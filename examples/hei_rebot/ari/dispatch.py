from rpent.code_policy.feedback import project_cell_feedback
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.base import Tool, ToolResult
from rpent.tools.toolkit import Toolkit

from .schemas import INVENTORY, SPATIAL, VISION


def execute_cell(cells, code, dispatch, *, stop_on_finish, archive_calls=False):
    """Motion ends immediately at finish. Offline plans must reject subsequent calls."""
    calls = []

    def call(name, args):
        result = dispatch(name, args)
        calls.append(dict(call=len(calls) + 1, tool=name, arguments=args, result=result))
        return None if stop_on_finish and name == "finish" else result

    raw = {"exception": None}
    try:
        cells.execute(code, call)
    except ValueError as exc:
        raw["exception"] = dict(type="ValueError", message=str(exc)[:512])
    if archive_calls:
        # Restocking projects the previous turn for the prompt after archiving all receipts.
        if cells.stdout:
            raw["stdout"] = cells.stdout
        return dict(raw, call_results=calls)
    return project_cell_feedback(raw, calls=calls, mode="structured")


def _invoke(owner, name, kwargs):
    result = getattr(owner, name)(**kwargs)
    # RPent and PyRUA require a mapping even when the public lookup returns None.
    return ToolResult(data={"trajectory": result} if name == "recall" else result)


class CellToolkit(Toolkit):
    def __init__(self, handler, schemas, *, memory=None, readonly=(), steps=None, views=None):
        self.steps = steps
        super().__init__(dashboard_events=NullDashboardEventSink(), memory=memory, action_model_available=False)
        for name, schema in schemas.items():
            owner = (
                views if views is not None and name in (VISION | SPATIAL | INVENTORY) and name != "state" else handler
            )
            self.add_tool(
                Tool(
                    name=name,
                    description=name.replace("_", " "),
                    args_schema=schema,
                    handler=lambda _name=name, _owner=owner, **kwargs: _invoke(_owner, _name, kwargs),
                    _input_schema=schema.model_json_schema(),
                    readonly=name in readonly,
                    capture_after=False,
                )
            )

    def _register_common_tools(self):
        """Only expose the episode's registered commands to the cell executor."""

    def execute_tool(self, name, input_dict):
        # The planner dispatch path imports common I/O and converts all handler
        # exceptions to payloads. Keep native exceptions for the cell executor.
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"Unknown tool: {name}")
        args = tool.args_schema.model_validate(input_dict)
        with self.tool_operation(readonly=tool.readonly):
            self.raise_if_cancelled()
            return tool(**args.model_dump()).data

    def env_steps(self):
        return self.steps() if self.steps else None
