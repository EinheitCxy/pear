"""Execute retail planning cells without granting the program access to the evaluator."""

import json
from copy import deepcopy
from typing import Literal

from pydantic import Field
from pyrualean._robot import RobotBase

from .ari import CAMERAS, INVENTORY, VISION, Args, Views, decode
from .ari.dispatch import CellToolkit, execute_cell
from .cells import Cells
from .inventory import verify
from .tasks.prompts import EXECUTION_PROMPT


class _Pick(Args):
    source: Literal["A", "B", "stock", "buffer"]
    tool: Literal["grip", "suction"]


class _Place(Args):
    target: Literal["A", "B", "buffer", "order"]


class _Finish(Args):
    finding: Literal["low", "empty", "misplaced", "ok", "pick", "unavailable"]
    visible_stock: int | None = Field(default=None, ge=0)


SKILLS = {"pick": _Pick, "place": _Place, "finish": _Finish}
READS = VISION | INVENTORY
MAX_TURNS = 3


class StockProgram(RobotBase):
    """One simulated hand. Record pairs first, then score them against a fresh inventory."""

    NAME = "hei_inventory"
    STATEFUL_TOOLS = frozenset(SKILLS)
    SUMMARY_KEYS = ("holding", "finding")

    def __init__(self, body=None, *, carton=None, segment=None):
        self.body = body
        self.history = []
        self.held = None
        self.moves = []
        self.finding = None
        self.visible_stock = None
        self.saw_carton = False
        self.views = None
        tools = SKILLS.copy()
        if body is not None and len(body["messages"]) > 1:
            blocks = body["messages"][1]["content"]
            if blocks[0]["text"].lstrip().startswith("{"):
                public = json.loads(blocks[0]["text"])
                if public.keys() != {"task", "source", "sku", "plan_id"} or public["source"] not in ("shelf", "stock"):
                    raise ValueError("Invalid public brief: regenerate visual stock cases")
                if len(blocks) != 7 or tuple(b["text"] for b in blocks[1::2]) != CAMERAS:
                    raise ValueError("Invalid inspection views")
                frames = {name: decode(block) for name, block in zip(CAMERAS, blocks[2::2], strict=True)}
                self.views = Views(frames.__getitem__, records=public, carton=carton, segment=segment)
                tools.update(READS)
        self.cells = Cells(tuple(tools))
        super().__init__(CellToolkit(self, tools, readonly=READS, views=self.views))

    def state(self):
        return dict(holding=self.held is not None, transfers=len(self.moves), observation="initial")

    def request(self):
        if not self.history:
            return self.body
        body = deepcopy(self.body)
        blocks = body["messages"][1]["content"]
        blocks[0]["text"] += "\nPrevious cells and receipts (initial images unchanged): " + json.dumps(self.history)
        calls = self.history[-1]["feedback"]["call_results"]
        if len(self.history) == 1 and [c["tool"] for c in calls] == ["get_planogram"]:
            blocks[0]["text"] += (
                "\nMatch the requested SKU to the returned plan. Call scan_sku for its lane and get_sku for "
                "the product. Stop for the results before transferring anything."
            )
        else:
            blocks[0]["text"] += "\n" + EXECUTION_PROMPT
        self.views.attach(blocks)
        if any(c["tool"] in ("get_inventory", "get_sku") and c["result"].get("view") == "carton" for c in calls):
            self.saw_carton = True
        return body

    def pick(self, source, tool):
        if self.views is not None and source == "stock" and not self.saw_carton:
            raise ValueError("inspect_carton_first")
        if self.held is not None:
            raise ValueError("already_holding")
        self.held = (source, tool)
        return {"holding": True}

    def place(self, target):
        if self.held is None:
            raise ValueError("nothing_held")
        source, tool = self.held
        self.moves.append([source, target, tool])
        self.held = None
        return {"holding": False}

    def finish(self, finding, visible_stock=None):
        if self.held is not None:
            raise ValueError("unfinished_transfer")
        self.finding = finding
        self.visible_stock = visible_stock
        return {"finding": finding}

    def _dispatch(self, name, args):
        if self.finding is not None:
            raise ValueError("call_after_finish")
        if name in READS:
            if name != "state" and (self.moves or self.held):
                raise ValueError("no_observation_after_logical_transfer")
            return self._readonly(name, args)
        return self._stateful(name, args, dict)

    def execute(self, code):
        feedback = execute_cell(self.cells, code, self._dispatch, stop_on_finish=False)
        self.history.append(dict(code=code, feedback=feedback))
        return feedback

    def close(self, ledger=None):
        self._backend.close()
        if ledger is not None:
            self._ledger.write_jsonl(ledger)


def decide(case, body, policy, ledger=None, *, turns=MAX_TURNS, carton=None, segment=None):
    """Allow observation-only turns before a single final transfer program."""
    program = StockProgram(body, carton=carton, segment=segment)
    rows = []
    try:
        for _ in range(turns):
            request = program.request()
            code = policy(request)
            feedback = program.execute(code)
            rows.append(dict(body=request, code=code, feedback=feedback))
            calls = feedback["call_results"]
            if (
                feedback["exception"]
                or not calls
                or program.finding is not None
                or program.moves
                or program.held
                or program.views is None
                or calls[-1]["result"].get("status") == "execution_failed"
            ):
                break
    finally:
        program.close(ledger)
    failed = next(
        (c["result"]["reason"] for c in feedback["call_results"] if c["result"].get("status") == "execution_failed"),
        None,
    )
    if failed:
        receipt = dict(ok=False, reason=failed, trace=[])
    elif feedback["exception"] or program.finding is None:
        reason = feedback["exception"]["message"] if feedback["exception"] else "missing_finish"
        receipt = dict(ok=False, reason=reason, trace=[])
    else:
        decision = json.dumps(dict(finding=program.finding, moves=program.moves))
        receipt = verify(case, decision)
    if carton is not None:
        estimate = program.visible_stock if program.saw_carton else None
        receipt.update(visible_stock=estimate, decision_ok=receipt["ok"], decision_reason=receipt["reason"])
        if receipt["ok"] and (estimate is None or estimate != len(case["slots"]["stock"])):
            receipt.update(ok=False, reason="unknown_stock" if estimate is None else "wrong_stock_count")
    return dict(finding=program.finding, feedback=feedback, **receipt), rows


def replay(case, code, ledger=None, *, body=None):
    return decide(case, body, lambda _: code, ledger, turns=1)[0]
