"""Execute retail planning cells without granting the program access to the evaluator."""

import json
from copy import deepcopy
from typing import Literal

import numpy as np
from pydantic import Field
from pyrualean._robot import RobotBase

from .ari import CAMERAS, INVENTORY, VISION, Args, Views
from .ari.dispatch import CellToolkit, execute_cell
from .ari.schemas import SKU
from .cells import Cells
from .inventory import verify_moves
from .perception.camera import _open_png
from .scenes.scenarios import brief
from .tasks.prompts import EXECUTION_PROMPT, SYSTEM


class _Brief(Args):
    task: Literal["inspect", "order"]
    source: Literal["shelf", "stock"]
    sku: SKU
    plan_id: Literal["water", "beer", "fruit", "soda"]


def validate_observation(case, body):
    """Validate an initial observation for this case and return only the public brief and RGB."""
    return _decode_observation(body, brief(case))


def _decode_observation(body, expected_brief):
    if (
        not isinstance(body, dict)
        or set(body) != {"messages", "max_tokens"}
        or type(body["max_tokens"]) is not int
        or body["max_tokens"] != 512
        or not isinstance(body["messages"], list)
        or len(body["messages"]) != 2
    ):
        raise ValueError("Expected a two-message inventory observation")
    system, user = body["messages"]
    if (
        system != {"role": "system", "content": SYSTEM}
        or not isinstance(user, dict)
        or set(user) != {"role", "content"}
        or user["role"] != "user"
        or not isinstance(user["content"], list)
        or len(user["content"]) != 7
    ):
        raise ValueError("Expected the inventory system prompt, public brief and three views")
    blocks = user["content"]
    try:
        public = _Brief.model_validate_json(blocks[0]["text"]).model_dump()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid public brief") from exc
    text = json.dumps(public)
    if blocks[0] != {"type": "text", "text": text} or (expected_brief is not None and text != expected_brief):
        raise ValueError("Mismatched public brief")

    frames = {}
    for name, label, image in zip(CAMERAS, blocks[1::2], blocks[2::2], strict=True):
        if (
            label != {"type": "text", "text": name}
            or not isinstance(image, dict)
            or set(image) != {"type", "image"}
            or image["type"] != "image"
            or not isinstance(image["image"], str)
        ):
            raise ValueError("Expected ordered inventory camera views")
        try:
            with _open_png(image["image"]) as frame:
                if frame.size != (640, 480) or frame.mode != "RGB" or frame.is_animated:
                    raise ValueError("Expected a single 640x480 RGB frame")
                frames[name] = np.asarray(frame)
                # PNG annotations may follow the pixel data. The HEI encoder emits bare RGB.
                if frame.info:
                    raise ValueError("Unexpected camera metadata")
        except (OSError, ValueError, SyntaxError) as exc:
            raise ValueError(f"Invalid inventory RGB image for {name}") from exc
    return public, frames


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

    def __init__(self, body, *, expected_brief=None, carton=None, segment=None):
        self.body = deepcopy(body)
        self.history = []
        self.held = None
        self.moves = []
        self.finding = None
        self.visible_stock = None
        self.saw_carton = False
        public, frames = _decode_observation(self.body, expected_brief)
        self.views = Views(frames.__getitem__, records=public, carton=carton, segment=segment)
        tools = SKILLS | READS
        self.cells = Cells(tuple(tools))
        super().__init__(CellToolkit(self, tools, readonly=READS, views=self.views))

    def state(self):
        return dict(holding=self.held is not None, transfers=len(self.moves), observation="initial")

    def request(self):
        body = deepcopy(self.body)
        if not self.history:
            return body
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
        if source == "stock" and not self.saw_carton:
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
    if case is None or body is None:
        raise ValueError("Inventory policy requires an observed case")
    program = StockProgram(body, expected_brief=brief(case), carton=carton, segment=segment)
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
                or calls[-1]["result"].get("status") == "execution_failed"
            ):
                break
    finally:
        program.close(ledger)
    return _receipt(case, program, feedback, carton), rows


def _receipt(case, program, feedback, carton):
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
        receipt = verify_moves(case, program.finding, program.moves)
    if carton is not None:
        estimate = program.visible_stock if program.saw_carton else None
        receipt.update(visible_stock=estimate, decision_ok=receipt["ok"], decision_reason=receipt["reason"])
        if receipt["ok"] and (estimate is None or estimate != len(case["slots"]["stock"])):
            receipt.update(ok=False, reason="unknown_stock" if estimate is None else "wrong_stock_count")
    return dict(finding=program.finding, feedback=feedback, **receipt)
