"""Independent verification of JSON inventory decisions, without robot motion."""

import json
from collections import deque


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_key")
    return result


def _replenishment_moves(items, stock, free):
    """Shortest front-insertion schedule for new lots with a shared staging stack."""
    # Older display items already occupy the bottom of the buffer.
    pending = deque([(tuple(items[i]["lot"] for i in stock), (), (), 0)])
    while pending:
        queue, stack, placed, count = pending.popleft()
        if not queue and not stack:
            return count
        if queue:
            if not placed or queue[0] <= placed[0]:
                pending.append((queue[1:], stack, queue[:1] + placed, count + 1))
            if len(stack) < free:
                pending.append((queue[1:], queue[:1] + stack, placed, count + 1))
        if stack and (not placed or stack[0] <= placed[0]):
            pending.append((queue, stack[1:], stack[:1] + placed, count + 1))
    raise ValueError("unsortable_lots")


def _goal(case, slots, items):
    """Derive finding, exact final inventory and minimum move count independently."""
    lane = case["lane"]
    if case["task"] == "order":
        source = case["source"]
        if source not in (*case["plan"], "stock"):
            raise ValueError("invalid_source")
        row = slots[source]
        if not row or items[row[0]]["sku"] != case["sku"]:
            return "unavailable", 0
        slots["order"].insert(0, row.pop(0))
        return "pick", 1

    if case["task"] != "inspect":
        raise ValueError("invalid_task")
    row = slots[lane]
    sku = case["plan"][lane]
    for index, uid in enumerate(row):
        actual = items[uid]["sku"]
        if actual != sku:
            targets = [name for name, key in case["plan"].items() if key == actual and not slots[name]]
            if len(targets) != 1:
                raise ValueError("no_unique_empty_home")
            slots[targets[0]].append(row.pop(index))
            return "misplaced", 2 * index + 1
    missing = case["capacity"] - len(row)
    if not missing or (row and len(row) > case["threshold"]):
        return "ok", 0
    incoming = slots["stock"][:missing]
    if len(incoming) < missing or any(items[i]["sku"] != sku for i in incoming):
        return "unavailable", 0
    new_moves = _replenishment_moves(items, incoming, 3 - len(row))
    finding = "low" if row else "empty"
    count = 2 * len(row) + new_moves
    del slots["stock"][:missing]
    row.extend(sorted(incoming, key=lambda i: items[i]["lot"]))
    return finding, count


def verify(case, code):
    """Replay a front-to-front list of [source, destination, tool] transfers.

    Slots are copied. The trace records the successfully applied prefix on rejection.
    Solver inputs are trusted fixture data. Teacher output is strictly JSON.
    """
    trace = []
    try:
        if not isinstance(code, str):
            raise ValueError("invalid_json")
        answer = json.loads(code, object_pairs_hook=_unique)
        if (
            not isinstance(answer, dict)
            or answer.keys() != {"finding", "moves"}
            or not isinstance(answer["moves"], list)
        ):
            raise ValueError("invalid_schema")
        slots = {k: v.copy() for k, v in case["slots"].items()}
        items = case["items"]
        lane = case["lane"]
        original = slots[lane].copy()
        uids = [i for row in slots.values() for i in row]
        if len(uids) != len(set(uids)) or slots["buffer"] or not 1 <= case["capacity"] <= 3:
            raise ValueError("invalid_initial_inventory")
        if any(len(slots[k]) > case["capacity"] for k in case["plan"]):
            raise ValueError("initial_overflow")
        goal = {k: v.copy() for k, v in slots.items()}
        finding, minimum = _goal(case, goal, items)
        if answer["finding"] != finding:
            raise ValueError("wrong_finding")
        if len(answer["moves"]) != minimum:
            raise ValueError("wrong_move_count")
        for move in answer["moves"]:
            if not isinstance(move, list) or len(move) != 3 or not all(isinstance(x, str) for x in move):
                raise ValueError("invalid_move")
            src, dst, tool = move
            if src == dst or src not in slots or dst not in slots or src == "order" or dst == "stock":
                raise ValueError("illegal_route")
            if finding == "misplaced" and (src, dst) not in ((lane, "buffer"), ("buffer", lane)):
                if src != lane or dst not in case["plan"] or goal[dst] != slots[src][:1]:
                    raise ValueError("invalid_return_route")
            if not slots[src]:
                raise ValueError("empty_source")
            uid = slots[src][0]
            if tool not in ("grip", "suction") or tool != items[uid]["tool"]:
                raise ValueError("wrong_tool")
            if dst in case["plan"] and len(slots[dst]) >= case["capacity"] or dst == "buffer" and len(slots[dst]) >= 3:
                raise ValueError("overflow")
            if finding in ("low", "empty"):
                if len(trace) < len(original):
                    if (src, dst) != (lane, "buffer"):
                        raise ValueError("clear_lane_first")
                elif (src, dst) not in (("stock", lane), ("stock", "buffer"), ("buffer", lane)):
                    raise ValueError("invalid_restock_route")
            slots[dst].insert(0, slots[src].pop(0))
            trace.append(dict(source=src, target=dst, item=uid, tool=tool))
        if finding in ("low", "empty"):
            row = slots[lane]
            lots = [items[i]["lot"] for i in row]
            if lots != sorted(lots) or row[: len(original)] != original:
                raise ValueError("fifo_violation")
            # Equal incoming lots can exchange identities, but must match the picked stock.
            if set(row) == set(goal[lane]):
                goal[lane] = row
        if slots != goal:
            raise ValueError("wrong_final_inventory")
    except (json.JSONDecodeError, RecursionError):
        return dict(ok=False, reason="invalid_json", trace=trace)
    except ValueError as exc:
        return dict(ok=False, reason=str(exc), trace=trace)
    return dict(ok=True, reason="accepted", trace=trace)
