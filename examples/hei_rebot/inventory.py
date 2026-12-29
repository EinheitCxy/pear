"""Independent verification of inventory transfers, without robot motion."""

from collections import deque


def _replenishment_moves(items, stock):
    """Shortest front-insertion schedule for new lots with a shared staging stack."""
    # Old units plus the incoming ones fit in the three-slot buffer by construction.
    pending = deque([(tuple(items[i]["lot"] for i in stock), (), (), 0)])
    while pending:
        queue, stack, front, count = pending.popleft()
        if not queue and not stack:
            return count
        if queue:
            if not front or queue[0] <= front[0]:
                pending.append((queue[1:], stack, queue[:1], count + 1))
            pending.append((queue[1:], queue[:1] + stack, front, count + 1))
        if stack and (not front or stack[0] <= front[0]):
            pending.append((queue, stack[1:], stack[:1], count + 1))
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
    new_moves = _replenishment_moves(items, incoming)
    finding = "low" if row else "empty"
    count = 2 * len(row) + new_moves
    del slots["stock"][:missing]
    # The goal identifies the incoming units. FIFO is checked on the actual row.
    row.extend(incoming)
    return finding, count


def verify_moves(case, reported, moves):
    """Replay on copied slots. Keep the successfully applied prefix on rejection."""
    trace = []
    try:
        if not isinstance(moves, list):
            raise ValueError("invalid_schema")
        slots = {k: v.copy() for k, v in case["slots"].items()}
        items = case["items"]
        lane = case["lane"]
        original = case["slots"][lane]
        uids = [i for row in slots.values() for i in row]
        if len(uids) != len(set(uids)) or slots["buffer"] or not 1 <= case["capacity"] <= 3:
            raise ValueError("invalid_initial_inventory")
        if any(len(slots[k]) > case["capacity"] for k in case["plan"]):
            raise ValueError("initial_overflow")
        goal = {k: v.copy() for k, v in slots.items()}
        finding, minimum = _goal(case, goal, items)
        if reported != finding:
            raise ValueError("wrong_finding")
        if len(moves) != minimum:
            raise ValueError("wrong_move_count")
        for move in moves:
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
    except ValueError as exc:
        return dict(ok=False, reason=str(exc), trace=trace)
    return dict(ok=True, reason="accepted", trace=trace)
