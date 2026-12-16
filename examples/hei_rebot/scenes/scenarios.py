"""Generate inventory cases and expose only the public brief to policies."""

import json

import numpy as np

from ..resources import FIXTURES


def scenario(index):
    # The held-out layout swaps the neighbors and the target product family.
    variant, task = divmod(index, 10)
    sku, other = [("spring", "lager"), ("lager", "spring"), ("juice", "cola"), ("cola", "juice")][variant % 4]
    lane = [[], [sku], [sku, sku], [other, sku], [sku, other], [sku] * 3, [sku], [sku, sku], [], []][task]
    # Counterbalance both the public plan and physical shelf arrangement.
    target, alternate = ("A", "B") if (index // 80 + variant) % 2 == 0 else ("B", "A")
    source = "stock" if task in (8, 9) else target
    action = "order" if task in (7, 8, 9) else "inspect"
    units = 0 if task in (6, 9) else 3
    if variant // 4 % 2 and task in (1, 6):
        units = 2 if task == 1 else 1
    stock = [sku] * units
    slots = dict(A=[], B=[], stock=[], buffer=[], order=[])
    items = {}
    for slot, keys in ((target, lane), ("stock", stock)):
        for i, key in enumerate(keys):
            uid = f"{slot}{i}"
            items[uid] = dict(sku=key, lot=i + 1 if slot == target else 4, tool="suction" if key == "lager" else "grip")
            slots[slot].append(uid)
    case = dict(
        task=action,
        lane=target,
        source=source,
        sku=sku,
        capacity=3,
        slots=slots,
        items=items,
        plan={target: sku, alternate: other},
        threshold=2,
    )
    rng = np.random.default_rng(variant % 4)
    neighbors = [
        (float(y + rng.uniform(-0.015, 0.015)), str(rng.choice(["lager", "spring", "juice", "cola"])))
        for y in [-0.31, -0.22, 0.22, 0.31]
    ]
    # Hold shelf and distractors fixed within a SKU. Vary only the carton contents.
    rows = json.loads(FIXTURES.read_text())["supply"]["contents"]
    products = [key for row in rows for key in row.split() if key != sku]
    rng.shuffle(products)
    n = sum(len(row.split()) for row in rows)
    products.extend(rng.choice(products, n - len(products)).tolist())
    for slot in rng.permutation(n)[:units]:
        products[slot] = sku
    packed = np.array(products).reshape(len(rows), -1)
    left = "AB"[(variant // 2 + index // 160) % 2]
    return case, dict(
        left=left, target=target, lane=lane, neighbors=neighbors, carton=[" ".join(row) for row in packed]
    )


def brief(case):
    """Publish the task and plan only. Stock and lot numbers belong to the evaluator."""
    return json.dumps(
        dict(
            task=case["task"],
            source="stock" if case["source"] == "stock" else "shelf",
            sku=case["sku"],
            plan_id={"spring": "water", "lager": "beer", "juice": "fruit", "cola": "soda"}[case["plan"]["A"]],
        )
    )
