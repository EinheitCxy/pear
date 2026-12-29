"""Single-cell response contract shared by teacher and student."""

import json

from ..robot.channels import GRIPPER_INDEX

CODE_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}},
    "required": ["code"],
    "additionalProperties": False,
}


def parse_code(raw):
    """Use the same single-cell envelope for teacher and student."""
    pairs = json.loads(raw, object_pairs_hook=tuple)
    if not (type(pairs) is tuple and len(pairs) == 1 and pairs[0][0] == "code" and isinstance(pairs[0][1], str)):
        raise ValueError("Expected exactly one code string")
    return pairs[0][1]


def _options(call):
    if call.get("tool") == "propose_grasps":
        candidates = (call.get("result") or {}).get("candidates")
        # Oversized RPent fields may be represented by a structured omission marker.
        if isinstance(candidates, list):
            return candidates
    return ()


def compact_grasps(prior):
    return sum(len(_options(c)) for c in prior) > 3


def displayed_motors(robot):
    # Rounding before converting to rack travel can change the displayed hundredth of a mm.
    def motors(values):
        return [v if i in GRIPPER_INDEX.values() else round(v, 7) for i, v in enumerate(values)]

    return dict(robot, measured=motors(robot["measured"]), target=motors(robot["target"]))


def observation_text(payload):
    """Keep multi-grasp requests small without changing bindings or execution receipts."""
    calls = payload["prior"]
    if compact_grasps(calls):
        # Preserve contact_xyz, stored poses and the exact motor sample in the execution log.
        def display(x):
            return [round(v, 7) for v in x]

        def pose(g):
            out = g.copy()
            for key in ("xyz", "pre_xyz", "closing_axis", "quaternion_xyzw"):
                if key in g:
                    out[key] = display(g[key])
            if "tilt_rad" in g:
                out["tilt_rad"] = round(g["tilt_rad"], 7)
            return out

        prior = []
        for call in calls:
            if choices := _options(call):
                result = dict(call["result"], candidates=[pose(g) for g in choices])
                call = dict(call, result=result)
            prior.append(call)
        payload = dict(payload, prior=prior, robot=displayed_motors(payload["robot"]))

    # A literal Qwen marker inside a public note or program is data, not another image or role.
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<|", r"\u003c|")
