"""Single-cell response contract shared by teacher and student."""

import json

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
