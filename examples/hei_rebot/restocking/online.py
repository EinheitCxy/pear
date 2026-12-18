"""Observe, request one bounded Python cell, execute, and repeat."""

import json
from time import monotonic


def model_policy(out, *, teacher_data, port):
    if teacher_data:
        from ..astra import Astra

        return Astra(out, effort="medium")
    from ..student import QwenStudent

    def record(reply):
        with (out / "responses.jsonl").open("a") as responses:
            responses.write(json.dumps(reply, allow_nan=False) + "\n")

    return QwenStudent(port, record=record)


def interact(agent, policy, out):
    sim = agent.sim
    with (out / "requests.jsonl").open("x") as requests:
        while sim.claim is None:
            if sim.failure:
                break
            body = agent.request()
            requests.write(json.dumps(body, allow_nan=False) + "\n")
            requests.flush()
            start = monotonic()
            code = policy(body)
            elapsed = monotonic() - start
            if not isinstance(code, str) or not code.strip():
                raise ValueError("Expected a non-empty Python cell")
            agent.execute(code)
            agent.history[-1]["model_seconds"] = elapsed
    return None
