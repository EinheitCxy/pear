"""Observe, request one bounded Python cell, execute, and repeat."""

import json
from time import monotonic, perf_counter

from .motion import observed_step


def model_policy(out, *, teacher_data, port, thinking=False):
    if teacher_data:
        from ..astra import Astra

        return Astra(out, effort="medium")
    from ..student import QwenStudent

    def record(reply):
        with (out / "responses.jsonl").open("a") as responses:
            responses.write(json.dumps(reply, allow_nan=False) + "\n")

    return QwenStudent(port, record=record, thinking=thinking)


def advance_wait(agent, steps):
    """Integrate the last targets, with no ARI action or synthetic receipt."""
    if type(steps) is not int or steps < 0:
        raise ValueError("Expected nonnegative integer wait_steps")
    if not steps:
        return
    sim = agent.sim
    start, phase = sim.ticks, sim.phase
    record = agent.bridge.ledger.open("inference_wait", {"steps": steps}, stateful=True)
    begin = perf_counter()
    sim.phase = "inference"
    sim.timeline.append(dict(start=start, phase=sim.phase))
    sim.checks = {}
    if hasattr(sim, "tail_peak"):
        del sim.tail_peak
    # A student query refers to the exposure in the outstanding request, even after a delay.
    if not getattr(agent.bridge, "student", None):
        agent.bridge.views.frames.clear()
    agent.bridge.views.focus = None
    try:
        for _ in range(steps):
            observed_step(sim)
        record.ok = True
    finally:
        sim.phase = phase
        record.env_steps = sim.ticks - start
        record.elapsed_s = perf_counter() - begin


def interact(agent, policy, out, *, inference_physics=False):
    remainder = 0.0
    sim = agent.sim
    with (out / "requests.jsonl").open("x") as requests:
        while sim.claim is None:
            if sim.failure:
                break
            body = agent.request()
            if getattr(policy, "thinking", False) is True:
                body["max_tokens"] = 5120
                body["answer_reserve"] = 512
            requests.write(json.dumps(body, allow_nan=False) + "\n")
            requests.flush()
            start = monotonic()
            try:
                code = policy(body)
            finally:
                elapsed = monotonic() - start
                if inference_physics:
                    total = remainder + elapsed / sim.dt
                    steps = int(total + 1e-9)
                    remainder = total - steps
                    advance_wait(agent, steps)
            if not isinstance(code, str) or not code.strip():
                raise ValueError("Expected a non-empty Python cell")
            agent.execute(code)
            agent.history[-1]["model_seconds"] = elapsed
            if inference_physics:
                agent.history[-1]["wait_steps"] = steps
    return None
