"""Observe, request one bounded Python cell, execute, and repeat."""

import json
from time import monotonic, perf_counter

from .motion import observed_step


def model_policy(out, *, port, thinking=False):
    from ..student import QwenStudent

    def record(reply):
        with (out / "responses.jsonl").open("a") as responses:
            responses.write(json.dumps(reply, allow_nan=False) + "\n")

    return QwenStudent(port, record=record, thinking=thinking)


def _wait_sample(sensors, tick):
    """Read the same motor channels as robo.state(), independently of camera and map availability."""
    from .odometry import gripper_gap_mm

    try:
        state = sensors.state()
    except (OSError, ValueError) as exc:
        return dict(tick=tick, unavailable=str(exc))
    if state["ticks"] != tick:
        return dict(tick=tick, unavailable="Motor sample is not current")
    return dict(tick=tick, gap_mm={arm: gap["measured"] for arm, gap in gripper_gap_mm(state).items()})


def _gap_delta(before, after):
    delta = {}
    for arm in ("left", "right"):
        a = before.get("gap_mm", {}).get(arm)
        b = after.get("gap_mm", {}).get(arm)
        delta[arm] = round(b - a, 2) if a is not None and b is not None else None
    return delta


def advance_wait(agent, steps):
    """Advance physics during inference, keeping arm targets and the recorded base control."""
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
    student = getattr(agent.bridge, "student", None)
    if not student:
        agent.bridge.views.frames.clear()
    agent.bridge.views.focus = None
    idle_base = student.navigation.idle_base if student and student.navigation is not None else None
    sensors = student.sensors if student else None
    try:
        if sensors is not None:
            record.summary["before"] = _wait_sample(sensors, start)
        for _ in range(steps):
            if idle_base:
                idle_base()
            observed_step(sim)
        record.ok = True
    finally:
        sim.phase = phase
        record.env_steps = sim.ticks - start
        record.elapsed_s = perf_counter() - begin
        if idle_base:
            idle_base()
        if "before" in record.summary:
            after = _wait_sample(sensors, sim.ticks)
            record.summary.update(
                after=after,
                duration_s=record.env_steps * sim.dt,
                gap_delta_mm=_gap_delta(record.summary["before"], after),
            )


def _request(agent, attempt):
    body = agent.request()
    if not attempt:
        return body
    # No code ran. Never echo a partial program or retry a tool that already moved.
    messages = body["messages"]
    retry = "\nLast reply was invalid and did not run. Return one short JSON object with a code string."
    return dict(body, messages=[dict(messages[0], content=messages[0]["content"] + retry), *messages[1:]])


def _attempt_waits(turn):
    if "model_attempts" not in turn and "attempt_wait_steps" not in turn:
        return [turn["wait_steps"]]
    waits = turn.get("attempt_wait_steps")
    if (
        type(turn.get("model_attempts")) is not int
        or turn["model_attempts"] != 2
        or not isinstance(waits, list)
        or len(waits) != 2
        or any(type(n) is not int or n < 0 for n in waits)
        or sum(waits) != turn["wait_steps"]
    ):
        raise ValueError("Invalid wait steps per model attempt")
    return waits


def replay_sensors(agent, cells, out, *, inference_physics):
    """Capture the independent public input at the same point as an online request."""
    with (out / "requests.jsonl").open("x") as requests:
        for cell in cells:
            if agent.sim.claim is not None or agent.sim.failure:
                break
            waits = _attempt_waits(cell) if inference_physics else [0]
            for attempt, steps in enumerate(waits):
                requests.write(json.dumps(_request(agent, attempt), allow_nan=False) + "\n")
                advance_wait(agent, steps)
            agent.execute(cell["code"] if inference_physics else cell)
            if inference_physics:
                agent.history[-1]["wait_steps"] = cell["wait_steps"]
                if len(waits) > 1:
                    agent.history[-1].update(model_attempts=len(waits), attempt_wait_steps=waits)


def interact(agent, policy, out, *, inference_physics=False):
    from ..student import InvalidModelReply

    student = agent.bridge.student
    if student is None or student.sensors is None:
        raise ValueError("Online restocking requires the sensor experiment")
    remainder = 0.0
    sim = agent.sim
    with (out / "requests.jsonl").open("x") as requests:
        while sim.claim is None:
            if sim.failure:
                break
            seconds = 0
            waits = []
            for attempt in range(2):
                body = _request(agent, attempt)
                if getattr(policy, "thinking", False) is True:
                    body["max_tokens"] = 5120
                    body["answer_reserve"] = 512
                requests.write(json.dumps(body, allow_nan=False) + "\n")
                requests.flush()
                start = monotonic()
                try:
                    code = policy(body)
                    if not isinstance(code, str) or not code.strip():
                        raise InvalidModelReply("Expected a non-empty Python cell")
                    break
                except InvalidModelReply:
                    if attempt:
                        raise
                finally:
                    elapsed = monotonic() - start
                    seconds += elapsed
                    if inference_physics:
                        total = remainder + elapsed / sim.dt
                        steps = int(total + 1e-9)
                        remainder = total - steps
                        advance_wait(agent, steps)
                        waits.append(steps)
                if sim.failure:
                    return sim.failure
            if sim.failure:
                return sim.failure
            index = len(agent.history)
            try:
                agent.execute(code)
            finally:
                # A later tool can raise after the agent has archived an executed prefix.
                if len(agent.history) > index:
                    agent.history[index]["model_seconds"] = seconds
                    if attempt:
                        agent.history[index]["model_attempts"] = attempt + 1
                    if inference_physics:
                        agent.history[index]["wait_steps"] = sum(waits)
                        if attempt:
                            agent.history[index]["attempt_wait_steps"] = waits
    return None
