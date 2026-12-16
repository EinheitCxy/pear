import json
import time
from contextlib import closing

import numpy as np

from ..agent import Agent
from ..sim import Station


def episode(side, variant, policy, memory, cells, out=None):
    rows = []
    with closing(Station(side, variant)) as sim:
        agent = Agent(sim, memory)
        for index in range(cells):
            body = agent.request()
            start = time.monotonic()
            code = policy(body)
            elapsed = time.monotonic() - start
            receipt = agent.execute(code)
            row = dict(turn=index, body=body, code=code, receipt=receipt, latency_s=elapsed)
            rows.append(row)
            if out:
                with (out / "turns.jsonl").open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)
                print(side, index, round(elapsed, 2), code, receipt.get("exception"), sim.ticks, flush=True)
            if sim.claim or sim.ticks >= 500:
                break
        result = dict(
            side=side,
            variant=variant,
            success=agent.success,
            claim=sim.claim,
            events=sim.events,
            ticks=sim.ticks,
            physical_success=sim.success,
            turns=len(rows),
            final_xyz=sim.data.body(sim.obj).xpos.tolist(),
            final_quat=sim.data.body(sim.obj).xquat.tolist(),
        )
        if out:
            agent.bridge.ledger.write_jsonl(out / "ledger.jsonl")
            np.save(out / "motors.npy", np.asarray(sim.trace))
            (out / "result.json").write_text(json.dumps(result, indent=2))
        return result, rows
