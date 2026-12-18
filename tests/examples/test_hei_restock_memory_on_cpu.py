import json

import pytest

from examples.hei_rebot.restock_memory import RestockMemory

CONTEXT = {"task": "restock", "product": "cola", "assist": False, "reference": "v1"}
CORRECTION = [0.002, 0.0, 0.0]


def episode(path, initial="B", develop=True, **context):
    return RestockMemory(path, context=CONTEXT | context, initial=initial, develop=develop)


def attempt(memory, status="completed", *, speed=0.8, offset=CORRECTION, segment="insert", **evidence):
    memory.record(
        segment,
        speed_scale=speed,
        offset_xyz=offset,
        receipt={
            "receipt_id": "after" if status == "completed" else "before",
            "status": status,
            "reason": None if status == "completed" else "misaligned",
            "verified": status == "completed",
            "executed_steps": 20,
            **evidence,
        },
    )


def propose(path):
    memory = episode(path, "A")
    attempt(memory, "needs_recovery", speed=1.0)
    attempt(memory)
    return memory.finish(True)


def test_only_independent_development_can_promote_and_snapshot_is_frozen(tmp_path):
    path = tmp_path / "memory.json"
    reader = episode(path, develop=False)
    defaults = reader.recall("insert")
    assert defaults["source"] == "default" and defaults["speed_scale"] == 1.0
    assert defaults["offset_xyz"] == [0, 0, 0]
    proposal = propose(path)
    assert [row["receipt_id"] for row in proposal["attempts"]] == ["before", "after"]
    assert proposal["changes"]
    assert episode(path, "A").recall("insert") == defaults
    assert episode(path, develop=False).recall("insert") == defaults
    trial = episode(path)
    hint = trial.recall("insert")
    assert hint["source"] == "trial" and hint["speed_scale"] == 0.8
    assert hint["offset_xyz"] == CORRECTION
    hint["offset_xyz"][0] = -0.01
    assert trial.recall("insert")["offset_xyz"] == CORRECTION
    attempt(trial, version=hint["version"])
    result = trial.finish(True)
    assert result["attempts"][0]["applied"] and result["changes"]
    json.dumps(result, allow_nan=False)
    assert reader.recall("insert") == defaults
    assert episode(path, "C", False).recall("insert") == trial.recall("insert") | {"source": "active"}
    for other in ({"assist": True}, {"product": "tea"}, {"reference": "v2"}):
        assert episode(path, **other).recall("insert") == defaults
    assert episode(path).recall("align") == defaults


@pytest.mark.parametrize("override", [{"speed": 0.9}, {"offset": [0, 0, 0]}, {"executed_steps": 0}, {"version": "v0"}])
def test_unused_or_stale_suggestion_is_not_a_trial(tmp_path, override):
    path = tmp_path / "memory.json"
    propose(path)
    trial = episode(path)
    assert trial.recall("insert")["source"] == "trial"
    attempt(trial, **override)
    assert not trial.finish(True)["changes"]
    assert episode(path, "C").recall("insert")["source"] == "trial"
    assert episode(path, develop=False).recall("insert")["source"] == "default"


@pytest.mark.parametrize(
    "before,after,success",
    [
        ({"status": "uncertain"}, {}, True),
        ({"executed_steps": 0}, {}, True),
        ({"segment": "align"}, {}, True),
        ({"speed": 0.8}, {}, True),
        ({}, {"verified": False}, True),
        ({}, {"receipt_id": "before"}, True),
        ({}, {}, False),
    ],
)
def test_proposal_needs_executed_deviation_verified_change_and_episode_success(tmp_path, before, after, success):
    path = tmp_path / "memory.json"
    memory = episode(path, "A")
    attempt(memory, **({"status": "needs_recovery", "speed": 1.0} | before))
    attempt(memory, **after)
    assert not memory.finish(success)["changes"]
    assert episode(path).recall("insert")["source"] == "default"


@pytest.mark.parametrize("promote", [False, True])
def test_adopted_failure_retires_only_in_development(tmp_path, promote):
    path = tmp_path / "memory.json"
    propose(path)
    if promote:
        trial = episode(path)
        attempt(trial)
        trial.finish(True)
    old = path.read_bytes()
    evaluation = episode(path, "C", False)
    attempt(evaluation)
    assert not evaluation.finish(False)["changes"]
    assert path.read_bytes() == old
    development = episode(path, "C")
    attempt(development)
    assert development.finish(False)["changes"]
    assert episode(path, "D").recall("insert")["source"] == "default"
    with pytest.raises(RuntimeError):
        development.finish(True)


def test_trial_that_needed_another_correction_does_not_become_active(tmp_path):
    path = tmp_path / "memory.json"
    propose(path)
    trial = episode(path)
    attempt(trial, "needs_recovery")
    attempt(trial, speed=0.7)
    trial.finish(True)
    assert episode(path, "C", False).recall("insert")["source"] == "default"
    hint = episode(path, "C").recall("insert")
    assert hint["source"] == "trial" and hint["speed_scale"] == 0.7


def test_successful_reuse_does_not_create_a_duplicate_trial(tmp_path):
    path = tmp_path / "memory.json"
    propose(path)
    trial = episode(path)
    attempt(trial, "needs_recovery", speed=1.0)
    attempt(trial)
    trial.finish(True)
    assert episode(path, "C").recall("insert")["source"] == "active"


def test_new_proposal_preserves_active_until_independent_replacement(tmp_path):
    path = tmp_path / "memory.json"
    propose(path)
    trial = episode(path)
    attempt(trial)
    trial.finish(True)
    correction = episode(path, "C")
    attempt(correction, "needs_recovery", speed=1.0)
    attempt(correction, speed=0.7)
    correction.finish(True)
    assert episode(path, "D", False).recall("insert")["speed_scale"] == 0.8
    replacement = episode(path, "D")
    assert replacement.recall("insert")["speed_scale"] == 0.7
    attempt(replacement, speed=0.7)
    replacement.finish(True)
    assert episode(path, "E", False).recall("insert")["speed_scale"] == 0.7
    failure = episode(path, "E")
    attempt(failure, speed=0.7)
    failure.finish(False)
    assert episode(path, "F", False).recall("insert")["source"] == "default"


@pytest.mark.parametrize(
    "bad",
    [{"speed": float("nan")}, {"speed": True}, {"speed": 1.21}, {"offset": [0, 0]}, {"offset": [0, 0, 0.031]}],
)
def test_parameter_bounds(bad):
    with pytest.raises(ValueError):
        attempt(episode(None, develop=False), **bad)


def test_stale_writer_cannot_erase_a_published_version(tmp_path):
    path = tmp_path / "memory.json"
    stale = episode(path, assist=True)
    propose(path)
    attempt(stale, "needs_recovery", speed=1.0)
    attempt(stale)
    with pytest.raises(RuntimeError):
        stale.finish(True)
    assert episode(path).recall("insert")["source"] == "trial"


def test_interrupted_inference_only_archives_used_hint(tmp_path):
    path = tmp_path / "memory.json"
    propose(path)
    original = path.read_bytes()
    trial = episode(path)
    attempt(trial, version=trial.recall("insert")["version"])
    report = trial.finish(False, publish=False)
    assert report["attempts"][0]["applied"] and not report["changes"]
    assert path.read_bytes() == original
