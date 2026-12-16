import math
import subprocess
import sys
from pathlib import Path

import pytest

from pear.models.qwen3_5.mlx_trainer.objective import grpo_advantages


def test_success_and_failure_advantages_use_sample_standard_deviation():
    epsilon = 1e-6
    expected = 0.5 / (math.sqrt(0.5) + epsilon)
    assert grpo_advantages([0.0, 1.0]) == pytest.approx([-expected, expected])


def test_one_group_is_centered_and_uses_the_requested_epsilon():
    rewards = [0, 0, 1]
    epsilon = 0.01
    denominator = math.sqrt(1 / 3) + epsilon
    expected = [-1 / 3 / denominator, -1 / 3 / denominator, 2 / 3 / denominator]
    advantages = grpo_advantages(rewards, epsilon=epsilon)
    assert advantages == pytest.approx(expected)
    assert sum(advantages) == pytest.approx(0)


@pytest.mark.parametrize("rewards", [[0, 0], [1, 1, 1]])
def test_no_reward_variance_has_zero_advantages(rewards):
    assert grpo_advantages(rewards) == [0.0] * len(rewards)


@pytest.mark.parametrize("rewards", [[], [1], [0, True], [0, "1"], [[0, 1], [1, 0]], [0, math.nan], [0, math.inf]])
def test_invalid_reward_groups_are_rejected(rewards):
    with pytest.raises(ValueError):
        grpo_advantages(rewards)


@pytest.mark.parametrize("epsilon", [0, -1, True, math.inf, math.nan])
def test_invalid_advantage_epsilon_is_rejected(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        grpo_advantages([0, 1], epsilon=epsilon)


def test_reward_math_imports_and_runs_without_mlx():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['mlx'] = None; "
            "from pear.models.qwen3_5.mlx_trainer.objective import grpo_advantages; "
            "assert grpo_advantages([0, 1])[1] > 0",
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
