import math
from collections.abc import Sequence
from numbers import Real


def _positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number above 0")


def grpo_advantages(rewards: Sequence[float], epsilon: float = 1e-6) -> list[float]:
    """Normalize one prompt's reward group using sample std (``ddof=1``).

    Constant-reward groups return zero advantages; the training coordinator must
    still discard and replace those groups according to PEAR's DAPO filter.
    """
    _positive_finite(epsilon, "epsilon")
    if len(rewards) < 2:
        raise ValueError("a GRPO group must contain at least two rewards")
    if any(isinstance(reward, bool) or not isinstance(reward, Real) or not math.isfinite(reward) for reward in rewards):
        raise ValueError("rewards must be one group of finite scalar numbers")
    values = [float(reward) for reward in rewards]
    mean = math.fsum(values) / len(values)
    sample_std = math.sqrt(math.fsum((reward - mean) ** 2 for reward in values) / (len(values) - 1))
    return [(reward - mean) / (sample_std + epsilon) for reward in values]
