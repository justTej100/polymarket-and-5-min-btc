"""How results are judged (docs/DESIGN.md, section 7).

An agent "beats the market" only if, on the held-out test windows:
  1. its mean P&L per window after fees is positive,
  2. the bootstrap confidence interval of that mean excludes zero, and
  3. it is ahead of the best rule-based baseline on the same windows
     (checked with a paired bootstrap of the per-window differences).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from ..core import Policy, run_episode
from ..env.market_env import MarketEnv


@dataclass
class Interval:
    mean: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def window_pnl(env: MarketEnv, policy: Policy, window_indices: Optional[list[int]] = None) -> np.ndarray:
    """P&L of `policy` on each window, every window played exactly once."""
    indices = range(len(env.windows)) if window_indices is None else window_indices
    return np.array(
        [run_episode(env, policy, {"window_index": i}).total_return for i in indices],
        dtype=float,
    )


def bootstrap_mean(
    values: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Interval:
    """Percentile bootstrap CI for the mean."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("no values")
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(values.mean()), float(low), float(high))


@dataclass
class Verdict:
    agent: Interval
    best_baseline: str
    vs_best_baseline: Interval  # mean of (agent - baseline) per window
    beats_market: bool

    def to_dict(self) -> dict:
        return asdict(self)


def judge(
    agent_pnl: np.ndarray,
    baseline_pnl: dict[str, np.ndarray],
    alpha: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Verdict:
    """Applies the three-part bar. All arrays are per window, same windows."""
    if not baseline_pnl:
        raise ValueError("need at least one baseline")
    rng = rng or np.random.default_rng(0)
    agent_pnl = np.asarray(agent_pnl, dtype=float)
    best_name = max(baseline_pnl, key=lambda k: float(np.mean(baseline_pnl[k])))
    best = np.asarray(baseline_pnl[best_name], dtype=float)
    if best.shape != agent_pnl.shape:
        raise ValueError("agent and baseline must be evaluated on the same windows")

    agent_ci = bootstrap_mean(agent_pnl, alpha=alpha, rng=rng)
    diff_ci = bootstrap_mean(agent_pnl - best, alpha=alpha, rng=rng)
    beats = agent_ci.mean > 0 and agent_ci.low > 0 and diff_ci.low > 0
    return Verdict(agent_ci, best_name, diff_ci, beats)
