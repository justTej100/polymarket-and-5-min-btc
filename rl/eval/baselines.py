"""The 9 rule-based strategies, replayed inside the RL env.

Each strategy from polymarket/strategies/ becomes an env policy, so baselines
and agents are scored with identical fills, fees and windows.

Signals map to the one-unit action space like this:
    YES      -> hold UP     (close a DOWN position first)
    NO       -> hold DOWN   (close an UP position first)
    NEUTRAL  -> be flat
    BOTH     -> keep whatever is held (one unit can't hold both sides)

A switch takes two decisions (close, then buy), because the env allows one
action per step. The rule strategies size by confidence in the live paper
engine; here every baseline trades the same single share as the agents.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from polymarket.strategies import STRATEGIES
from polymarket.strategies.base import BOTH, NEUTRAL, NO, YES, MarketHistory, MarketSnapshot, Strategy

from ..core import Policy
from ..env.core import BUY_DOWN, BUY_UP, CLOSE, FLAT, HOLD, LONG_DOWN, LONG_UP, N_ACTIONS, Observation
from ..env.features import WindowArrays
from ..env.market_env import MarketEnv
from .metrics import window_pnl


def _q(value: float) -> Optional[float]:
    return None if not np.isfinite(value) else float(value)


def window_snapshots(window: WindowArrays) -> list[MarketSnapshot]:
    """Rebuilds the per-second MarketSnapshots a strategy would have seen live."""
    snapshots = []
    for t in range(window.btc.size):
        up_bid, up_ask = _q(window.up_bid[t]), _q(window.up_ask[t])
        down_bid, down_ask = _q(window.down_bid[t]), _q(window.down_ask[t])
        up_mid = (up_bid + up_ask) / 2 if up_bid is not None and up_ask is not None else None
        down_mid = (
            (down_bid + down_ask) / 2 if down_bid is not None and down_ask is not None else None
        )
        yes_price = up_mid if up_mid is not None else (1 - down_mid if down_mid is not None else 0.5)
        no_price = down_mid if down_mid is not None else 1 - yes_price
        snapshots.append(
            MarketSnapshot(
                condition_id=window.slug,
                price_to_beat=window.strike,
                current_price=float(window.btc[t]),
                yes_price=yes_price,
                no_price=no_price,
                seconds_remaining=window.btc.size - t,
                timestamp=window.open_time_ms + t * 1000,
                yes_bid_ask_spread=(up_ask - up_bid) if up_bid is not None and up_ask is not None else 0.01,
                up_bid=up_bid,
                up_ask=up_ask,
                down_bid=down_bid,
                down_ask=down_ask,
            )
        )
    return snapshots


class RulePolicy:
    """Wraps a rule strategy as a policy over MarketEnv observations."""

    def __init__(self, strategy: Strategy, env: MarketEnv) -> None:
        self.strategy = strategy
        self.env = env
        self._snapshots: dict[int, list[MarketSnapshot]] = {}
        self._signals: dict[int, dict[int, str]] = {}

    @property
    def name(self) -> str:
        return self.strategy.id

    def direction(self, window_index: int, t: int) -> str:
        cache = self._signals.setdefault(window_index, {})
        if t not in cache:
            snaps = self._snapshots.get(window_index)
            if snaps is None:
                snaps = window_snapshots(self.env.windows[window_index])
                self._snapshots[window_index] = snaps
            history = MarketHistory(snapshots=snaps[: t + 1])
            cache[t] = self.strategy.evaluate(snaps[t], history).direction
        return cache[t]

    def __call__(self, obs: Observation) -> int:
        direction = self.direction(self.env.window_index, obs.t)
        target = {YES: LONG_UP, NO: LONG_DOWN, NEUTRAL: FLAT, BOTH: obs.position}[direction]
        if target == obs.position:
            return HOLD
        if obs.position != FLAT:
            return CLOSE if obs.legal[CLOSE] else HOLD
        action = BUY_UP if target == LONG_UP else BUY_DOWN
        return action if obs.legal[action] else HOLD

    def probs(self, obs: Observation, epsilon: float = 0.1) -> np.ndarray:
        """An epsilon-soft version b(.|s), so off-policy methods (ch. 5, 11) can
        learn from the baselines' behaviour with importance sampling."""
        legal = np.asarray(obs.legal, dtype=bool)
        probs = np.zeros(N_ACTIONS)
        probs[legal] = epsilon / legal.sum()
        probs[self(obs)] += 1.0 - epsilon
        return probs


def baseline_policies(env: MarketEnv) -> dict[str, RulePolicy]:
    return {s.id: RulePolicy(s, env) for s in STRATEGIES}


def baseline_pnl(env: MarketEnv, window_indices: Optional[list[int]] = None) -> dict[str, np.ndarray]:
    """Per-window P&L for every rule strategy on the env's windows."""
    return {name: window_pnl(env, policy, window_indices) for name, policy in baseline_policies(env).items()}


def flat_policy(_: Observation) -> int:
    """Never trades. Its P&L is exactly zero -- the floor every agent must clear."""
    return HOLD


__all__ = ["RulePolicy", "baseline_policies", "baseline_pnl", "flat_policy", "window_snapshots", "Policy"]
