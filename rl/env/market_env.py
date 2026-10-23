"""Replay env: every episode is one recorded 5-minute window.

The agent decides every `step_seconds` (default 1s, so 300 decisions per
episode). A trade at second t fills at that second's recorded quote; then
time advances. After the last decision the window resolves and any open
position pays $1 per share if it is on the winning side.

The market itself doesn't react to the agent (one share is far below the
book's depth), so replaying recorded quotes is a fair simulation for this
action space. That is also why an empirical model can be built from any
behaviour policy (rl/model/empirical.py).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from data.window import WINDOW_SECONDS, WindowRecord

from .core import (
    BUY_DOWN,
    BUY_UP,
    CLOSE,
    FLAT,
    LONG_DOWN,
    LONG_UP,
    N_ACTIONS,
    Observation,
    legal_mask,
    position_one_hot,
)
from .discretize import Discretizer
from .features import FEATURE_NAMES, WindowArrays, window_arrays
from .fills import FeeModel


class MarketEnv:
    n_actions = N_ACTIONS

    def __init__(
        self,
        windows: Sequence[WindowRecord | WindowArrays],
        step_seconds: int = 1,
        fees: FeeModel = FeeModel(),
        discretizer: Discretizer = Discretizer(),
        seed: Optional[int] = None,
    ) -> None:
        if not windows:
            raise ValueError("MarketEnv needs at least one window")
        if not 1 <= step_seconds <= WINDOW_SECONDS:
            raise ValueError("step_seconds must be between 1 and 300")
        self.windows = [w if isinstance(w, WindowArrays) else window_arrays(w) for w in windows]
        self.step_seconds = step_seconds
        self.fees = fees
        self.discretizer = discretizer
        self.rng = np.random.default_rng(seed)
        self.n_states = discretizer.n_states
        # Market features + position one-hot + a constant bias term.
        self.n_features = len(FEATURE_NAMES) + 3 + 1

        self.window: Optional[WindowArrays] = None
        self.window_index = -1
        self.t = 0
        self.position = FLAT

    @property
    def decisions_per_episode(self) -> int:
        return -(-WINDOW_SECONDS // self.step_seconds)

    # -- episode -------------------------------------------------------------

    def reset(self, window_index: Optional[int] = None) -> Observation:
        if window_index is None:
            window_index = int(self.rng.integers(len(self.windows)))
        self.window_index = window_index
        self.window = self.windows[window_index]
        self.t = 0
        self.position = FLAT
        return self._observe()

    def step(self, action: int) -> tuple[Observation, float, bool, dict]:
        if self.window is None:
            raise RuntimeError("call reset() first")
        w, t = self.window, self.t
        obs_legal = self._legal()
        illegal = not obs_legal[action]
        reward = 0.0

        if not illegal:
            if action == BUY_UP:
                reward -= self.fees.buy_cost(w.up_ask[t])
                self.position = LONG_UP
            elif action == BUY_DOWN:
                reward -= self.fees.buy_cost(w.down_ask[t])
                self.position = LONG_DOWN
            elif action == CLOSE:
                bid = w.up_bid[t] if self.position == LONG_UP else w.down_bid[t]
                reward += self.fees.sell_proceeds(bid)
                self.position = FLAT

        self.t = t + self.step_seconds
        done = self.t >= WINDOW_SECONDS
        if done:
            reward += self._settlement()
            self.t = WINDOW_SECONDS - 1  # keep the final observation in range
        return self._observe(), float(reward), done, {"illegal": illegal}

    # -- helpers -------------------------------------------------------------

    def _settlement(self) -> float:
        assert self.window is not None
        if self.position == FLAT:
            return 0.0
        won = (self.position == LONG_UP) == self.window.outcome_up
        return 1.0 if won else 0.0

    def _legal(self) -> tuple[bool, bool, bool, bool]:
        w, t = self.window, self.t
        assert w is not None
        if self.position == LONG_UP:
            can_close = bool(np.isfinite(w.up_bid[t]))
        elif self.position == LONG_DOWN:
            can_close = bool(np.isfinite(w.down_bid[t]))
        else:
            can_close = False
        return legal_mask(
            self.position,
            bool(np.isfinite(w.up_ask[t])),
            bool(np.isfinite(w.down_ask[t])),
            can_close,
        )

    def _observe(self) -> Observation:
        assert self.window is not None
        market = self.window.features[self.t]
        features = np.concatenate([market, position_one_hot(self.position), [1.0]])
        return Observation(
            state=self.discretizer.index(market, self.position),
            features=features,
            t=self.t,
            position=self.position,
            legal=self._legal(),
        )
