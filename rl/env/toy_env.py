"""A tiny synthetic market with a known model, for checking algorithms.

Never used for reported results -- it exists so every chapter's algorithm can
be shown to learn on a problem whose answer is known before it ever touches
recorded data.

The market: a "gap" (BTC minus strike, in ticks) does a lazy random walk on
-K..K for T steps. Both sides always quote ask = 0.5 + half_spread and
bid = 0.5 - half_spread, regardless of the gap -- a deliberately mispriced
market. At the end UP wins if gap > 0, DOWN if gap < 0, a coin flip at 0.
So the optimal policy buys the side the gap favours once it is far enough
from 0 relative to the time left, and the exact optimum is computable.

It has the same interface and action rules as MarketEnv, plus
transition_model() giving the true p(s', r | s, a) for DP (ch. 4).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .core import (
    BUY_DOWN,
    BUY_UP,
    CLOSE,
    FLAT,
    LONG_DOWN,
    LONG_UP,
    N_ACTIONS,
    N_POSITIONS,
    Observation,
    legal_mask,
    position_one_hot,
)

# One transition: (probability, next_state, reward, done)
Transition = tuple[float, int, float, bool]


class ToyMarketEnv:
    n_actions = N_ACTIONS

    def __init__(
        self,
        horizon: int = 8,
        max_gap: int = 3,
        move_probs: tuple[float, float, float] = (0.3, 0.4, 0.3),  # down, stay, up
        half_spread: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        if abs(sum(move_probs) - 1.0) > 1e-9:
            raise ValueError("move_probs must sum to 1")
        self.horizon = horizon
        self.max_gap = max_gap
        self.move_probs = move_probs
        self.ask = 0.5 + half_spread
        self.bid = 0.5 - half_spread
        self.rng = np.random.default_rng(seed)
        self.n_gaps = 2 * max_gap + 1
        self.n_states = horizon * self.n_gaps * N_POSITIONS
        self.n_features = 2 + N_POSITIONS + 1  # gap, time, position one-hot, bias

        self.t = 0
        self.gap = 0
        self.position = FLAT

    # -- state indexing --------------------------------------------------------

    def state_index(self, t: int, gap: int, position: int) -> int:
        return (t * self.n_gaps + (gap + self.max_gap)) * N_POSITIONS + position

    def decode_state(self, state: int) -> tuple[int, int, int]:
        position = state % N_POSITIONS
        rest = state // N_POSITIONS
        return rest // self.n_gaps, rest % self.n_gaps - self.max_gap, position

    # -- episode -------------------------------------------------------------

    def reset(self, start_state: Optional[int] = None) -> Observation:
        """Starts at t=0, gap=0, flat -- or at any state (exploring starts)."""
        if start_state is None:
            self.t, self.gap, self.position = 0, 0, FLAT
        else:
            self.t, self.gap, self.position = self.decode_state(start_state)
        return self._observe()

    def step(self, action: int) -> tuple[Observation, float, bool, dict]:
        legal = legal_mask(self.position, True, True, True)
        illegal = not legal[action]
        reward, self.position = self._trade(action if not illegal else 0, self.position)
        move = self.rng.choice(3, p=self.move_probs) - 1
        self.gap = int(np.clip(self.gap + move, -self.max_gap, self.max_gap))
        self.t += 1
        done = self.t >= self.horizon
        if done:
            reward += self._settle_expected(self.gap, self.position, sample=True)
            self.t = self.horizon - 1
        return self._observe(), float(reward), done, {"illegal": illegal}

    # -- the true model --------------------------------------------------------

    def transition_model(self) -> list[list[list[Transition]]]:
        """P[s][a] = [(prob, s', r, done), ...] -- the exact MDP.

        Terminal transitions use the expected settlement payout at the final
        gap (0.5 at gap 0), which leaves expected returns unchanged.
        """
        model: list[list[list[Transition]]] = []
        for s in range(self.n_states):
            t, gap, position = self.decode_state(s)
            legal = legal_mask(position, True, True, True)
            per_action: list[list[Transition]] = []
            for a in range(N_ACTIONS):
                trade_reward, new_position = self._trade(a if legal[a] else 0, position)
                outcomes: dict[tuple[int, bool], list[float]] = {}
                for move, p in zip((-1, 0, 1), self.move_probs):
                    if p == 0:
                        continue
                    g2 = int(np.clip(gap + move, -self.max_gap, self.max_gap))
                    done = t + 1 >= self.horizon
                    reward = trade_reward
                    if done:
                        reward += self._settle_expected(g2, new_position, sample=False)
                        s2 = self.state_index(self.horizon - 1, g2, new_position)
                    else:
                        s2 = self.state_index(t + 1, g2, new_position)
                    entry = outcomes.setdefault((s2, done), [0.0, 0.0])
                    entry[0] += p
                    entry[1] += p * reward
                per_action.append(
                    [(p, s2, r_sum / p, done) for (s2, done), (p, r_sum) in outcomes.items()]
                )
            model.append(per_action)
        return model

    # -- helpers -------------------------------------------------------------

    def _trade(self, action: int, position: int) -> tuple[float, int]:
        if action == BUY_UP and position == FLAT:
            return -self.ask, LONG_UP
        if action == BUY_DOWN and position == FLAT:
            return -self.ask, LONG_DOWN
        if action == CLOSE and position != FLAT:
            return self.bid, FLAT
        return 0.0, position

    def _settle_expected(self, gap: int, position: int, sample: bool) -> float:
        if position == FLAT:
            return 0.0
        if gap == 0:
            if not sample:
                return 0.5
            return float(self.rng.random() < 0.5)
        up_wins = gap > 0
        return 1.0 if (position == LONG_UP) == up_wins else 0.0

    def _observe(self) -> Observation:
        features = np.concatenate(
            [
                [self.gap / self.max_gap, 1.0 - self.t / self.horizon],
                position_one_hot(self.position),
                [1.0],
            ]
        )
        return Observation(
            state=self.state_index(self.t, self.gap, self.position),
            features=features,
            t=self.t,
            position=self.position,
            legal=legal_mask(self.position, True, True, True),
        )
