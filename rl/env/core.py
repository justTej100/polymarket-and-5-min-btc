"""The shared MDP interface every chapter is written against.

Actions (one fixed-size unit, at most one position at a time):
    HOLD      do nothing
    BUY_UP    flat -> long UP, pays the UP ask (+ fee)
    BUY_DOWN  flat -> long DOWN, pays the DOWN ask (+ fee)
    CLOSE     long -> flat, receives the bid (- fee)

An action that isn't legal in the current state (buying while already long,
closing while flat, trading a side with no quote) is executed as HOLD and
reported in info["illegal"]. Observation.legal lets algorithms mask them.

Reward is cash flow in dollars per share: negative on a buy, positive on a
close, and $1 per share held on the winning side when the window resolves.
The undiscounted episode return is the window's P&L (gamma = 1).

Position encoding: 0 = flat, 1 = long UP, 2 = long DOWN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

HOLD, BUY_UP, BUY_DOWN, CLOSE = 0, 1, 2, 3
N_ACTIONS = 4
ACTION_NAMES = ("hold", "buy_up", "buy_down", "close")

FLAT, LONG_UP, LONG_DOWN = 0, 1, 2
N_POSITIONS = 3


@dataclass
class Observation:
    state: int  # discrete state index, for tabular methods
    features: np.ndarray  # real-valued feature vector, for approximation
    t: int  # seconds (market env) or steps (toy env) since window open
    position: int  # FLAT / LONG_UP / LONG_DOWN
    legal: tuple[bool, bool, bool, bool]  # per action

    def legal_actions(self) -> list[int]:
        return [a for a, ok in enumerate(self.legal) if ok]


class Env(Protocol):
    n_states: int
    n_actions: int
    n_features: int

    def reset(self, **kwargs: Any) -> Observation: ...

    def step(self, action: int) -> tuple[Observation, float, bool, dict]: ...


def legal_mask(position: int, can_buy_up: bool, can_buy_down: bool, can_close: bool):
    return (
        True,
        position == FLAT and can_buy_up,
        position == FLAT and can_buy_down,
        position != FLAT and can_close,
    )


def position_one_hot(position: int) -> np.ndarray:
    out = np.zeros(N_POSITIONS)
    out[position] = 1.0
    return out
