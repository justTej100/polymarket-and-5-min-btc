"""Discrete states for the tabular chapters (2-8).

A state is (gap bucket, time bucket, UP-price bucket, position). With the
defaults that is 9 x 10 x 5 x 3 = 1,350 states: small enough for tabular
methods to visit every state many times in a few thousand recorded windows.
Changing the edges is the main tabular knob (see ch. 9 for why tile coding
replaces this).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import N_POSITIONS
from .features import F


@dataclass(frozen=True)
class Discretizer:
    gap_edges: tuple[float, ...] = (-2.0, -1.0, -0.5, -0.15, 0.15, 0.5, 1.0, 2.0)
    time_buckets: int = 10
    price_edges: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)

    @property
    def n_gap(self) -> int:
        return len(self.gap_edges) + 1

    @property
    def n_price(self) -> int:
        return len(self.price_edges) + 1

    @property
    def n_states(self) -> int:
        return self.n_gap * self.time_buckets * self.n_price * N_POSITIONS

    def index(self, features: np.ndarray, position: int) -> int:
        gap = int(np.searchsorted(self.gap_edges, features[F["gap_z"]], side="right"))
        # time_frac runs 1 -> 0; bucket 0 is the start of the window.
        elapsed = 1.0 - float(features[F["time_frac"]])
        time = min(int(elapsed * self.time_buckets), self.time_buckets - 1)
        up_mid = 0.5 * (features[F["up_bid"]] + features[F["up_ask"]])
        price = int(np.searchsorted(self.price_edges, up_mid, side="right"))
        return ((gap * self.time_buckets + time) * self.n_price + price) * N_POSITIONS + position
