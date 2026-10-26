"""Tile coding and linear function helpers for chapters 9-13.

Tile coding (9.5.4): several overlapping grids ("tilings") over a few
continuous features; each tiling contributes one active binary feature, so
x(s) is a short list of indices and a linear value is a sum of weights.
Tilings are offset asymmetrically (displacements 1, 3, 5, ... in units of
tile_width / n_tilings), as the book recommends. Discrete parts of the state
(position) and the action are hashed in, giving separate weights per
position and action.

Indices are hashed into a fixed-size table; occasional collisions are the
accepted cost (the book's IHT does the same once full).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .env.core import Observation
from .env.features import F


@dataclass(frozen=True)
class TileCoder:
    dims: tuple[int, ...]  # which entries of Observation.features to tile
    ranges: tuple[tuple[float, float], ...]
    n_tilings: int = 8
    tiles_per_dim: int = 8
    size: int = 2**16

    def active(self, features: np.ndarray, *extra: int) -> np.ndarray:
        scaled = []
        for d, (lo, hi) in zip(self.dims, self.ranges):
            x = (float(features[d]) - lo) / (hi - lo)
            scaled.append(min(max(x, 0.0), 1.0) * self.tiles_per_dim)
        out = np.empty(self.n_tilings, dtype=np.int64)
        for i in range(self.n_tilings):
            coords = tuple(
                math.floor(x + i * (2 * k + 1) / self.n_tilings) for k, x in enumerate(scaled)
            )
            out[i] = hash((i, coords, extra)) % self.size
        return out


def tile_coder_for(env, n_tilings: int = 8, tiles_per_dim: int = 8) -> TileCoder:
    """Toy env: tile (gap, time). Market env: tile (gap_z, time left, UP ask)."""
    if hasattr(env, "max_gap"):  # ToyMarketEnv
        return TileCoder((0, 1), ((-1.0, 1.0), (0.0, 1.0)), n_tilings, tiles_per_dim, 2**14)
    return TileCoder(
        (F["gap_z"], F["time_frac"], F["up_ask"]),
        ((-3.0, 3.0), (0.0, 1.0), (0.0, 1.0)),
        n_tilings,
        tiles_per_dim,
        2**18,
    )


def state_tiles(coder: TileCoder, obs: Observation) -> np.ndarray:
    return coder.active(obs.features, obs.position)


def action_tiles(coder: TileCoder, obs: Observation, action: int) -> np.ndarray:
    return coder.active(obs.features, obs.position, 1000 + action)


def all_action_tiles(coder: TileCoder, obs: Observation, n_actions: int) -> list[np.ndarray]:
    return [action_tiles(coder, obs, a) for a in range(n_actions)]


def linear_q(w: np.ndarray, tiles: list[np.ndarray]) -> np.ndarray:
    return np.array([w[idx].sum() for idx in tiles])
