"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from data.window import WINDOW_SECONDS, WindowRecord

OPEN_MS = 1_797_930_900_000


def synthetic_record(
    index: int = 0,
    drift: float = 0.0,
    seed: int = 0,
    up_ask: float = 0.52,
    up_bid: float = 0.48,
    missing_up_ask_at: tuple[int, ...] = (),
) -> WindowRecord:
    """A complete fake window: BTC random walk around 100k, flat 48/52 book."""
    rng = np.random.default_rng(seed + index)
    btc = 100_000.0 + np.cumsum(rng.normal(drift, 5.0, WINDOW_SECONDS))
    open_ms = OPEN_MS + index * WINDOW_SECONDS * 1000
    up_asks = [None if t in missing_up_ask_at else up_ask for t in range(WINDOW_SECONDS)]
    return WindowRecord(
        condition_id=f"0x{index}",
        slug=f"btc-updown-5m-{open_ms // 1000}",
        open_time_ms=open_ms,
        close_time_ms=open_ms + WINDOW_SECONDS * 1000,
        price_to_beat=100_000.0,
        price_to_beat_pending=False,
        outcome="UP" if btc[-1] >= 100_000.0 else "DOWN",
        columns={
            "second": list(range(WINDOW_SECONDS)),
            "ts_ms": [open_ms + t * 1000 for t in range(WINDOW_SECONDS)],
            "btc": btc.tolist(),
            "eth": [3_000.0] * WINDOW_SECONDS,
            "up_bid": [up_bid] * WINDOW_SECONDS,
            "up_ask": up_asks,
            "down_bid": [1 - up_ask] * WINDOW_SECONDS,
            "down_ask": [1 - up_bid] * WINDOW_SECONDS,
            "observed": [True] * WINDOW_SECONDS,
        },
    )


@pytest.fixture
def make_record():
    return synthetic_record


# -- toy-env helpers for the chapter tests ---------------------------------------


@pytest.fixture
def toy():
    from rl.env.toy_env import ToyMarketEnv

    return ToyMarketEnv(seed=0)


@pytest.fixture
def toy_optimum(toy):
    """(v*, q*) of the toy env from value iteration on its true model."""
    from rl.chapters.ch04_dp import value_iteration

    return value_iteration(toy.transition_model())


def toy_score(env, policy, episodes: int = 600) -> float:
    from rl.core import run_episode

    return float(np.mean([run_episode(env, policy).total_return for _ in range(episodes)]))


@pytest.fixture
def score():
    return toy_score
