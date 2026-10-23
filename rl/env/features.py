"""State features computed from one recorded window.

All features at second t use only data up to and including t (no peeking).
Per second:

    gap_z      (btc - strike) / (sigma * sqrt(seconds_left)) -- how many
               standard deviations BTC is from the strike, given the time left
    time_frac  seconds_left / 300
    up_bid, up_ask, down_bid, down_ask   order-book quotes (0-1)
    up_spread  up_ask - up_bid
    mom_10, mom_30, mom_60   BTC return over the last 10/30/60s, in bp
    vol_60     per-second BTC volatility over the last 60s, in bp

Missing quotes are filled for the *features* (complement of the other side,
else 0.5) but stay NaN in the raw arrays, so the env refuses to trade them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.window import WINDOW_SECONDS, WindowRecord

FEATURE_NAMES = (
    "gap_z",
    "time_frac",
    "up_bid",
    "up_ask",
    "down_bid",
    "down_ask",
    "up_spread",
    "mom_10",
    "mom_30",
    "mom_60",
    "vol_60",
)
F = {name: i for i, name in enumerate(FEATURE_NAMES)}

VOL_LOOKBACK = 60
GAP_Z_CLIP = 5.0
# Floor on per-second $ volatility, as a fraction of the strike, so gap_z
# stays finite in a dead-flat market.
MIN_SIGMA_FRAC = 1e-5


@dataclass
class WindowArrays:
    """One window as NumPy arrays, ready for the env."""

    slug: str
    open_time_ms: int
    strike: float
    outcome_up: bool
    btc: np.ndarray  # (300,), back/forward-filled
    up_bid: np.ndarray  # (300,), NaN where missing
    up_ask: np.ndarray
    down_bid: np.ndarray
    down_ask: np.ndarray
    features: np.ndarray  # (300, len(FEATURE_NAMES))


def _column(record: WindowRecord, name: str) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in record.columns[name]], dtype=float)


def _fill_edges(values: np.ndarray) -> np.ndarray:
    """Back-fills leading NaNs with the first real value (forward-fill is
    already done by the recorder)."""
    out = values.copy()
    finite = np.flatnonzero(np.isfinite(out))
    if finite.size == 0:
        raise ValueError("window has no BTC prices")
    out[: finite[0]] = out[finite[0]]
    # Defensive forward fill in case a file wasn't produced by the recorder.
    for i in range(1, out.size):
        if not np.isfinite(out[i]):
            out[i] = out[i - 1]
    return out


def _filled_quote(own: np.ndarray, opposite: np.ndarray) -> np.ndarray:
    out = own.copy()
    missing = ~np.isfinite(out)
    out[missing] = 1.0 - opposite[missing]
    out[~np.isfinite(out)] = 0.5
    return out


def window_arrays(record: WindowRecord) -> WindowArrays:
    if record.price_to_beat is None or record.outcome not in ("UP", "DOWN"):
        raise ValueError(f"window {record.slug} has no strike or outcome")
    strike = float(record.price_to_beat)
    btc = _fill_edges(_column(record, "btc"))
    up_bid, up_ask = _column(record, "up_bid"), _column(record, "up_ask")
    down_bid, down_ask = _column(record, "down_bid"), _column(record, "down_ask")

    f_up_bid = _filled_quote(up_bid, down_ask)
    f_up_ask = _filled_quote(up_ask, down_bid)
    f_down_bid = _filled_quote(down_bid, up_ask)
    f_down_ask = _filled_quote(down_ask, up_bid)

    n = WINDOW_SECONDS
    seconds_left = (n - np.arange(n)).astype(float)
    diffs = np.diff(btc, prepend=btc[0])
    sigma = np.empty(n)
    for t in range(n):
        window = diffs[max(1, t - VOL_LOOKBACK + 1) : t + 1]
        sigma[t] = window.std() if window.size >= 2 else 0.0
    sigma = np.maximum(sigma, strike * MIN_SIGMA_FRAC)

    gap_z = np.clip((btc - strike) / (sigma * np.sqrt(seconds_left)), -GAP_Z_CLIP, GAP_Z_CLIP)

    def momentum(k: int) -> np.ndarray:
        past = btc[np.maximum(np.arange(n) - k, 0)]
        return (btc - past) / past * 1e4

    features = np.column_stack(
        [
            gap_z,
            seconds_left / n,
            f_up_bid,
            f_up_ask,
            f_down_bid,
            f_down_ask,
            f_up_ask - f_up_bid,
            momentum(10),
            momentum(30),
            momentum(60),
            sigma / strike * 1e4,
        ]
    )
    return WindowArrays(
        slug=record.slug,
        open_time_ms=record.open_time_ms,
        strike=strike,
        outcome_up=record.outcome == "UP",
        btc=btc,
        up_bid=up_bid,
        up_ask=up_ask,
        down_bid=down_bid,
        down_ask=down_ask,
        features=features,
    )
