"""Tick recorder: one file per 5-minute window, for offline RL.

The live runner calls begin() when a window activates, observe() for every
snapshot it emits, and finish() at rollover. Samples are bucketed by whole
second (the last snapshot inside a second wins), then laid out on a dense
300-row grid: seconds with no sample are forward-filled from the previous
second and marked observed=false. Seconds before the first sample stay null.

The finished window is uploaded off the event loop, so a slow upload never
stalls the feed. Storage is chosen from the environment:

    R2_* variables set   -> Cloudflare R2 (see data/r2_store.py)
    RECORDER_LOCAL_DIR   -> a local folder with the same key layout
    neither              -> recording is off
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Optional

from data.r2_store import LocalStore, WindowStore, r2_from_env, r2_prefix
from data.window import WINDOW_SECONDS, WindowRecord, encode, object_key

from ..feed.gamma_client import ActiveMarketMeta
from ..strategies.base import MarketSnapshot

log = logging.getLogger("recorder")


@dataclass
class _Sample:
    ts_ms: int
    btc: float
    eth: Optional[float]
    up_bid: Optional[float]
    up_ask: Optional[float]
    down_bid: Optional[float]
    down_ask: Optional[float]


class TickRecorder:
    def __init__(self, store: Optional[WindowStore], prefix: str = "windows/") -> None:
        self.store = store
        self.prefix = prefix
        self._market: Optional[ActiveMarketMeta] = None
        self._samples: dict[int, _Sample] = {}
        self._price_to_beat: Optional[float] = None
        self._price_to_beat_pending = True
        self.windows_written = 0
        self.last_error: Optional[str] = None

    def configure(self, store: Optional[WindowStore], prefix: Optional[str] = None) -> None:
        self.store = store
        if prefix:
            self.prefix = prefix

    def configure_from_env(self) -> None:
        self.configure(store_from_env(), r2_prefix())

    @property
    def enabled(self) -> bool:
        return self.store is not None

    # -- capture -------------------------------------------------------------

    def begin(self, market: ActiveMarketMeta) -> None:
        """Starts a fresh buffer; anything unfinished is discarded."""
        self._market = market
        self._samples = {}
        self._price_to_beat = None
        self._price_to_beat_pending = True

    def observe(self, snapshot: MarketSnapshot) -> None:
        market = self._market
        if not self.enabled or market is None or snapshot.condition_id != market.condition_id:
            return
        second = (snapshot.timestamp - market.open_time_ms) // 1000
        if not 0 <= second < WINDOW_SECONDS:
            return
        self._samples[second] = _Sample(
            ts_ms=snapshot.timestamp,
            btc=snapshot.current_price,
            eth=snapshot.eth_price,
            up_bid=snapshot.up_bid,
            up_ask=snapshot.up_ask,
            down_bid=snapshot.down_bid,
            down_ask=snapshot.down_ask,
        )
        self._price_to_beat = snapshot.price_to_beat
        self._price_to_beat_pending = snapshot.price_to_beat_pending

    # -- output --------------------------------------------------------------

    def finish(self, outcome: Optional[str]) -> Optional[WindowRecord]:
        """Builds the window record and clears the buffer.

        Returns None when nothing was observed (or recording is off).
        """
        market = self._market
        samples = self._samples
        self._market = None
        self._samples = {}
        if not self.enabled or market is None or not samples:
            return None

        columns: dict[str, list] = {
            name: []
            for name in ("second", "ts_ms", "btc", "eth", "up_bid", "up_ask", "down_bid", "down_ask", "observed")
        }
        previous: Optional[_Sample] = None
        for second in range(WINDOW_SECONDS):
            sample = samples.get(second)
            observed = sample is not None
            if sample is None:
                sample = previous  # forward-fill the gap (None before the first sample)
            columns["second"].append(second)
            columns["observed"].append(observed)
            for name in ("ts_ms", "btc", "eth", "up_bid", "up_ask", "down_bid", "down_ask"):
                columns[name].append(getattr(sample, name) if sample is not None else None)
            previous = sample

        return WindowRecord(
            condition_id=market.condition_id,
            slug=market.slug,
            question=market.question,
            open_time_ms=market.open_time_ms,
            close_time_ms=market.close_time_ms,
            price_to_beat=self._price_to_beat,
            price_to_beat_pending=self._price_to_beat_pending,
            outcome=outcome,
            columns=columns,
        )

    async def upload(self, record: WindowRecord) -> None:
        if self.store is None:
            return
        key = object_key(record, self.prefix)
        try:
            await asyncio.to_thread(self.store.put, key, encode(record))
        except Exception as err:  # noqa: BLE001 -- a failed upload must not kill the feed
            self.last_error = str(err)
            log.error("could not save window %s: %s", key, err)
            return
        self.windows_written += 1
        log.info(
            "saved %s (%d/%d seconds observed, %s)",
            key,
            record.observed_seconds,
            WINDOW_SECONDS,
            "complete" if record.complete else "partial",
        )


def store_from_env() -> Optional[WindowStore]:
    store: Optional[WindowStore] = None
    try:
        store = r2_from_env()
    except Exception as err:  # noqa: BLE001 -- bad credentials should not stop the board
        log.error("R2 is configured but could not be set up: %s", err)
    if store is not None:
        log.info("recording windows to R2")
        return store
    local_dir = os.environ.get("RECORDER_LOCAL_DIR")
    if local_dir:
        log.info("recording windows to %s", local_dir)
        return LocalStore(local_dir)
    log.info("recording is off (set R2_* or RECORDER_LOCAL_DIR to turn it on)")
    return None


# One recorder for the whole process. Configured when the runner starts, after
# .env has been loaded.
recorder = TickRecorder(None)
