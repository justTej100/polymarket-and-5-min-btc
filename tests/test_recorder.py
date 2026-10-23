"""Tick recorder and window storage, no network."""

from __future__ import annotations

import asyncio

import pytest

from data.dataset import chronological_split, load_windows
from data.r2_store import LocalStore, sync
from data.window import WINDOW_SECONDS, WindowRecord, decode, encode, object_key
from polymarket.feed.gamma_client import ActiveMarketMeta
from polymarket.feed.recorder import TickRecorder
from polymarket.strategies.base import MarketSnapshot

OPEN_MS = 1_797_930_900_000  # 2026-12-22 09:15:00 UTC


def make_market(open_ms: int = OPEN_MS) -> ActiveMarketMeta:
    start = open_ms // 1000
    return ActiveMarketMeta(
        condition_id=f"0x{start}",
        slug=f"btc-updown-5m-{start}",
        question="Bitcoin Up or Down - test",
        up_token_id="up",
        down_token_id="down",
        open_time_ms=open_ms,
        close_time_ms=open_ms + WINDOW_SECONDS * 1000,
    )


def snap(market: ActiveMarketMeta, offset_ms: int, btc: float, **kw) -> MarketSnapshot:
    return MarketSnapshot(
        condition_id=market.condition_id,
        price_to_beat=kw.pop("price_to_beat", 100_000.0),
        current_price=btc,
        yes_price=0.5,
        no_price=0.5,
        seconds_remaining=0,
        timestamp=market.open_time_ms + offset_ms,
        up_bid=kw.pop("up_bid", 0.49),
        up_ask=kw.pop("up_ask", 0.51),
        down_bid=0.48,
        down_ask=0.52,
        eth_price=3_000.0,
        **kw,
    )


def full_window(recorder: TickRecorder, market: ActiveMarketMeta, outcome: str = "UP") -> WindowRecord:
    recorder.begin(market)
    for second in range(WINDOW_SECONDS):
        recorder.observe(snap(market, second * 1000 + 200, 100_000.0 + second))
    record = recorder.finish(outcome)
    assert record is not None
    return record


def test_samples_bucket_by_second_and_forward_fill_gaps(tmp_path):
    recorder = TickRecorder(LocalStore(tmp_path))
    market = make_market()
    recorder.begin(market)
    recorder.observe(snap(market, 2_100, 1.0))
    recorder.observe(snap(market, 2_900, 2.0))  # same second: last one wins
    recorder.observe(snap(market, 5_000, 3.0))  # seconds 3-4 missing
    recorder.observe(snap(market, 301_000, 9.0))  # after close: ignored
    record = recorder.finish("UP")

    cols = record.columns
    assert len(cols["second"]) == WINDOW_SECONDS
    assert cols["btc"][:2] == [None, None]  # nothing before the first sample
    assert cols["btc"][2] == 2.0
    assert cols["btc"][3:5] == [2.0, 2.0] and cols["observed"][3:5] == [False, False]
    assert cols["btc"][5] == 3.0 and cols["observed"][5] is True
    assert cols["btc"][-1] == 3.0  # filled to the end
    assert record.observed_seconds == 2
    assert not record.complete


def test_complete_window_round_trips_through_storage(tmp_path):
    store = LocalStore(tmp_path)
    recorder = TickRecorder(store)
    market = make_market()
    record = full_window(recorder, market)
    assert record.complete

    asyncio.run(recorder.upload(record))
    key = object_key(record)
    assert key == f"windows/2026/12/22/{market.slug}.json.gz"
    assert store.list_keys() == [key]

    loaded = decode(store.get(key))
    assert loaded.to_dict() == record.to_dict()
    assert encode(loaded) == encode(record)  # deterministic bytes


def test_snapshots_from_another_market_are_ignored(tmp_path):
    recorder = TickRecorder(LocalStore(tmp_path))
    market = make_market()
    recorder.begin(market)
    other = make_market(OPEN_MS + 300_000)
    recorder.observe(snap(other, 1_000, 5.0))
    assert recorder.finish("UP") is None


def test_disabled_recorder_records_nothing():
    recorder = TickRecorder(None)
    market = make_market()
    recorder.begin(market)
    recorder.observe(snap(market, 1_000, 5.0))
    assert recorder.finish("UP") is None


@pytest.mark.parametrize(
    "change",
    [
        {"price_to_beat_pending": True},
        {"outcome": None},
        {"price_to_beat": None},
    ],
)
def test_incomplete_windows_are_flagged(tmp_path, change):
    record = full_window(TickRecorder(LocalStore(tmp_path)), make_market())
    for name, value in change.items():
        setattr(record, name, value)
    assert not record.complete


def test_local_store_refuses_keys_outside_root(tmp_path):
    with pytest.raises(ValueError):
        LocalStore(tmp_path).put("../escape.json.gz", b"x")


def test_dataset_loads_complete_windows_and_splits_chronologically(tmp_path):
    store = LocalStore(tmp_path)
    recorder = TickRecorder(store)
    for i in reversed(range(20)):  # written out of order on purpose
        record = full_window(recorder, make_market(OPEN_MS + i * 300_000))
        asyncio.run(recorder.upload(record))
    partial = make_market(OPEN_MS + 20 * 300_000)
    recorder.begin(partial)
    recorder.observe(snap(partial, 1_000, 1.0))
    asyncio.run(recorder.upload(recorder.finish("UP")))

    windows = load_windows(store)
    assert len(windows) == 20  # the partial window is filtered out
    opens = [w.open_time_ms for w in windows]
    assert opens == sorted(opens)

    split = chronological_split(windows, 0.7, 0.15)
    assert split.sizes() == (14, 3, 3)
    assert split.train[-1].open_time_ms < split.val[0].open_time_ms
    assert split.val[-1].open_time_ms < split.test[0].open_time_ms


def test_sync_copies_only_missing_windows(tmp_path):
    remote = LocalStore(tmp_path / "remote")
    cache = LocalStore(tmp_path / "cache")
    recorder = TickRecorder(remote)
    for i in range(3):
        asyncio.run(recorder.upload(full_window(recorder, make_market(OPEN_MS + i * 300_000))))
    assert len(sync(remote, cache)) == 3
    assert sync(remote, cache) == []
