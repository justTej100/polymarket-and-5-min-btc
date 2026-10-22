"""The window file format.

One recorded 5-minute window is one gzipped JSON document with a header and
one column per field. Row i is second i of the window (0..299). Columnar JSON
keeps the recorder dependency-free and loads straight into NumPy arrays:

    {
      "version": 1,
      "condition_id": "0x...", "slug": "btc-updown-5m-1797930900",
      "open_time_ms": ..., "close_time_ms": ...,
      "price_to_beat": 97000.12, "price_to_beat_pending": false,
      "outcome": "UP" | "DOWN" | null,
      "outcome_source": "chainlink_last_tick",
      "observed_seconds": 297, "complete": true,
      "columns": {
        "second":  [0, 1, ...],          # 0..299
        "ts_ms":   [...],                # timestamp of the sample used
        "btc":     [...],                # Chainlink BTC/USD
        "eth":     [...],                # Chainlink ETH/USD (recorded, unused for now)
        "up_bid":  [...], "up_ask": [...],
        "down_bid": [...], "down_ask": [...],
        "observed": [true, false, ...]   # false = forward-filled gap
      }
    }

Missing quotes are null. A window counts as complete when the strike was
confirmed and at least MIN_OBSERVED_FRACTION of its seconds were observed.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from typing import Optional

FORMAT_VERSION = 1
WINDOW_SECONDS = 300
MIN_OBSERVED_FRACTION = 0.9

COLUMNS = ("second", "ts_ms", "btc", "eth", "up_bid", "up_ask", "down_bid", "down_ask", "observed")


@dataclass
class WindowRecord:
    condition_id: str
    slug: str
    open_time_ms: int
    close_time_ms: int
    price_to_beat: Optional[float]
    price_to_beat_pending: bool
    outcome: Optional[str]  # "UP" | "DOWN" | None
    columns: dict[str, list] = field(default_factory=dict)
    outcome_source: str = "chainlink_last_tick"
    question: Optional[str] = None

    @property
    def start_sec(self) -> int:
        return self.open_time_ms // 1000

    @property
    def observed_seconds(self) -> int:
        return sum(1 for v in self.columns.get("observed", []) if v)

    @property
    def complete(self) -> bool:
        return (
            self.price_to_beat is not None
            and not self.price_to_beat_pending
            and self.outcome in ("UP", "DOWN")
            and len(self.columns.get("second", [])) == WINDOW_SECONDS
            and self.observed_seconds >= MIN_OBSERVED_FRACTION * WINDOW_SECONDS
        )

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "condition_id": self.condition_id,
            "slug": self.slug,
            "question": self.question,
            "open_time_ms": self.open_time_ms,
            "close_time_ms": self.close_time_ms,
            "price_to_beat": self.price_to_beat,
            "price_to_beat_pending": self.price_to_beat_pending,
            "outcome": self.outcome,
            "outcome_source": self.outcome_source,
            "observed_seconds": self.observed_seconds,
            "complete": self.complete,
            "columns": self.columns,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "WindowRecord":
        version = raw.get("version")
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported window format version {version!r}")
        return cls(
            condition_id=raw["condition_id"],
            slug=raw["slug"],
            question=raw.get("question"),
            open_time_ms=int(raw["open_time_ms"]),
            close_time_ms=int(raw["close_time_ms"]),
            price_to_beat=raw.get("price_to_beat"),
            price_to_beat_pending=bool(raw.get("price_to_beat_pending")),
            outcome=raw.get("outcome"),
            outcome_source=raw.get("outcome_source", "chainlink_last_tick"),
            columns={name: list(raw["columns"][name]) for name in COLUMNS},
        )


def encode(record: WindowRecord) -> bytes:
    payload = json.dumps(record.to_dict(), separators=(",", ":")).encode("utf-8")
    # mtime=0 keeps the bytes deterministic for identical windows.
    return gzip.compress(payload, mtime=0)


def decode(blob: bytes) -> WindowRecord:
    return WindowRecord.from_dict(json.loads(gzip.decompress(blob).decode("utf-8")))


def object_key(record: WindowRecord, prefix: str = "windows/") -> str:
    """windows/YYYY/MM/DD/<slug>.json.gz, UTC date of the window open."""
    import datetime as dt

    day = dt.datetime.fromtimestamp(record.start_sec, tz=dt.timezone.utc)
    return f"{prefix}{day:%Y/%m/%d}/{record.slug}.json.gz"
