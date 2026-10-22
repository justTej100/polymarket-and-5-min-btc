"""Load recorded windows and split them chronologically.

The split is by window open time, never shuffled: train on the oldest
windows, tune on the next block, and report once on the newest block. That
keeps the test set strictly in the future of everything an agent learned from.
"""

from __future__ import annotations

from dataclasses import dataclass

from .r2_store import DEFAULT_PREFIX, LocalStore, WindowStore
from .window import WindowRecord, decode


@dataclass
class Split:
    train: list[WindowRecord]
    val: list[WindowRecord]
    test: list[WindowRecord]

    def sizes(self) -> tuple[int, int, int]:
        return len(self.train), len(self.val), len(self.test)


def load_windows(
    store: WindowStore | None = None,
    prefix: str = DEFAULT_PREFIX,
    complete_only: bool = True,
) -> list[WindowRecord]:
    """Every window in the store, oldest first."""
    store = store or LocalStore()
    windows = [decode(store.get(key)) for key in store.list_keys(prefix)]
    if complete_only:
        windows = [w for w in windows if w.complete]
    windows.sort(key=lambda w: w.open_time_ms)
    # One file per window, but guard against duplicates across re-uploads.
    unique: dict[int, WindowRecord] = {}
    for w in windows:
        unique[w.open_time_ms] = w
    return list(unique.values())


def chronological_split(
    windows: list[WindowRecord],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Split:
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("need 0 < train_frac, val_frac and train_frac + val_frac < 1")
    ordered = sorted(windows, key=lambda w: w.open_time_ms)
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return Split(
        train=ordered[:n_train],
        val=ordered[n_train : n_train + n_val],
        test=ordered[n_train + n_val :],
    )
