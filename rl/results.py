"""Saving results for the static results site.

Each training run writes rl/results/<chapter>/<method>.json. The site build
copies these into site/data/, so the site never talks to the live server.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def save_results(chapter: str, method: str, payload: dict, root: Path = RESULTS_DIR) -> Path:
    path = root / chapter / f"{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "chapter": chapter,
        "method": method,
        "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **_jsonable(payload),
    }
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def smooth(returns: list[float] | np.ndarray, window: int = 100) -> list[float]:
    """Trailing moving average for learning curves."""
    values = np.asarray(returns, dtype=float)
    if values.size == 0:
        return []
    kernel = np.ones(min(window, values.size)) / min(window, values.size)
    return np.convolve(values, kernel, mode="valid").tolist()
