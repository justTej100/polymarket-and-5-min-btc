"""Copies saved results into the static site.

    uv run python -m rl.publish

Reads every rl/results/<chapter>/<method>.json and writes one combined
site/data/results.json, which site/index.html renders as the results table.
Per-window P&L arrays are dropped to keep the page small.
"""

from __future__ import annotations

import json
from pathlib import Path

from .results import RESULTS_DIR

SITE_DATA = Path(__file__).resolve().parent.parent / "site" / "data" / "results.json"


def collect(root: Path = RESULTS_DIR) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        document.pop("args", None)
        evaluation = document.get("evaluation") or {}
        evaluation.pop("pnl_per_window", None)
        rows.append(document)
    return rows


def publish(root: Path = RESULTS_DIR, out: Path = SITE_DATA) -> int:
    rows = collect(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    count = publish()
    print(f"wrote {count} result(s) to {SITE_DATA}")


if __name__ == "__main__":
    main()
