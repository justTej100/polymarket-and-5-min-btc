import json

from rl.publish import publish
from rl.results import save_results


def test_publish_combines_results_and_drops_bulky_fields(tmp_path):
    root = tmp_path / "results"
    save_results("ch06_td", "q_learning", {
        "env": "market", "args": {"seed": 0}, "learning_curve": [0.0, 0.1],
        "evaluation": {"split": "val", "windows": 2, "pnl_per_window": [0.1, -0.1]},
    }, root=root)
    save_results("ch02_bandits", "ucb", {"env": "toy", "evaluation": {"mean_return": 0.2}}, root=root)

    out = tmp_path / "site" / "results.json"
    assert publish(root, out) == 2

    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["chapter"] for r in rows] == ["ch02_bandits", "ch06_td"]
    assert "args" not in rows[1]
    assert "pnl_per_window" not in rows[1]["evaluation"]
    assert rows[1]["learning_curve"] == [0.0, 0.1]
