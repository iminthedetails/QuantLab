import json
from pathlib import Path

import pytest

from quantlab import demo


def test_demo_analysis_and_figure_generation(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"
    report_path = tmp_path / "summary.json"
    code = demo.main(
        [
            "--null-paths",
            "4",
            "--figures-dir",
            str(figures_dir),
            "--report-path",
            str(report_path),
        ]
    )
    assert code == 0
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["seed"] == 20261213
    assert report["null_paths_evaluated"] == 4
    assert set(report["deterministic_scenarios"]) == {
        "up",
        "down",
        "reversal",
        "shocks",
    }
    assert report["null_gate_summary"]["H1_50"]["mean_cost_drag_pct"] < 0
    assert (
        report["deterministic_scenarios"]["down"]["H1_50"]["max_drawdown"]
        < report["deterministic_scenarios"]["down"]["Buy & Hold"]["max_drawdown"]
    )
    for filename in (
        "synthetic_equity_drawdown.png",
        "null_gate_distribution.png",
        "sensitivity_and_regimes.png",
    ):
        fig = figures_dir / filename
        assert fig.is_file() and fig.stat().st_size > 10_000


def test_demo_rejects_invalid_null_paths() -> None:
    with pytest.raises(ValueError, match="null_paths"):
        demo.run_demo_analysis(null_paths=1)
