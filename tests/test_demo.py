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


def test_verify_figure_parity_raises_on_divergence(tmp_path: Path) -> None:
    summary, artifacts = demo.run_demo_analysis(null_paths=3)
    demo.verify_figure_parity(summary, artifacts)

    # Divergência no null gate deve levantar AssertionError antes de salvar PNGs.
    tampered_null = json.loads(json.dumps(summary))
    tampered_null["null_gate_summary"]["H1_50"]["mean_net_sharpe"] += 1e-4
    with pytest.raises(AssertionError, match="Parity mismatch"):
        demo.verify_figure_parity(tampered_null, artifacts)

    out_dir = tmp_path / "blocked_figs"
    with pytest.raises(AssertionError, match="Parity mismatch"):
        demo.generate_figures(tampered_null, artifacts, out_dir)
    assert not out_dir.exists()

    # Divergência no retorno determinístico também deve falhar na asserção.
    tampered_det = json.loads(json.dumps(summary))
    tampered_det["deterministic_scenarios"]["reversal"]["H1_50"]["total_return"] += 1e-5
    with pytest.raises(AssertionError, match="Parity mismatch"):
        demo.verify_figure_parity(tampered_det, artifacts)
