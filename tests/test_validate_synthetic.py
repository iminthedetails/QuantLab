import json
import sys
from pathlib import Path

import numpy as np
import pytest

from quantlab import validate_synthetic as cli
from quantlab.hypotheses import Configuration
from quantlab.synthetic import WARMUP_DAYS


def test_cli_with_reduced_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    returns = np.tile([0.01, 0.006], (WARMUP_DAYS + 12, 1))
    returns[1::2] *= -0.1
    shock = returns.copy()
    shock[-5] = [-0.30, -0.45]
    configs = (Configuration(30), Configuration(30, 0.2))
    monkeypatch.setattr(cli, "GRID", configs)
    monkeypatch.setattr(
        cli, "scenarios", lambda: iter([("null_001", returns), ("shocks", shock)])
    )
    output = tmp_path / "validation.json"
    monkeypatch.setattr(sys, "argv", ["validate_synthetic", "--output", str(output)])
    status = cli.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["failures"] == []
    assert status == 0
    assert report["seed"] == 20261213 and report["duration_seconds"] >= 0
    assert [row["scenario"] for row in report["cases"]] == ["null_001", "shocks"]
    case = report["cases"][0]
    assert case["net"]["cash"]["BTCUSDT"]["total_return"] == 0
    candidate = case["net"]["H1_30_None"]["basket"]
    assert (
        candidate["benchmark_differences"]["cash"]["total_return"]
        == candidate["total_return"]
    )
    delta = report["null_net_minus_cost_free"]["H1_30_None/basket"]
    expected = (
        candidate["total_return"]
        - case["cost_free"]["H1_30_None"]["basket"]["total_return"]
    )
    assert delta["paired_returns"] == [expected]
    assert delta["mean"] < 0
    for family in ("H1", "H2"):
        rows = report["reconciliation"][family]
        assert rows and len(rows) <= 5
        assert all(row["passed"] for row in rows)


def test_reports_bad_scenario() -> None:
    report = cli.validation_report([("bad", np.array([[-1.0, 0.0]]))], ())
    assert report["cases"] == []
    assert "Retornos" in str(report["failures"])
