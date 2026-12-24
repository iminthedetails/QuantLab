import json
import os
import subprocess
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from quantlab import synthetic_checkpoints as checkpoints
from quantlab import validate_synthetic as cli
from quantlab.hypotheses import GRID, Configuration
from quantlab.synthetic import SEED, WARMUP_DAYS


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


def test_serial_interruption_and_parallel_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Geração real no pai, janelas curtas e mais de uma trajetória para agregar.
    fixtures = [
        (name, returns[: WARMUP_DAYS + 40])
        for name, returns in islice(cli.scenarios(), 3)
    ]
    configs = (Configuration(30), Configuration(30, 0.2))
    monkeypatch.setattr(cli, "GRID", configs)
    monkeypatch.setattr(cli, "scenarios", lambda: iter(fixtures))
    reference = cli.validation_report(fixtures, configs)
    reference.pop("duration_seconds")
    output = tmp_path / "parallel.json"
    assert cli.run_validation(output, workers=2, resume=False) == 0
    parallel = json.loads(output.read_bytes())
    assert all(
        parallel[key] == json.loads(json.dumps(value))
        for key, value in reference.items()
    )
    for family in ("H1", "H2"):
        assert len(parallel["reconciliation"][family]) == 5

    # Interrupção logo depois de uma publicação durável.
    partial = tmp_path / "partial.json"
    write = checkpoints.write_json

    def interrupt(path: Path, value: object) -> None:
        write(path, value)
        if path.name == "000.json":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(cli, "write_json", interrupt)
        with pytest.raises(KeyboardInterrupt):
            cli.run_validation(partial, workers=1, resume=False)
    assert not partial.exists()
    first = tmp_path / "partial.json.checkpoints" / "000.json"
    saved = first.read_bytes()
    assert cli.run_validation(partial, workers=2, resume=True) == 0
    assert first.read_bytes() == saved
    resumed = json.loads(partial.read_bytes())
    assert resumed["resumed_scenarios"] == 1
    for key in (*reference, "identity"):
        assert resumed[key] == parallel[key]
    messages = capsys.readouterr().err
    for token in ("1/3", "3/3", "decorrido", "restante", "retomados 1"):
        assert token in messages


def test_resume_rejects_incompatible_inputs_and_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "invalid.json"
    bad = np.array([[-1.0, 0.0]])
    monkeypatch.setattr(cli, "scenarios", lambda: iter([("bad", bad)]))
    assert cli.run_validation(output, workers=1, resume=False) == 1
    assert cli.run_validation(output, workers=1, resume=True) == 1
    saved = output.read_bytes()
    assert json.loads(saved)["failures"]
    with pytest.raises(ValueError, match="existente"):
        cli.run_validation(output, workers=1, resume=False)
    for field, value in (("SEED", SEED + 1), ("GRID", GRID[:-1])):
        with monkeypatch.context() as patch:
            patch.setattr(cli, field, value)
            with pytest.raises(ValueError, match="incompatível"):
                cli.run_validation(output, workers=1, resume=True)
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "check_output", lambda *a, **kw: "new")
        with pytest.raises(ValueError, match="incompatível"):
            cli.run_validation(output, workers=1, resume=True)
    bad[0, 1] = 0.01
    with pytest.raises(ValueError, match="incompatível"):
        cli.run_validation(output, workers=1, resume=True)
    bad[0, 1] = 0.0
    path = tmp_path / "invalid.json.checkpoints" / "000.json"
    record = json.loads(path.read_bytes())
    record["result"]["failures"] = []
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="corrompido"):
        cli.run_validation(output, workers=1, resume=True)
    assert output.read_bytes() == saved


def test_atomic_replace_failure_leaves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "result.json"
    checkpoints.write_json(path, {"previous": True})

    def fail(source: Path, destination: Path) -> None:
        assert source.parent == destination.parent
        assert json.loads(source.read_bytes()) == {"new": True}
        raise OSError("falha de disco")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="falha de disco"):
        checkpoints.write_json(path, {"new": True})
    assert json.loads(path.read_bytes()) == {"previous": True}
    assert list(tmp_path.iterdir()) == [path]
