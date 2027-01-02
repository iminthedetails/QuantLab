"""Somente insumos artificiais no diretório temporário do pytest."""

import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from quantlab import hr
from quantlab import hr_evaluation as evaluation
from quantlab.experiment import MODES, Row
from quantlab.ingest import DAY, DAY_MS, EPOCH, next_month, parse_month, sha256
from quantlab.synthetic import WARMUP_DAYS


def fake_zip(url: str, raw_dir: Path) -> tuple[Path, str, bool]:
    filename = url.rsplit("/", 1)[-1]
    month = date.fromisoformat(filename[-11:-4] + "-01")
    rng = np.random.default_rng(month.month + (0 if filename.startswith("BTC") else 10))
    lines = []
    day = month
    while day < next_month(month):
        opened = (day - EPOCH.date()).days * DAY_MS * 1000
        closed = opened + DAY_MS * 1000 - 1
        price = 110 + rng.uniform(-8, 8)
        lines.append(f"{opened},{price},130,90,{price + 1},10,{closed},100,3,2,20,0")
        day += DAY
    raw_dir.mkdir(exist_ok=True, parents=True)
    path = raw_dir / filename
    with ZipFile(path, "w") as archive:
        archive.writestr(path.stem + ".csv", "\n".join(lines))
    digest = sha256(path.read_bytes())
    target = raw_dir / digest / filename
    target.parent.mkdir()
    path.rename(target)
    return target, digest, False


def test_microseconds_and_month_boundary(tmp_path: Path) -> None:
    assert len(hr.months()) == 46
    assert hr.months()[0][1] == date(2025, 1, 1)
    assert hr.months()[-1][1] == date(2026, 11, 1)
    path, _, _ = fake_zip("BTCUSDT-1d-2000-02.zip", tmp_path)
    first = date(2000, 2, 1)
    rows = parse_month(path, first, next_month(first), microseconds=True)
    assert len(rows) == 29
    assert rows[0][0] == "2000-02-01T00:00:00+00:00"
    assert rows[-1][6] == "2000-02-29T23:59:59.999999+00:00"
    with pytest.raises(ValueError):
        parse_month(path, first, next_month(first))
    with pytest.raises(ValueError):
        parse_month(path, first + DAY, next_month(first), microseconds=True)


def test_strict_gates_and_diagnostic_delay() -> None:
    scores: dict[str, dict[str, Row]] = {
        mode: {
            name: {"sharpe": 0.5, "total_return": 0.0, "max_drawdown": 0.3}
            for name in ("hold", "passive_0.75", "passive_0.5")
        }
        for mode in MODES
    }
    name = "H1_50"
    comp = {name: "passive_0.75", "H1_30": "passive_0.5", "H1_75": "passive_0.75"}
    for mode in MODES:
        scores[mode][name] = {"sharpe": 1.0, "total_return": 0.1, "max_drawdown": 0.2}
    base = scores["base"]
    for neighbor in evaluation.NEIGHBORS[name]:
        base[neighbor] = {"sharpe": 0.6, "total_return": 0.0}
    scores["delay"][name]["total_return"] = -0.1
    assert (
        evaluation.decision(name, scores, comp)["economic_status"]
        == "ELEGÍVEL A PAPER TRADING"
    )
    base["H1_30"]["sharpe"] = 0.5
    assert (
        evaluation.decision(name, scores, comp)["economic_status"]
        == "REJEITADA PARA PROMOÇÃO"
    )
    base["H1_30"]["sharpe"] = None
    assert evaluation.decision(name, scores, comp)["economic_status"] == "INCONCLUSIVA"
    scores["stress"][name]["total_return"] = 0
    assert (
        evaluation.decision(name, scores, comp)["economic_status"]
        == "REJEITADA PARA PROMOÇÃO"
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_single_open_and_synthetic_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool
) -> None:
    monkeypatch.setattr(hr, "FIRST", date(2000, 1, 1))
    monkeypatch.setattr(hr, "END", date(2000, 4, 1))
    monkeypatch.setattr(hr, "verified_zip", fake_zip)
    plan = json.loads(
        (Path(__file__).resolve().parents[1] / "HR_PLAN.json").read_bytes()
    )
    assert plan["trials"] == [t.parameters() for t in evaluation.schedule()]
    assert plan["selected"] == ["H1_50", "H2_50_0.2"]
    assert plan["comparables"]["H1_30"]["basket"] == "passive_0.5"
    events: list[str] = []

    def audit(kind: str, details: Row) -> None:
        events.append(kind)

    identity = {"operator": "fixture", "commit": "artificial"}
    digest = hr.collect(tmp_path, identity, audit)
    prior = np.full((WARMUP_DAYS, 2, 2), 100.0)
    with pytest.raises(ValueError, match="divergente"):
        hr.open_once(tmp_path, identity, "wrong", prior, plan, audit)
    with pytest.raises(ValueError, match="divergente"):
        hr.open_once(tmp_path, {}, digest, prior, plan, audit)
    assert not (tmp_path / "opening.lock").exists()
    if corrupt:
        path = next((tmp_path / "raw").rglob("*.zip"))
        path.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="ZIP"):
            hr.open_once(tmp_path, identity, digest, prior, plan, audit)
        assert not (tmp_path / "report.json").exists()
    else:
        hr.open_once(tmp_path, identity, digest, prior, plan, audit)
        report = json.loads((tmp_path / "report.json").read_bytes())
        assert report["independent_custody"] is False
        assert report["custody"] == "LACRE NÃO COMPROVADO"
        assert set(report["decisions"]) == set(evaluation.SELECTED)
        assert len(report["records"]) == 29 * 3
        assert len(report["vol_matched_ex_post"]) == 18
        assert len(report["regimes"]) == 29 * 2 * 5
        assert all(row["days"] == 91 for row in report["records"])
        assert events.count("START") == 29 and events[-1] == "COMPLETE"
        intervals = report["decisions"]["H1_50"]["bootstrap"]["base"]["hold"]
        assert set(intervals) == {"20", "40", "60"}
        assert all("lower" in v and "upper" in v for v in intervals.values())
        assert set(report["timeline_diagnostics"]) == set(evaluation.SELECTED)
        h1_hr_diag = report["timeline_diagnostics"]["H1_50"]
        assert set(h1_hr_diag) == {"normalized_shift_t1_vs_t2", "same_bar_correlation"}
        assert (tmp_path / "metrics.csv").exists()
    with pytest.raises(FileExistsError):
        hr.open_once(tmp_path, identity, digest, prior, plan, audit)
    assert events.count("OPENED") == 1 and events.index("OPENED") < events.index("READ")


def test_default_vault_uses_current_profile_outside_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    vault = tmp_path / hr.VAULT_NAME
    with pytest.raises(ValueError, match="indisponível"):
        hr.vault_directory(create=False)
    assert not vault.exists()
    assert hr.vault_directory(create=True) == vault
    assert hr.vault_directory(create=False) == vault
    monkeypatch.setattr(hr, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="segregado"):
        hr.vault_directory(create=True)
