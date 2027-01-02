import csv
import json
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from quantlab import experiment as exp
from quantlab import is_val as cli
from quantlab.hypotheses import GRID
from quantlab.ingest import FIELDS, FIRST_DAY, STOP, SYMBOLS, sha256
from quantlab.synthetic import WARMUP_DAYS, synthetic_prices


def synthetic_csv() -> bytes:
    stream = StringIO()
    out = csv.writer(stream)
    out.writerow(FIELDS)
    for i in range((STOP - FIRST_DAY).days):
        day = FIRST_DAY + timedelta(days=i)
        out.writerow(
            [
                f"{day}T00:00:00+00:00",
                100 + i,
                102 + i,
                99 + i,
                101 + i,
                5,
                f"{day}T23:59:59.999+00:00",
                500,
                2,
                1,
                100,
                0,
            ]
        )
    return stream.getvalue().encode()


def test_offline_boundaries_and_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = synthetic_csv()
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    folder = tmp_path / "data" / "binance-vision"
    folder.mkdir(parents=True)
    for symbol in SYMBOLS:
        (folder / symbol).write_bytes(raw)
    manifest = json.dumps(
        {
            "first_eligible_is_day_utc": "2018-01-25",
            "symbols": {
                s: {
                    "normalized_path": s,
                    "normalized_sha256": sha256(raw),
                    "archives": [],
                }
                for s in SYMBOLS
            },
        }
    ).encode()
    (tmp_path / "binance-vision-manifest.json").write_bytes(manifest)
    monkeypatch.setattr(cli, "MANIFEST", sha256(manifest))
    blocks = cli.load_blocks()
    assert set(blocks) == {"IS", "VAL"}
    assert len(blocks["IS"].opens) == 1802 + WARMUP_DAYS
    assert len(blocks["VAL"].opens) == 731 + WARMUP_DAYS
    np.testing.assert_array_equal(
        blocks["IS"].closes[-WARMUP_DAYS:], blocks["VAL"].closes[:WARMUP_DAYS]
    )
    assert blocks["VAL"].opens[WARMUP_DAYS, 0] == 100 + 1963
    for bad in (
        raw.replace(b"2017-08-18", b"2017-08-17"),
        raw + b"invalid\n",
        raw.splitlines(keepends=True)[0],
    ):
        with pytest.raises(ValueError):
            cli._prices(bad)
    (folder / SYMBOLS[0]).write_bytes(raw + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.load_blocks()
    (tmp_path / "binance-vision-manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Manifesto"):
        cli.load_blocks()


def test_selection_ties_negative_and_na() -> None:
    names = [exp.label(c) for c in GRID]
    scores: dict[str, exp.Row] = {
        k: {"sharpe": -1.0, "annual_turnover": 2.0} for k in names
    }
    scores[names[1]]["annual_turnover"] = 1.0
    scores[names[-1]]["sharpe"] = -0.5
    assert exp.select(scores) == {"H1": names[1], "H2": names[-1]}
    for key in names[:5]:
        scores[key]["sharpe"] = None
    scores[names[-1]]["sharpe"] = -1.0
    assert exp.select(scores) == {"H1": None, "H2": names[5]}


def test_synthetic_plan_ledger_and_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    blocks = {
        k: exp.Block(
            date(year, 1, 1),
            *synthetic_prices(rng.normal(0.001, 0.025, (WARMUP_DAYS + 35, 2))),
        )
        for k, year in (("IS", 2000), ("VAL", 2001))
    }
    assert len(exp.plan()) == 126
    path = tmp_path / "trials.csv"
    output = tmp_path / "is-val.json"
    info = {"commit": "fixture", "version": "fixture"}
    with cli.writer(path) as stream:
        ledger = cli.Ledger(stream, info)
        uid = ledger.log("TEST")
        assert cli.run(blocks, output, ledger, uid, 2, False) == 0
    report = json.loads(output.read_bytes())
    assert len(report["records"]) == 378 and not report["failures"]
    assert set(report["selection"]) == {"H1", "H2"}
    assert set(report["timeline_diagnostics"]) == {"IS", "VAL"}
    h1_diag = report["timeline_diagnostics"]["VAL"]["H1_50"]
    assert set(h1_diag) == {"normalized_shift_t1_vs_t2", "same_bar_correlation"}
    assert set(h1_diag["normalized_shift_t1_vs_t2"]) == {"basket", "BTCUSDT", "ETHUSDT"}
    assert set(h1_diag["same_bar_correlation"]) == {"BTCUSDT", "ETHUSDT"}
    diagnostics = report["regimes"]
    assert len(diagnostics) == 126 * 2 * 5
    trial_rows = [
        r
        for r in diagnostics
        if r["block"] == "VAL"
        and r["mode"] == "base"
        and r["scope"] == "BTCUSDT"
        and r["name"] == "cash"
    ]
    assert sum(r["observations"] for r in trial_rows) == 35
    with output.with_name("is-val-regimes.csv").open(
        encoding="utf8", newline=""
    ) as stream:
        assert len(list(csv.DictReader(stream))) == len(diagnostics)
    rows = report["records"]
    assert any(r["total_return"] < 0 for r in rows)
    assert all(
        r["initial_equity"] == (10000 if r["scope"] == "basket" else 5000) for r in rows
    )
    assert all(r["fee_bps"] == (20 if r["mode"] == "stress" else 10) for r in rows)
    assert all(r["delay"] == (2 if r["mode"] == "delay" else 1) for r in rows)
    for family, winner in report["selection"].items():
        choices = [
            r
            for r in rows
            if r["block"] == "VAL"
            and r["scope"] == "basket"
            and r["name"].startswith(family)
            and r["mode"] == "base"
        ]
        assert all(r["IS+VAL_n_raw"] == r["VAL_n_raw"] == 15 for r in choices)
        best = min(
            (r for r in choices if r["sharpe"] is not None),
            key=lambda r: (-r["sharpe"], r["annual_turnover"]),
        )
        assert best["name"] == winner and best["selected_in_val"]
        assert best["delta_total_return_cash"] == best["total_return"]
    with output.with_suffix(".csv").open(encoding="utf8", newline="") as stream_csv:
        assert len(list(csv.DictReader(stream_csv))) == 378
    saved = path.read_bytes()
    with cli.writer(path) as stream:
        ledger = cli.Ledger(stream, info)
        starts = set()
        for e in ledger.events:
            if e["status"] == "START":
                starts.add(e["event_id"])
            if e["status"] == "RESULT":
                assert e["parent_id"] in starts
        assert len(starts) == 126
        assert cli.run(blocks, output, ledger, uid, 1, True) == 0
        assert report == json.loads(output.read_bytes())
        with pytest.raises(ValueError, match="incompatível"):
            cli.run(
                blocks, output, cli.Ledger(stream, {"commit": "other"}), uid, 1, True
            )
        checkpoint = tmp_path / "is-val.json.checkpoints" / "000.json"
        record = json.loads(checkpoint.read_bytes())
        record["result"] = {}
        checkpoint.write_text(json.dumps(record), encoding="utf8")
        with pytest.raises(ValueError, match="Checkpoint"):
            cli.run(blocks, output, ledger, uid, 1, True)
    assert path.read_bytes().startswith(saved)


def test_no_selection_on_integrity_failure() -> None:
    report = exp.assemble({t: {"error": "fixture"} for t in exp.plan()}, {})
    assert report["status"] == "INVALIDADA"
    assert report["selection"] == {} and len(report["failures"]) == 126


def test_regime_first_eligible_day_and_threshold_ties() -> None:
    prices = np.full((94, 2), 100.0)
    prices[90:, 0] = 101
    labels, limits = exp.regime_labels(prices, 0, (0.0, 0.0))
    assert labels[0][:91] == labels[1][:91] == ["indisponivel"] * 91
    assert labels[0][91] == "alta_vol_alta"
    assert labels[1][91] == "baixa_vol_baixa"
    assert limits == (0.0, 0.0)
    assert exp.regime_labels(prices[:30], 0)[1] == (None, None)
    prices[40, 0] = np.nan
    with_gap, _ = exp.regime_labels(prices, 91, (0.0, None))
    assert with_gap == [["indisponivel"] * 3] * 2


def test_regimes_are_causal_and_val_uses_only_is_threshold() -> None:
    rng = np.random.default_rng(31)
    prices = 100 * np.cumprod(1 + rng.normal(0.001, 0.01, (180, 2)), axis=0)
    start, cut = 100, 143
    base, frozen = exp.regime_labels(prices, start)
    changed = prices.copy()
    changed[cut:] *= np.linspace(1.4, 8, len(prices) - cut)[:, None]
    perturbed, _ = exp.regime_labels(changed, start)
    assert any(a != b for a, b in zip(base, perturbed, strict=True))
    assert all(
        a[: cut - start + 1] == b[: cut - start + 1]
        for a, b in zip(base, perturbed, strict=True)
    )
    for col, median in enumerate(frozen):
        expected = []
        for i in range(start, len(prices)):
            window = prices[i - 31 : i, col]
            expected.append(np.std(window[1:] / window[:-1] - 1, ddof=1) * np.sqrt(365))
        assert median == pytest.approx(np.median(expected))
    val, limits = exp.regime_labels(changed, cut, frozen)
    assert limits == frozen
    prefix, _ = exp.regime_labels(changed[: cut + 1], cut, frozen)
    assert prefix == [[column[0]] for column in val]


def test_regime_metrics_group_disconnected_days_without_rebuilding_equity() -> None:
    rows = exp.regime_metrics(
        [0.03, 0.8, -0.01], ["alta_vol_alta", "indisponivel", "alta_vol_alta"]
    )
    keyed = {row["regime"]: row for row in rows}
    assert keyed["alta_vol_alta"]["observations"] == 2
    assert keyed["alta_vol_alta"]["mean_daily_return"] == pytest.approx(0.01)
    assert keyed["alta_vol_alta"]["daily_sortino"] == pytest.approx(np.sqrt(2))
    assert keyed["indisponivel"]["observations"] == 1
    assert keyed["indisponivel"]["mean_daily_return"] is None
    assert keyed["baixa_vol_baixa"]["daily_sharpe"] is None


def test_skip_freeze_check_flag_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(
        cli,
        "identity",
        lambda: {
            "commit": "head-unfrozen",
            "executor_sha256": "abc123",
            "version": "F03.6B",
        },
    )

    def fail_verify(_info: exp.Row) -> None:
        raise ValueError("Fontes ou documentos locais divergentes")

    monkeypatch.setattr(cli, "verify_source", fail_verify)

    # 1. Comportamento padrão bloqueia quando o repositório não está no commit congelado.
    monkeypatch.setattr("sys.argv", ["quantlab-is-val", "--register"])
    with pytest.raises(ValueError, match="divergentes"):
        cli.main()

    # 2. Com --skip-freeze-check, prossegue, emite aviso e registra freeze_check_skipped=True.
    monkeypatch.setattr(
        "sys.argv", ["quantlab-is-val", "--register", "--skip-freeze-check"]
    )
    assert cli.main() == 0
    captured = capsys.readouterr()
    assert "freeze_check_skipped=True" in captured.err
    emitted = json.loads(captured.out)
    assert emitted["freeze_check_skipped"] is True

    with (tmp_path / "trials.csv").open(encoding="utf-8", newline="") as stream:
        events = list(csv.DictReader(stream))
    registered = [e for e in events if e["status"] == "REGISTERED"]
    assert len(registered) == 1
    assert json.loads(registered[0]["parameters_json"])["freeze_check_skipped"] is True


def test_inference_report_export_and_case_study_update(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    blocks = {
        k: exp.Block(
            date(year, 1, 1),
            *synthetic_prices(rng.normal(0.001, 0.025, (WARMUP_DAYS + 45, 2))),
        )
        for k, year in (("IS", 2000), ("VAL", 2001))
    }
    ledger_path = tmp_path / "trials.csv"
    output_path = tmp_path / "is-val.json"
    inference_path = tmp_path / "is_val_inference_summary.json"
    info = {
        "commit": "fixture-commit",
        "version": "fixture",
        "freeze_check_skipped": True,
    }

    with cli.writer(ledger_path) as stream:
        ledger = cli.Ledger(stream, info)
        uid = ledger.log("TEST")
        code = cli.run(
            blocks,
            output_path,
            ledger,
            uid,
            1,
            False,
            inference_report=inference_path,
        )
    assert code == 0
    assert inference_path.is_file()

    summary = json.loads(inference_path.read_text(encoding="utf-8"))
    assert summary["experiment"] == "EXP-001"
    assert summary["mode"] == "base"
    assert summary["costs_bps_per_side"] == 15
    assert summary["delay"] == 1
    assert summary["bootstrap_block_days"] == 20
    assert summary["bootstrap_seed"] == 20261213
    assert summary["grid_size"] == 15
    assert summary["freeze_check_skipped"] is True
    assert set(summary["blocks"]) == {"IS", "VAL"}

    for block_name in ("IS", "VAL"):
        block_data = summary["blocks"][block_name]
        assert set(block_data) == set(cli.INFERENCE_STRATEGIES)
        for strat in cli.INFERENCE_STRATEGIES:
            row = block_data[strat]
            assert "returns" not in row and "prices" not in row
            assert set(row["paired_sharpe_diff_ci95_b20"]) == {"hold", "passive_0.5"}
            if strat in ("H1_50", "H2_50_0.2"):
                assert row["dsr"] is not None
                assert row["dsr"]["n_raw"] == 15
                assert row["dsr"]["n_eff"] is not None
                assert row["paired_sharpe_diff_ci95_b20"]["hold"] is not None
            else:
                assert row["dsr"] is None

    # Testa atualização determinística da tabela Markdown a partir do JSON.
    case_study_copy = tmp_path / "EXP-001_CASE_STUDY.md"
    case_study_copy.write_text(
        f"# Title\n\n{cli.TABLE_START_MARKER}\nold\n{cli.TABLE_END_MARKER}\n\nFooter\n",
        encoding="utf-8",
    )
    rendered = cli.update_case_study_table(inference_path, case_study_copy)
    updated_text = case_study_copy.read_text(encoding="utf-8")
    assert "ΔSharpe vs. Hold (95% CI, b=20)" in rendered
    assert "DSR (N_eff)" in rendered
    assert "N_eff=" in updated_text
    assert "`H2_50_0.2`" in updated_text and "`H1_50`" in updated_text
    assert "Footer" in updated_text
