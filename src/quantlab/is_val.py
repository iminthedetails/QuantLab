"""EXP-001 offline, exclusivamente IS/VAL. --register não lê séries históricas."""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import UTC, date, datetime
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import TextIO
from uuid import uuid4

import numpy as np
import vectorbt as vbt
from vectorbt.portfolio.enums import RejectedOrderError

from quantlab.execution import Matrix
from quantlab.experiment import (
    Block,
    Row,
    Trial,
    assemble,
    evaluate,
    label,
    plan,
    regime_labels,
    timeline_diagnostics,
)
from quantlab.hypotheses import GRID
from quantlab.inference import (
    SEED,
    deflated_sharpe,
    effective_trials,
    paired_percentile_intervals,
    selection_diagnostics,
)
from quantlab.ingest import (
    DAY,
    FIELDS,
    FIRST_DAY,
    STOP,
    SYMBOLS,
    first_eligible_is,
    sha256,
)
from quantlab.metrics import daily_sharpe
from quantlab.synthetic import WARMUP_DAYS
from quantlab.synthetic_checkpoints import encoded, prepare_directory, write_json
from quantlab.validate_synthetic import CAPITAL, _progress

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INFERENCE_REPORT = ROOT / "docs" / "reports" / "is_val_inference_summary.json"
DEFAULT_CASE_STUDY = ROOT / "docs" / "EXP-001_CASE_STUDY.md"
INFERENCE_STRATEGIES = ("H2_50_0.2", "H1_50", "hold", "quarterly", "passive_0.5")
INFERENCE_BENCHMARKS = ("hold", "passive_0.5")
TABLE_START_MARKER = "<!-- REAL_MARKET_TABLE_START -->"
TABLE_END_MARKER = "<!-- REAL_MARKET_TABLE_END -->"
IMPLEMENTATION = "b571180ae146c4393e7a902afc74f4432d05ed7f"
REGISTRATION = "322c92dd6874010d30c0bcc9574f103a84e241fd"
MANIFEST = "d15c74e067f346437cce1defc4772b8a3f4d16dedab96324cc4c6225ae04556c"
LOCK = "86999c11f657d7cdd8edf9b28cb5b5dc997e9de6bb8a9d7ab4ee032be5a0ef7c"
EXECUTOR = (
    "src/quantlab/experiment.py",
    "src/quantlab/is_val.py",
    "ADENDO_OPERACIONAL_F03.6B.md",
)
SPLIT = date(2023, 1, 1)
HEADER = [
    "event_id",
    "parent_id",
    "timestamp_utc",
    "experiment",
    "hypothesis",
    "parameters_json",
    "asset_or_basket",
    "block",
    "dataset_sha256",
    "commit",
    "engine",
    "engine_version",
    "config_sha256",
    "seed",
    "costs_bps",
    "delay",
    "metrics_json",
    "status",
    "error",
    "artifact_sha256",
]


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _text(path: str) -> bytes:
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n")


def identity() -> Row:
    files = {path: sha256(_text(path)) for path in EXECUTOR}
    return {
        "version": "F03.6B",
        "commit": _git("log", "-1", "--format=%H", "--", *EXECUTOR),
        "executor_sha256": sha256(encoded(files)),
        "files": files,
        "implementation": IMPLEMENTATION,
        "registration": REGISTRATION,
        "manifest_sha256": MANIFEST,
        "lock_sha256": LOCK,
        "python": sys.version,
        "engine": vbt.__version__,
        "seed": SEED,
        "capital": CAPITAL,
        "warmup": WARMUP_DAYS,
        "symbols": SYMBOLS,
        "IS": ["2018-01-25", "2022-12-31"],
        "VAL": ["2023-01-01", "2024-12-31"],
        "plan_sha256": sha256(encoded([t.parameters() for t in plan()])),
    }


def verify_source(info: Row) -> None:
    if _git("rev-parse", REGISTRATION + "^") != IMPLEMENTATION or not info["commit"]:
        raise ValueError("Base F03.5 inválida")
    _git("merge-base", "--is-ancestor", REGISTRATION, info["commit"])
    _git("merge-base", "--is-ancestor", info["commit"], "HEAD")
    _git(
        "diff",
        "--exit-code",
        REGISTRATION,
        "--",
        "QUANT_F00_v1.0",
        "PRE_REGISTRATION.md",
        "ADENDO_F03.2B.md",
        "pyproject.toml",
        "src",
        *(f":(exclude){p}" for p in EXECUTOR),
    )
    _git("diff", "--exit-code", info["commit"], "--", *EXECUTOR)
    if _git(
        "status",
        "--porcelain",
        "--",
        "src",
        "QUANT_F00_v1.0",
        "PRE_REGISTRATION.md",
        *EXECUTOR,
    ):
        raise ValueError("Fontes ou documentos locais divergentes")
    if (
        sha256(_text("binance-vision-manifest.json")) != MANIFEST
        or sha256(_text("requirements-dev.txt")) != LOCK
    ):
        raise ValueError("Manifesto ou dependências divergentes")
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Esperado Python 3.13")
    for line in _text("requirements-dev.txt").decode().splitlines():
        if "==" in line:
            package, pinned = line.split()[0].split("==")
            if version(package) != pinned:
                raise ValueError(f"Versão divergente de {package}")


def _verified(relative: str, digest: str) -> bytes:
    root = ROOT / "data" / "binance-vision"
    path = root / relative
    if (
        path.resolve() != path.absolute()
        or not path.is_relative_to(root)
        or ".." in path.parts
    ):
        raise ValueError("Caminho fora da área autorizada")
    raw = path.read_bytes()
    if sha256(raw) != digest:
        raise ValueError(f"SHA-256 divergente em {relative}")
    return raw


def _prices(raw: bytes) -> list[tuple[float, float]]:
    reader = csv.reader(StringIO(raw.decode("ascii")), strict=True)
    if tuple(next(reader, [])) != FIELDS:
        raise ValueError("Esquema inesperado")
    day = FIRST_DAY
    values = []
    for row in reader:
        if (
            day >= STOP
            or len(row) != len(FIELDS)
            or row[0] != f"{day}T00:00:00+00:00"
            or row[6] != f"{day}T23:59:59.999+00:00"
        ):
            raise ValueError(f"Descontinuidade ou data proibida em {day}")
        op, high, low, close, volume = map(float, row[1:6])
        if not (
            np.isfinite([op, high, low, close, volume]).all()
            and 0 < low <= min(op, close) <= max(op, close) <= high
            and volume >= 0
        ):
            raise ValueError("OHLCV inválido")
        values.append((op, close))
        day += DAY
    if day != STOP:
        raise ValueError("Cobertura incompleta")
    return values


def load_blocks() -> dict[str, Block]:
    raw = _text("binance-vision-manifest.json")
    if sha256(raw) != MANIFEST:
        raise ValueError("Manifesto divergente")
    manifest = json.loads(raw)
    columns = []
    for symbol in SYMBOLS:
        item = manifest["symbols"][symbol]
        for archive in item["archives"]:
            _verified(archive["source_path"], archive["sha256"])
        columns.append(
            _prices(_verified(item["normalized_path"], item["normalized_sha256"]))
        )
    prices = np.stack(columns, axis=1)
    start = first_eligible_is(FIRST_DAY)
    if (
        start != date(2018, 1, 25)
        or STOP != date(2025, 1, 1)
        or start.isoformat() != manifest["first_eligible_is_day_utc"]
    ):
        raise ValueError("Fronteiras divergentes")
    blocks = {}
    for key, first, stop in (("IS", start, SPLIT), ("VAL", SPLIT, STOP)):
        left = (first - FIRST_DAY).days - WARMUP_DAYS
        right = (stop - FIRST_DAY).days
        window = prices[left:right]
        if left < 0 or len(window) != WARMUP_DAYS + (stop - first).days:
            raise ValueError("Aquecimento ou cobertura incompleta")
        blocks[key] = Block(first, window[:, :, 0].copy(), window[:, :, 1].copy())
    return blocks


@contextmanager
def writer(path: Path) -> Iterator[TextIO]:
    with path.open("a+", encoding="utf-8", newline="") as stream:
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


class Ledger:
    def __init__(self, stream: TextIO, info: Row) -> None:
        self.stream = stream
        self.info = info
        self.fingerprint = sha256(encoded(info))
        stream.seek(0)
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames is None:
            csv.writer(stream).writerow(HEADER)
            stream.seek(0, 2)
        elif reader.fieldnames != HEADER:
            raise ValueError("Cabeçalho do ledger incompatível")
        self.events = list(reader)
        if any(None in event or None in event.values() for event in self.events):
            raise ValueError("Ledger truncado")
        stream.seek(0, 2)

    def log(
        self,
        status: str,
        parent: str = "NA",
        trial: Trial | None = None,
        *,
        scope: str = "basket",
        metrics: Row | None = None,
        error: str = "NA",
        artifact: str = "NA",
    ) -> str:
        uid = uuid4().hex
        params = trial.parameters() if trial else self.info
        csv.writer(self.stream).writerow(
            [
                uid,
                parent,
                datetime.now(UTC).isoformat(),
                "EXP-001",
                trial.name if trial else "IS_VAL",
                encoded(params).decode(),
                scope,
                trial.block if trial else "IS+VAL",
                MANIFEST,
                self.info["commit"],
                "VectorBT",
                vbt.__version__,
                sha256(encoded([self.fingerprint, params]))
                if trial
                else self.fingerprint,
                SEED,
                params["fee_bps"] + params["slippage_bps"] if trial else "NA",
                params.get("delay", "NA"),
                encoded(metrics).decode() if metrics is not None else "NA",
                status,
                error,
                artifact,
            ]
        )
        self.stream.flush()
        os.fsync(self.stream.fileno())
        return uid


def _publish_csv(path: Path, rows: list[Row]) -> None:
    columns = sorted({key for row in rows for key in row})
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=columns, restval="NA")
        out.writeheader()
        for row in rows:
            out.writerow(
                {
                    key: "NA"
                    if value is None
                    else encoded(value).decode()
                    if isinstance(value, dict)
                    else value
                    for key, value in row.items()
                }
            )
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _attempt(trial: Trial, block: Block) -> Row:
    try:
        result = evaluate(trial, block)
        encoded(result)
        return result
    except (ValueError, ArithmeticError, RuntimeError, RejectedOrderError) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _block_dsr(matrix: Matrix, selected_idx: int) -> Row:
    count = matrix.shape[1]
    n_eff = effective_trials(matrix)
    ratios = [daily_sharpe(col) for col in matrix.T]
    if None in ratios:
        return {
            "n_raw": count,
            "n_eff": n_eff,
            "dsr_raw": None,
            "dsr_n15": None,
            "dsr_effective": None,
        }
    spread = (
        0.0 if count == 1 else float(np.std(np.asarray(ratios, dtype=float), ddof=1))
    )
    chosen = matrix[:, selected_idx]
    return {
        "n_raw": count,
        "n_eff": n_eff,
        "dsr_raw": deflated_sharpe(chosen, trials=count, sharpe_std=spread),
        "dsr_n15": deflated_sharpe(chosen, trials=15, sharpe_std=spread),
        "dsr_effective": (
            None
            if n_eff is None
            else deflated_sharpe(chosen, trials=n_eff, sharpe_std=spread)
        ),
    }


def build_inference_summary(results: dict[Trial, Row], identity_info: Row) -> Row:
    """Extrai DSR (com N_eff) e bootstrap circular pareado (b=20, seed=20261213) de IS e VAL."""
    by_key = {(t.block, t.mode, t.name): part for t, part in results.items()}
    grid_names = [label(cfg) for cfg in GRID]
    is_matrix = np.column_stack(
        [by_key["IS", "base", name]["basket"]["returns"] for name in grid_names]
    )
    val_matrix = np.column_stack(
        [by_key["VAL", "base", name]["basket"]["returns"] for name in grid_names]
    )

    blocks_out: dict[str, dict[str, Row]] = {}
    for block_name in ("IS", "VAL"):
        block_rows: dict[str, Row] = {}
        bench_returns = {
            bench: np.asarray(
                by_key[block_name, "base", bench]["basket"]["returns"], dtype=float
            )
            for bench in INFERENCE_BENCHMARKS
        }
        for name in INFERENCE_STRATEGIES:
            part = by_key[block_name, "base", name]["basket"]
            metrics = part["metrics"]
            ret = np.asarray(part["returns"], dtype=float)

            paired_ci: dict[str, Row | None] = {}
            for bench in INFERENCE_BENCHMARKS:
                if name == bench:
                    paired_ci[bench] = None
                    continue
                interval = paired_percentile_intervals(ret, bench_returns[bench])[20]
                paired_ci[bench] = interval._asdict()

            dsr_info: Row | None = None
            if name in grid_names:
                idx = grid_names.index(name)
                if block_name == "IS":
                    dsr_info = _block_dsr(is_matrix, idx)
                else:
                    diag = selection_diagnostics(is_matrix, val_matrix, idx)
                    dsr_info = {
                        **diag["VAL"]._asdict(),
                        "IS+VAL": diag["IS+VAL"]._asdict(),
                    }

            block_rows[name] = {
                "days": metrics["days"],
                "cagr": metrics["cagr"],
                "sharpe": metrics["sharpe"],
                "max_drawdown": metrics["max_drawdown"],
                "final_equity": metrics["final_equity"],
                "annual_turnover": metrics["annual_turnover"],
                "paired_sharpe_diff_ci95_b20": paired_ci,
                "dsr": dsr_info,
            }
        blocks_out[block_name] = block_rows

    return {
        "experiment": "EXP-001",
        "mode": "base",
        "costs_bps_per_side": 15,
        "delay": 1,
        "scope": "basket",
        "bootstrap_block_days": 20,
        "bootstrap_seed": SEED,
        "grid_size": len(grid_names),
        "commit": identity_info.get("commit"),
        "freeze_check_skipped": bool(identity_info.get("freeze_check_skipped", False)),
        "blocks": blocks_out,
    }


def _format_ci_cell(ci: Row | None) -> str:
    if ci is None or ci.get("lower") is None or ci.get("upper") is None:
        return "—"
    return f"[{float(ci['lower']):+.2f}, {float(ci['upper']):+.2f}]"


def _format_dsr_cell(dsr: Row | None) -> str:
    if dsr is None or dsr.get("dsr_effective") is None:
        return "N/A"
    n_eff = dsr.get("n_eff")
    n_eff_str = "N/A" if n_eff is None else f"{float(n_eff):.1f}"
    return f"{float(dsr['dsr_effective']):.3f} (N_eff={n_eff_str})"


def update_case_study_table(
    summary_path: Path = DEFAULT_INFERENCE_REPORT,
    case_study_path: Path = DEFAULT_CASE_STUDY,
) -> str:
    """Atualiza deterministicamente a tabela IS/VAL em EXP-001_CASE_STUDY.md a partir do JSON."""
    summary: Row = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        "| Block | Strategy | CAGR | Ann. Sharpe | ΔSharpe vs. Hold (95% CI, b=20) | DSR (N_eff) | Max DD | Final Equity | Annual Turnover |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for block_name in ("IS", "VAL"):
        block_rows: dict[str, Row] = summary["blocks"][block_name]
        for strat in INFERENCE_STRATEGIES:
            row = block_rows[strat]
            cagr = "N/A" if row["cagr"] is None else f"{float(row['cagr']) * 100:.2f}%"
            sharpe = "N/A" if row["sharpe"] is None else f"{float(row['sharpe']):.2f}"
            ci_cell = _format_ci_cell(row["paired_sharpe_diff_ci95_b20"]["hold"])
            dsr_cell = _format_dsr_cell(row["dsr"])
            mdd = f"{float(row['max_drawdown']) * 100:.2f}%"
            eq = f"${float(row['final_equity']):,.2f}"
            turn = f"{float(row['annual_turnover']):.2f}x"
            lines.append(
                f"| **{block_name}** | `{strat}` | {cagr} | {sharpe} | "
                f"{ci_cell} | {dsr_cell} | {mdd} | {eq} | {turn} |"
            )
        lines.append(
            f"| **{block_name}** | `cash` | 0.00% | N/A | — | N/A | 0.00% | $10,000.00 | 0.00x |"
        )

    table_block = "\n".join([TABLE_START_MARKER, *lines, TABLE_END_MARKER])
    content = case_study_path.read_text(encoding="utf-8")
    if TABLE_START_MARKER not in content or TABLE_END_MARKER not in content:
        raise ValueError(
            f"Marcadores {TABLE_START_MARKER} / {TABLE_END_MARKER} ausentes em {case_study_path}"
        )
    before, rest = content.split(TABLE_START_MARKER, 1)
    _, after = rest.split(TABLE_END_MARKER, 1)
    updated = before + table_block + after
    case_study_path.write_text(updated, encoding="utf-8")
    return table_block


def run(
    blocks: dict[str, Block],
    output: Path,
    ledger: Ledger,
    parent: str,
    workers: int,
    resume: bool,
    *,
    inference_report: Path | None = None,
) -> int:
    started = perf_counter()
    tasks = plan()
    directory = prepare_directory(
        output,
        {"identity": ledger.info, "plan": [t.parameters() for t in tasks]},
        resume=resume,
    )
    results: dict[Trial, Row] = {}
    previous = 0.0
    paths = {t: directory / f"{i:03}.json" for i, t in enumerate(tasks)}
    for trial, path in paths.items():
        if path.exists():
            payload = json.loads(path.read_bytes())
            digest = payload.pop("sha256")
            if (
                sha256(encoded(payload)) != digest
                or payload["run"] != ledger.fingerprint
                or payload["trial"] != trial.parameters()
                or not any(
                    e["parent_id"] == payload["start_event"]
                    and e["artifact_sha256"] == digest
                    for e in ledger.events
                )
            ):
                raise ValueError(f"Checkpoint inválido: {path}")
            results[trial] = payload["result"]
            previous = max(previous, payload["elapsed"])
    reused = len(results)
    _progress(reused, len(tasks), reused, started, previous)
    missing = deque(t for t in tasks if t not in results)
    pending: deque[tuple[Trial, str, Future[Row]]] = deque()
    with (
        ProcessPoolExecutor(max_workers=workers)
        if workers > 1 and missing
        else nullcontext()
    ) as pool:
        while missing or pending:
            while missing and len(pending) < workers:
                trial = missing.popleft()
                event = ledger.log(
                    "START", parent, trial, scope="basket+BTCUSDT+ETHUSDT"
                )
                if pool is None:
                    future: Future[Row] = Future()
                    future.set_result(_attempt(trial, blocks[trial.block]))
                else:
                    future = pool.submit(_attempt, trial, blocks[trial.block])
                pending.append((trial, event, future))
            trial, event, future = pending.popleft()
            try:
                part = future.result()
            except BaseException as error:
                ledger.log("ABORTED", event, trial, error=repr(error))
                raise
            payload = {
                "run": ledger.fingerprint,
                "trial": trial.parameters(),
                "result": part,
                "elapsed": previous + perf_counter() - started,
                "start_event": event,
            }
            digest = sha256(encoded(payload))
            if "error" in part:
                ledger.log("FAILED", event, trial, error=part["error"], artifact=digest)
            else:
                for scope, item in part.items():
                    ledger.log(
                        "RESULT",
                        event,
                        trial,
                        scope=scope,
                        metrics=item["metrics"],
                        artifact=digest,
                    )
            write_json(paths[trial], {**payload, "sha256": digest})
            results[trial] = part
            _progress(len(results), len(tasks), reused, started, previous)

    is_labels, frozen = regime_labels(blocks["IS"].closes, WARMUP_DAYS)
    val_labels, _ = regime_labels(blocks["VAL"].closes, WARMUP_DAYS, frozen)
    report = assemble(results, {"IS": is_labels, "VAL": val_labels})
    report["regime_volatility_median_is"] = dict(zip(SYMBOLS, frozen, strict=True))
    if not report["failures"]:
        by_key = {(t.block, t.mode, t.name): part for t, part in results.items()}
        diagnostics: dict[str, dict[str, Row]] = {}
        for block_name in ("IS", "VAL"):
            diagnostics[block_name] = {
                label(cfg): timeline_diagnostics(
                    blocks[block_name],
                    by_key[block_name, "base", label(cfg)],
                    by_key[block_name, "delay", label(cfg)],
                    seed=SEED,
                )
                for cfg in GRID
            }
        report["timeline_diagnostics"] = diagnostics
        if inference_report is not None:
            inference_summary = build_inference_summary(results, ledger.info)
            inference_report.parent.mkdir(parents=True, exist_ok=True)
            write_json(inference_report, inference_summary)
    regimes_path = output.with_name(output.stem + "-regimes.csv")
    _publish_csv(regimes_path, report["regimes"])
    report.update(
        identity=ledger.info,
        plan=[t.parameters() for t in tasks],
        limitations=[
            "Bootstrap e vol-matched reservados ao HR",
        ],
    )
    csv_path = output.with_suffix(".csv")
    _publish_csv(csv_path, report["records"] + report["failures"])
    write_json(output, report)
    ledger.log(
        report["status"],
        parent,
        metrics={
            "selection": report["selection"],
            "csv_sha256": sha256(csv_path.read_bytes()),
            "regimes_csv_sha256": sha256(regimes_path.read_bytes()),
            "failures": len(report["failures"]),
        },
        artifact=sha256(output.read_bytes()),
    )
    return int(report["status"] != "CONCLUÍDA")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--register",
        action="store_true",
        help="Registrar versão e hashes sem ler preços",
    )
    mode.add_argument(
        "--confirm-release",
        action="store_true",
        help="Confirmar revisão manual e custódia documentada antes de executar IS/VAL",
    )
    mode.add_argument(
        "--update-case-study",
        action="store_true",
        help=(
            "Atualiza a tabela IS/VAL em docs/EXP-001_CASE_STUDY.md a partir do "
            "JSON de inferência exportado."
        ),
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-freeze-check",
        action="store_true",
        help=(
            "Modo exploratório: ignora a verificação de commit congelado "
            "(registra freeze_check_skipped=True nos metadados)."
        ),
    )
    parser.add_argument(
        "--export-inference-report",
        type=Path,
        default=None,
        help=(
            "Caminho do JSON derivado de inferência IS/VAL "
            "(padrão em --confirm-release: docs/reports/is_val_inference_summary.json)."
        ),
    )
    args = parser.parse_args()
    if args.update_case_study:
        summary_path = args.export_inference_report or DEFAULT_INFERENCE_REPORT
        update_case_study_table(summary_path, DEFAULT_CASE_STUDY)
        print(f"Updated {DEFAULT_CASE_STUDY} from {summary_path}")
        return 0
    if args.workers < 1 or (args.register and args.resume):
        parser.error("Opções incompatíveis")
    info = identity()
    if args.skip_freeze_check:
        info["freeze_check_skipped"] = True
        print(
            "WARNING: --skip-freeze-check enabled (exploratory mode; "
            "freeze_check_skipped=True).",
            file=sys.stderr,
        )
    with writer(ROOT / "trials.csv") as stream:
        ledger = Ledger(stream, info)
        parent = ledger.log(
            "REGISTER_START" if args.register else "PREFLIGHT",
            metrics={
                "workers": args.workers,
                "resume": args.resume,
                "freeze_check_skipped": bool(args.skip_freeze_check),
            },
        )
        try:
            if not args.skip_freeze_check:
                verify_source(info)
            if args.register:
                ledger.log("REGISTERED", parent, artifact=info["executor_sha256"])
                print(encoded(info).decode())
                return 0
            if not args.skip_freeze_check and not any(
                e["status"] == "REGISTERED"
                and e["config_sha256"] == ledger.fingerprint
                and e["artifact_sha256"] == info["executor_sha256"]
                for e in ledger.events
            ):
                raise ValueError("Executor não registrado ou incompatível")
            start = ledger.log("RELEASE_CONFIRMED", parent)
            blocks = load_blocks()
            inference_path = args.export_inference_report or DEFAULT_INFERENCE_REPORT
            return run(
                blocks,
                ROOT / "data" / "EXP-001" / "is-val.json",
                ledger,
                start,
                args.workers,
                args.resume,
                inference_report=inference_path,
            )
        except BaseException as error:
            ledger.log("ABORTED", parent, error=repr(error))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
