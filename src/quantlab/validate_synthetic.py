"""Validação sintética. Use --resume com a mesma saída para continuar."""

import argparse
import json
import sys
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import TypedDict, cast

import numpy as np
import vectorbt as vbt
from vectorbt.portfolio.enums import RejectedOrderError

from quantlab.baselines import PASSIVE_WEIGHTS, execute_baseline
from quantlab.execution import Matrix, _cost_rates, final_liquidation_value
from quantlab.hypotheses import GRID, Configuration, execute_hypothesis
from quantlab.inference import BLOCKS, REPLICATES
from quantlab.metrics import operations, performance, profit_concentration
from quantlab.synthetic import (
    IS_COVARIANCE,
    SEED,
    WARMUP_DAYS,
    deterministic_returns,
    null_returns,
    synthetic_prices,
)
from quantlab.synthetic_checkpoints import (
    encoded,
    prepare_directory,
    run_identity,
    write_json,
)

CAPITAL = 10_000
FIRST_DAY = date(2000, 1, 1)
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def summarize(
    portfolio: vbt.Portfolio,
    opens: Matrix,
    *,
    sleeve: int | None = None,
    cost_free: bool,
) -> dict[str, object]:
    values = np.asarray(portfolio.value(), dtype=float).reshape(len(opens), -1)
    equity = values.sum(axis=1) if sleeve is None else values[:, sleeve]
    invested_cash = np.asarray(portfolio.init_cash, dtype=float).reshape(-1)
    initial = float(invested_cash.sum() if sleeve is None else invested_cash[sleeve])
    if portfolio.cash_sharing:
        fee, slip = _cost_rates(False, cost_free=cost_free)
        marked = float(
            (portfolio.assets().to_numpy()[-1] * portfolio.close.to_numpy()[-1]).sum()
        )
        liquidated = float(equity[-1]) - marked * (1 - (1 - fee) * (1 - slip))
    else:
        liquidation = final_liquidation_value(
            portfolio, stress=False, cost_free=cost_free
        )
        liquidated = float(liquidation.sum() if sleeve is None else liquidation[sleeve])
    trades = operations(portfolio, opens, start=WARMUP_DAYS, sleeve=sleeve)
    return {
        **performance(np.r_[initial, equity[WARMUP_DAYS:]])._asdict(),
        "final_equity": float(equity[-1]),
        "liquidated_equity": liquidated,
        "annual_turnover": trades.annual_turnover,
        "fills": trades.fills,
        "fills_per_day": trades.fills_per_day,
        "mean_exposure": trades.mean_close_exposure,
        "total_costs": trades.total_costs,
        "closed_concentration": profit_concentration(trades.closed),
        "open_concentration": profit_concentration(trades.still_open),
    }


def reconcile(
    portfolio: vbt.Portfolio, opens: Matrix, decisions: Matrix, remaining: int
) -> list[dict[str, object]]:
    """Decimal independente a partir do alvo registrado e da abertura bruta."""
    cash = [Decimal(CAPITAL // 2)] * 2
    units = [Decimal(0)] * 2
    records = sorted(
        portfolio.orders.records_arr, key=lambda fill: (fill["idx"], fill["col"])
    )
    balances = portfolio.cash().to_numpy()
    positions = portfolio.assets().to_numpy()
    rows = []
    for fill in records[:remaining]:
        day, col = int(fill["idx"]), int(fill["col"])
        target = Decimal(str(decisions[day - 1, col]))
        opening = Decimal(str(opens[day, col]))
        before_cash, before_units = cash[col], units[col]
        delta = target * (before_cash / opening + before_units) - before_units
        price = opening * (Decimal("1.0005") if delta > 0 else Decimal("0.9995"))
        delta = min(delta, before_cash / (price * Decimal("1.001")))
        fee = abs(delta) * price * Decimal("0.001")
        cash[col] = before_cash - delta * price - fee
        units[col] = before_units + delta
        expected = [float(x) for x in (abs(delta), price, fee, cash[col], units[col])]
        actual = [
            float(fill["size"]),
            float(fill["price"]),
            float(fill["fees"]),
            float(balances[day, col]),
            float(positions[day, col]),
        ]
        rows.append(
            {
                "asset": SYMBOLS[col],
                "day": (FIRST_DAY + timedelta(days=day - WARMUP_DAYS)).isoformat(),
                "target": float(target),
                "open": float(opening),
                "cash_before": float(before_cash),
                "units_before": float(before_units),
                "fields": ["size", "price", "fee", "cash_after", "units_after"],
                "expected": expected,
                "actual": actual,
                "passed": bool(
                    int(fill["side"]) == (0 if delta > 0 else 1)
                    and np.allclose(actual, expected, rtol=1e-9, atol=1e-9)
                ),
            }
        )
    return rows


class Partial(TypedDict):
    case: dict[str, object] | None
    failures: list[dict[str, object]]
    samples: dict[str, list[dict[str, object]]]
    deltas: dict[str, list[float]]
    baseline_seconds: float
    hypothesis_seconds: float


def _evaluate(
    scenario: tuple[str, Matrix], configs: tuple[Configuration, ...]
) -> Partial:
    name, returns = scenario
    failures: list[dict[str, object]] = []
    samples: dict[str, list[dict[str, object]]] = {"H1": [], "H2": []}
    null_deltas: dict[str, list[float]] = {}
    result_part = Partial(
        case=None,
        failures=failures,
        samples=samples,
        deltas=null_deltas,
        baseline_seconds=0.0,
        hypothesis_seconds=0.0,
    )
    try:
        opens, closes = synthetic_prices(returns)
        if len(opens) <= WARMUP_DAYS:
            raise ValueError("Cenário sem janela de avaliação")
    except (ValueError, ArithmeticError) as error:
        failures.append({"scenario": name, "error": str(error)})
        return result_part
    case: dict[str, object] = {"scenario": name, "days": len(opens) - WARMUP_DAYS}
    result_part["case"] = case
    base: dict[tuple[str, str, str], float] = {}
    for cost_free in (False, True):
        mode = "cost_free" if cost_free else "net"
        reports: dict[str, dict[str, dict[str, object]]] = {}
        case[mode] = reports
        for scope, columns in (
            ("basket", slice(None)),
            (SYMBOLS[0], slice(0, 1)),
            (SYMBOLS[1], slice(1, 2)),
        ):
            specs: list[tuple[str, float | None]] = [
                ("cash", None),
                ("hold", None),
                ("quarterly", None),
            ]
            specs.extend(("passive", weight) for weight in PASSIVE_WEIGHTS)
            for kind, exposure in specs:
                label = kind if exposure is None else f"{kind}_{exposure}"
                try:
                    select = opens[:, columns]
                    start = perf_counter()
                    portfolio = execute_baseline(
                        select,
                        closes[:, columns],
                        FIRST_DAY,
                        kind,
                        exposure=exposure,
                        cost_free=cost_free,
                        capital=CAPITAL if scope == "basket" else CAPITAL / 2,
                    )
                    result_part["baseline_seconds"] += perf_counter() - start
                    reports.setdefault(label, {})[scope] = summarize(
                        portfolio,
                        select,
                        cost_free=cost_free,
                    )
                except (
                    ValueError,
                    ArithmeticError,
                    RuntimeError,
                    RejectedOrderError,
                ) as error:
                    failures.append(
                        {
                            "scenario": name,
                            "mode": mode,
                            "configuration": label,
                            "scope": scope,
                            "error": str(error),
                        }
                    )
        for config in configs:
            family = "H1" if config.volatility_target is None else "H2"
            key = f"{family}_{config.lookback}_{config.volatility_target}"
            try:
                start = perf_counter()
                portfolio, _, decisions = execute_hypothesis(
                    opens, closes, config, cost_free=cost_free
                )
                result_part["hypothesis_seconds"] += perf_counter() - start
                result = {"basket": summarize(portfolio, opens, cost_free=cost_free)}
                for col, symbol in enumerate(SYMBOLS):
                    result[symbol] = summarize(
                        portfolio, opens, sleeve=col, cost_free=cost_free
                    )
                for scope, row in result.items():
                    total = row["total_return"]
                    sharpe = row["sharpe"]
                    assert isinstance(total, float)
                    row["benchmark_differences"] = {
                        label: {
                            "total_return": total - float(other_return),
                            "sharpe": sharpe - other_sharpe
                            if isinstance(sharpe, float)
                            and isinstance(other_sharpe, float)
                            else None,
                        }
                        for label, entries in reports.items()
                        if scope in entries and not label.startswith(("H1_", "H2_"))
                        if isinstance(
                            other_return := entries[scope]["total_return"], float
                        )
                        for other_sharpe in (entries[scope]["sharpe"],)
                    }
                    if name.startswith("null_"):
                        pair = (name, key, scope)
                        if not cost_free:
                            base[pair] = total
                        elif pair in base:
                            null_deltas.setdefault(f"{key}/{scope}", []).append(
                                base[pair] - total
                            )
                reports[key] = result
                if not cost_free and len(samples[family]) < 5:
                    rows = reconcile(
                        portfolio, opens, decisions, 5 - len(samples[family])
                    )
                    for row in rows:
                        row.update(scenario=name, configuration=key)
                    samples[family].extend(rows)
            except (
                ValueError,
                ArithmeticError,
                RuntimeError,
                RejectedOrderError,
            ) as error:
                failures.append(
                    {
                        "scenario": name,
                        "mode": mode,
                        "configuration": key,
                        "error": str(error),
                    }
                )
    return result_part


def _settings(configs: tuple[Configuration, ...]) -> dict[str, object]:
    return {
        "seed": SEED,
        "rng": "PCG64/Cholesky",
        "numpy": np.__version__,
        "vectorbt": vbt.__version__,
        "covariance": IS_COVARIANCE.tolist(),
        "calendar_start": FIRST_DAY.isoformat(),
        "capital_usdt": CAPITAL,
        "grid": [item._asdict() for item in configs],
        "warmup_days": WARMUP_DAYS,
        "costs_bps": {"net": [10, 5], "cost_free": [0, 0]},
        "delay": 1,
        "symbols": SYMBOLS,
        "passive_weights": PASSIVE_WEIGHTS,
        "inference_reserved_for_hr": {"blocks": BLOCKS, "replicates": REPLICATES},
    }


def _combine(
    parts: Iterable[Partial], settings: dict[str, object], started: float
) -> dict[str, object]:
    # Ordem original, inclusive para somas, falhas e as cinco primeiras operações.
    cases = []
    failures: list[dict[str, object]] = []
    samples: dict[str, list[dict[str, object]]] = {"H1": [], "H2": []}
    null_deltas: dict[str, list[float]] = {}
    for part in parts:
        if part["case"] is not None:
            cases.append(part["case"])
        failures.extend(part["failures"])
        for family, rows in part["samples"].items():
            take = rows[: 5 - len(samples[family])]
            samples[family].extend(take)
            failures.extend(
                {"reconciliation": row} for row in take if not row["passed"]
            )
        for key, values in part["deltas"].items():
            null_deltas.setdefault(key, []).extend(values)
    return {
        **settings,
        "duration_seconds": perf_counter() - started,
        "cases": cases,
        "failures": failures,
        "reconciliation": samples,
        "null_net_minus_cost_free": {
            key: {"mean": float(np.mean(deltas)), "paired_returns": deltas}
            for key, deltas in null_deltas.items()
        },
    }


def scenarios() -> Iterable[tuple[str, Matrix]]:
    for index, returns in enumerate(null_returns(), 1):
        yield f"null_{index:03}", returns
    yield from deterministic_returns().items()


def validation_report(
    scenarios: Iterable[tuple[str, Matrix]], configs: tuple[Configuration, ...]
) -> dict[str, object]:
    started = perf_counter()
    return _combine(
        (_evaluate(item, configs) for item in scenarios), _settings(configs), started
    )


def _progress(
    completed: int, total: int, reused: int, started: float, previous: float
) -> None:
    elapsed = perf_counter() - started
    remaining = total - completed
    fresh = completed - reused
    eta = "calculando"
    if fresh:
        eta = str(timedelta(seconds=round(elapsed * remaining / fresh)))
    elif completed:
        eta = str(timedelta(seconds=round(previous * remaining / completed)))
    print(
        f"{completed}/{total} ({completed / total:.1%}) | retomados {reused} | "
        f"decorrido {timedelta(seconds=round(previous + elapsed))} | restante {eta}",
        file=sys.stderr,
        flush=True,
    )


def _restore(path: Path, run_id: str, index: int) -> tuple[float, Partial]:
    data = json.loads(path.read_bytes())
    checksum = data.pop("sha256", None) if isinstance(data, dict) else None
    if (
        checksum != sha256(encoded(data)).hexdigest()
        or data.get("run_id") != run_id
        or data.get("index") != index
    ):
        raise ValueError(f"Checkpoint incompatível ou corrompido: {path}")
    return float(data["elapsed"]), cast(Partial, data["result"])


def run_validation(output: Path, *, workers: int, resume: bool) -> int:
    """Gera todo o lote uma vez no pai. Somente o pai publica resultados."""
    if workers < 1:
        raise ValueError("--workers deve ser positivo")
    started = perf_counter()
    inputs = list(scenarios())
    settings = _settings(GRID)
    identity = run_identity(settings, inputs)
    manifest: dict[str, object] = {
        "identity": identity,
        "settings": settings,
        "scenarios": [name for name, _ in inputs],
    }
    directory = prepare_directory(output, manifest, resume=resume)
    run_id = str(identity["run_id"])
    paths = [directory / f"{i:03}.json" for i in range(len(inputs))]
    completed: dict[int, Partial] = {}
    previous = 0.0
    for i, path in enumerate(paths):
        if path.exists():
            elapsed, completed[i] = _restore(path, run_id, i)
            previous = max(previous, elapsed)
    reused = len(completed)
    total = len(inputs)
    _progress(reused, total, reused, started, previous)

    def publish(index: int, part: Partial) -> None:
        record: dict[str, object] = {
            "run_id": run_id,
            "index": index,
            "elapsed": previous + (perf_counter() - started),
            "workers": workers,
            "result": part,
        }
        record["sha256"] = sha256(encoded(record)).hexdigest()
        write_json(paths[index], record)
        completed[index] = part
        _progress(len(completed), total, reused, started, previous)

    missing = (i for i in range(total) if i not in completed)
    if workers == 1:
        for i in missing:
            publish(i, _evaluate(inputs[i], GRID))
    elif reused < total:
        # Limita o trabalho em voo ao número de processos, inclusive sob Ctrl+C.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {
                pool.submit(_evaluate, inputs[i], GRID): i
                for i in islice(missing, workers)
            }
            while pending:
                done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                if not done:
                    _progress(len(completed), total, reused, started, previous)
                for future in done:
                    publish(pending.pop(future), future.result())
                    i_next = next(missing, None)
                    if i_next is not None:
                        pending[pool.submit(_evaluate, inputs[i_next], GRID)] = i_next

    report = _combine(
        (completed[i] for i in range(total)), settings, started - previous
    )
    report.update(identity=identity, workers=workers, resumed_scenarios=reused)
    write_json(output, report)
    return int(bool(report["failures"]))


def benchmark(workers: int) -> None:
    """Quatro trajetórias, primeira configuração de cada família e todos os baselines."""
    inputs = list(islice(scenarios(), 4))
    configs = (GRID[0], GRID[5])
    _evaluate((inputs[0][0], inputs[0][1][: WARMUP_DAYS + 19]), configs)
    start = perf_counter()
    serial = [_evaluate(item, configs) for item in inputs]
    seconds = perf_counter() - start
    timings = {
        "serial_seconds": seconds,
        "baseline_seconds": sum(p["baseline_seconds"] for p in serial),
        "hypothesis_seconds": sum(p["hypothesis_seconds"] for p in serial),
    }
    reference = _combine(serial, _settings(configs), start)
    reference.pop("duration_seconds")
    if reference["failures"]:
        raise ValueError(f"Falhas no benchmark: {reference['failures']}")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for phase in ("startup_included_seconds", "warm_seconds"):
            futures = [pool.submit(_evaluate, item, configs) for item in inputs]
            results = [future.result() for future in futures]
            timings[phase] = perf_counter() - start
            report = _combine(results, _settings(configs), start)
            report.pop("duration_seconds")
            if report != reference:
                raise ValueError("Divergência financeira no benchmark")
            start = perf_counter()
    print(json.dumps({"workers": workers, "identical": True, **timings}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--output", type=Path, help="Relatório JSON da validação integral"
    )
    mode.add_argument("--benchmark", action="store_true", help=benchmark.__doc__)
    parser.add_argument("--resume", action="store_true", help="Reutilizar checkpoints")
    parser.add_argument("--workers", type=int, help="Processos (padrão 1, benchmark 2)")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers deve ser positivo")
    if args.resume and args.benchmark:
        parser.error("--resume exige --output")
    try:
        if args.benchmark:
            benchmark(args.workers or 2)
            return 0
        return run_validation(
            args.output, workers=args.workers or 1, resume=args.resume
        )
    except KeyboardInterrupt:
        print("Interrompido. Retome com --resume.", file=sys.stderr)
        return 130
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
