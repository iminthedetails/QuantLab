"""CLI serial da validação sintética do EXP-001."""

import argparse
import json
from collections.abc import Iterable
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from time import perf_counter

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


def validation_report(
    scenarios: Iterable[tuple[str, Matrix]], configs: tuple[Configuration, ...]
) -> dict[str, object]:
    started = perf_counter()
    failures: list[dict[str, object]] = []
    cases = []
    samples: dict[str, list[dict[str, object]]] = {"H1": [], "H2": []}
    null_deltas: dict[str, list[float]] = {}
    for name, returns in scenarios:
        try:
            opens, closes = synthetic_prices(returns)
            if len(opens) <= WARMUP_DAYS:
                raise ValueError("Cenário sem janela de avaliação")
        except (ValueError, ArithmeticError) as error:
            failures.append({"scenario": name, "error": str(error)})
            continue
        case: dict[str, object] = {"scenario": name, "days": len(opens) - WARMUP_DAYS}
        cases.append(case)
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
                        portfolio = execute_baseline(
                            select,
                            closes[:, columns],
                            FIRST_DAY,
                            kind,
                            exposure=exposure,
                            cost_free=cost_free,
                            capital=CAPITAL if scope == "basket" else CAPITAL / 2,
                        )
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
                    portfolio, _, decisions = execute_hypothesis(
                        opens, closes, config, cost_free=cost_free
                    )
                    result = {
                        "basket": summarize(portfolio, opens, cost_free=cost_free)
                    }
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
                            if not row["passed"]:
                                failures.append({"reconciliation": row})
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
        "duration_seconds": perf_counter() - started,
        "inference_reserved_for_hr": {"blocks": BLOCKS, "replicates": REPLICATES},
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validation_report(scenarios(), GRID)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
