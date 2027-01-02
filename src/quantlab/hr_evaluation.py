"""Lote único do HR. Somente as duas candidatas registradas recebem decisão."""

from collections.abc import Callable
from typing import Any

import numpy as np

from quantlab.baselines import diagnostic_exposure, execute_baseline
from quantlab.experiment import (
    BASELINES,
    MODES,
    SCOPES,
    Block,
    Row,
    Trial,
    _measure,
    evaluate,
    label,
    regime_labels,
    regime_metrics,
    timeline_diagnostics,
)
from quantlab.hypotheses import Configuration
from quantlab.inference import SEED, paired_percentile_intervals
from quantlab.ingest import SYMBOLS
from quantlab.metrics import daily_volatility, volatility_match
from quantlab.synthetic import WARMUP_DAYS
from quantlab.validate_synthetic import CAPITAL

SELECTED = ("H1_50", "H2_50_0.2")
NEIGHBORS = {"H1_50": ("H1_30", "H1_75"), "H2_50_0.2": ("H2_30_0.2", "H2_75_0.2")}
SENSITIVITY = "H2_50_0.4"
CONFIGS = {
    label(config): config
    for config in (
        Configuration(50),
        Configuration(50, 0.2),
        Configuration(30),
        Configuration(75),
        Configuration(30, 0.2),
        Configuration(75, 0.2),
        Configuration(50, 0.4),
    )
}
type Audit = Callable[[str, Row], None]


def schedule() -> list[Trial]:
    return [
        Trial("HR", mode, name, CONFIGS.get(name))
        for mode in MODES
        for name in (*BASELINES, *(CONFIGS if mode == "base" else SELECTED))
    ]


def _delta(left: Row, right: Row) -> float | None:
    a, b = left["sharpe"], right["sharpe"]
    return None if a is None or b is None else float(a - b)


def decision(
    name: str, metrics: dict[str, dict[str, Row]], comparable: dict[str, str]
) -> Row:
    """Portões econômicos do cesto. A inferência é relatada separadamente."""
    base = metrics["base"]
    checks: dict[str, bool | None] = {}
    differences: dict[str, float | None] = {}
    for mode in ("base", "stress"):
        scores = metrics[mode]
        checks[f"{mode}_return"] = scores[name]["total_return"] > 0
        for benchmark in ("hold", comparable[name]):
            key = f"{mode}_sharpe_{benchmark}"
            diff = _delta(scores[name], scores[benchmark])
            differences[key] = diff
            checks[key] = None if diff is None else diff > 0
    mdd = base[name]["max_drawdown"]
    hold_mdd = base["hold"]["max_drawdown"]
    checks["lower_drawdown"] = mdd < hold_mdd
    for neighbor in NEIGHBORS[name]:
        checks[f"{neighbor}_return"] = base[neighbor]["total_return"] >= 0
        diff = _delta(base[neighbor], base[comparable[neighbor]])
        differences[neighbor] = diff
        checks[f"{neighbor}_sharpe"] = None if diff is None else diff > 0
    if False in checks.values():
        status = "REJEITADA PARA PROMOÇÃO"
    elif None in checks.values():
        status = "INCONCLUSIVA"
    else:
        status = "ELEGÍVEL A PAPER TRADING"
    delayed = metrics["delay"][name]
    return {
        "economic_status": status,
        "checks": checks,
        "sharpe_differences": differences,
        "relative_mdd_reduction": 1 - mdd / hold_mdd if hold_mdd else None,
        "delay_return_delta": delayed["total_return"] - base[name]["total_return"],
        "delay_sharpe_delta": _delta(delayed, base[name]),
        "edge": False,
    }


def matched(block: Block, mode: str, scope: str, candidate: Row, reference: Row) -> Row:
    """Escala ex post a passiva trimestral do mesmo escopo."""
    left = np.asarray(candidate["returns"], dtype=float)
    right = np.asarray(reference["returns"], dtype=float)
    a, b = daily_volatility(left), daily_volatility(right)
    weight = None if a is None or b is None else diagnostic_exposure(a, b)
    if weight is None:
        return {"status": "INCONCLUSIVA", "target": None}
    stress, delay = MODES[mode]
    columns = slice(None) if scope == "basket" else [SYMBOLS.index(scope)]
    opens = block.opens[:, columns]
    pf = execute_baseline(
        opens,
        block.closes[:, columns],
        block.first,
        "diagnostic",
        exposure=weight,
        capital=CAPITAL if scope == "basket" else CAPITAL / 2,
        stress=stress,
        delay=delay,
    )
    scaled = _measure(pf, opens, None, stress)
    match = volatility_match(
        left,
        right,
        np.asarray(scaled["returns"], dtype=float),
        realized_exposure=scaled["metrics"]["mean_exposure"],
    )
    return {"status": "EX_POST", "metrics": scaled["metrics"], **match._asdict()}


def assess(block: Block, plan: Row, audit: Audit) -> Row:
    labels, _ = regime_labels(
        block.closes, WARMUP_DAYS, tuple(plan["median_is"][s] for s in SYMBOLS)
    )
    results: dict[str, dict[str, Row]] = {mode: {} for mode in MODES}
    records: list[Row] = []
    regimes: list[Row] = []
    for trial in schedule():
        params = trial.parameters()
        audit("START", params)
        part = evaluate(trial, block)
        results[trial.mode][trial.name] = part
        for scope in SCOPES:
            series = part[scope]
            row = {**params, "scope": scope, **series["metrics"]}
            if trial.config:
                row["comparable"] = plan["comparables"][trial.name][scope]
            records.append(row)
            audit("RESULT", row)
            if scope != "basket":
                regimes.extend(
                    {**params, "scope": scope, **item}
                    for item in regime_metrics(
                        series["returns"], labels[SYMBOLS.index(scope)]
                    )
                )
    basket = {
        mode: {name: part["basket"]["metrics"] for name, part in group.items()}
        for mode, group in results.items()
    }
    comparable = {k: v["basket"] for k, v in plan["comparables"].items()}
    decisions = {}
    diagnostics: list[Row] = []
    for name in SELECTED:
        outcome = decision(name, basket, comparable)
        intervals: dict[str, Any] = {}
        for mode, group in results.items():
            for scope in SCOPES:
                params = {"name": name, "mode": mode, "scope": scope}
                audit("MATCH_START", params)
                diagnostic = matched(
                    block, mode, scope, group[name][scope], group["quarterly"][scope]
                )
                diagnostics.append({**params, **diagnostic})
                audit("MATCH_RESULT", diagnostics[-1])
            intervals[mode] = {}
            for benchmark in ("hold", comparable[name]):
                comparison = paired_percentile_intervals(
                    np.asarray(group[name]["basket"]["returns"], dtype=float),
                    np.asarray(group[benchmark]["basket"]["returns"], dtype=float),
                )
                intervals[mode][benchmark] = {
                    str(n): {
                        **ci._asdict(),
                        "status": "INCONCLUSIVA" if ci.lower is None else "ESTIMADA",
                        "positive_lower": None if ci.lower is None else ci.lower > 0,
                    }
                    for n, ci in comparison.items()
                }
        outcome["bootstrap"] = intervals
        if name == "H2_50_0.2":
            other = basket["base"][SENSITIVITY]
            outcome["vol_target_40_minus_20"] = {
                "sharpe": _delta(other, basket["base"][name]),
                "return": other["total_return"] - basket["base"][name]["total_return"],
            }
        decisions[name] = outcome
    hr_timeline = {
        name: timeline_diagnostics(
            block,
            results["base"][name],
            results["delay"][name],
            seed=SEED,
        )
        for name in SELECTED
    }
    return {
        "mechanical_status": "LOTE ÍNTEGRO",
        "records": records,
        "regimes": regimes,
        "vol_matched_ex_post": diagnostics,
        "decisions": decisions,
        "timeline_diagnostics": hr_timeline,
    }
