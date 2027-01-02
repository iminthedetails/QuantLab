"""EXP-001. Avaliação de um bloco isolado e seleção exclusiva no VAL."""

from dataclasses import asdict
from datetime import date
from math import isfinite, sqrt
from typing import Any, NamedTuple

import numpy as np
import vectorbt as vbt

from quantlab.baselines import PASSIVE_WEIGHTS, comparable_exposure, execute_baseline
from quantlab.execution import Matrix, _cost_rates, final_liquidation_value
from quantlab.hypotheses import GRID, Configuration, execute_hypothesis
from quantlab.inference import (
    SEED,
    same_bar_correlation_gate,
    selection_diagnostics,
)
from quantlab.ingest import SYMBOLS
from quantlab.metrics import (
    daily_returns,
    daily_sharpe,
    daily_volatility,
    normalized_shift_bps,
    operations,
    performance,
    profit_concentration,
)
from quantlab.synthetic import WARMUP_DAYS
from quantlab.validate_synthetic import CAPITAL

type Row = dict[str, Any]
SCOPES = ("basket", *SYMBOLS)
MODES = {"base": (False, 1), "stress": (True, 1), "delay": (False, 2)}
BASELINES: dict[str, float | None] = {
    "cash": None,
    "hold": None,
    "quarterly": None,
    **{f"passive_{w}": w for w in PASSIVE_WEIGHTS},
}


class Block(NamedTuple):
    first: date
    opens: Matrix
    closes: Matrix


REGIMES = (
    "alta_vol_alta",
    "alta_vol_baixa",
    "baixa_vol_alta",
    "baixa_vol_baixa",
    "indisponivel",
)


def regime_labels(
    closes: Matrix, start: int, frozen: tuple[float | None, ...] | None = None
) -> tuple[list[list[str]], tuple[float | None, ...]]:
    """Rotula o retorno do dia i com fechamentos até i-1. None calibra o IS."""
    if closes.ndim != 2 or not 0 <= start <= len(closes):
        raise ValueError("Matriz ou início inválido para regimes")
    if frozen is not None and len(frozen) != closes.shape[1]:
        raise ValueError("Esperado um limiar por ativo")
    labels: list[list[str]] = []
    medians: list[float | None] = []
    for col, series in enumerate(closes.T):
        history: list[float] = []
        asset_labels = []
        threshold = None if frozen is None else frozen[col]
        for i in range(start, len(series)):
            regime = "indisponivel"
            window = series[max(0, i - 31) : i]
            vol = None
            if len(window) == 31 and np.isfinite(window).all() and (window > 0).all():
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    returns = window[1:] / window[:-1] - 1
                    if np.isfinite(returns).all():
                        value = float(np.std(returns, ddof=1)) * sqrt(365)
                        if isfinite(value):
                            vol = value
            if frozen is None and vol is not None:
                history.append(vol)
                threshold = float(np.median(history))
            trend = series[max(0, i - 91) : i]
            if (
                vol is not None
                and threshold is not None
                and len(trend) == 91
                and np.isfinite(trend).all()
                and (trend > 0).all()
            ):
                direction = "alta" if trend[-1] > trend[0] else "baixa"
                level = "alta" if vol > threshold else "baixa"
                regime = f"{direction}_vol_{level}"
            asset_labels.append(regime)
        labels.append(asset_labels)
        medians.append(threshold)
    return labels, tuple(medians)


def regime_metrics(returns: list[float], labels: list[str]) -> list[Row]:
    grouped: dict[str, list[float]] = {regime: [] for regime in REGIMES}
    for value, regime in zip(returns, labels, strict=True):
        grouped[regime].append(value)
    rows = []
    for regime, group in grouped.items():
        mean = vol = sharpe = sortino = None
        if group and regime != "indisponivel":
            sample = np.asarray(group, dtype=float)
            mean = float(sample.mean())
            vol = daily_volatility(sample)
            sharpe = daily_sharpe(sample)
            downside = sqrt(float(np.mean(np.minimum(sample, 0.0) ** 2)))
            if downside:
                sortino = mean / downside
        rows.append(
            {
                "regime": regime,
                "observations": len(group),
                "mean_daily_return": mean,
                "daily_volatility": vol,
                "daily_sharpe": sharpe,
                "daily_sortino": sortino,
            }
        )
    return rows


def label(config: Configuration) -> str:
    target = config.volatility_target
    return (
        f"H1_{config.lookback}" if target is None else f"H2_{config.lookback}_{target}"
    )


class Trial(NamedTuple):
    block: str
    mode: str
    name: str
    config: Configuration | None

    def parameters(self) -> Row:
        stress, delay = MODES[self.mode]
        fee, slip = _cost_rates(stress)
        return {
            "block": self.block,
            "mode": self.mode,
            "name": self.name,
            "configuration": self.config._asdict() if self.config else None,
            "exposure": BASELINES.get(self.name),
            "fee_bps": round(fee * 10000),
            "slippage_bps": round(slip * 10000),
            "delay": delay,
        }


def plan() -> list[Trial]:
    variants: list[tuple[str, Configuration | None]] = [
        (name, None) for name in BASELINES
    ]
    variants.extend((label(c), c) for c in GRID)
    return [
        Trial(block, mode, name, config)
        for block in ("IS", "VAL")
        for mode in MODES
        for name, config in variants
    ]


def _executed_open_weights(
    pf: vbt.Portfolio, opens: Matrix, sleeve: int | None
) -> list[float]:
    """Pesos executados na abertura (pós-fill, antes do fechamento da barra)."""
    days = len(opens)
    units = np.asarray(pf.assets(), dtype=float).reshape(days, -1)
    cash = np.asarray(pf.cash(), dtype=float).reshape(days, -1)
    if sleeve is None:
        invested = (units * opens).sum(axis=1)
        equity_open = cash.sum(axis=1) + invested
    else:
        invested = units[:, sleeve] * opens[:, sleeve]
        equity_open = cash[:, sleeve] + invested
    weights = np.where(equity_open > 0.0, invested / equity_open, 0.0)
    return [float(x) for x in weights]


def timeline_diagnostics(
    block: Block,
    base_part: Row,
    delay_part: Row,
    *,
    seed: int = SEED,
) -> Row:
    """Diagnostica shift normalizado (t+1 vs t+2) e correlação contemporânea."""
    shift_by_scope: dict[str, Row] = {}
    for scope in SCOPES:
        weights_post_warmup = base_part[scope]["open_weights"][WARMUP_DAYS:]
        shift = normalized_shift_bps(
            float(base_part[scope]["metrics"]["final_equity"]),
            float(delay_part[scope]["metrics"]["final_equity"]),
            weights_post_warmup,
        )
        shift_by_scope[scope] = asdict(shift)

    same_bar_by_asset: dict[str, Row] = {}
    for col, symbol in enumerate(SYMBOLS):
        gate = same_bar_correlation_gate(
            base_part[symbol]["open_weights"],
            block.opens[:, col],
            block.closes[:, col],
            warmup_bars=WARMUP_DAYS,
            seed=seed,
        )
        same_bar_by_asset[symbol] = asdict(gate)

    return {
        "normalized_shift_t1_vs_t2": shift_by_scope,
        "same_bar_correlation": same_bar_by_asset,
    }


def _measure(pf: vbt.Portfolio, opens: Matrix, sleeve: int | None, stress: bool) -> Row:
    values = np.asarray(pf.value(), dtype=float).reshape(len(opens), -1)
    initial = np.asarray(pf.init_cash, dtype=float).reshape(-1)
    if sleeve is None:
        equity = np.r_[initial.sum(), values[WARMUP_DAYS:].sum(axis=1)]
    else:
        equity = np.r_[initial[sleeve], values[WARMUP_DAYS:, sleeve]]
    if pf.cash_sharing:
        fee, slip = _cost_rates(stress)
        marked = float((pf.assets().to_numpy()[-1] * pf.close.to_numpy()[-1]).sum())
        liquidated = float(equity[-1]) - marked * (1 - (1 - fee) * (1 - slip))
    else:
        proceeds = final_liquidation_value(pf, stress=stress)
        liquidated = float(proceeds.sum() if sleeve is None else proceeds[sleeve])
    trades = operations(pf, opens, start=WARMUP_DAYS, sleeve=sleeve)
    metrics = dict(
        performance(equity)._asdict(),
        days=len(equity) - 1,
        initial_equity=float(equity[0]),
        final_equity=float(equity[-1]),
        liquidated_equity=liquidated,
        annual_turnover=trades.annual_turnover,
        fills=trades.fills,
        fills_per_day=trades.fills_per_day,
        mean_exposure=trades.mean_close_exposure,
        fees=trades.fees,
        slippage=trades.slippage,
        total_costs=trades.total_costs,
        closed_concentration=profit_concentration(trades.closed),
        open_concentration=profit_concentration(trades.still_open),
    )
    return {
        "metrics": metrics,
        "returns": daily_returns(equity).tolist(),
        "open_weights": _executed_open_weights(pf, opens, sleeve),
    }


def evaluate(trial: Trial, data: Block) -> Row:
    stress, delay = MODES[trial.mode]
    first, opens, closes = data
    rows: Row = {}
    if trial.config:
        pf, _, _ = execute_hypothesis(
            opens, closes, trial.config, capital=CAPITAL, stress=stress, delay=delay
        )
        for scope, col in zip(SCOPES, (None, 0, 1), strict=True):
            rows[scope] = _measure(pf, opens, col, stress)
    else:
        weight = BASELINES[trial.name]
        for scope, columns in zip(
            SCOPES, (slice(None), slice(0, 1), slice(1, 2)), strict=True
        ):
            selected = opens[:, columns]
            pf = execute_baseline(
                selected,
                closes[:, columns],
                first,
                "passive" if weight is not None else trial.name,
                exposure=weight,
                capital=CAPITAL if scope == "basket" else CAPITAL / 2,
                stress=stress,
                delay=delay,
            )
            rows[scope] = _measure(pf, selected, None, stress)
    return rows


def select(scores: dict[str, Row]) -> dict[str, str | None]:
    """A ordem estável de min preserva a ordem da grade no segundo desempate."""
    chosen: dict[str, str | None] = {}
    for family in ("H1", "H2"):
        eligible = [
            label(c)
            for c in GRID
            if label(c).startswith(family) and scores[label(c)]["sharpe"] is not None
        ]
        chosen[family] = min(
            eligible,
            key=lambda key: (-scores[key]["sharpe"], scores[key]["annual_turnover"]),
            default=None,
        )
    return chosen


def assemble(results: dict[Trial, Row], regimes: dict[str, list[list[str]]]) -> Row:
    """Redução em ordem fixa. Qualquer falha de integridade invalida a seleção."""
    names = [label(c) for c in GRID]
    records: list[Row] = []
    failures: list[Row] = []
    diagnostics_by_regime: list[Row] = []
    indexed: dict[tuple[str, str, str, str], Row] = {}
    for trial in plan():
        part = results[trial]
        if "error" in part:
            failures.append({**trial.parameters(), "error": part["error"]})
            continue
        for scope in SCOPES:
            key = (trial.block, trial.mode, trial.name, scope)
            indexed[key] = part[scope]
            records.append(
                {**trial.parameters(), "scope": scope, **part[scope]["metrics"]}
            )
        for col, scope in enumerate(SYMBOLS):
            diagnostics_by_regime.extend(
                {**trial.parameters(), "scope": scope, **row}
                for row in regime_metrics(
                    part[scope]["returns"], regimes[trial.block][col]
                )
            )
    report: Row = {
        "records": records,
        "regimes": diagnostics_by_regime,
        "failures": failures,
        "selection": {},
        "status": "INVALIDADA" if failures else "CONCLUÍDA",
    }
    if failures:
        return report
    scores = {name: indexed["VAL", "base", name, "basket"]["metrics"] for name in names}
    chosen = select(scores)
    report["selection"] = chosen
    if None in chosen.values():
        report["status"] = "INCONCLUSIVA"
    for row in records:
        name, scope, mode, block = row["name"], row["scope"], row["mode"], row["block"]
        if name not in names:
            continue
        row["selected_in_val"] = name in chosen.values()
        weight = comparable_exposure(
            indexed["VAL", "base", name, scope]["metrics"]["mean_exposure"]
        )
        row["comparable"] = f"passive_{weight}"
        for baseline in BASELINES:
            other = indexed[block, mode, baseline, scope]["metrics"]
            for metric in ("total_return", "sharpe"):
                a, b = row[metric], other[metric]
                row[f"delta_{metric}_{baseline}"] = (
                    None if a is None or b is None else a - b
                )
    # Tentativas da carteira, sem contar sleeves ou cenários como novas candidatas.
    for mode in MODES:
        matrices = [
            np.column_stack([indexed[b, mode, n, "basket"]["returns"] for n in names])
            for b in ("IS", "VAL")
        ]
        for i, name in enumerate(names):
            diagnostics = selection_diagnostics(matrices[0], matrices[1], i)
            target = next(
                row
                for row in records
                if row["block"] == "VAL"
                and row["scope"] == "basket"
                and row["mode"] == mode
                and row["name"] == name
            )
            for window, diagnostic in diagnostics.items():
                target.update(
                    {
                        f"{window}_{key}": value
                        for key, value in diagnostic._asdict().items()
                    }
                )
    return report
