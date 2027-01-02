"""Self-contained synthetic validation demo and publication-quality figure generator.

Runs entirely offline on QuantLab's deterministic regime stress scenarios and
correlated zero-expected-return null paths (PCG64 / Cholesky, seed 20261213).
Produces verified JSON metrics and three matplotlib figures without requiring
external market data downloads.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from quantlab.baselines import execute_baseline
from quantlab.execution import Matrix
from quantlab.experiment import regime_labels, regime_metrics
from quantlab.hypotheses import GRID, Configuration, execute_hypothesis
from quantlab.inference import (
    effective_trials,
    paired_percentile_intervals,
    selection_diagnostics,
)
from quantlab.metrics import daily_returns, operations, performance
from quantlab.synthetic import (
    SEED,
    WARMUP_DAYS,
    deterministic_returns,
    null_returns,
    synthetic_prices,
)
from quantlab.validate_synthetic import CAPITAL

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIGURES_DIR = ROOT / "docs" / "figures"
DEFAULT_REPORT_PATH = ROOT / "docs" / "reports" / "synthetic_demo_summary.json"
DEMO_START = date(2020, 1, 1)

H1_50 = Configuration(50)
H2_50_20 = Configuration(50, 0.20)
type Summary = dict[str, Any]


def _basket_equity(values: Matrix) -> Matrix:
    """Prepend initial capital to post-warmup basket equity curve."""
    arr = np.asarray(values, dtype=float)
    basket = arr[WARMUP_DAYS:] if arr.ndim == 1 else arr.sum(axis=1)[WARMUP_DAYS:]
    return np.asarray(np.r_[float(CAPITAL), basket], dtype=float)


def _drawdown_series(equity: Matrix) -> Matrix:
    peaks = np.maximum.accumulate(equity)
    return np.asarray((equity / peaks - 1.0) * 100.0, dtype=float)


def _run_strategy(
    opens: Matrix,
    closes: Matrix,
    kind: str,
    *,
    config: Configuration | None = None,
    exposure: float | None = None,
    stress: bool = False,
    delay: int = 1,
    cost_free: bool = False,
) -> tuple[Matrix, Summary]:
    if config is not None:
        portfolio, _, _ = execute_hypothesis(
            opens,
            closes,
            config,
            capital=CAPITAL,
            delay=delay,
            stress=stress,
            cost_free=cost_free,
        )
    else:
        portfolio = execute_baseline(
            opens,
            closes,
            DEMO_START,
            kind,
            exposure=exposure,
            capital=CAPITAL,
            delay=delay,
            stress=stress,
            cost_free=cost_free,
        )
    equity = _basket_equity(np.asarray(portfolio.value(), dtype=float))
    perf = performance(equity)
    ops = operations(portfolio, opens, start=WARMUP_DAYS)
    metrics: Summary = {
        "total_return": perf.total_return,
        "cagr": perf.cagr,
        "sharpe": perf.sharpe,
        "sortino": perf.sortino,
        "calmar": perf.calmar,
        "max_drawdown": perf.max_drawdown,
        "longest_underwater_days": perf.longest_underwater_days,
        "annual_turnover": ops.annual_turnover,
        "fills": ops.fills,
        "mean_exposure": ops.mean_close_exposure,
        "total_costs": ops.total_costs,
    }
    return equity, metrics


def _evaluate_null_path(
    path_returns: Matrix,
) -> dict[str, tuple[float | None, float | None, float]]:
    opens, closes = synthetic_prices(path_returns)
    out: dict[str, tuple[float | None, float | None, float]] = {}
    for label, kind, cfg in (
        ("H1_50", "hypothesis", H1_50),
        ("H2_50_0.2", "hypothesis", H2_50_20),
        ("Buy & Hold", "hold", None),
    ):
        _, net_m = _run_strategy(opens, closes, kind, config=cfg)
        _, cf_m = _run_strategy(opens, closes, kind, config=cfg, cost_free=True)
        net_s = None if net_m["sharpe"] is None else float(net_m["sharpe"])
        cf_s = None if cf_m["sharpe"] is None else float(cf_m["sharpe"])
        # Scale-invariant terminal wealth drag: (Equity_net / Equity_cost_free - 1) * 100.
        wealth_drag = (
            (1.0 + float(net_m["total_return"])) / (1.0 + float(cf_m["total_return"]))
            - 1.0
        ) * 100.0
        out[label] = (net_s, cf_s, wealth_drag)
    return out


def run_demo_analysis(
    *, null_paths: int = 30, workers: int = 1
) -> tuple[Summary, dict[str, Any]]:
    """Run synthetic regime, null-gate, sensitivity, and causal-regime analyses."""
    if null_paths < 2 or null_paths > 100:
        raise ValueError("null_paths must be between 2 and 100")
    if workers < 1:
        raise ValueError("workers must be >= 1")

    scenarios = deterministic_returns()
    deterministic_summary: dict[str, dict[str, Summary]] = {}
    curves: dict[str, dict[str, Matrix]] = {}

    specs: list[tuple[str, str, Configuration | None, float | None]] = [
        ("H1_50", "hypothesis", H1_50, None),
        ("H2_50_0.2", "hypothesis", H2_50_20, None),
        ("Buy & Hold", "hold", None, None),
        ("Passive 75%", "passive", None, 0.75),
        ("Passive 25%", "passive", None, 0.25),
    ]

    for scenario_name, returns in scenarios.items():
        opens, closes = synthetic_prices(returns)
        deterministic_summary[scenario_name] = {}
        curves[scenario_name] = {}
        for label, kind, config, exposure in specs:
            equity, metrics = _run_strategy(
                opens, closes, kind, config=config, exposure=exposure
            )
            deterministic_summary[scenario_name][label] = metrics
            curves[scenario_name][label] = equity

    # Sensitivity across the frozen H1 lookback grid on the regime-reversal scenario.
    rev_opens, rev_closes = synthetic_prices(scenarios["reversal"])
    h1_configs = [c for c in GRID if c.volatility_target is None]
    modes: dict[str, tuple[bool, int]] = {
        "Base (15 bps, t+1)": (False, 1),
        "Stress (30 bps, t+1)": (True, 1),
        "Delay (15 bps, t+2)": (False, 2),
    }
    sensitivity: dict[str, dict[str, float | None]] = {}
    for mode_label, (stress, delay) in modes.items():
        sensitivity[mode_label] = {}
        for cfg in h1_configs:
            _, m = _run_strategy(
                rev_opens,
                rev_closes,
                "hypothesis",
                config=cfg,
                stress=stress,
                delay=delay,
            )
            cagr = m["cagr"]
            sensitivity[mode_label][f"L={cfg.lookback}"] = (
                None if cagr is None else float(cagr) * 100.0
            )

    # Statistical diagnostics (DSR + circular block bootstrap) on reversal scenario.
    rev_grid_returns = []
    for cfg in GRID:
        eq, _ = _run_strategy(rev_opens, rev_closes, "hypothesis", config=cfg)
        rev_grid_returns.append(daily_returns(eq))
    grid_matrix = np.column_stack(rev_grid_returns)
    split = len(grid_matrix) // 2
    sel_diag = selection_diagnostics(grid_matrix[:split], grid_matrix[split:], 1)
    n_eff_full = effective_trials(grid_matrix)

    h1_rev_ret = daily_returns(curves["reversal"]["H1_50"])
    hold_rev_ret = daily_returns(curves["reversal"]["Buy & Hold"])
    bootstrap_ci = {
        str(block): ci._asdict()
        for block, ci in paired_percentile_intervals(h1_rev_ret, hold_rev_ret).items()
    }

    # Monte Carlo zero-expected-return null gate (correlated Cholesky/PCG64 paths).
    all_null = null_returns()[:null_paths]
    null_data: dict[str, dict[str, list[float]]] = {
        "H1_50": {"net_sharpe": [], "cost_free_sharpe": [], "cost_drag_pct": []},
        "H2_50_0.2": {"net_sharpe": [], "cost_free_sharpe": [], "cost_drag_pct": []},
        "Buy & Hold": {"net_sharpe": [], "cost_free_sharpe": [], "cost_drag_pct": []},
    }
    path_list = [all_null[i] for i in range(null_paths)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            path_results = list(pool.map(_evaluate_null_path, path_list))
    else:
        path_results = [_evaluate_null_path(p) for p in path_list]
    for res in path_results:
        for label, (net_s, cf_s, drag) in res.items():
            if net_s is not None:
                null_data[label]["net_sharpe"].append(net_s)
            if cf_s is not None:
                null_data[label]["cost_free_sharpe"].append(cf_s)
            null_data[label]["cost_drag_pct"].append(drag)

    null_summary: dict[str, Summary] = {}
    for label, series in null_data.items():
        net_arr = np.asarray(series["net_sharpe"], dtype=float)
        cf_arr = np.asarray(series["cost_free_sharpe"], dtype=float)
        drag_arr = np.asarray(series["cost_drag_pct"], dtype=float)
        null_summary[label] = {
            "paths": null_paths,
            "mean_net_sharpe": float(net_arr.mean()) if net_arr.size else None,
            "median_net_sharpe": float(np.median(net_arr)) if net_arr.size else None,
            "mean_cost_free_sharpe": float(cf_arr.mean()) if cf_arr.size else None,
            "mean_cost_drag_pct": float(drag_arr.mean()) if drag_arr.size else None,
            "pct_negative_cost_drag": (
                float((drag_arr < 0).mean() * 100.0) if drag_arr.size else None
            ),
        }

    # Causal regime breakdown on first correlated null path (realistic multi-regime BTC path).
    sample_opens, sample_closes = synthetic_prices(all_null[0])
    asset_labels, frozen_medians = regime_labels(sample_closes, WARMUP_DAYS)
    btc_labels = asset_labels[0]
    regime_summary: dict[str, list[Summary]] = {}
    regime_specs: tuple[tuple[str, str, Configuration | None], ...] = (
        ("H1_50", "hypothesis", H1_50),
        ("H2_50_0.2", "hypothesis", H2_50_20),
        ("Buy & Hold", "hold", None),
    )
    for label, kind, regime_cfg in regime_specs:
        eq, _ = _run_strategy(sample_opens, sample_closes, kind, config=regime_cfg)
        rets = daily_returns(eq).tolist()
        regime_summary[label] = regime_metrics(rets, btc_labels)

    summary: Summary = {
        "suite": "QuantLab Synthetic Validation Demo",
        "seed": SEED,
        "initial_capital_usdt": CAPITAL,
        "null_paths_evaluated": null_paths,
        "note": (
            "All metrics are computed on deterministic stress regimes and "
            "zero-expected-return correlated synthetic paths (not historical "
            "Binance Vision returns)."
        ),
        "deterministic_scenarios": deterministic_summary,
        "reversal_lookback_sensitivity_cagr_pct": sensitivity,
        "reversal_selection_diagnostics": {
            "n_effective_full": n_eff_full,
            "IS+VAL": sel_diag["IS+VAL"]._asdict(),
            "VAL": sel_diag["VAL"]._asdict(),
        },
        "reversal_bootstrap_h1_50_vs_hold": bootstrap_ci,
        "null_gate_summary": null_summary,
        "causal_regime_sample_medians": {
            "BTC_synthetic": frozen_medians[0],
            "ETH_synthetic": frozen_medians[1],
        },
        "causal_regime_breakdown": regime_summary,
    }

    hold_cagr = deterministic_summary["reversal"]["Buy & Hold"]["cagr"]
    artifacts: dict[str, Any] = {
        "curves": curves,
        "null_data": null_data,
        "sensitivity": sensitivity,
        "regime_summary": regime_summary,
        "hold_reversal_cagr_pct": (
            None if hold_cagr is None else float(hold_cagr) * 100.0
        ),
    }
    return summary, artifacts


def _assert_close(
    label: str, left: float | None, right: float | None, tol: float
) -> None:
    if left is None or right is None:
        assert left is right, f"Parity mismatch for {label}: {left!r} != {right!r}"
        return
    assert abs(float(left) - float(right)) <= tol, (
        f"Parity mismatch for {label}: plotted={left!r} vs json={right!r} (tol={tol})"
    )


def verify_figure_parity(
    summary: Summary, artifacts: dict[str, Any], *, tol: float = 1e-9
) -> None:
    """Assert strict numerical parity between plotted figure data and JSON summary."""
    assert int(summary["seed"]) == SEED, (
        f"Parity mismatch for seed: plotted={SEED} vs json={summary['seed']}"
    )
    n_paths = int(summary["null_paths_evaluated"])
    initial_capital = float(summary["initial_capital_usdt"])

    # 1. Equity curves & underwater drawdowns (Figure 1).
    for scenario_key in ("reversal", "down"):
        for name in ("H1_50", "H2_50_0.2", "Buy & Hold", "Passive 75%"):
            eq = np.asarray(artifacts["curves"][scenario_key][name], dtype=float)
            row = summary["deterministic_scenarios"][scenario_key][name]
            _assert_close(
                f"{scenario_key}.{name}.initial_equity",
                float(eq[0]),
                initial_capital,
                tol,
            )
            plotted_return = float(eq[-1] / eq[0] - 1.0)
            _assert_close(
                f"{scenario_key}.{name}.total_return",
                plotted_return,
                float(row["total_return"]),
                tol,
            )
            plotted_mdd = float(-np.min(_drawdown_series(eq)) / 100.0)
            _assert_close(
                f"{scenario_key}.{name}.max_drawdown",
                plotted_mdd,
                float(row["max_drawdown"]),
                tol,
            )

    # 2. Zero-drift null gate & terminal wealth drag (Figure 2).
    null_data = artifacts["null_data"]
    for name in ("H1_50", "H2_50_0.2", "Buy & Hold"):
        stats = summary["null_gate_summary"][name]
        assert (
            len(null_data[name]["cost_drag_pct"]) == n_paths == int(stats["paths"])
        ), f"Parity mismatch for {name}.paths"
        cf_mean = float(np.mean(null_data[name]["cost_free_sharpe"]))
        net_mean = float(np.mean(null_data[name]["net_sharpe"]))
        drag_mean = float(np.mean(null_data[name]["cost_drag_pct"]))
        _assert_close(
            f"null.{name}.mean_cost_free_sharpe",
            cf_mean,
            stats["mean_cost_free_sharpe"],
            tol,
        )
        _assert_close(
            f"null.{name}.mean_net_sharpe",
            net_mean,
            stats["mean_net_sharpe"],
            tol,
        )
        _assert_close(
            f"null.{name}.mean_cost_drag_pct",
            drag_mean,
            stats["mean_cost_drag_pct"],
            tol,
        )

    # 3. Lookback/cost/delay sensitivity (Net CAGR %) & causal regime volatilities (Figure 3).
    sensitivity = artifacts["sensitivity"]
    summary_sens = summary["reversal_lookback_sensitivity_cagr_pct"]
    for mode_label, scores in sensitivity.items():
        for lb in ("L=30", "L=50", "L=75", "L=110", "L=160"):
            _assert_close(
                f"sensitivity.{mode_label}.{lb}",
                scores[lb],
                summary_sens[mode_label][lb],
                tol,
            )
    hold_cagr = summary["deterministic_scenarios"]["reversal"]["Buy & Hold"]["cagr"]
    _assert_close(
        "reversal.Buy & Hold.cagr_pct",
        artifacts["hold_reversal_cagr_pct"],
        None if hold_cagr is None else float(hold_cagr) * 100.0,
        tol,
    )

    regime_keys = (
        "alta_vol_baixa",
        "alta_vol_alta",
        "baixa_vol_baixa",
        "baixa_vol_alta",
    )
    for strat_name in ("H1_50", "H2_50_0.2", "Buy & Hold"):
        art_by_reg = {r["regime"]: r for r in artifacts["regime_summary"][strat_name]}
        sum_by_reg = {
            r["regime"]: r for r in summary["causal_regime_breakdown"][strat_name]
        }
        for key in regime_keys:
            _assert_close(
                f"regime.{strat_name}.{key}.daily_volatility",
                art_by_reg[key]["daily_volatility"],
                sum_by_reg[key]["daily_volatility"],
                tol,
            )


def generate_figures(
    summary: Summary, artifacts: dict[str, Any], figures_dir: Path
) -> list[Path]:
    """Render three publication-grade PNG figures to figures_dir."""
    verify_figure_parity(summary, artifacts)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#9da7b3",
            "ytick.color": "#9da7b3",
            "grid.color": "#262c36",
            "grid.alpha": 0.8,
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
            "font.size": 10,
        }
    )

    palette = {
        "H1_50": "#58a6ff",
        "H2_50_0.2": "#3fb950",
        "Buy & Hold": "#f85149",
        "Passive 75%": "#d29922",
    }

    created: list[Path] = []

    # 1. Equity curves & underwater drawdowns on Reversal and Downtrend regimes.
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex="col")
    for col_idx, (scenario_key, title) in enumerate(
        (
            ("reversal", "Synthetic Regime Reversal (Bull -> Bear Midpoint)"),
            ("down", "Synthetic Persistent Downtrend"),
        )
    ):
        ax_eq = axes[0, col_idx]
        ax_dd = axes[1, col_idx]
        for name, color in palette.items():
            eq = artifacts["curves"][scenario_key][name]
            days = np.arange(len(eq))
            ax_eq.plot(days, eq / 1_000.0, label=name, color=color, linewidth=1.9)
            dd = _drawdown_series(eq)
            ax_dd.plot(days, dd, label=name, color=color, linewidth=1.5)
            if name == "Buy & Hold":
                ax_dd.fill_between(days, dd, 0.0, color=color, alpha=0.12)
        ax_eq.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax_eq.set_ylabel("Portfolio Equity (k USDT)")
        ax_eq.grid(True, linestyle="--", linewidth=0.6)
        ax_dd.set_ylabel("Underwater Drawdown (%)")
        ax_dd.set_xlabel("Evaluation Day")
        ax_dd.grid(True, linestyle="--", linewidth=0.6)
        if col_idx == 0:
            ax_eq.legend(loc="upper left", frameon=True, fontsize=9)
    fig.suptitle(
        "QuantLab Synthetic Stress Suite: Equity Growth & Drawdown Containment (Base 15 bps/side, t+1)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path1 = figures_dir / "synthetic_equity_drawdown.png"
    fig.savefig(path1, dpi=160)
    plt.close(fig)
    created.append(path1)

    # 2. Zero-expected-return null gate distribution & paired cost drag.
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5.2))
    null_data = artifacts["null_data"]
    n_paths = summary["null_paths_evaluated"]

    labels = ["H1_50", "H2_50_0.2", "Buy & Hold"]
    positions = np.arange(len(labels))
    width = 0.34

    cf_means = [float(np.mean(null_data[k]["cost_free_sharpe"])) for k in labels]
    net_means = [float(np.mean(null_data[k]["net_sharpe"])) for k in labels]
    cf_stds = [float(np.std(null_data[k]["cost_free_sharpe"], ddof=1)) for k in labels]
    net_stds = [float(np.std(null_data[k]["net_sharpe"], ddof=1)) for k in labels]

    ax_left.axhline(0.0, color="#8b949e", linestyle="--", linewidth=1.1)
    ax_left.bar(
        positions - width / 2,
        cf_means,
        width,
        yerr=cf_stds,
        capsize=4,
        label="Cost-Free Sharpe (mean +/- 1 SD)",
        color="#58a6ff",
        alpha=0.85,
        error_kw={"ecolor": "#c9d1d9", "elinewidth": 1.1},
    )
    ax_left.bar(
        positions + width / 2,
        net_means,
        width,
        yerr=net_stds,
        capsize=4,
        label="Net 15 bps Sharpe (mean +/- 1 SD)",
        color="#3fb950",
        alpha=0.85,
        error_kw={"ecolor": "#c9d1d9", "elinewidth": 1.1},
    )
    ax_left.set_xticks(positions)
    ax_left.set_xticklabels(labels)
    ax_left.set_ylabel("Annualized Sharpe Ratio")
    ax_left.set_title(
        f"Zero-Drift Null Gate ({n_paths} Correlated Paths)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_left.grid(True, axis="y", linestyle="--", linewidth=0.6)
    ax_left.legend(loc="upper right", fontsize=9)

    all_drags = np.concatenate(
        [
            np.asarray(null_data[k]["cost_drag_pct"], dtype=float)
            for k in ("H1_50", "H2_50_0.2")
        ]
    )
    bins = np.linspace(float(all_drags.min()) - 0.5, 0.0, 22)
    for strategy_key, color in (("H1_50", "#58a6ff"), ("H2_50_0.2", "#3fb950")):
        drags = np.asarray(null_data[strategy_key]["cost_drag_pct"], dtype=float)
        ax_right.hist(
            drags,
            bins=bins,
            alpha=0.68,
            label=f"{strategy_key} (mean {drags.mean():.2f}%)",
            color=color,
            edgecolor="#0d1117",
        )
    ax_right.axvline(0.0, color="#f85149", linestyle="--", linewidth=1.1)
    ax_right.set_xlabel("Terminal Wealth Consumed by Friction: (Net / Cost-Free - 1) %")
    ax_right.set_ylabel("Path Count")
    ax_right.set_title(
        "Transaction Friction & 5 pp Rebalancing Band Impact",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_right.grid(True, axis="y", linestyle="--", linewidth=0.6)
    ax_right.legend(loc="upper left", fontsize=9)

    fig.suptitle(
        f"QuantLab Anti-Leakage Mechanical Gate (PCG64/Cholesky Null, Seed {SEED})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path2 = figures_dir / "null_gate_distribution.png"
    fig.savefig(path2, dpi=160)
    plt.close(fig)
    created.append(path2)

    # 3. Cost/Delay sensitivity across lookback grid + Causal regime volatility control.
    fig, (ax_sens, ax_reg) = plt.subplots(1, 2, figsize=(13, 5.4))
    sensitivity = artifacts["sensitivity"]
    lookbacks = ["L=30", "L=50", "L=75", "L=110", "L=160"]
    x = np.arange(len(lookbacks))
    bar_w = 0.25
    mode_colors = ("#58a6ff", "#d29922", "#a371f7")
    max_val = 0.0
    for idx, ((mode_label, scores), color) in enumerate(
        zip(sensitivity.items(), mode_colors, strict=True)
    ):
        vals = [float(scores[lb] or 0.0) for lb in lookbacks]
        max_val = max(max_val, max(vals))
        ax_sens.bar(
            x + (idx - 1) * bar_w,
            vals,
            bar_w,
            label=mode_label,
            color=color,
            alpha=0.9,
        )
    hold_cagr_pct = artifacts["hold_reversal_cagr_pct"]
    if hold_cagr_pct is not None:
        ax_sens.axhline(
            float(hold_cagr_pct),
            color="#f85149",
            linestyle="--",
            linewidth=1.3,
            label=f"Buy & Hold ({float(hold_cagr_pct):.2f}%)",
        )
    ax_sens.set_ylim(-4.0, max_val * 1.24)
    ax_sens.set_xticks(x)
    ax_sens.set_xticklabels(lookbacks)
    ax_sens.set_ylabel("Annualized Net CAGR (%)")
    ax_sens.set_title(
        "H1 Lookback, Cost Stress & Delay Sensitivity (Reversal)",
        fontsize=11.2,
        fontweight="bold",
    )
    ax_sens.grid(True, axis="y", linestyle="--", linewidth=0.6)
    ax_sens.legend(loc="upper right", ncol=2, fontsize=8.3)

    regime_order = [
        ("alta_vol_baixa", "Uptrend\nLow Vol"),
        ("alta_vol_alta", "Uptrend\nHigh Vol"),
        ("baixa_vol_baixa", "Downtrend\nLow Vol"),
        ("baixa_vol_alta", "Downtrend\nHigh Vol"),
    ]
    rx = np.arange(len(regime_order))
    reg_w = 0.25
    regime_summary = artifacts["regime_summary"]
    sqrt_365 = float(np.sqrt(365.0))
    for idx, (strat_name, color) in enumerate(
        (("H1_50", "#58a6ff"), ("H2_50_0.2", "#3fb950"), ("Buy & Hold", "#f85149"))
    ):
        by_regime = {row["regime"]: row for row in regime_summary[strat_name]}
        ann_vols = [
            float((by_regime[key]["daily_volatility"] or 0.0) * sqrt_365 * 100.0)
            for key, _ in regime_order
        ]
        ax_reg.bar(
            rx + (idx - 1) * reg_w,
            ann_vols,
            reg_w,
            label=strat_name,
            color=color,
            alpha=0.9,
        )
    ax_reg.axhline(
        20.0,
        color="#3fb950",
        linestyle=":",
        linewidth=1.3,
        label="H2 Vol Target (20%)",
    )
    ax_reg.set_ylim(0.0, 98.0)
    ax_reg.set_xticks(rx)
    ax_reg.set_xticklabels([title for _, title in regime_order])
    ax_reg.set_ylabel("Conditional Realized Volatility (% ann.)")
    ax_reg.set_title(
        "Causal Regime Risk Containment (Sample Synthetic Path)",
        fontsize=11.2,
        fontweight="bold",
    )
    ax_reg.grid(True, axis="y", linestyle="--", linewidth=0.6)
    ax_reg.legend(loc="upper right", ncol=2, fontsize=8.3)

    fig.suptitle(
        "QuantLab Robustness Diagnostics: Execution Friction, Parameter Neighborhood & Causal Regimes",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path3 = figures_dir / "sensitivity_and_regimes.png"
    fig.savefig(path3, dpi=160)
    plt.close(fig)
    created.append(path3)

    return created


def _print_summary(summary: Summary, figures: list[Path], report_path: Path) -> None:
    print("QuantLab Synthetic Validation Demo")
    print(f"Seed: {summary['seed']} | Null paths: {summary['null_paths_evaluated']}")
    print("\nDeterministic Regime Stress Suite (Base 15 bps/side, t+1):")
    print(f"{'Scenario':10} {'Strategy':12} {'Return':>9} {'MaxDD':>8} {'MeanExp':>8}")
    for scenario, rows in summary["deterministic_scenarios"].items():
        for name in ("H1_50", "H2_50_0.2", "Buy & Hold"):
            row = rows[name]
            print(
                f"{scenario:10} {name:12} {row['total_return']:9.1%} "
                f"{row['max_drawdown']:8.1%} {row['mean_exposure']:8.1%}"
            )
    print("\nZero-Drift Null Gate Summary:")
    for name, stats in summary["null_gate_summary"].items():
        print(
            f"  {name:11} | Mean Cost-Free Sharpe: {stats['mean_cost_free_sharpe']:+.3f} "
            f"| Mean Net Sharpe: {stats['mean_net_sharpe']:+.3f} "
            f"| Mean Wealth Drag: {stats['mean_cost_drag_pct']:+.2f}%"
        )
    print(f"\nReport saved to: {report_path}")
    for fig_path in figures:
        print(f"Figure saved to: {fig_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run QuantLab's offline synthetic validation demo and generate charts."
    )
    parser.add_argument(
        "--null-paths",
        type=int,
        default=30,
        help="Number of correlated zero-drift null paths to simulate (2..100, default: 30).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Worker processes for Monte Carlo null paths (default: up to 4).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quick smoke-test mode using 8 null paths.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for PNG charts.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for the JSON summary report.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip matplotlib figure rendering.",
    )
    args = parser.parse_args(argv)
    paths = 8 if args.fast else args.null_paths
    workers = 1 if paths <= 8 else args.workers
    try:
        summary, artifacts = run_demo_analysis(null_paths=paths, workers=workers)
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(
            json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )
        persisted: Summary = json.loads(args.report_path.read_text(encoding="utf-8"))
        figures: list[Path] = []
        if not args.no_figures:
            figures = generate_figures(persisted, artifacts, args.figures_dir)
    except (OSError, ValueError) as error:
        print(f"Demo failed: {error}", file=sys.stderr)
        return 1
    _print_summary(summary, figures, args.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
