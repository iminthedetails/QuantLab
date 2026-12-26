"""QuantLab: reproducible quantitative research, causal backtesting, and paper trading."""

from quantlab.baselines import (
    comparable_exposure,
    diagnostic_exposure,
    execute_baseline,
)
from quantlab.execution import execute_targets, final_liquidation_value
from quantlab.hypotheses import (
    GRID,
    Configuration,
    execute_hypothesis,
    hypothesis_targets,
)
from quantlab.inference import (
    deflated_sharpe,
    effective_trials,
    paired_percentile_intervals,
    selection_diagnostics,
)
from quantlab.metrics import (
    compare,
    daily_returns,
    daily_sharpe,
    daily_volatility,
    operations,
    performance,
    profit_concentration,
    volatility_match,
)

__all__ = [
    "GRID",
    "Configuration",
    "comparable_exposure",
    "compare",
    "daily_returns",
    "daily_sharpe",
    "daily_volatility",
    "deflated_sharpe",
    "diagnostic_exposure",
    "effective_trials",
    "execute_baseline",
    "execute_hypothesis",
    "execute_targets",
    "final_liquidation_value",
    "hypothesis_targets",
    "operations",
    "paired_percentile_intervals",
    "performance",
    "profit_concentration",
    "selection_diagnostics",
    "volatility_match",
]
