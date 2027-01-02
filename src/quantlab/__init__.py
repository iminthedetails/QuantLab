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
    SameBarCorrelationResult,
    deflated_sharpe,
    effective_trials,
    paired_percentile_intervals,
    same_bar_correlation_gate,
    selection_diagnostics,
)
from quantlab.metrics import (
    NormalizedShiftResult,
    TriggerAsymmetryResult,
    compare,
    daily_returns,
    daily_sharpe,
    daily_volatility,
    normalized_shift_bps,
    operations,
    performance,
    profit_concentration,
    trigger_day_asymmetry,
    volatility_match,
)

__all__ = [
    "GRID",
    "Configuration",
    "NormalizedShiftResult",
    "SameBarCorrelationResult",
    "TriggerAsymmetryResult",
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
    "normalized_shift_bps",
    "operations",
    "paired_percentile_intervals",
    "performance",
    "profit_concentration",
    "same_bar_correlation_gate",
    "selection_diagnostics",
    "trigger_day_asymmetry",
    "volatility_match",
]
