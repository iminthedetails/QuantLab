from math import e, erf, log, sqrt
from statistics import mean, stdev

import numpy as np
import pytest

from quantlab.execution import execute_targets
from quantlab.inference import (
    circular_indices,
    deflated_sharpe,
    effective_trials,
    paired_percentile_intervals,
    selection_diagnostics,
)
from quantlab.metrics import (
    Episode,
    NormalizedShiftResult,
    TriggerAsymmetryResult,
    compare,
    daily_returns,
    normalized_shift_bps,
    operations,
    performance,
    profit_concentration,
    trigger_day_asymmetry,
    volatility_match,
)


def test_net_growth_ratios_and_unrecovered_drawdown() -> None:
    # 365 dias. Três retornos não nulos, incluindo a perda no primeiro dia.
    equity = np.array([100.0, 80, 100] + [110.0] * 360 + [88.0] * 3)
    returns = [-0.2, 0.25, 0.1] + [0.0] * 359 + [-0.2, 0.0, 0.0]
    np.testing.assert_allclose(daily_returns(equity), returns)
    result = performance(equity)
    assert result.total_return == pytest.approx(-0.12)
    assert result.cagr == pytest.approx(-0.12)
    assert result.max_drawdown == pytest.approx(0.20)
    assert result.calmar == pytest.approx(-0.6)
    assert result.longest_underwater_days == 3
    assert result.sharpe == pytest.approx(mean(returns) / stdev(returns) * sqrt(365))
    assert result.sortino == pytest.approx(mean(returns) * sqrt(365) / sqrt(0.08 / 365))


def test_units_recovery_and_degenerate_cases() -> None:
    equity = np.array([100.0, 90, 95, 100, 101])
    result = performance(equity)
    assert result.longest_underwater_days == 2
    assert result.cagr == pytest.approx(1.01 ** (365 / 4) - 1)
    cash = performance(np.ones(6))
    assert cash.sharpe is cash.sortino is cash.calmar is None
    assert cash.cagr == cash.max_drawdown == cash.longest_underwater_days == 0
    assert performance(np.array([1.0, 1.01])).sharpe is None
    for invalid in (np.array([1.0]), np.array([1.0, np.nan]), np.array([1.0, 0])):
        with pytest.raises(ValueError):
            performance(invalid)


def test_order_accounting_and_episode_attribution() -> None:
    opens = np.full((6, 2), 100.0)
    opens[3, 0] = 120
    closes = opens.copy()
    closes[2, 0] = 110
    closes[-1, 0] = 130
    targets = np.full_like(opens, np.nan)
    targets[[0, 2, 4], 0] = [0.5, 0, 0.5]
    portfolio, _, _ = execute_targets(opens, closes, targets, initial_cash=5000)
    report = operations(portfolio, opens, start=1)
    purchase = 25 * 100.05
    sale = 25 * 119.94
    profit = sale * 0.999 - purchase * 1.001
    second_size = (5000 + profit) / 200
    second = second_size * 100.05
    prior_sale = 10000 - purchase * 1.001 + 25 * 110
    turnover = purchase / 10000 + sale / prior_sale + second / (10000 + profit)
    assert report.annual_turnover == pytest.approx(turnover * 365 / 5)
    assert report.fills == 3
    assert report.fills_per_day == pytest.approx(3 / 5)
    assert report.fees == pytest.approx((purchase + sale + second) * 0.001)
    assert report.slippage == pytest.approx(25 * 0.11 + second_size * 0.05)
    assert len(report.closed) == len(report.still_open) == 1
    assert report.closed[0][:3] == (0, 0, 2)
    assert report.closed[0].net_profit == pytest.approx(profit)
    assert report.still_open[0][:3] == (0, 4, None)
    assert report.still_open[0].net_profit == pytest.approx(
        second_size * 130 - second * 1.001
    )
    assert profit_concentration(report.closed) == 1
    assert profit_concentration([]) is None
    assert profit_concentration([Episode(0, 0, 1, p) for p in (4, 6, -5)]) == 0.6
    idle = operations(portfolio, opens, start=1, sleeve=1)
    assert idle.mean_close_exposure == idle.annual_turnover == idle.fills == 0
    with pytest.raises(ValueError, match="anterior"):
        operations(portfolio, opens, start=2)


def test_benchmark_and_realized_volatility_gap() -> None:
    left = np.array([100.0, 105, 99, 103])
    right = np.array([100.0, 97, 102, 101])
    a = [0.05, -6 / 105, 4 / 99]
    b = [-0.03, 5 / 97, -1 / 102]
    result = compare(left, right)
    assert result.sharpe_difference == pytest.approx(
        (mean(a) / stdev(a) - mean(b) / stdev(b)) * sqrt(365)
    )
    basket = np.array(b)
    match = volatility_match(
        basket * 0.5, basket, basket * 0.48, realized_exposure=0.49
    )
    assert match.target == pytest.approx(0.5)
    assert match.realized_exposure == 0.49
    assert match.annual_volatility_gap == pytest.approx(stdev(b) * 0.02 * sqrt(365))
    capped = volatility_match(basket * 2, basket, basket, realized_exposure=1)
    assert capped.capped and capped.target == 1
    assert (
        volatility_match(basket, basket * 0, basket, realized_exposure=0).target is None
    )
    with pytest.raises(ValueError):
        compare(left, right[1:])


def test_dsr_daily_frequency_non_excess_kurtosis_and_selection_penalty() -> None:
    # Dois ensaios: primeiro quantil normal é zero. Invertemos o segundo por bisseção.
    lower, upper = 0.0, 3.0
    for _ in range(60):
        mid = (lower + upper) / 2
        if (1 + erf(mid / sqrt(2))) / 2 < 1 - 1 / (2 * e):
            lower = mid
        else:
            upper = mid
    hurdle = 0.15 * 0.5772156649015329 * mid
    data = [-0.02, -0.01, 0.01, 0.01, 0.04]
    ratio = mean(data) / stdev(data)
    deviations = [item - mean(data) for item in data]
    m2, m3, m4 = (mean(x**p for x in deviations) for p in (2, 3, 4))
    skew = m3 / m2**1.5 * sqrt(20) / 3
    pearson = 3 + 4 * (6 * (m4 / m2**2 - 3) + 6) / 6
    variance = 1 - skew * ratio + (pearson - 1) * ratio**2 / 4
    expected = (1 + erf((ratio - hurdle) * sqrt(4 / (2 * variance)))) / 2
    assert deflated_sharpe(np.array(data), trials=2, sharpe_std=0.15) == pytest.approx(
        expected, abs=1e-12
    )
    assert deflated_sharpe(np.zeros(10), trials=2, sharpe_std=0.1) is None


def test_trial_dependence_and_separate_validation() -> None:
    x = np.array([-1.0, -1, 1, 1]) / 100
    y = np.array([-1.0, 1, -1, 1]) / 100
    assert effective_trials(np.column_stack((x, x))) == pytest.approx(1)
    assert effective_trials(np.column_stack((x, y))) == pytest.approx(2)
    assert effective_trials(np.column_stack((x, x, y))) == pytest.approx(7 / 3)
    assert effective_trials(np.column_stack((x, x * 0))) is None
    val = np.column_stack((x + 0.001, x + y))
    diagnostics = selection_diagnostics(val * 2, val, 0)
    assert diagnostics["VAL"].n_raw == 2
    spread = stdev(mean(col) / stdev(col) for col in val.T)
    assert diagnostics["VAL"].dsr_n15 == deflated_sharpe(
        val[:, 0], trials=15, sharpe_std=spread
    )
    assert diagnostics["VAL"].n_eff == pytest.approx(2 - 1 / sqrt(2))
    assert diagnostics["VAL"].dsr_raw != diagnostics["IS+VAL"].dsr_raw
    assert diagnostics["VAL"].dsr_effective is not None
    degenerate = selection_diagnostics(val, val * 0, 0)
    assert degenerate["VAL"].dsr_raw is None


def test_paired_circular_bootstrap_by_independent_counts() -> None:
    np.testing.assert_array_equal(
        circular_indices(np.array([4, 2], dtype=np.int64), 3, 5), [4, 0, 1, 2, 3]
    )
    days = 97
    positive = [day % 11 < 6 for day in range(days)]
    a = np.where(positive, 0.02, -0.01)
    b = np.where(positive, 0.01, -0.02)
    intervals = paired_percentile_intervals(a, b)
    assert tuple(intervals) == (20, 40, 60)
    rng = np.random.Generator(np.random.PCG64(20261213))
    for block, result in intervals.items():
        # As séries têm diferença constante e o mesmo desvio padrão.
        estimates = []
        for _ in range(2000):
            starts = rng.integers(
                days, size=(days + block - 1) // block, dtype=np.int64
            )
            count = sum(
                positive[(int(starts[i // block]) + i % block) % days]
                for i in range(days)
            )
            sigma = 0.03 * sqrt(count * (days - count) / (days * (days - 1)))
            estimates.append(0.01 * sqrt(365) / sigma)
        estimates.sort()
        assert result.valid_replicates == 2000
        assert result.lower == pytest.approx(
            0.025 * estimates[49] + 0.975 * estimates[50]
        )
        assert result.upper == pytest.approx(
            0.975 * estimates[1949] + 0.025 * estimates[1950]
        )


def test_bootstrap_inconclusive() -> None:
    x = np.array([0.01, -0.01] * 10)
    for y in (x, np.zeros_like(x)):
        for result in paired_percentile_intervals(x, y).values():
            assert result.lower is None and result.upper is None
            assert result.valid_replicates == 0


def test_bootstrap_interpolates_both_tails_without_ties() -> None:
    days = 83
    a = [((i * 17) % 31 - 12 + i / 100) / 1000 for i in range(days)]
    b = [((i * 7) % 19 - 9) / 1000 for i in range(days)]
    result = paired_percentile_intervals(np.array(a), np.array(b))[20]
    rng = np.random.Generator(np.random.PCG64(20261213))
    samples = []
    for _ in range(2000):
        indices = [
            (int(j) + k) % days
            for j in rng.integers(days, size=5, dtype=np.int64)
            for k in range(20)
        ][:days]
        left, right = [a[i] for i in indices], [b[i] for i in indices]
        samples.append(
            (mean(left) / stdev(left) - mean(right) / stdev(right)) * sqrt(365)
        )
    samples.sort()
    assert samples[49] < samples[50] and samples[1949] < samples[1950]
    assert result.lower == pytest.approx(
        (samples[49] + 39 * samples[50]) / 40, abs=1e-12
    )
    assert result.upper == pytest.approx(
        (39 * samples[1949] + samples[1950]) / 40, abs=1e-12
    )


def test_normalized_shift_binary_paper_benchmark_and_honest_latency() -> None:
    # 233 barras alternando {0, 1} produzem exatamente 232 flips (turnover = 232.0).
    binary_weights = np.array([float(i % 2) for i in range(233)], dtype=np.float64)

    contaminated = normalized_shift_bps(6094.94, 14.41, binary_weights)
    assert isinstance(contaminated, NormalizedShiftResult)
    assert contaminated.total_turnover == pytest.approx(232.0)
    assert contaminated.rebalance_count == 232
    expected_contaminated = (log(6094.94 / 14.41) / 232.0) * 10_000.0
    assert contaminated.shift_bps_per_turnover == pytest.approx(
        expected_contaminated, rel=1e-12
    )
    assert contaminated.shift_bps_per_turnover == pytest.approx(260.7, abs=0.1)
    assert contaminated.signed_shift_bps_per_turnover == pytest.approx(
        expected_contaminated, rel=1e-12
    )
    assert contaminated.flag_audit is True

    with pytest.raises(AttributeError):
        contaminated.flag_audit = False  # type: ignore[misc]

    honest = normalized_shift_bps(14.41, 10.24, binary_weights)
    expected_honest = (log(14.41 / 10.24) / 232.0) * 10_000.0
    assert honest.shift_bps_per_turnover == pytest.approx(expected_honest, rel=1e-12)
    assert honest.shift_bps_per_turnover == pytest.approx(14.7, abs=0.1)
    assert honest.flag_audit is False

    inverted = normalized_shift_bps(10.24, 14.41, binary_weights)
    assert inverted.signed_shift_bps_per_turnover == pytest.approx(
        -expected_honest, rel=1e-12
    )
    assert inverted.shift_bps_per_turnover == pytest.approx(expected_honest, rel=1e-12)


def test_normalized_shift_continuous_h2_zero_turnover_and_invalid_wealth() -> None:
    # Pesos fracionários (H2) com banda de 5 pp e ruído sub-1e-12 ignorado na contagem.
    h2_weights = [0.0, 0.25, 0.25 + 1e-15, 0.60, 0.40, 0.0]
    expected_turnover = 0.25 + 0.35 + 0.20 + 0.40  # 1.20
    result = normalized_shift_bps(120.0, 100.0, h2_weights, threshold_bps=100.0)
    assert result.total_turnover == pytest.approx(expected_turnover, abs=1e-12)
    assert result.rebalance_count == 4
    expected_bps = (log(120.0 / 100.0) / expected_turnover) * 10_000.0
    assert result.shift_bps_per_turnover == pytest.approx(expected_bps, rel=1e-12)
    assert result.flag_audit is True

    for idle in (np.ones(12, dtype=np.float64), [0.5], []):
        zero_turn = normalized_shift_bps(500.0, 100.0, idle)
        assert zero_turn.shift_bps_per_turnover == 0.0
        assert zero_turn.signed_shift_bps_per_turnover == 0.0
        assert zero_turn.rebalance_count == 0
        assert zero_turn.flag_audit is False

    for bad_unshifted, bad_shifted in (
        (0.0, 10.0),
        (-1.0, 10.0),
        (10.0, 0.0),
        (10.0, -5.0),
        (float("nan"), 10.0),
        (10.0, float("inf")),
    ):
        with pytest.raises(ValueError, match="wealth"):
            normalized_shift_bps(bad_unshifted, bad_shifted, [0.0, 1.0])


def test_trigger_day_asymmetry_entries_exits_and_edge_cases() -> None:
    # u=0: warmup/base; u=1: entrada (+300 bps); u=2: manutenção (+50 bps);
    # u=3: reforço fracionário (+200 bps); u=4: redução parcial (-150 bps);
    # u=5: saída integral (-250 bps).
    weights = np.array([0.0, 0.5, 0.5, 0.8, 0.3, 0.0], dtype=np.float64)
    opens = np.full(6, 100.0, dtype=np.float64)
    intrabar = np.array([0.10, 0.03, 0.005, 0.02, -0.015, -0.025], dtype=np.float64)
    closes = opens * (1.0 + intrabar)

    result = trigger_day_asymmetry(weights, opens, closes)
    assert isinstance(result, TriggerAsymmetryResult)
    assert result.entry_count == 2
    assert result.exit_count == 2
    assert result.entry_mean_bps == pytest.approx(250.0)
    assert result.exit_mean_bps == pytest.approx(-200.0)
    # Média incondicional em u=1..5: (300 + 50 + 200 - 150 - 250) / 5 = 30 bps.
    assert result.unconditional_mean_bps == pytest.approx(30.0)
    assert result.entry_to_unconditional_ratio == pytest.approx(250.0 / 30.0)

    # Com warmup_bars=3, avalia apenas u=3, 4, 5: (+200, -150, -250) -> média -200/3 bps.
    warmed = trigger_day_asymmetry(weights, opens, closes, warmup_bars=3)
    assert warmed.entry_count == 1
    assert warmed.exit_count == 2
    assert warmed.entry_mean_bps == pytest.approx(200.0)
    assert warmed.unconditional_mean_bps == pytest.approx(-200.0 / 3.0)
    assert warmed.entry_to_unconditional_ratio == pytest.approx(-3.0)

    # Média incondicional nula -> razão None sem divisão por zero.
    flat_closes = opens * (1.0 + np.array([0.0, 0.02, 0.0, -0.02, 0.0, 0.0]))
    zero_mean = trigger_day_asymmetry(
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0], opens, flat_closes
    )
    assert zero_mean.unconditional_mean_bps == pytest.approx(0.0)
    assert zero_mean.entry_to_unconditional_ratio is None

    # Sem entradas -> entry_count == 0 e razão None.
    no_entries = trigger_day_asymmetry(np.ones(6), opens, closes)
    assert no_entries.entry_count == 0 and no_entries.exit_count == 0
    assert no_entries.entry_mean_bps == 0.0 and no_entries.exit_mean_bps == 0.0
    assert no_entries.entry_to_unconditional_ratio is None

    with pytest.raises(ValueError, match="open_prices"):
        trigger_day_asymmetry(weights, np.zeros(6), closes)
    with pytest.raises(ValueError, match="comprimento"):
        trigger_day_asymmetry(weights[:-1], opens, closes)
