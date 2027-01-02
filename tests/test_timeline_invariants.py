"""Suíte adversarial isolada para invariantes de linha do tempo (SSRN 7654039).

Todos os ledgers contaminados (same-bar) existem exclusivamente como helpers
privados deste módulo de teste, mantendo `quantlab.execution` estritamente causal.
"""

from math import isfinite

import numpy as np
import pytest

from quantlab.execution import Matrix
from quantlab.hypotheses import Configuration, execute_hypothesis
from quantlab.inference import same_bar_correlation_gate
from quantlab.metrics import normalized_shift_bps, trigger_day_asymmetry
from quantlab.synthetic import WARMUP_DAYS

_TEST_SEED = 20261213
_N_BARS = 1500
_COST_BPS = 15.0


def _make_synthetic_crypto_ohlc(
    n_bars: int = _N_BARS, *, seed: int = _TEST_SEED
) -> tuple[Matrix, Matrix]:
    """Gera aberturas e fechamentos diários (2 ativos) com regimes e vol cripto.

    Combina regimes alternados de tendência lenta (para que a correlação causal
    defasada kappa_1 seja estatisticamente identificável sem eco artificial em
    lag 1), choques intrabarra correlacionados (~3% ao dia) e pequenos gaps de
    rolagem entre fechamento anterior e próxima abertura.
    """
    rng = np.random.default_rng(seed)
    regimes = np.empty((n_bars, 2), dtype=np.float64)
    for col, block_len in enumerate((120, 140)):
        sign = 1.0 if col == 0 else -1.0
        for start in range(0, n_bars, block_len):
            regimes[start : start + block_len, col] = sign * 0.0085
            sign *= -1.0

    # Choques intrabarra correlacionados entre BTC e ETH (~2.5% vol diária ≈ 48% a.a.).
    cov = np.array([[0.000625, 0.00045], [0.00045, 0.00075]], dtype=np.float64)
    shocks = rng.multivariate_normal(
        mean=np.zeros(2), cov=cov, size=n_bars, method="cholesky"
    )
    intrabar = np.clip(regimes + shocks, -0.35, 0.35)
    rollover = np.clip(rng.normal(0.0, 0.0015, size=(n_bars, 2)), -0.02, 0.02)

    opens = np.empty((n_bars, 2), dtype=np.float64)
    closes = np.empty((n_bars, 2), dtype=np.float64)
    opens[0] = [100.0, 100.0]
    closes[0] = opens[0] * (1.0 + intrabar[0])
    for t in range(1, n_bars):
        opens[t] = closes[t - 1] * (1.0 + rollover[t])
        closes[t] = opens[t] * (1.0 + intrabar[t])
    return opens, closes


@pytest.fixture(scope="module")
def synthetic_ohlc() -> tuple[Matrix, Matrix]:
    return _make_synthetic_crypto_ohlc()


def _causal_momentum_signal(closes: Matrix, *, lookback: int = 20) -> Matrix:
    """Sinal binário {0, 1} decidido no fechamento t usando close[t] / close[t-L] - 1."""
    weights = np.zeros(len(closes), dtype=np.float64)
    for t in range(lookback, len(closes)):
        weights[t] = 1.0 if closes[t] > closes[t - lookback] else 0.0
    return weights


def _causal_reversal_signal(
    closes: Matrix, *, lookback: int = 5, vol_window: int = 60, z_cutoff: float = -1.0
) -> Matrix:
    """Sinal binário {0, 1} de reversão à média: compra quando retorno 5d z-scored < -1.0."""
    n = len(closes)
    ret_l = np.full(n, np.nan, dtype=np.float64)
    ret_l[lookback:] = closes[lookback:] / closes[:-lookback] - 1.0
    weights = np.zeros(n, dtype=np.float64)
    start = lookback + vol_window
    for t in range(start, n):
        window = ret_l[t - vol_window + 1 : t + 1]
        std = float(np.std(window, ddof=1))
        if std > 1e-12:
            z_score = float(ret_l[t]) / std
            weights[t] = 1.0 if z_score < z_cutoff else 0.0
    return weights


def _ledger_clean_a(
    weights: Matrix, open_p: Matrix, cost_bps: float
) -> tuple[Matrix, float]:
    """Ledger A (limpo): decisão em close[u-1], retorno open-to-open em u."""
    cost = cost_bps / 10_000.0
    n = len(weights)
    r_open = open_p[1:] / open_p[:-1] - 1.0
    p_prev = np.r_[0.0, weights[:-2]]
    p_prev2 = np.r_[0.0, 0.0, weights[:-3]]
    bar_returns = p_prev * r_open - cost * np.abs(p_prev - p_prev2)
    assert len(bar_returns) == n - 1
    return bar_returns, float(np.prod(1.0 + bar_returns))


def _ledger_delay_b(
    weights: Matrix, close_p: Matrix, cost_bps: float
) -> tuple[Matrix, float]:
    """Ledger B (atraso T+1): p_{u-2} * rho_u - cost * |p_{u-2} - p_{u-3}|."""
    cost = cost_bps / 10_000.0
    n = len(weights)
    rho = np.zeros(n - 1, dtype=np.float64)
    rho[1:] = close_p[1:-1] / close_p[:-2] - 1.0
    p_lag2 = np.r_[0.0, 0.0, weights[:-3]]
    p_lag3 = np.r_[0.0, 0.0, 0.0, weights[:-4]]
    bar_returns = p_lag2 * rho - cost * np.abs(p_lag2 - p_lag3)
    return bar_returns, float(np.prod(1.0 + bar_returns))


def _ledger_same_bar_f(
    weights: Matrix, open_p: Matrix, cost_bps: float
) -> tuple[Matrix, float]:
    """Ledger F (contaminado same-bar): p_u * R_u - cost * |p_u - p_{u-1}|."""
    cost = cost_bps / 10_000.0
    r_open = open_p[1:] / open_p[:-1] - 1.0
    p_cur = weights[:-1]
    p_prev = np.r_[0.0, weights[:-2]]
    bar_returns = p_cur * r_open - cost * np.abs(p_cur - p_prev)
    return bar_returns, float(np.prod(1.0 + bar_returns))


def test_flip_neighborhood_support_identity(
    synthetic_ohlc: tuple[Matrix, Matrix],
) -> None:
    opens_2d, closes_2d = synthetic_ohlc
    opens = opens_2d[:, 0]
    closes = closes_2d[:, 0]
    weights = _causal_momentum_signal(closes, lookback=20)

    g_a, _ = _ledger_clean_a(weights, opens, _COST_BPS)
    g_f, _ = _ledger_same_bar_f(weights, opens, _COST_BPS)
    d = np.log1p(g_f) - np.log1p(g_a)

    # Suporte teórico N* = {u: w_u != w_{u-1}} | {u: w_{u-1} != w_{u-2}} (em u=0..n-2).
    w_cur = weights[:-1]
    w_prev = np.r_[0.0, weights[:-2]]
    w_prev2 = np.r_[0.0, 0.0, weights[:-3]]
    n_star = (w_cur != w_prev) | (w_prev != w_prev2)

    outside_sum = float(np.sum(np.abs(d[~n_star])))
    total_gap = float(np.sum(d))
    inside_gap = float(np.sum(d[n_star]))

    assert outside_sum == pytest.approx(0.0, abs=1e-12)
    assert abs(total_gap) > 1e-6
    assert inside_gap / total_gap == pytest.approx(1.0, abs=1e-9)


def test_canary_momentum_same_bar_triggers_both_gates(
    synthetic_ohlc: tuple[Matrix, Matrix],
) -> None:
    opens_2d, closes_2d = synthetic_ohlc
    opens = opens_2d[:, 0]
    closes = closes_2d[:, 0]
    weights = _causal_momentum_signal(closes, lookback=3)

    _, wealth_a = _ledger_clean_a(weights, opens, _COST_BPS)
    _, wealth_b = _ledger_delay_b(weights, closes, _COST_BPS)
    _, wealth_f = _ledger_same_bar_f(weights, opens, _COST_BPS)

    # 1. Comparação honesta A vs B não dispara o detector de shift normalizado.
    honest_shift = normalized_shift_bps(wealth_a, wealth_b, weights)
    assert honest_shift.flag_audit is False
    assert honest_shift.shift_bps_per_turnover < 100.0

    # 2. Comparação contaminada F vs A dispara com folga (> 100 bps/turnover).
    contaminated_shift = normalized_shift_bps(wealth_f, wealth_a, weights)
    assert contaminated_shift.flag_audit is True
    assert contaminated_shift.shift_bps_per_turnover > 100.0

    # 3. Alinhamento same-bar dispara o Contemporaneous-Correlation Gate e assimetria.
    corr_gate = same_bar_correlation_gate(
        weights,
        opens,
        closes,
        warmup_bars=25,
        block_size=20,
        n_resamples=600,
        seed=_TEST_SEED,
    )
    assert corr_gate.kappa_0 > 0.0
    assert corr_gate.lambda_informative is True
    assert corr_gate.flag_audit is True

    asymmetry = trigger_day_asymmetry(weights, opens, closes, warmup_bars=25)
    assert asymmetry.entry_count > 0
    assert asymmetry.entry_mean_bps > asymmetry.unconditional_mean_bps


def test_canary_reversal_same_bar_triggers_gate_with_negative_kappa(
    synthetic_ohlc: tuple[Matrix, Matrix],
) -> None:
    opens_2d, closes_2d = synthetic_ohlc
    opens = opens_2d[:, 0]
    closes = closes_2d[:, 0]
    weights = _causal_reversal_signal(closes, lookback=5, vol_window=60, z_cutoff=-1.0)

    corr_gate = same_bar_correlation_gate(
        weights,
        opens,
        closes,
        warmup_bars=70,
        block_size=20,
        n_resamples=600,
        seed=_TEST_SEED,
    )
    assert isfinite(corr_gate.kappa_0) and isfinite(corr_gate.kappa_1)
    assert corr_gate.kappa_0 < 0.0
    assert corr_gate.lambda_informative is True
    assert corr_gate.lambda_ratio is not None and corr_gate.lambda_ratio > 2.0
    assert corr_gate.flag_audit is True


def test_production_execution_engine_passes_timeline_gates(
    synthetic_ohlc: tuple[Matrix, Matrix],
) -> None:
    opens_2d, closes_2d = synthetic_ohlc
    config = Configuration(50)

    pf_t1, effective_t1, _ = execute_hypothesis(
        opens_2d, closes_2d, config, capital=10_000, delay=1
    )
    pf_t2, _, _ = execute_hypothesis(
        opens_2d, closes_2d, config, capital=10_000, delay=2
    )

    values_t1 = np.asarray(pf_t1.value(), dtype=np.float64)
    values_t2 = np.asarray(pf_t2.value(), dtype=np.float64)

    for col in range(2):
        # 1. Pesos executados pelo motor real passam no Contemporaneous-Correlation Gate.
        gate = same_bar_correlation_gate(
            effective_t1[:, col],
            opens_2d[:, col],
            closes_2d[:, col],
            warmup_bars=WARMUP_DAYS,
            block_size=20,
            n_resamples=600,
            seed=_TEST_SEED,
        )
        assert gate.flag_audit is False

        # 2. Sensibilidade honesta t+1 vs t+2 passa em normalized_shift_bps.
        shift = normalized_shift_bps(
            float(values_t1[-1, col]),
            float(values_t2[-1, col]),
            effective_t1[WARMUP_DAYS:, col],
        )
        assert shift.flag_audit is False
