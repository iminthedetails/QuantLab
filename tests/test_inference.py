from math import isfinite

import numpy as np
import pytest

from quantlab.execution import Matrix
from quantlab.inference import (
    SameBarCorrelationResult,
    same_bar_correlation_gate,
)


def _prices_from_intrabar(
    iota: Matrix, *, base_open: float = 100.0
) -> tuple[Matrix, Matrix]:
    """Constrói séries de abertura e fechamento cuja razão close/open - 1 é iota."""
    opens = np.full(len(iota), base_open, dtype=np.float64)
    closes = opens * (1.0 + iota)
    return opens, closes


def _assert_all_finite(result: SameBarCorrelationResult) -> None:
    assert isfinite(result.kappa_0)
    assert isfinite(result.kappa_1)
    assert isfinite(result.kappa_1_ci_low)
    assert isfinite(result.kappa_1_ci_high)
    for opt in (result.lambda_ratio, result.lambda_ci_low, result.lambda_ci_high):
        if opt is not None:
            assert isfinite(opt)


def test_same_bar_gate_determinism_and_frozen_dataclass() -> None:
    rng = np.random.default_rng(101)
    n = 400
    signal = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 0.02, size=n)
    iota = np.empty(n, dtype=np.float64)
    iota[0] = noise[0]
    iota[1:] = 0.006 * signal[:-1] + noise[1:]
    weights = signal + 35.0 * iota
    opens, closes = _prices_from_intrabar(iota)

    first = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=500, seed=20261213
    )
    second = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=500, seed=20261213
    )
    assert first == second
    assert first.n_valid == n - 1
    assert first.block_size == 20
    assert first.n_resamples == 500
    _assert_all_finite(first)

    with pytest.raises(AttributeError):
        first.flag_audit = False  # type: ignore[misc]


def test_clean_independent_series_does_not_flag() -> None:
    rng = np.random.default_rng(202)
    n = 500
    weights = rng.normal(0.0, 1.0, size=n)
    iota = rng.normal(0.0, 0.02, size=n)
    opens, closes = _prices_from_intrabar(iota)

    result = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=500, seed=20261213
    )
    _assert_all_finite(result)
    assert result.flag_audit is False
    assert abs(result.kappa_0) < 0.2


def test_clean_causal_predictive_series_is_informative_and_does_not_flag() -> None:
    rng = np.random.default_rng(203)
    n = 600
    weights = rng.normal(0.0, 1.0, size=n)
    iota = np.empty(n, dtype=np.float64)
    iota[0] = rng.normal(0.0, 0.02)
    # Apenas w_{u-1} prediz iota_u; w_u não tem acesso a iota_u.
    iota[1:] = 0.01 * weights[:-1] + rng.normal(0.0, 0.02, size=n - 1)
    opens, closes = _prices_from_intrabar(iota)

    result = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=600, seed=20261213
    )
    _assert_all_finite(result)
    assert result.kappa_1 > 0.2
    assert result.kappa_1_ci_low > 0.0
    assert result.lambda_informative is True
    assert result.lambda_ratio is not None and result.lambda_ratio < 1.0
    assert result.flag_audit is False


def test_momentum_same_bar_contamination_flags_audit() -> None:
    rng = np.random.default_rng(303)
    n = 600
    causal_signal = rng.normal(0.0, 1.0, size=n)
    iota = np.empty(n, dtype=np.float64)
    iota[0] = rng.normal(0.0, 0.02)
    iota[1:] = 0.008 * causal_signal[:-1] + rng.normal(0.0, 0.02, size=n - 1)
    # Contaminação positiva (momentum same-bar): w_u incorpora +iota_u.
    weights = 0.6 * causal_signal + 30.0 * iota + rng.normal(0.0, 0.2, size=n)
    opens, closes = _prices_from_intrabar(iota)

    result = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=600, seed=20261213
    )
    _assert_all_finite(result)
    assert result.kappa_0 > 0.5
    assert result.kappa_1_ci_low > 0.0
    assert result.lambda_informative is True
    assert result.lambda_ratio is not None and result.lambda_ratio > 2.0
    assert result.lambda_ci_low is not None and result.lambda_ci_low > 2.0
    assert result.flag_audit is True


def test_reversal_same_bar_contamination_flags_audit_via_abs_ratio() -> None:
    rng = np.random.default_rng(404)
    n = 600
    causal_signal = rng.normal(0.0, 1.0, size=n)
    iota = np.empty(n, dtype=np.float64)
    iota[0] = rng.normal(0.0, 0.02)
    iota[1:] = 0.008 * causal_signal[:-1] + rng.normal(0.0, 0.02, size=n - 1)
    # Contaminação negativa (reversão same-bar): w_u incorpora -iota_u.
    weights = 0.5 * causal_signal - 50.0 * iota + rng.normal(0.0, 0.2, size=n)
    opens, closes = _prices_from_intrabar(iota)

    result = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=600, seed=20261213
    )
    _assert_all_finite(result)
    assert result.kappa_0 < -0.7
    assert result.kappa_1_ci_low > 0.0
    assert result.lambda_informative is True
    assert result.lambda_ratio is not None and result.lambda_ratio > 2.0
    assert result.lambda_ci_low is not None and result.lambda_ci_low > 2.0
    assert result.flag_audit is True


def test_near_zero_denominator_triggers_guardrail_without_nan_or_inf() -> None:
    rng = np.random.default_rng(506)
    n = 500
    iota = rng.normal(0.0, 0.02, size=n)
    # w_u correlacionado apenas com iota_u; w_{u-1} independente de iota_u -> kappa_1 ~ 0.
    weights = 20.0 * iota + rng.normal(0.0, 0.3, size=n)
    opens, closes = _prices_from_intrabar(iota)

    result = same_bar_correlation_gate(
        weights, opens, closes, block_size=20, n_resamples=600, seed=20261213
    )
    _assert_all_finite(result)
    assert result.kappa_0 > 0.5
    assert result.kappa_1_ci_low <= 0.0 <= result.kappa_1_ci_high
    assert result.lambda_informative is False
    assert result.lambda_ratio is None
    assert result.lambda_ci_low is None
    assert result.lambda_ci_high is None
    assert result.flag_audit is False


def test_constant_and_short_series_return_clean_zeros() -> None:
    n = 100
    opens = np.full(n, 100.0)
    closes = np.linspace(100.0, 120.0, n)
    const_weights = np.ones(n)

    for w, o, c in (
        (const_weights, opens, closes),
        (np.sin(np.arange(n)), opens, opens.copy()),
        (np.sin(np.arange(10)), np.full(10, 100.0), np.linspace(100.0, 110.0, 10)),
    ):
        result = same_bar_correlation_gate(
            w, o, c, block_size=20, n_resamples=200, seed=20261213
        )
        _assert_all_finite(result)
        assert result.kappa_0 == 0.0
        assert result.kappa_1 == 0.0
        assert result.kappa_1_ci_low == 0.0
        assert result.kappa_1_ci_high == 0.0
        assert result.lambda_ratio is None
        assert result.lambda_ci_low is None
        assert result.lambda_ci_high is None
        assert result.lambda_informative is False
        assert result.flag_audit is False


def test_warmup_and_input_validation() -> None:
    rng = np.random.default_rng(606)
    n = 250
    iota = rng.normal(0.0, 0.02, size=n)
    weights = rng.normal(0.0, 1.0, size=n)
    # NaNs e contaminação restritos ao aquecimento devem ser ignorados.
    weights[:40] = np.nan
    opens, closes = _prices_from_intrabar(iota)

    result = same_bar_correlation_gate(
        weights,
        opens,
        closes,
        warmup_bars=50,
        block_size=15,
        n_resamples=200,
        seed=20261213,
    )
    assert result.n_valid == n - 50
    _assert_all_finite(result)

    with pytest.raises(ValueError, match="comprimento"):
        same_bar_correlation_gate(weights[:-1], opens, closes)
    bad_opens = opens.copy()
    bad_opens[10] = 0.0
    with pytest.raises(ValueError, match="open_prices"):
        same_bar_correlation_gate(weights, bad_opens, closes)
    with pytest.raises(ValueError, match="block_size"):
        same_bar_correlation_gate(weights, opens, closes, block_size=0)
    with pytest.raises(ValueError, match="n_resamples"):
        same_bar_correlation_gate(weights, opens, closes, n_resamples=50)
    with pytest.raises(ValueError, match="warmup_bars"):
        same_bar_correlation_gate(weights, opens, closes, warmup_bars=-1)
