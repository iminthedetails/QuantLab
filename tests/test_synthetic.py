import numpy as np
import pytest

from quantlab.execution import Matrix, execute_targets
from quantlab.synthetic import (
    IS_COVARIANCE,
    WARMUP_DAYS,
    deterministic_returns,
    exposure_episodes,
    null_returns,
    synthetic_prices,
)


@pytest.fixture(scope="module")
def paths() -> Matrix:
    return null_returns()


def test_seed_and_joint_draws(paths: Matrix) -> None:
    assert paths.shape == (100, 161 + 1802, 2)
    np.testing.assert_array_equal(paths, null_returns())
    # Reconstrução independente dos primeiros vetores a partir de normais padrão.
    rng = np.random.Generator(np.random.PCG64(20261213))
    draws = rng.standard_normal((4, 2))
    expected = draws @ np.linalg.cholesky(IS_COVARIANCE).T
    expected -= np.diag(IS_COVARIANCE) / 2
    np.testing.assert_allclose(np.log1p(paths[0, :4]), expected, atol=1e-15, rtol=0)


def test_null_distribution(paths: Matrix) -> None:
    assert np.isfinite(paths).all() and (paths > -1).all()
    logs = np.log1p(paths)
    sample = logs.reshape(-1, 2)
    variance = np.diag(IS_COVARIANCE)
    n = len(sample)
    # Seis erros-padrão sob o nulo, com covariância amostral (n-1).
    assert np.all(abs(sample.mean(axis=0) + variance / 2) < 6 * np.sqrt(variance / n))
    assert np.all(abs(paths.mean(axis=(0, 1))) < 6 * np.sqrt(np.expm1(variance) / n))
    covariance_se = np.sqrt(
        (np.outer(variance, variance) + IS_COVARIANCE**2) / (n - 1)
    )
    assert np.all(abs(np.cov(sample.T) - IS_COVARIANCE) < 6 * covariance_se)
    standardized = (logs + variance / 2) / np.sqrt(variance)
    assert np.all(abs((standardized**3).mean(axis=(0, 1))) < 6 * np.sqrt(15 / n))
    assert np.all(abs((standardized**4).mean(axis=(0, 1)) - 3) < 6 * np.sqrt(96 / n))
    # Pares consecutivos dentro da mesma trajetória, inclusive entre ativos.
    prior = standardized[:, :-1].reshape(-1, 2)
    following = standardized[:, 1:].reshape(-1, 2)
    assert np.all(abs(prior.T @ following / len(prior)) < 6 / np.sqrt(len(prior)))


def test_price_validity(paths: Matrix) -> None:
    for returns in paths:
        opens, closes = synthetic_prices(returns)
        assert np.isfinite(closes).all() and (closes > 0).all()
        np.testing.assert_array_equal(opens[0], [100, 100])
        np.testing.assert_array_equal(opens[1:], closes[:-1])
        np.testing.assert_allclose(closes / opens - 1, returns, atol=1e-15, rtol=0)


@pytest.mark.parametrize("invalid", [-1, -1.1, np.nan, np.inf])
def test_rejects_invalid_returns(invalid: float) -> None:
    with pytest.raises(ValueError, match="Retornos"):
        synthetic_prices(np.array([[0.0, invalid]]))


def test_known_scenarios() -> None:
    cases = deterministic_returns()
    assert (cases["up"] > 0).all()
    assert (cases["down"] < 0).all()
    turn = WARMUP_DAYS + 901
    assert (cases["reversal"][:turn] > 0).all()
    assert (cases["reversal"][turn:] < 0).all()
    opens, closes = synthetic_prices(cases["shocks"])
    np.testing.assert_array_equal(opens[161], [100, 100])
    np.testing.assert_allclose(closes[161], [70, 55])
    np.testing.assert_allclose(closes[162:], np.tile([84, 74.25], (1801, 1)))


def test_execution_and_episodes(paths: Matrix) -> None:
    # Instruções fixas de teste, com rebalanceamento, saída e reentrada.
    for returns in (paths[0], *deterministic_returns().values()):
        opens, closes = synthetic_prices(returns[WARMUP_DAYS - 1 : WARMUP_DAYS + 5])
        targets = np.array(
            [[0.5, 1], [0.8, np.nan], [0, np.nan], [0.5, 0], [np.nan, 0], [0, 0]]
        )
        portfolio, _, _ = execute_targets(opens, closes, targets, initial_cash=5000)
        positions = portfolio.assets().to_numpy()
        assert exposure_episodes(positions) == [[(1, 3), (4, None)], [(1, 4)]]
        assert (portfolio.cash().to_numpy() >= 0).all()
        assert np.isfinite(portfolio.value().to_numpy()).all()


def test_episode_boundaries() -> None:
    positions = np.array([[0, 1], [0, 0.01], [0, 0], [0, 1]], dtype=float)
    assert exposure_episodes(positions) == [[], [(0, 2), (3, None)]]
    positions[0, 0] = -1
    with pytest.raises(ValueError, match="Posições"):
        exposure_episodes(positions)
