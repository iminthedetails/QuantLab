from datetime import date
from math import sqrt
from statistics import stdev

import numpy as np
import pytest

from quantlab.baselines import (
    comparable_exposure,
    diagnostic_exposure,
    execute_baseline,
)
from quantlab.hypotheses import (
    GRID,
    Configuration,
    execute_hypothesis,
    hypothesis_targets,
)
from quantlab.synthetic import deterministic_returns, synthetic_prices


def test_frozen_grid_and_common_warmup() -> None:
    windows = (30, 50, 75, 110, 160)
    assert list(GRID) == [(days, None) for days in windows] + [
        (days, vol) for days in windows for vol in (0.2, 0.4)
    ]
    closes = np.full((161, 2), 100.0)
    closes[-1] = [101, 99]
    for config in GRID:
        targets = hypothesis_targets(closes, config)
        assert np.isnan(targets[:160]).all()
        np.testing.assert_array_equal(targets[160], [1, 0])
    with pytest.raises(ValueError, match="grade"):
        hypothesis_targets(closes, Configuration(60))


def test_h1_equal_price_and_direction_changes() -> None:
    closes = np.full((166, 2), 100.0)
    closes[160:, 0] = [100, 102, 103, 100, 99, 101]
    closes[0, 1] = 99
    targets = hypothesis_targets(closes, Configuration(160))
    np.testing.assert_array_equal(targets[160:, 0], [0, 1, np.nan, 0, np.nan, 1])
    np.testing.assert_array_equal(targets[160:162, 1], [1, 0])


def test_h2_trailing_sample_volatility_and_invalid_windows() -> None:
    closes = np.full((163, 2), 100.0)
    closes[129, 0] = 10
    closes[160, 0] = 150
    closes[161, 0] = np.nan
    closes[110, 1] = 90
    for vol in (0.2, 0.4):
        targets = hypothesis_targets(closes, Configuration(50, vol))
        expected = vol / (stdev([0.0] * 29 + [0.5]) * sqrt(365))
        assert targets[160, 0] == pytest.approx(expected, rel=1e-12)
        assert targets[160, 1] == 0  # tendência positiva, volatilidade zero
        np.testing.assert_array_equal(targets[161:, 0], [0, 0])


@pytest.mark.parametrize("config", [Configuration(30), Configuration(50, 0.2)])
@pytest.mark.parametrize("delay", [1, 2])
@pytest.mark.parametrize("cut", [161, 163, 166])
def test_open_cut_and_first_fill(config: Configuration, delay: int, cut: int) -> None:
    returns = deterministic_returns()["up"][:170]
    returns[159] = [0.15, 0.10]
    opens, closes = synthetic_prices(returns)
    original, weights, decisions = execute_hypothesis(
        opens, closes, config, delay=delay
    )
    before = original.orders.records_arr
    assert min(before["idx"]) == 160 + delay
    assert (original.cash().to_numpy()[:161] == 5000).all()
    opens[cut + 1 :] *= 0.4
    closes[cut:] *= 0.3
    changed, new_weights, new_decisions = execute_hypothesis(
        opens, closes, config, delay=delay
    )
    np.testing.assert_array_equal(weights[:cut], new_weights[:cut])
    np.testing.assert_array_equal(decisions[:cut], new_decisions[:cut])
    after = changed.orders.records_arr
    for field in ("idx", "col", "side", "size", "price", "fees"):
        np.testing.assert_array_equal(
            before[field][before["idx"] <= cut], after[field][after["idx"] <= cut]
        )


def test_h1_pending_exit_and_reentry() -> None:
    closes = np.full((166, 2), 100.0)
    closes[160:, 0] = [110, 110, 90, 110, 110, 110]
    portfolio, _, _ = execute_hypothesis(
        np.full_like(closes, 100), closes, Configuration(30), delay=2
    )
    assert portfolio.orders.records_arr["idx"].tolist() == [162, 164, 165]


@pytest.mark.parametrize("delay", [1, 2])
def test_quarterly_restores_equal_allocations_after_drift(delay: int) -> None:
    prices = np.full((166, 2), 100.0)
    prices[163:, 0] = 200
    first_day = date(2020, 3, 30)
    quarterly = execute_baseline(prices, prices, first_day, "quarterly", delay=delay)
    orders = quarterly.orders.records_arr
    assert orders["idx"].tolist() == [160 + delay] * 2 + [162 + delay] * 2
    assert orders["side"].tolist() == [0, 0, 1, 0]
    amounts = quarterly.assets().to_numpy() * prices
    assert amounts[-1, 0] == pytest.approx(amounts[-1, 1], abs=1e-9)
    assert np.all(quarterly.cash().to_numpy() >= 0)
    hold = execute_baseline(prices, prices, first_day, "hold", delay=delay)
    assert len(hold.orders.records_arr) == 2
    np.testing.assert_allclose(hold.assets().to_numpy()[-1], 5000 / (100.05 * 1.001))


def test_cash_single_asset_and_fixed_baskets() -> None:
    prices = np.full((165, 2), 100.0)
    first_day = date(2020, 9, 30)
    cash = execute_baseline(prices, prices, first_day, "cash")
    assert len(cash.orders.records_arr) == 0
    single = execute_baseline(prices[:, :1], prices[:, :1], first_day, "hold")
    assert single.orders.records_arr[0]["size"] == pytest.approx(
        10000 / (100.05 * 1.001)
    )
    for exposure in (0.25, 0.5, 0.75):
        basket = execute_baseline(
            prices, prices, first_day, "passive", exposure=exposure
        )
        np.testing.assert_allclose(basket.assets().to_numpy()[161], 50 * exposure)
        assert basket.orders.records_arr["idx"].tolist() == [161, 161, 162, 162]


def test_comparable_and_ex_post_exposure() -> None:
    assert comparable_exposure(0.375) == 0.25
    assert comparable_exposure(0.625) == 0.50
    assert comparable_exposure(0.99) == 0.75
    assert diagnostic_exposure(0.6, 0.3) == 1
    assert diagnostic_exposure(0.1, 0) is None
    prices = np.full((163, 2), 100.0)
    diagnostic = execute_baseline(
        prices,
        prices,
        date(2021, 1, 1),
        "diagnostic",
        exposure=diagnostic_exposure(0.12, 0.4),
    )
    np.testing.assert_allclose(diagnostic.assets().to_numpy()[-1], 15)
