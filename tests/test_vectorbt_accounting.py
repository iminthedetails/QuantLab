"""F02.1 — preços e sinais sintéticos, com uma linha por dia UTC.

Quantidades fracionárias sem arredondamento de lote. O alvo usa o patrimônio
na abertura antes dos custos. A marcação ao fechamento só ocorre após a ordem.
"""

from decimal import Decimal

import numpy as np
import pytest
import vectorbt as vbt
from numpy.typing import NDArray

from quantlab.execution import execute_targets, final_liquidation_value

Matrix = NDArray[np.float64]
INITIAL = 5_000
# Referência Decimal: erro <= max(tolerância absoluta, REL_TOL * |referência|).
# A banda, a causalidade e a ausência de saldo negativo não usam tolerância.
REL_TOL = 1e-12
CASH_TOL = 1e-9
UNITS_TOL = 1e-12
WEIGHT_TOL = 1e-12
# Exclusivamente para a subtração de saldos quase iguais no VectorBT 1.2.2.
# A escala é a dos operandos cancelados, nunca a do patrimônio de outro sleeve.
VBT_CANCEL_REL = 1e-9
VBT_CANCEL_ABS = 1e-12


@pytest.fixture
def market() -> tuple[Matrix, Matrix, Matrix]:
    # Colunas BTC e ETH. NaN significa ausência de instrução ao fechamento.
    opens = np.array(
        [[95, 55], [100, 40], [125, 50], [80, 65], [120, 45], [110, 60]],
        dtype=float,
    )
    closes = np.array(
        [[90, 45], [110, 42], [115, 70], [85, 60], [125, 50], [100, 75]],
        dtype=float,
    )
    signals = np.array(
        [[0.5, np.nan], [0.75, 1], [0.25, np.nan], [1, 0], [0, np.nan], [1, 1]]
    )
    return opens, closes, signals


def execute(
    opens: Matrix,
    closes: Matrix,
    signals: Matrix,
    *,
    delay: int = 1,
    multiplier: int = 1,
) -> vbt.Portfolio:
    targets = np.full_like(signals, np.nan)
    targets[delay:] = signals[:-delay]
    return vbt.Portfolio.from_orders(
        close=closes,
        price=opens,
        val_price=opens,
        size=targets,
        size_type="targetpercent",
        direction="longonly",
        init_cash=INITIAL,
        cash_sharing=False,
        fees=0.001 * multiplier,
        slippage=0.0005 * multiplier,
        allow_partial=True,
        raise_reject=True,
        freq="1D",
    )


@pytest.mark.parametrize("multiplier", [1, 2], ids=["base", "stress"])
def test_reconcile_each_fill_and_daily_balance(
    market: tuple[Matrix, Matrix, Matrix], multiplier: int
) -> None:
    opens, closes, signals = market
    portfolio = execute(opens, closes, signals, multiplier=multiplier)
    reconcile(portfolio, opens, closes, multiplier)


def reconcile(
    portfolio: vbt.Portfolio,
    opens: Matrix,
    closes: Matrix,
    multiplier: int,
    effective: Matrix | None = None,
) -> None:
    cash = portfolio.cash().to_numpy()
    units = portfolio.assets().to_numpy()
    equity = portfolio.value().to_numpy()
    orders = portfolio.orders.records_arr
    assert np.all(cash >= 0)
    assert np.all(units >= 0)
    assert np.all(units * closes <= equity + CASH_TOL)
    assert np.all(units[-1] == 0)
    assert len(orders) == 7

    # Referência manual por dia de execução, independente do deslocamento acima.
    # Cinco operações BTC e duas ETH, com saídas em dias diferentes.
    schedule = (
        {1: "0.50", 2: "0.75", 3: "0.25", 4: "1", 5: "0"},
        {2: "1", 4: "0"},
    )
    fee_rate = Decimal(10 * multiplier) / 10_000
    friction = Decimal(5 * multiplier) / 10_000
    for col, instructions in enumerate(schedule):
        balance = Decimal(INITIAL)
        position = Decimal(0)
        fills = orders[orders["col"] == col]
        assert fills["idx"].tolist() == list(instructions)
        accumulated_fees = Decimal(0)
        for day in range(len(opens)):
            if day in instructions:
                opening = Decimal(str(opens[day, col]))
                weight = Decimal(instructions[day])
                target = weight * (position + balance / opening)
                buying = target > position
                price = opening * (1 + friction if buying else 1 - friction)
                quantity = abs(target - position)
                if buying:
                    quantity = min(quantity, balance / (price * (1 + fee_rate)))
                notional = quantity * price
                fee = notional * fee_rate
                accumulated_fees += fee
                balance += (-notional if buying else notional) - fee
                position += quantity if buying else -quantity

                fill = fills[fills["idx"] == day][0]
                assert fill["side"] == (0 if buying else 1)
                assert fill["size"] == pytest.approx(
                    float(quantity), abs=UNITS_TOL, rel=REL_TOL
                )
                assert fill["price"] == pytest.approx(
                    float(price), abs=CASH_TOL, rel=REL_TOL
                )
                assert fill["fees"] == pytest.approx(
                    float(fee), abs=CASH_TOL, rel=REL_TOL
                )
            marked = balance + position * Decimal(str(closes[day, col]))
            assert cash[day, col] == pytest.approx(
                float(balance), abs=CASH_TOL, rel=REL_TOL
            )
            assert units[day, col] == pytest.approx(
                float(position), abs=UNITS_TOL, rel=REL_TOL
            )
            assert equity[day, col] == pytest.approx(
                float(marked), abs=CASH_TOL, rel=REL_TOL
            )
            if effective is not None:
                weight = (marked - balance) / marked
                assert effective[day, col] == pytest.approx(
                    float(weight), abs=WEIGHT_TOL, rel=REL_TOL
                )
        assert fills["fees"].sum() == pytest.approx(
            float(accumulated_fees), abs=CASH_TOL, rel=REL_TOL
        )


@pytest.mark.parametrize("cut", [1, 2, 4])
def test_orders_only_use_information_available_at_open(
    market: tuple[Matrix, Matrix, Matrix], cut: int
) -> None:
    opens, closes, signals = market
    original = execute(opens, closes, signals)
    # À abertura do corte, seu fechamento e sinal ainda são desconhecidos.
    opens[cut + 1 :] *= 3
    closes[cut:] *= 2
    signals[cut:] = np.nan
    changed = execute(opens, closes, signals)
    before = original.orders.records_arr
    after = changed.orders.records_arr
    # IDs globais dependem do número de ordens em outras colunas.
    for field in ("idx", "col", "side", "size", "price", "fees"):
        np.testing.assert_array_equal(
            before[field][before["idx"] <= cut], after[field][after["idx"] <= cut]
        )


def test_extra_bar_delay(market: tuple[Matrix, Matrix, Matrix]) -> None:
    portfolio = execute(*market, delay=2)
    orders = portfolio.orders.records_arr
    btc = orders[orders["col"] == 0]
    assert btc["idx"].tolist() == [2, 3, 4, 5]
    assert btc["price"][0] == pytest.approx(125 * 1.0005, abs=CASH_TOL)
    assert btc["size"][0] == pytest.approx(20, abs=UNITS_TOL)


@pytest.mark.parametrize("col", [0, 1])
def test_sleeve_matches_standalone_account(
    market: tuple[Matrix, Matrix, Matrix], col: int
) -> None:
    together = execute(*market)
    opens, closes, signals = market
    alone = execute(opens[:, [col]], closes[:, [col]], signals[:, [col]])
    for shared_run, isolated_run in (
        (together.cash(), alone.cash()),
        (together.assets(), alone.assets()),
        (together.value(), alone.value()),
    ):
        np.testing.assert_array_equal(
            shared_run.to_numpy()[:, col], isolated_run.to_numpy().ravel()
        )


@pytest.mark.parametrize("multiplier", [1, 2], ids=["base", "stress"])
def test_dynamic_accounting(
    market: tuple[Matrix, Matrix, Matrix], multiplier: int
) -> None:
    opens, closes, targets = market
    # ETH permanece integralmente investido no dia 2. A redução de 4 p.p.
    # deve ser ignorada e a saída do dia 3 deve vender toda a posição.
    targets[2, 1] = 0.96
    portfolio, effective, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL, stress=multiplier == 2
    )
    assert np.isnan(decisions[2, 1])
    assert decisions[3, 1] == 0
    reconcile(portfolio, opens, closes, multiplier, effective)


@pytest.mark.parametrize(
    ("initial", "target", "trade"),
    [
        (0, np.nextafter(0.05, 0), False),
        (0, 0.05, True),
        (0, np.nextafter(0.05, 1), True),
        (1, np.nextafter(0.95, 1), False),
        (1, 0.95, True),
        (1, np.nextafter(0.95, 0), True),
    ],
)
def test_inclusive_band(initial: int, target: float, trade: bool) -> None:
    prices = np.full((3, 1), 100.0)
    targets = np.array([[initial], [target], [np.nan]])
    portfolio, weights, decisions = execute_targets(
        prices, prices, targets, initial_cash=INITIAL
    )
    assert weights[1, 0] == initial
    if initial == 0:
        assert np.isnan(decisions[0, 0])
    assert bool(2 in portfolio.orders.records_arr["idx"]) == trade
    if trade:
        assert decisions[1, 0] == target
    else:
        assert np.isnan(decisions[1, 0])


def test_exit_below_band_after_price_drop() -> None:
    opens = np.array([[100.0], [100.0], [40.0], [30.0]])
    closes = np.array([[100.0], [40.0], [35.0], [25.0]])
    targets = np.array([[0.05], [np.nan], [0.0], [np.nan]])
    portfolio, weights, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL
    )
    assert 0 < weights[2, 0] < 0.05
    assert np.isnan(decisions[1, 0])
    assert decisions[2, 0] == 0
    orders = portfolio.orders.records_arr
    assert orders["idx"].tolist() == [1, 3]
    assert orders["size"].tolist() == [2.5, 2.5]
    assert portfolio.assets().to_numpy().ravel()[-1] == 0
    expected = INITIAL - 250 * 1.0005 * 1.001 + 75 * 0.9995 * 0.999
    assert portfolio.cash().to_numpy().ravel()[-1] == pytest.approx(
        expected, abs=CASH_TOL
    )


def test_gap_changes_quantity_but_cannot_reopen_band_decision() -> None:
    opens = np.array([[100.0], [100.0], [200.0], [120.0]])
    closes = np.array([[100.0], [100.0], [200.0], [130.0]])
    # Os custos elevam o peso efetivo acima de 50%, deixando o primeiro
    # desvio abaixo da banda mesmo com um aumento de 5 p.p. no alvo.
    targets = np.array([[0.5], [0.55], [0.55], [np.nan]])
    portfolio, weights, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL
    )
    # A compra inicial de 25 unidades deixa o caixa abaixo de 2.500.
    cash = Decimal(5000) - Decimal(2500) * Decimal("1.0005") * Decimal("1.001")
    for day, exposure in [(1, 2500), (2, 5000)]:
        weight = Decimal(exposure) / (cash + exposure)
        assert weights[day, 0] == pytest.approx(float(weight), abs=WEIGHT_TOL)
    # O primeiro gap ampliaria o desvio. O segundo o reduziria para < 5 p.p.
    assert np.isnan(decisions[1, 0])
    assert decisions[2, 0] == 0.55
    fills = portfolio.orders.records_arr
    assert fills["idx"].tolist() == [1, 3]
    assert fills["side"].tolist() == [0, 0]
    quantity = Decimal("0.55") * (cash + 3000) / 120 - 25
    assert fills["size"][1] == pytest.approx(float(quantity), abs=UNITS_TOL)
    assert fills["price"][1] == pytest.approx(120 * 1.0005, abs=CASH_TOL)


@pytest.mark.parametrize("delay", [1, 2])
@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5])
def test_dynamic_decisions_are_causal(
    market: tuple[Matrix, Matrix, Matrix], cut: int, delay: int
) -> None:
    opens, closes, targets = market
    original, weights, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL, delay=delay
    )
    # A abertura do corte já ocorreu. Seu fechamento e alvo ainda são futuros.
    opens[cut + 1 :] *= 2
    closes[cut:] *= 3
    targets[cut:] = np.where(targets[cut:] == 0, 1.0, 0.0)
    changed, new_weights, new_decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL, delay=delay
    )
    np.testing.assert_array_equal(weights[:cut], new_weights[:cut])
    np.testing.assert_array_equal(decisions[:cut], new_decisions[:cut])
    for previous, perturbed in (
        (original.cash(), changed.cash()),
        (original.assets(), changed.assets()),
    ):
        np.testing.assert_array_equal(
            previous.to_numpy()[: cut + 1], perturbed.to_numpy()[: cut + 1]
        )
    before = original.orders.records_arr
    after = changed.orders.records_arr
    for field in ("idx", "col", "side", "size", "price", "fees"):
        np.testing.assert_array_equal(
            before[field][before["idx"] <= cut], after[field][after["idx"] <= cut]
        )


@pytest.mark.parametrize("col", [0, 1])
def test_dynamic_sleeves_are_independent(
    market: tuple[Matrix, Matrix, Matrix], col: int
) -> None:
    opens, closes, targets = market
    together, weights, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL
    )
    alone, single_weights, single_decisions = execute_targets(
        opens[:, [col]], closes[:, [col]], targets[:, [col]], initial_cash=INITIAL
    )
    np.testing.assert_array_equal(weights[:, [col]], single_weights)
    np.testing.assert_array_equal(decisions[:, [col]], single_decisions)
    for both, single in (
        (together.cash(), alone.cash()),
        (together.assets(), alone.assets()),
        (together.value(), alone.value()),
    ):
        np.testing.assert_array_equal(
            both.to_numpy()[:, col], single.to_numpy().ravel()
        )


@pytest.mark.parametrize("invalid", [-0.01, 1.01, np.inf])
def test_rejects_short_or_leveraged_targets(invalid: float) -> None:
    prices = np.full((2, 1), 100.0)
    with pytest.raises(ValueError, match="Peso-alvo"):
        execute_targets(
            prices, prices, np.array([[invalid], [0.0]]), initial_cash=INITIAL
        )


def test_delay_two_keeps_original_band_and_pending_orders() -> None:
    opens = np.array([[90.0], [80.0], [100.0], [102.0], [200.0], [70.0], [90.0]])
    closes = np.array([[95.0], [75.0], [100.0], [105.0], [180.0], [80.0], [85.0]])
    targets = np.array([[0.50], [0.52], [0.54], [0.0], [0.0], [1.0], [0.0]])
    portfolio, weights, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL, delay=2
    )
    # Os dois primeiros sinais encontram caixa. O alvo de 52% seria barrado
    # se reavaliado após a primeira compra. O de 54% é barrado antes do gap.
    np.testing.assert_array_equal(
        decisions[:, 0], [0.50, 0.52, np.nan, 0.0, 0.0, 1.0, 0.0]
    )
    assert weights[1, 0] == 0
    assert 0.50 < weights[2, 0] < 0.52
    orders = portfolio.orders.records_arr
    assert orders["idx"].tolist() == [2, 3, 5]
    assert orders["side"].tolist() == [0, 0, 1]
    buy_factor = Decimal("1.0005") * Decimal("1.001")
    cash = Decimal(INITIAL) - 2500 * buy_factor
    second = (cash + 25 * 102) * Decimal("0.52") / 102 - 25
    cash -= second * 102 * buy_factor
    final = cash + (25 + second) * 70 * Decimal("0.9995") * Decimal("0.999")
    assert orders["size"][1] == pytest.approx(float(second), abs=UNITS_TOL, rel=REL_TOL)
    assert portfolio.cash().to_numpy().ravel()[-1] == pytest.approx(
        float(final), abs=CASH_TOL, rel=REL_TOL
    )
    assert portfolio.assets().to_numpy().ravel()[-1] == 0


def test_pending_entry_then_exit_while_still_flat() -> None:
    prices = np.full((5, 2), 100.0)
    targets = np.array([[1, 1], [0, 1], [0, 0], [np.nan, np.nan], [np.nan, np.nan]])
    portfolio, _, decisions = execute_targets(
        prices, prices, targets, initial_cash=INITIAL, delay=2
    )
    np.testing.assert_array_equal(decisions[1], [0, 1])
    orders = portfolio.orders.records_arr
    assert orders["idx"][orders["col"] == 0].tolist() == [2, 3]
    assert orders["idx"][orders["col"] == 1].tolist() == [2, 4]
    assert np.all(portfolio.assets().to_numpy()[-1] == 0)


@pytest.mark.parametrize("stress", [False, True])
def test_final_liquidation_is_separate_and_charges_only_open_sleeves(
    stress: bool,
) -> None:
    opens = np.array([[90.0, 50.0], [100.0, 60.0], [130.0, 70.0]])
    closes = np.array([[95.0, 52.0], [120.0, 62.0], [150.0, 73.0]])
    targets = np.array([[0.5, np.nan], [np.nan, np.nan], [1.0, 1.0]])
    portfolio, _, _ = execute_targets(
        opens, closes, targets, initial_cash=INITIAL, stress=stress
    )
    before = portfolio.value().to_numpy().copy()
    liquidated = final_liquidation_value(portfolio, stress=stress)
    fee = Decimal("0.002") if stress else Decimal("0.001")
    slip = Decimal("0.001") if stress else Decimal("0.0005")
    cash = Decimal(INITIAL) - 25 * 100 * (1 + slip) * (1 + fee)
    sale = 25 * 150 * (1 - slip)
    expected = cash + sale - sale * fee
    assert before[-1, 0] == pytest.approx(float(cash + 3750), abs=CASH_TOL, rel=REL_TOL)
    assert liquidated[0] == pytest.approx(float(expected), abs=CASH_TOL, rel=REL_TOL)
    assert liquidated[1] == INITIAL
    np.testing.assert_array_equal(portfolio.value().to_numpy(), before)
    np.testing.assert_array_equal(portfolio.assets().to_numpy()[-1], [25, 0])
    assert len(portfolio.orders.records_arr) == 1


@pytest.mark.parametrize("residual", ["0.0000025", "0.0000100"])
def test_cash_cancellation_only_within_engine_tolerance(residual: str) -> None:
    prices = np.full((2, 1), 100.0)
    budget = Decimal(INITIAL)
    cost_factor = Decimal("1.0005") * Decimal("1.001")
    target = float((budget - Decimal(residual)) / (budget * cost_factor))
    portfolio, _, _ = execute_targets(
        prices, prices, np.array([[target], [np.nan]]), initial_cash=INITIAL
    )
    spent = Decimal(str(target)) * budget * cost_factor
    remainder = float(budget - spent)
    cash = portfolio.cash().to_numpy().ravel()[-1]
    assert cash >= 0
    limit = max(VBT_CANCEL_ABS, VBT_CANCEL_REL * INITIAL)
    if remainder <= limit:
        assert cash == 0
        assert abs(cash - remainder) <= limit
    else:
        assert cash == pytest.approx(remainder, abs=CASH_TOL, rel=REL_TOL)
    fill = portfolio.orders.records_arr[0]
    assert fill["size"] * fill["price"] + fill["fees"] == pytest.approx(
        float(spent), abs=CASH_TOL, rel=REL_TOL
    )


@pytest.mark.parametrize("delay", [True, 0, -1, 3, 1.5])
def test_rejects_invalid_delay(delay: int) -> None:
    prices = np.full((2, 1), 100.0)
    with pytest.raises(ValueError, match="delay"):
        execute_targets(prices, prices, prices * 0, initial_cash=INITIAL, delay=delay)


@pytest.mark.parametrize("cash", [0, -1, np.inf, np.nan, True, 1e-13])
def test_rejects_invalid_initial_cash(cash: float) -> None:
    prices = np.full((2, 1), 100.0)
    with pytest.raises(ValueError, match="Caixa inicial"):
        execute_targets(prices, prices, prices * 0, initial_cash=cash)


@pytest.mark.parametrize("price", [np.nan, np.inf, -np.inf, -1, 0])
def test_rejects_invalid_prices(price: float) -> None:
    valid = np.full((2, 1), 100.0)
    invalid = np.array([[100.0], [price]])
    for opens, closes in ((invalid, valid), (valid, invalid)):
        with pytest.raises(ValueError, match="Preços"):
            execute_targets(opens, closes, valid * 0, initial_cash=INITIAL)


def test_rejects_invalid_matrix() -> None:
    prices = np.full((2, 1), 100.0)
    for invalid in (prices[:0], prices.ravel(), prices.astype(str)):
        with pytest.raises(ValueError, match="matriz"):
            execute_targets(invalid, prices, prices * 0, initial_cash=INITIAL)


@pytest.mark.parametrize("stress", [np.nan, 1, "false"])
def test_rejects_invalid_cost_mode(stress: bool) -> None:
    prices = np.full((2, 1), 100.0)
    with pytest.raises(TypeError, match="stress"):
        execute_targets(prices, prices, prices * 0, initial_cash=INITIAL, stress=stress)


def _decimal_reconcile_long_run(
    portfolio: vbt.Portfolio,
    opens: Matrix,
    closes: Matrix,
    decisions: Matrix,
    effective: Matrix,
    *,
    delay: int,
    stress: bool,
) -> None:
    cash = portfolio.cash().to_numpy()
    units = portfolio.assets().to_numpy()
    equity = portfolio.value().to_numpy()
    orders = portfolio.orders.records_arr

    assert np.all(cash >= 0)
    assert np.all(units >= 0)
    assert np.all(units * closes <= equity + CASH_TOL)

    multiplier = 2 if stress else 1
    fee_rate = Decimal(10 * multiplier) / Decimal(10_000)
    friction = Decimal(5 * multiplier) / Decimal(10_000)
    n_days, n_cols = opens.shape

    # Tolerâncias compostas para 200 barras em float64 vs Decimal exato.
    long_cash_tol = 1e-6
    long_units_tol = 1e-9
    long_rel_tol = 1e-9

    for col in range(n_cols):
        balance = Decimal(INITIAL)
        position = Decimal(0)
        fills = orders[orders["col"] == col]
        fill_cursor = 0
        accumulated_fees = Decimal(0)

        for day in range(n_days):
            signal_day = day - delay
            if signal_day >= 0 and not np.isnan(decisions[signal_day, col]):
                opening = Decimal(str(opens[day, col]))
                weight = Decimal(str(decisions[signal_day, col]))
                target = weight * (position + balance / opening)
                if target != position:
                    buying = target > position
                    price = opening * (1 + friction if buying else 1 - friction)
                    quantity = abs(target - position)
                    if buying:
                        quantity = min(quantity, balance / (price * (1 + fee_rate)))
                    if quantity > 0:
                        notional = quantity * price
                        fee = notional * fee_rate
                        accumulated_fees += fee
                        balance += (-notional if buying else notional) - fee
                        if balance < 0 and abs(balance) <= Decimal("1e-12"):
                            balance = Decimal(0)
                        position += quantity if buying else -quantity

                        assert fill_cursor < len(fills)
                        fill = fills[fill_cursor]
                        fill_cursor += 1
                        assert int(fill["idx"]) == day
                        assert int(fill["side"]) == (0 if buying else 1)
                        assert fill["size"] == pytest.approx(
                            float(quantity), abs=long_units_tol, rel=long_rel_tol
                        )
                        assert fill["price"] == pytest.approx(
                            float(price), abs=long_cash_tol, rel=long_rel_tol
                        )
                        assert fill["fees"] == pytest.approx(
                            float(fee), abs=long_cash_tol, rel=long_rel_tol
                        )

            marked = balance + position * Decimal(str(closes[day, col]))
            assert cash[day, col] == pytest.approx(
                float(balance), abs=long_cash_tol, rel=long_rel_tol
            )
            assert units[day, col] == pytest.approx(
                float(position), abs=long_units_tol, rel=long_rel_tol
            )
            assert equity[day, col] == pytest.approx(
                float(marked), abs=long_cash_tol, rel=long_rel_tol
            )
            weight_close = (marked - balance) / marked
            assert effective[day, col] == pytest.approx(
                float(weight_close), abs=WEIGHT_TOL, rel=long_rel_tol
            )

        assert fill_cursor == len(fills)
        assert float(fills["fees"].sum()) == pytest.approx(
            float(accumulated_fees), abs=long_cash_tol, rel=long_rel_tol
        )


@pytest.mark.parametrize("stress", [False, True], ids=["base", "stress"])
@pytest.mark.parametrize("delay", [1, 2], ids=["delay1", "delay2"])
def test_long_scripted_adversarial_reconciliation(stress: bool, delay: int) -> None:
    rng = np.random.default_rng(20261213)
    n_days, n_cols = 200, 2

    opens = np.empty((n_days, n_cols), dtype=float)
    closes = np.empty((n_days, n_cols), dtype=float)
    price = np.array([100.0, 50.0], dtype=float)
    for day in range(n_days):
        gap = rng.choice([-0.15, 0.0, 0.15], size=n_cols, p=[0.05, 0.90, 0.05])
        intraday = rng.normal(0.0, 0.03, size=n_cols)
        opens[day] = np.round(np.maximum(price * (1.0 + gap), 1.0), 4)
        closes[day] = np.round(np.maximum(opens[day] * (1.0 + intraday), 1.0), 4)
        price = closes[day]

    # Sinais adversariais: NaN, saída total (0.0), alocação cheia (1.0)
    # e alvos contínuos para exercitar a banda de 5 p.p. em sequência.
    palette = np.array([np.nan, 0.0, 0.04, 0.05, 0.50, 0.54, 0.55, 0.95, 1.0])
    targets = rng.choice(palette, size=(n_days, n_cols))

    portfolio, effective, decisions = execute_targets(
        opens, closes, targets, initial_cash=INITIAL, delay=delay, stress=stress
    )
    _decimal_reconcile_long_run(
        portfolio, opens, closes, decisions, effective, delay=delay, stress=stress
    )



@pytest.mark.parametrize("last_close", [1e-300, 1e308])
def test_fails_before_dividing_by_unusable_equity(last_close: float) -> None:
    opens = np.full((2, 1), 100.0)
    closes = np.array([[100.0], [last_close]])
    with pytest.raises(ValueError, match="Patrimônio"):
        execute_targets(opens, closes, np.array([[1.0], [0.0]]), initial_cash=INITIAL)


