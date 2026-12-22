"""Execução diária de pesos-alvo em sleeves independentes.

Preços e quantidades fracionários em float64, sem arredondamento por lote.
A banda compara as representações decimais dos pesos sem arredondar o desvio
nem aplicar tolerância. A valoração para dimensionamento precede os custos.

O VectorBT 1.2.2 usa tolerâncias absoluta 1e-12 e relativa 1e-9 para
cancelamento de saldos. Contra zero, só vale a absoluta. Valores de patrimônio
nesse intervalo não permitem dimensionamento. Caixa e posição negativos são
erros, sem truncamento nem substituição de valores não finitos.
"""

from decimal import Decimal
from math import isfinite

import numpy as np
import vectorbt as vbt
from numpy.typing import NDArray
from vectorbt.portfolio.enums import (
    Direction,
    NoOrder,
    Order,
    OrderContext,
    SegmentContext,
    SizeType,
)

Matrix = NDArray[np.float64]
BAND = Decimal("0.05")
ZERO_TOL = 1e-12


def _cost_rates(stress: bool, *, cost_free: bool = False) -> tuple[float, float]:
    if not isinstance(stress, bool):
        raise TypeError("stress deve ser booleano")
    if cost_free:
        return (0.0, 0.0)
    return (0.002, 0.001) if stress else (0.001, 0.0005)


def _equity(cash: float, position: float, price: float) -> float:
    if not isfinite(cash) or not isfinite(position) or cash < 0 or position < 0:
        raise ValueError("Caixa ou posição inválidos")
    value = cash + position * price
    if not isfinite(value) or value <= ZERO_TOL:
        raise ValueError("Patrimônio não finito ou numericamente nulo")
    return value


def final_liquidation_value(
    portfolio: vbt.Portfolio, *, stress: bool, cost_free: bool = False
) -> Matrix:
    """Caixa por sleeve após venda hipotética no último fechamento.

    Use o mesmo cenário de custos da execução. A venda aplica slippage adverso e
    taxa sobre o valor vendido. Não altera a carteira nem executa alvos pendentes.
    """
    fee, slippage = _cost_rates(stress, cost_free=cost_free)
    cash = np.asarray(portfolio.cash(), dtype=float)[-1].reshape(-1)
    units = np.asarray(portfolio.assets(), dtype=float)[-1].reshape(-1)
    prices = np.asarray(portfolio.close, dtype=float)[-1].reshape(-1)
    result = np.empty(len(cash), dtype=float)
    for col in range(len(cash)):
        price = float(prices[col])
        if not isfinite(price) or price <= 0:
            raise ValueError("Fechamento final inválido")
        balance, quantity = float(cash[col]), float(units[col])
        _equity(balance, quantity, price)
        proceeds = quantity * (price * (1 - slippage))
        result[col] = balance + (proceeds - proceeds * fee)
        if not isfinite(result[col]) or result[col] <= ZERO_TOL:
            raise ValueError("Patrimônio inválido após liquidação")
    return result


def execute_targets(
    opens: Matrix,
    closes: Matrix,
    targets: Matrix,
    *,
    initial_cash: float,
    stress: bool = False,
    cost_free: bool = False,
    delay: int = 1,
    apply_band: bool = True,
) -> tuple[vbt.Portfolio, Matrix, Matrix]:
    """Retorna carteira, pesos efetivos e alvos aprovados por fechamento.

    Linhas são dias UTC, colunas são sleeves com o mesmo caixa inicial individual.
    NaN indica ausência de instrução. Saídas, inclusive por sinal inválido, devem
    ser informadas como zero.

    Cada fechamento t avalia a banda sobre o saldo efetivo, sem antecipar
    ordens pendentes. O alvo aprovado vence na abertura t+delay (1 ou 2),
    em ordem cronológica, sem cancelamento nem nova avaliação da banda.
    Só a quantidade é calculada na abertura. Uma saída após compra pendente
    também entra na fila. Alvos já satisfeitos não geram operação. Decisões
    além da última abertura ficam registradas, sem execução.
    H1 fornece apenas mudanças de direção e desativa a banda, inclusive
    quando uma saída anterior ainda aguarda execução.
    """
    if isinstance(delay, bool) or not isinstance(delay, int) or delay not in (1, 2):
        raise ValueError("delay deve ser 1 ou 2")
    fee, slippage = _cost_rates(stress, cost_free=cost_free)
    for matrix in (opens, closes, targets):
        if not isinstance(matrix, np.ndarray) or matrix.dtype.kind not in "iuf":
            raise ValueError("Esperadas matrizes numéricas reais")
    if (
        opens.ndim != 2
        or not opens.size
        or opens.shape != closes.shape
        or opens.shape != targets.shape
    ):
        raise ValueError("Aberturas, fechamentos e alvos exigem a mesma matriz diária")
    if (
        isinstance(initial_cash, bool)
        or not isinstance(initial_cash, (int, float, np.integer, np.floating))
        or not isfinite(initial_cash)
        or initial_cash <= ZERO_TOL
    ):
        raise ValueError("Caixa inicial inválido ou numericamente nulo")
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    targets = np.asarray(targets, dtype=float)
    for prices in (opens, closes):
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Preços devem ser finitos e positivos")
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError("Peso-alvo fora de [0, 1]")

    if (opens <= ZERO_TOL).any():
        raise ValueError("Abertura numericamente nula para o VectorBT")
    effective = np.empty(opens.shape, dtype=float)
    decisions = np.full(opens.shape, np.nan)

    def mark_open(context: SegmentContext) -> tuple[()]:
        col = context.from_col
        _equity(
            float(context.last_cash[col]),
            float(context.last_position[col]),
            float(opens[context.i, col]),
        )
        context.last_val_price[col] = opens[context.i, col]
        return ()

    def place_order(context: OrderContext) -> Order:
        day, col = context.i, context.col
        if day < delay:
            return NoOrder
        target = decisions[day - delay, col]
        if np.isnan(target):
            return NoOrder
        if (target == 0 and context.position_now == 0) or (
            target == 1 and context.cash_now == 0
        ):
            return NoOrder
        return Order(
            size=float(target),
            price=float(opens[day, col]),
            size_type=SizeType.TargetPercent,
            direction=Direction.LongOnly,
            fees=fee,
            slippage=slippage,
            allow_partial=True,
            raise_reject=True,
        )

    def decide_at_close(context: SegmentContext) -> None:
        day, col = context.i, context.from_col
        cash = float(context.last_cash[col])
        position = float(context.last_position[col])
        price = float(closes[day, col])
        value = _equity(cash, position, price)
        weight = position * price / value
        effective[day, col] = weight
        target = targets[day, col]
        if np.isnan(target):
            return
        pending_buy = delay == 2 and day > 0 and decisions[day - 1, col] > 0
        if target == 0 and position == 0 and not pending_buy:
            return
        if (
            not apply_band
            or target == 0
            or abs(Decimal(str(target)) - Decimal(str(weight))) >= BAND
        ):
            decisions[day, col] = target

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            portfolio = vbt.Portfolio.from_order_func(
                closes,
                place_order,
                # Inteiros 0 e 1 têm significado especial em InitCashMode.
                init_cash=float(initial_cash),
                cash_sharing=False,
                group_by=False,
                pre_segment_func_nb=mark_open,
                post_segment_func_nb=decide_at_close,
                use_numba=False,
                freq="1D",
            )
    except FloatingPointError as error:
        raise ValueError("Patrimônio ou operação numérica inválida") from error
    return portfolio, effective, decisions
