"""Referências passivas do EXP-001 por ativo ou para o cesto BTC/ETH."""

from datetime import date, timedelta
from math import isfinite

import numpy as np
import vectorbt as vbt
from vectorbt.portfolio.enums import (
    Direction,
    NoOrder,
    Order,
    OrderContext,
    SegmentContext,
    SizeType,
)

from quantlab.execution import Matrix, _cost_rates
from quantlab.synthetic import WARMUP_DAYS

PASSIVE_WEIGHTS = (0.25, 0.50, 0.75)


def comparable_exposure(val_mean_weight: float) -> float:
    """Recebe exclusivamente a exposição média observada no VAL."""
    if not 0 <= val_mean_weight <= 1:
        raise ValueError("Exposição VAL inválida")
    return min(PASSIVE_WEIGHTS, key=lambda weight: abs(weight - val_mean_weight))


def diagnostic_exposure(candidate_vol: float, basket_vol: float) -> float | None:
    """Razão ex-post do HR, sem uso na seleção ou nas decisões das candidatas.

    None indica razão indefinida. Acima de 1, o teto impede equiparação.
    """
    if not isfinite(candidate_vol) or not isfinite(basket_vol):
        return None
    if candidate_vol < 0 or basket_vol <= 0:
        return None
    return min(1.0, candidate_vol / basket_vol)


def execute_baseline(
    opens: Matrix,
    closes: Matrix,
    first_day: date,
    baseline: str,
    *,
    exposure: float | None = None,
    capital: float = 10_000,
    delay: int = 1,
    stress: bool = False,
    cost_free: bool = False,
) -> vbt.Portfolio:
    """first_day é a primeira abertura UTC após 161 linhas de aquecimento.

    Uma coluna representa o próprio ativo. Duas representam o cesto 50/50.
    cash mantém USDT, hold compra uma vez, quarterly restaura pesos iguais
    na primeira abertura de cada trimestre civil. passive usa os três pesos
    fixos e diagnostic recebe a exposição ex-post. Ambos seguem o calendário
    trimestral. O atraso adicional desloca toda ordem em uma abertura.
    """
    if baseline == "cash":
        weight = 0.0
    elif baseline in ("hold", "quarterly"):
        weight = 1.0
    elif baseline == "passive" and exposure is not None and exposure in PASSIVE_WEIGHTS:
        weight = float(exposure)
    elif baseline == "diagnostic" and exposure is not None and 0 <= exposure <= 1:
        weight = exposure
    else:
        raise ValueError("Baseline ou exposição inválida")
    if exposure is not None and baseline not in ("passive", "diagnostic"):
        raise ValueError("Exposição inesperada")
    if (
        opens.ndim != 2
        or opens.shape != closes.shape
        or opens.shape[1] not in (1, 2)
        or not len(opens)
        or not np.isfinite(opens).all()
        or not np.isfinite(closes).all()
        or (opens <= 0).any()
        or (closes <= 0).any()
    ):
        raise ValueError("Preços inválidos")
    if not isfinite(capital) or capital <= 0:
        raise ValueError("Capital inválido")
    if isinstance(delay, bool) or not isinstance(delay, int) or delay not in (1, 2):
        raise ValueError("Atraso inválido")
    fee, slip = _cost_rates(stress, cost_free=cost_free)
    buy, sell = (1 + slip) * (1 + fee), (1 - slip) * (1 - fee)
    first = WARMUP_DAYS + delay - 1
    count = opens.shape[1]

    def prepare(context: SegmentContext) -> tuple[float]:
        day = context.i
        if day < first or weight == 0:
            return (0.0,)
        scheduled = first_day + timedelta(days=day - first)
        if day != first and (
            baseline == "hold"
            or scheduled.day != 1
            or scheduled.month not in (1, 4, 7, 10)
        ):
            return (0.0,)
        prices = opens[day]
        context.last_val_price[:] = prices
        invested = context.last_position * prices
        cash = float(context.last_cash[0])
        total = float(invested.sum())
        # Limite financiável por ativo. Se o maior peso precisar vender,
        # sua receita líquida financia a outra compra antes da nova alocação.
        limit = (total + cash / buy) / count
        if count == 2:
            assert context.call_seq_now is not None
            context.call_seq_now[:] = np.argsort(-invested)
            high, low = float(invested.max()), float(invested.min())
            if high > limit:
                limit = (cash + high * sell + low * buy) / (buy + sell)
        return (min(weight * (cash + total) / count, limit),)

    def place(context: OrderContext, amount: float) -> Order:
        if amount == 0:
            return NoOrder
        current = context.position_now * opens[context.i, context.col]
        if abs(current - amount) <= 4 * np.finfo(float).eps * amount:
            return NoOrder
        return Order(
            size=amount,
            size_type=SizeType.TargetValue,
            direction=Direction.LongOnly,
            price=float(opens[context.i, context.col]),
            fees=fee,
            slippage=slip,
            raise_reject=True,
        )

    return vbt.Portfolio.from_order_func(
        closes,
        place,
        init_cash=float(capital),
        cash_sharing=True,
        group_by=True,
        pre_segment_func_nb=prepare,
        use_numba=False,
        freq="1D",
    )
