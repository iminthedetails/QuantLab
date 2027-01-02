"""Métricas de um bloco diário já líquido de custos. Frações, dias e USDT.

None representa NA. O desvio padrão é amostral.
As séries devem cobrir os mesmos dias UTC, na mesma ordem, sem aquecimento.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import expm1, isfinite, log, sqrt
from typing import NamedTuple

import numpy as np
import vectorbt as vbt
from numpy.typing import ArrayLike, NDArray

from quantlab.baselines import diagnostic_exposure
from quantlab.execution import Matrix
from quantlab.synthetic import exposure_episodes

_WEIGHT_TOL = 1e-12
_BPS_SCALE = 10_000.0


class Performance(NamedTuple):
    total_return: float
    cagr: float | None
    sharpe: float | None
    sortino: float | None
    calmar: float | None
    max_drawdown: float
    longest_underwater_days: int


def daily_returns(equity: Matrix) -> Matrix:
    """Inclui o caixa anterior ao primeiro dia no índice zero do patrimônio."""
    if equity.ndim != 1 or len(equity) < 2 or not np.isfinite(equity).all():
        raise ValueError("Patrimônio diário incompleto")
    if (equity <= 0).any():
        raise ValueError("Patrimônio deve ser positivo")
    return np.asarray(np.diff(equity) / equity[:-1], dtype=float)


def daily_volatility(returns: Matrix) -> float | None:
    if returns.ndim != 1 or not np.isfinite(returns).all():
        raise ValueError("Retornos diários inválidos")
    if len(returns) <= 1:
        return None
    if np.ptp(returns) == 0:
        return 0.0
    return float(np.std(returns, ddof=1))


def daily_sharpe(returns: Matrix) -> float | None:
    volatility = daily_volatility(returns)
    if not volatility:
        return None
    return float(np.mean(returns)) / volatility


def performance(equity: Matrix) -> Performance:
    """MDD como perda positiva. Conta fechamentos abaixo do pico até o fim."""
    returns = daily_returns(equity)
    growth = float(equity[-1]) / float(equity[0])
    try:
        cagr = expm1(log(growth) * 365 / len(returns))
    except OverflowError:
        cagr = None
    daily = daily_sharpe(returns)
    downside = sqrt(float(np.mean(np.minimum(returns, 0.0) ** 2)))
    drawdowns = 1 - equity / np.maximum.accumulate(equity)
    mdd = float(drawdowns.max())
    longest = current = 0
    for drawdown in drawdowns:
        current = current + 1 if drawdown > 0 else 0
        longest = max(longest, current)
    return Performance(
        growth - 1,
        cagr,
        None if daily is None else daily * sqrt(365),
        float(returns.mean()) * sqrt(365) / downside if downside else None,
        cagr / mdd if mdd and cagr is not None else None,
        mdd,
        longest,
    )


class Episode(NamedTuple):
    sleeve: int
    entry: int
    exit_day: int | None
    net_profit: float


class Operations(NamedTuple):
    annual_turnover: float
    fills: int
    fills_per_day: float
    mean_close_exposure: float
    fees: float
    slippage: float
    closed: list[Episode]
    still_open: list[Episode]

    @property
    def total_costs(self) -> float:
        return self.fees + self.slippage


def profit_concentration(episodes: list[Episode]) -> float | None:
    """Maior lucro dividido pelo total dos lucros do grupo informado."""
    profits = [episode.net_profit for episode in episodes]
    if not all(isfinite(profit) for profit in profits):
        raise ValueError("Lucros não finitos")
    positive = [profit for profit in profits if profit > 0]
    return max(positive) / sum(positive) if positive else None


def operations(
    portfolio: vbt.Portfolio, opens: Matrix, *, start: int, sleeve: int | None = None
) -> Operations:
    """Mede execuções desde a primeira abertura elegível, com início em caixa.

    Índices de episódios relativos ao bloco. Para caixa compartilhado a base
    de turnover é a carteira. O P&L usa fluxos individuais, incluindo taxas
    e preços executados. Uma posição aberta recebe a marcação final.
    """
    prices = np.asarray(portfolio.close, dtype=float)
    positions = np.asarray(portfolio.assets(), dtype=float)
    if opens.shape != prices.shape or opens.ndim != 2 or not 0 <= start < len(opens):
        raise ValueError("Aberturas ou início incompatíveis com a carteira")
    if not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("Aberturas inválidas")
    if sleeve is not None and (
        portfolio.cash_sharing or not 0 <= sleeve < opens.shape[1]
    ):
        raise ValueError("Sleeve exige caixa independente")
    records = portfolio.orders.records_arr
    if (records["idx"] < start).any():
        raise ValueError("Operação anterior ao início em caixa")
    values = np.asarray(portfolio.value(), dtype=float).reshape(len(opens), -1)
    initial = np.asarray(portfolio.init_cash, dtype=float).reshape(-1)
    if sleeve is None:
        equity = values.sum(axis=1)
        capital = float(initial.sum())
        columns = list(range(opens.shape[1]))
    else:
        equity = values[:, sleeve]
        capital = float(initial[sleeve])
        columns = [sleeve]
        records = records[records["col"] == sleeve]
    equity = equity[start:]
    if not np.isfinite(equity).all() or (equity <= 0).any() or capital <= 0:
        raise ValueError("Patrimônio inválido")
    prior = np.r_[capital, equity[:-1]]
    flows = np.zeros_like(prices)
    turnover = fees = slippage = 0.0
    for fill in records:
        day, col = int(fill["idx"]), int(fill["col"])
        quantity, price, fee = (
            float(fill["size"]),
            float(fill["price"]),
            float(fill["fees"]),
        )
        direction = 1 if fill["side"] == 0 else -1
        notional = quantity * price
        turnover += notional / float(prior[day - start])
        fees += fee
        slippage += direction * quantity * float(price - opens[day, col])
        flows[day, col] += -direction * notional - fee
    invested = positions * prices
    exposure = invested[start:, columns].sum(axis=1) / equity
    closed: list[Episode] = []
    still_open: list[Episode] = []
    groups = exposure_episodes(positions[start:, columns])
    for col, episodes in zip(columns, groups, strict=True):
        for entry, exit_day in episodes:
            stop = len(prices) if exit_day is None else start + exit_day + 1
            profit = float(flows[start + entry : stop, col].sum())
            if exit_day is None:
                profit += float(invested[-1, col])
                still_open.append(Episode(col, entry, None, profit))
            else:
                closed.append(Episode(col, entry, exit_day, profit))
    days = len(equity)
    return Operations(
        turnover * 365 / days,
        len(records),
        len(records) / days,
        float(exposure.mean()),
        fees,
        slippage,
        closed,
        still_open,
    )


class Comparison(NamedTuple):
    candidate: Performance
    benchmark: Performance
    sharpe_difference: float | None


def compare(candidate: Matrix, benchmark: Matrix) -> Comparison:
    """Patrimônios líquidos alinhados, ambos com o capital inicial."""
    if candidate.shape != benchmark.shape:
        raise ValueError("Períodos incompatíveis")
    left = performance(candidate)
    right = performance(benchmark)
    difference = None
    if left.sharpe is not None and right.sharpe is not None:
        difference = left.sharpe - right.sharpe
    return Comparison(left, right, difference)


class VolatilityMatch(NamedTuple):
    target: float | None
    capped: bool | None
    realized_exposure: float
    annual_volatility_gap: float | None


def volatility_match(
    candidate: Matrix, basket: Matrix, scaled: Matrix, *, realized_exposure: float
) -> VolatilityMatch:
    """Diagnóstico ex-post em retornos alinhados. Resíduo = candidata − cesto escalado."""
    if candidate.shape != basket.shape or candidate.shape != scaled.shape:
        raise ValueError("Períodos incompatíveis")
    if not 0 <= realized_exposure <= 1:
        raise ValueError("Exposição realizada inválida")
    left = daily_volatility(candidate)
    base = daily_volatility(basket)
    actual = daily_volatility(scaled)
    if left is None or not base or actual is None:
        return VolatilityMatch(None, None, realized_exposure, None)
    return VolatilityMatch(
        diagnostic_exposure(left, base),
        left > base,
        realized_exposure,
        (left - actual) * sqrt(365),
    )


@dataclass(frozen=True, slots=True)
class NormalizedShiftResult:
    """Degradação logarítmica de riqueza por unidade de turnover (SSRN 7654039)."""

    shift_bps_per_turnover: float
    signed_shift_bps_per_turnover: float
    total_turnover: float
    rebalance_count: int
    wealth_unshifted: float
    wealth_shifted: float
    flag_audit: bool


def normalized_shift_bps(
    wealth_unshifted: float,
    wealth_shifted: float,
    weights: Sequence[float] | NDArray[np.float64],
    *,
    threshold_bps: float = 100.0,
) -> NormalizedShiftResult:
    """Normaliza a razão de patrimônio entre execuções pelo turnover total em pesos.

    Em estratégias binárias {0, 1} (H1), total_turnover coincide com o número de flips.
    Em estratégias contínuas (H2), soma |w_u - w_{u-1}| ao longo da série.
    """
    if (
        isinstance(wealth_unshifted, bool)
        or isinstance(wealth_shifted, bool)
        or not isinstance(wealth_unshifted, (int, float, np.integer, np.floating))
        or not isinstance(wealth_shifted, (int, float, np.integer, np.floating))
        or not isfinite(wealth_unshifted)
        or not isfinite(wealth_shifted)
        or wealth_unshifted <= 0.0
        or wealth_shifted <= 0.0
    ):
        raise ValueError(
            "wealth_unshifted e wealth_shifted devem ser finitos e estritamente positivos"
        )
    if (
        isinstance(threshold_bps, bool)
        or not isinstance(threshold_bps, (int, float, np.integer, np.floating))
        or not isfinite(threshold_bps)
        or threshold_bps < 0.0
    ):
        raise ValueError("threshold_bps deve ser finito e >= 0")

    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError("weights deve ser uma sequência ou vetor 1D finito")

    unshifted = float(wealth_unshifted)
    shifted = float(wealth_shifted)
    deltas = np.abs(np.diff(w))
    total_turnover = float(np.sum(deltas))
    rebalance_count = int(np.sum(deltas > _WEIGHT_TOL))

    if total_turnover <= _WEIGHT_TOL:
        return NormalizedShiftResult(
            shift_bps_per_turnover=0.0,
            signed_shift_bps_per_turnover=0.0,
            total_turnover=total_turnover,
            rebalance_count=rebalance_count,
            wealth_unshifted=unshifted,
            wealth_shifted=shifted,
            flag_audit=False,
        )

    signed = (log(unshifted / shifted) / total_turnover) * _BPS_SCALE
    unsigned = abs(signed)
    return NormalizedShiftResult(
        shift_bps_per_turnover=unsigned,
        signed_shift_bps_per_turnover=signed,
        total_turnover=total_turnover,
        rebalance_count=rebalance_count,
        wealth_unshifted=unshifted,
        wealth_shifted=shifted,
        flag_audit=bool(unsigned > float(threshold_bps)),
    )


@dataclass(frozen=True, slots=True)
class TriggerAsymmetryResult:
    """Assimetria do retorno intrabarra nos dias de aumento e redução de peso."""

    entry_mean_bps: float
    exit_mean_bps: float
    unconditional_mean_bps: float
    entry_count: int
    exit_count: int
    entry_to_unconditional_ratio: float | None


def trigger_day_asymmetry(
    weights: ArrayLike,
    open_prices: ArrayLike,
    close_prices: ArrayLike,
    *,
    warmup_bars: int = 0,
) -> TriggerAsymmetryResult:
    """Mede o retorno intrabarra médio (em bps) em barras de entrada vs. saída."""
    w = np.asarray(weights, dtype=np.float64)
    opens = np.asarray(open_prices, dtype=np.float64)
    closes = np.asarray(close_prices, dtype=np.float64)
    if w.ndim != 1 or opens.ndim != 1 or closes.ndim != 1:
        raise ValueError("weights, open_prices e close_prices devem ser vetores 1D")
    if not (len(w) == len(opens) == len(closes)):
        raise ValueError(
            "weights, open_prices e close_prices devem ter o mesmo comprimento"
        )
    if not np.isfinite(opens).all() or (opens <= 0.0).any():
        raise ValueError("open_prices devem ser finitos e estritamente positivos")
    if (
        isinstance(warmup_bars, bool)
        or not isinstance(warmup_bars, int)
        or warmup_bars < 0
    ):
        raise ValueError("warmup_bars deve ser inteiro >= 0")

    start = max(1, warmup_bars)
    if start >= len(w):
        return TriggerAsymmetryResult(
            entry_mean_bps=0.0,
            exit_mean_bps=0.0,
            unconditional_mean_bps=0.0,
            entry_count=0,
            exit_count=0,
            entry_to_unconditional_ratio=None,
        )

    iota = closes / opens - 1.0
    w_cur = w[start:]
    w_prev = w[start - 1 : -1]
    iota_sub = iota[start:]
    valid_mask = np.isfinite(w_cur) & np.isfinite(w_prev) & np.isfinite(iota_sub)
    if not valid_mask.any():
        return TriggerAsymmetryResult(
            entry_mean_bps=0.0,
            exit_mean_bps=0.0,
            unconditional_mean_bps=0.0,
            entry_count=0,
            exit_count=0,
            entry_to_unconditional_ratio=None,
        )

    delta_w = w_cur[valid_mask] - w_prev[valid_mask]
    iota_bps = iota_sub[valid_mask] * _BPS_SCALE
    unconditional_mean_bps = float(np.mean(iota_bps))

    entry_mask = delta_w > _WEIGHT_TOL
    exit_mask = delta_w < -_WEIGHT_TOL
    entry_count = int(np.sum(entry_mask))
    exit_count = int(np.sum(exit_mask))

    entry_mean_bps = float(np.mean(iota_bps[entry_mask])) if entry_count > 0 else 0.0
    exit_mean_bps = float(np.mean(iota_bps[exit_mask])) if exit_count > 0 else 0.0

    ratio: float | None = None
    if entry_count > 0 and abs(unconditional_mean_bps) >= _WEIGHT_TOL:
        ratio = entry_mean_bps / unconditional_mean_bps

    return TriggerAsymmetryResult(
        entry_mean_bps=entry_mean_bps,
        exit_mean_bps=exit_mean_bps,
        unconditional_mean_bps=unconditional_mean_bps,
        entry_count=entry_count,
        exit_count=exit_count,
        entry_to_unconditional_ratio=ratio,
    )
