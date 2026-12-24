"""Métricas de um bloco diário já líquido de custos. Frações, dias e USDT.

None representa NA. O desvio padrão é amostral.
As séries devem cobrir os mesmos dias UTC, na mesma ordem, sem aquecimento.
"""

from math import expm1, isfinite, log, sqrt
from typing import NamedTuple

import numpy as np
import vectorbt as vbt

from quantlab.baselines import diagnostic_exposure
from quantlab.execution import Matrix
from quantlab.synthetic import exposure_episodes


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
