"""Grade congelada do EXP-001. Cada chamada corresponde a um bloco em caixa."""

from math import sqrt
from typing import NamedTuple

import numpy as np
import vectorbt as vbt

from quantlab.execution import Matrix, execute_targets
from quantlab.synthetic import WARMUP_DAYS


class Configuration(NamedTuple):
    lookback: int
    volatility_target: float | None = None  # None identifica H1.


GRID = tuple(
    Configuration(days, target)
    for family in ((None,), (0.20, 0.40))
    for days in (30, 50, 75, 110, 160)
    for target in family
)


def hypothesis_targets(closes: Matrix, config: Configuration) -> Matrix:
    """Instruções ao fechamento. NaN mantém posição, zero solicita saída.

    O bloco inclui os 161 fechamentos de aquecimento. A primeira instrução
    possível é no índice 160. Uma janela inválida após o aquecimento força
    exposição zero. A execução exige preços observados válidos.
    """
    if (
        not isinstance(config, Configuration)
        or config not in GRID
        or not isinstance(config.lookback, int)
    ):
        raise ValueError("Configuração fora da grade congelada")
    if closes.ndim != 2 or closes.shape[1] != 2:
        raise ValueError("Esperadas colunas BTC e ETH")
    targets = np.full(closes.shape, np.nan)
    valid = np.isfinite(closes) & (closes > 0)
    for col in range(2):
        previous = None
        for day in range(WARMUP_DAYS - 1, len(closes)):
            start = day - config.lookback
            window = closes[start : day + 1, col]
            weight = 0.0
            if valid[start : day + 1, col].all() and window[-1] > window[0]:
                if config.volatility_target is None:
                    weight = 1.0
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        returns = window[-30:] / window[-31:-1] - 1
                        volatility = float(np.std(returns, ddof=1)) * sqrt(365)
                    if (
                        np.isfinite(volatility)
                        and volatility > 0
                        and np.ptp(returns) > 0
                    ):
                        weight = min(1.0, config.volatility_target / volatility)
            if config.volatility_target is not None or weight != previous:
                targets[day, col] = weight
            previous = weight
    return targets


def execute_hypothesis(
    opens: Matrix,
    closes: Matrix,
    config: Configuration,
    *,
    capital: float = 10_000,
    delay: int = 1,
    stress: bool = False,
    cost_free: bool = False,
) -> tuple[vbt.Portfolio, Matrix, Matrix]:
    """Executa uma configuração. A avaliação começa na linha WARMUP_DAYS."""
    return execute_targets(
        opens,
        closes,
        hypothesis_targets(closes, config),
        initial_cash=capital / 2,
        delay=delay,
        stress=stress,
        cost_free=cost_free,
        apply_band=config.volatility_target is not None,
    )
