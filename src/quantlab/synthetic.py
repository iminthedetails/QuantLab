"""Cenários diários BTCUSDT/ETHUSDT, nessa ordem, para o portão sintético.

Calibração F02.5: CSVs verificados contra binance-vision-manifest.json
(commit fb4cba5). Em cada coluna, usar somente os 1.802 fechamentos UTC
de 2018-01-25 a 2022-12-31, inclusive. Calcular math.log(atual/anterior)
e statistics.covariance para cada par de séries de 1.801 retornos (n-1).
Fixar a matriz permite repetir o nulo sem abrir o histórico nos testes.

NumPy 2.5.5, PCG64 e Cholesky. Cada trajetória inclui 161 fechamentos
de aquecimento e 1.802 dias de avaliação. A primeira abertura vale 100.
Antes da avaliação, usar alvos NaN até o penúltimo fechamento do aquecimento.
O último pode produzir a primeira instrução para o motor iniciado em caixa.
"""

import numpy as np

from quantlab.execution import Matrix

SEED = 20261213
WARMUP_DAYS = 161
EVALUATION_DAYS = 1802
DAYS = WARMUP_DAYS + EVALUATION_DAYS
IS_COVARIANCE = np.array(
    [
        [0.0015387206999402856, 0.0017009202613378234],
        [0.0017009202613378234, 0.002654240066456802],
    ]
)


def null_returns() -> Matrix:
    """Retornos simples por trajetória, dia e ativo, com esperança zero."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    log_returns = rng.multivariate_normal(
        -0.5 * np.diag(IS_COVARIANCE),
        IS_COVARIANCE,
        size=(100, DAYS),
        method="cholesky",
    )
    return np.asarray(np.expm1(log_returns), dtype=float)


def deterministic_returns() -> dict[str, Matrix]:
    """Tendências diárias, reversão no meio da avaliação e dois choques."""
    up = np.tile([0.002, 0.003], (DAYS, 1))
    reversal = up.copy()
    reversal[WARMUP_DAYS + EVALUATION_DAYS // 2 :] *= -1
    shocks = np.zeros_like(up)
    shocks[WARMUP_DAYS] = [-0.30, -0.45]
    shocks[WARMUP_DAYS + 1] = [0.20, 0.35]
    return {"up": up, "down": -up, "reversal": reversal, "shocks": shocks}


def synthetic_prices(returns: Matrix) -> tuple[Matrix, Matrix]:
    """Converte uma trajetória em aberturas e fechamentos para execute_targets."""
    if returns.ndim != 2 or returns.shape[1] != 2 or not len(returns):
        raise ValueError("Esperada uma trajetória diária com dois ativos")
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Retornos devem ser finitos e maiores que -1")
    with np.errstate(over="raise", invalid="raise", under="raise"):
        closes = 100.0 * np.cumprod(1.0 + returns, axis=0)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Preço sintético inválido")
    opens = np.empty_like(closes)
    opens[0] = 100.0
    opens[1:] = closes[:-1]
    return opens, closes


def exposure_episodes(positions: Matrix) -> list[list[tuple[int, int | None]]]:
    """Agrupa posições executadas por sleeve, partindo de caixa em cada bloco.

    Cada par contém o índice da entrada (zero para positivo) e o da saída
    integral (positivo para zero), incluindo os custos dessas duas operações.
    Rebalanceamentos positivos pertencem ao mesmo episódio. Uma reentrada
    inicia outro. None identifica episódios ainda abertos, marcados ao último
    fechamento e separados dos encerrados na análise de concentração.
    """
    if positions.ndim != 2 or not np.isfinite(positions).all() or (positions < 0).any():
        raise ValueError("Posições devem ser uma matriz finita e não negativa")
    sleeves = []
    for sleeve in positions.T:
        episodes: list[tuple[int, int | None]] = []
        entry = None
        for day, quantity in enumerate(sleeve):
            if quantity > 0 and entry is None:
                entry = day
            elif quantity == 0 and entry is not None:
                episodes.append((entry, day))
                entry = None
        if entry is not None:
            episodes.append((entry, None))
        sleeves.append(episodes)
    return sleeves
