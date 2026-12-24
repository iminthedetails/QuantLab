"""Diagnósticos do EXP-001. Entradas em retornos líquidos simples diários.

O IC percentil é bilateral. O DSR é um diagnóstico de seleção, sem correção para autocorrelação temporal.
"""

from math import e, isfinite, sqrt
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from quantlab.execution import Matrix
from quantlab.metrics import daily_sharpe

BLOCKS = (20, 40, 60)
REPLICATES = 2_000
SEED = 20261213


class SelectionDiagnostic(NamedTuple):
    n_raw: int
    n_eff: float | None
    dsr_raw: float | None
    dsr_n15: float | None
    dsr_effective: float | None


def effective_trials(trials: Matrix) -> float | None:
    """Sensibilidade pela correlação média fora da diagonal, apêndice A.3, eq. 9.

    Colunas são tentativas registradas, linhas são dias comuns. Com correlação
    média negativa, a interpolação sairia de [1, M] e fica inconclusiva.
    """
    if trials.ndim != 2 or not trials.shape[1] or not np.isfinite(trials).all():
        raise ValueError("Matriz de tentativas inválida")
    days, count = trials.shape
    if days < 2 or (np.ptp(trials, axis=0) == 0).any():
        return None
    if count == 1:
        return 1.0
    correlations = np.asarray(np.corrcoef(trials, rowvar=False), dtype=float)
    rho = float(correlations[np.triu_indices(count, k=1)].mean())
    # Produtos escalares ortogonais podem resultar em um resíduo sub-épsilon.
    if abs(rho) <= np.finfo(float).eps:
        rho = 0.0
    if not 0 <= rho <= 1:
        return None
    return float(1 + (count - 1) * (1 - rho))


def deflated_sharpe(
    returns: Matrix, *, trials: float, sharpe_std: float
) -> float | None:
    """Equação 2 de Bailey e López de Prado (2014), toda em frequência diária.

    sharpe_std é a dispersão transversal dos Sharpes diários das tentativas.
    Assimetria e curtose de Pearson têm correção de viés.
    """
    if not isfinite(trials) or trials < 1 or not isfinite(sharpe_std) or sharpe_std < 0:
        raise ValueError("Número de tentativas ou dispersão inválida")
    sr = daily_sharpe(returns)
    if sr is None or len(returns) < 4:
        return None
    normal = NormalDist()
    threshold = 0.0
    if trials > 1 and sharpe_std > 0:
        gamma = float(np.euler_gamma)
        threshold = sharpe_std * (
            (1 - gamma) * normal.inv_cdf(1 - 1 / trials)
            + gamma * normal.inv_cdf(1 - 1 / (trials * e))
        )
        if threshold < 0:
            return None  # Aproximação do máximo falha para N muito próximo de 1.
    centered = returns - returns.mean()
    z = centered / np.sqrt(np.mean(centered**2))
    n = len(returns)
    skew = float(np.mean(z**3)) * sqrt(n * (n - 1)) / (n - 2)
    excess = float(np.mean(z**4)) - 3
    kurtosis = 3 + (n - 1) * ((n + 1) * excess + 6) / ((n - 2) * (n - 3))
    variance = 1 - skew * sr + (kurtosis - 1) * sr**2 / 4
    if not isfinite(variance) or variance <= 0:
        return None
    return normal.cdf((sr - threshold) * sqrt((len(returns) - 1) / variance))


def selection_diagnostics(
    in_sample: Matrix,
    validation: Matrix,
    selected: int,
) -> dict[str, SelectionDiagnostic]:
    """Mesmas tentativas em ambas as matrizes, na ordem do registro.

    Concatena retornos já calculados em cada bloco, sem retorno entre blocos.
    Uma tentativa com Sharpe indefinido impede estimar a dispersão conjunta.
    """
    if (
        in_sample.ndim != 2
        or validation.ndim != 2
        or not len(in_sample)
        or not len(validation)
        or in_sample.shape[1] != validation.shape[1]
        or not 0 <= selected < validation.shape[1]
    ):
        raise ValueError("Blocos ou tentativas incompatíveis")
    results = {}
    for label, data in (
        ("IS+VAL", np.vstack((in_sample, validation))),
        ("VAL", validation),
    ):
        count = data.shape[1]
        effective = effective_trials(data)
        ratios = [daily_sharpe(column) for column in data.T]
        if None in ratios:
            results[label] = SelectionDiagnostic(count, effective, None, None, None)
            continue
        spread = (
            0.0
            if count == 1
            else float(np.std(np.asarray(ratios, dtype=float), ddof=1))
        )
        chosen = data[:, selected]
        raw = deflated_sharpe(chosen, trials=count, sharpe_std=spread)
        fixed = deflated_sharpe(chosen, trials=15, sharpe_std=spread)
        adjusted = None
        if effective is not None:
            adjusted = deflated_sharpe(chosen, trials=effective, sharpe_std=spread)
        results[label] = SelectionDiagnostic(count, effective, raw, fixed, adjusted)
    return results


class SharpeInterval(NamedTuple):
    difference: float | None
    lower: float | None
    upper: float | None
    valid_replicates: int


def circular_indices(
    starts: NDArray[np.int64], block: int, days: int
) -> NDArray[np.int64]:
    """Cada início gera um bloco consecutivo, circular, truncado ao tamanho original."""
    return np.asarray(
        (starts[:, None] + np.arange(block)) % days, dtype=np.int64
    ).ravel()[:days]


def paired_percentile_intervals(
    candidate: Matrix, benchmark: Matrix
) -> dict[int, SharpeInterval]:
    """IC percentil bilateral de 95% para diferença de Sharpes anualizados.

    Gerador PCG64 único na ordem 20, 40, 60. Uma série que cabe num bloco
    não permite reamostragem informativa. Réplicas indefinidas são contadas
    e deixam o intervalo inconclusivo, sem descarte seletivo.
    """
    if candidate.shape != benchmark.shape:
        raise ValueError("Retornos devem estar alinhados")
    left = daily_sharpe(candidate)
    right = daily_sharpe(benchmark)
    estimate = None if left is None or right is None else (left - right) * sqrt(365)
    rng = np.random.Generator(np.random.PCG64(SEED))
    days = len(candidate)
    intervals = {}
    for block in BLOCKS:
        if estimate is None or days <= block:
            intervals[block] = SharpeInterval(estimate, None, None, 0)
            continue
        differences = []
        for _ in range(REPLICATES):
            starts = rng.integers(
                days, size=(days + block - 1) // block, dtype=np.int64
            )
            indices = circular_indices(starts, block, days)
            a = daily_sharpe(candidate[indices])
            b = daily_sharpe(benchmark[indices])
            if a is not None and b is not None:
                differences.append((a - b) * sqrt(365))
        low = high = None
        if len(differences) == REPLICATES:
            low, high = map(
                float, np.quantile(differences, [0.025, 0.975], method="linear")
            )
        intervals[block] = SharpeInterval(estimate, low, high, len(differences))
    return intervals
