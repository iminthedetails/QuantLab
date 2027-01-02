"""Diagnósticos do EXP-001. Entradas em retornos líquidos simples diários.

O IC percentil é bilateral. O DSR é um diagnóstico de seleção, sem correção para autocorrelação temporal.
"""

from dataclasses import dataclass
from math import e, isfinite, sqrt
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantlab.execution import Matrix
from quantlab.metrics import daily_sharpe

BLOCKS = (20, 40, 60)
REPLICATES = 2_000
SEED = 20261213
_MIN_VARIANCE = 1e-12
_MBB_BATCH_SIZE = 256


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


@dataclass(frozen=True, slots=True)
class SameBarCorrelationResult:
    """Resultado do Contemporaneous-Correlation Gate (SSRN 7654039, Teste 2)."""

    kappa_0: float
    kappa_1: float
    kappa_1_ci_low: float
    kappa_1_ci_high: float
    lambda_ratio: float | None
    lambda_ci_low: float | None
    lambda_ci_high: float | None
    lambda_informative: bool
    flag_audit: bool
    n_valid: int
    block_size: int
    n_resamples: int


def _pearson_correlation(left: Matrix, right: Matrix) -> float:
    xc = left - float(np.mean(left))
    yc = right - float(np.mean(right))
    denom = sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if not isfinite(denom) or denom <= 0.0:
        return 0.0
    value = float(np.dot(xc, yc)) / denom
    return float(np.clip(value, -1.0, 1.0))


def _batch_pearson(left: Matrix, right: Matrix) -> Matrix:
    """Correlação de Pearson linha a linha; retorna 0.0 quando variância < 1e-12."""
    xc = left - np.mean(left, axis=1, keepdims=True)
    yc = right - np.mean(right, axis=1, keepdims=True)
    length = left.shape[1]
    ss_x = np.sum(xc * xc, axis=1)
    ss_y = np.sum(yc * yc, axis=1)
    valid = (ss_x / (length - 1) >= _MIN_VARIANCE) & (
        ss_y / (length - 1) >= _MIN_VARIANCE
    )
    out = np.zeros(left.shape[0], dtype=np.float64)
    if valid.any():
        denom = np.sqrt(ss_x[valid] * ss_y[valid])
        num = np.sum(xc[valid] * yc[valid], axis=1)
        out[valid] = np.clip(num / denom, -1.0, 1.0)
    return out


def _uninformative_zero_result(
    n_valid: int, block_size: int, n_resamples: int
) -> SameBarCorrelationResult:
    return SameBarCorrelationResult(
        kappa_0=0.0,
        kappa_1=0.0,
        kappa_1_ci_low=0.0,
        kappa_1_ci_high=0.0,
        lambda_ratio=None,
        lambda_ci_low=None,
        lambda_ci_high=None,
        lambda_informative=False,
        flag_audit=False,
        n_valid=n_valid,
        block_size=block_size,
        n_resamples=n_resamples,
    )


def same_bar_correlation_gate(
    weights: ArrayLike,
    open_prices: ArrayLike,
    close_prices: ArrayLike,
    *,
    warmup_bars: int = 0,
    block_size: int = 20,
    n_resamples: int = 1000,
    seed: int = 20261213,
    lambda_threshold: float = 2.0,
) -> SameBarCorrelationResult:
    """Contemporaneous-Correlation Gate (Teste 2, SSRN 7654039).

    Compara a correlação contemporânea kappa_0 = corr(w_u, iota_u) com a
    correlação defasada causal kappa_1 = corr(w_{u-1}, iota_u), onde
    iota_u = close_u / open_u - 1.0, via moving-block bootstrap (PCG64).
    """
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
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
    ):
        raise ValueError("block_size deve ser inteiro >= 1")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, int)
        or n_resamples < 100
    ):
        raise ValueError("n_resamples deve ser inteiro >= 100")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed deve ser inteiro")
    if (
        isinstance(lambda_threshold, bool)
        or not isinstance(lambda_threshold, (int, float))
        or not isfinite(lambda_threshold)
        or lambda_threshold < 0.0
    ):
        raise ValueError("lambda_threshold deve ser finito e >= 0")

    iota = closes / opens - 1.0
    start = max(1, warmup_bars)
    if start >= len(w):
        return _uninformative_zero_result(0, block_size, n_resamples)

    w_cur_raw = w[start:]
    w_prev_raw = w[start - 1 : -1]
    iota_raw = iota[start:]
    valid_mask = (
        np.isfinite(w_cur_raw) & np.isfinite(w_prev_raw) & np.isfinite(iota_raw)
    )
    w_cur = np.asarray(w_cur_raw[valid_mask], dtype=np.float64)
    w_prev = np.asarray(w_prev_raw[valid_mask], dtype=np.float64)
    iota_cur = np.asarray(iota_raw[valid_mask], dtype=np.float64)
    n_valid = len(iota_cur)

    if n_valid < max(block_size, 2):
        return _uninformative_zero_result(n_valid, block_size, n_resamples)

    var_w_cur = float(np.var(w_cur, ddof=1))
    var_w_prev = float(np.var(w_prev, ddof=1))
    var_iota = float(np.var(iota_cur, ddof=1))
    if (
        not (isfinite(var_w_cur) and isfinite(var_w_prev) and isfinite(var_iota))
        or var_w_cur < _MIN_VARIANCE
        or var_w_prev < _MIN_VARIANCE
        or var_iota < _MIN_VARIANCE
    ):
        return _uninformative_zero_result(n_valid, block_size, n_resamples)

    kappa_0 = _pearson_correlation(w_cur, iota_cur)
    kappa_1 = _pearson_correlation(w_prev, iota_cur)

    rng = np.random.Generator(np.random.PCG64(seed))
    max_start = n_valid - block_size + 1
    n_blocks = (n_valid + block_size - 1) // block_size
    offsets = np.arange(block_size, dtype=np.int64)

    k0_samples = np.empty(n_resamples, dtype=np.float64)
    k1_samples = np.empty(n_resamples, dtype=np.float64)
    done = 0
    while done < n_resamples:
        batch = min(_MBB_BATCH_SIZE, n_resamples - done)
        starts = rng.integers(max_start, size=(batch, n_blocks), dtype=np.int64)
        idx = (starts[:, :, None] + offsets).reshape(batch, -1)[:, :n_valid]
        iota_batch = iota_cur[idx]
        k0_samples[done : done + batch] = _batch_pearson(w_cur[idx], iota_batch)
        k1_samples[done : done + batch] = _batch_pearson(w_prev[idx], iota_batch)
        done += batch

    kappa_1_ci_low, kappa_1_ci_high = map(
        float, np.quantile(k1_samples, [0.025, 0.975], method="linear")
    )

    if (
        not (
            isfinite(kappa_0)
            and isfinite(kappa_1)
            and isfinite(kappa_1_ci_low)
            and isfinite(kappa_1_ci_high)
        )
        or abs(kappa_1) < _MIN_VARIANCE
        or kappa_1_ci_low <= 0.0 <= kappa_1_ci_high
    ):
        return SameBarCorrelationResult(
            kappa_0=kappa_0,
            kappa_1=kappa_1,
            kappa_1_ci_low=kappa_1_ci_low,
            kappa_1_ci_high=kappa_1_ci_high,
            lambda_ratio=None,
            lambda_ci_low=None,
            lambda_ci_high=None,
            lambda_informative=False,
            flag_audit=False,
            n_valid=n_valid,
            block_size=block_size,
            n_resamples=n_resamples,
        )

    lambda_ratio = abs(kappa_0) / abs(kappa_1)
    abs_k0 = np.abs(k0_samples)
    abs_k1 = np.abs(k1_samples)
    safe_denom = np.where(abs_k1 >= _MIN_VARIANCE, abs_k1, 1.0)
    lambda_samples = np.where(
        abs_k1 >= _MIN_VARIANCE,
        abs_k0 / safe_denom,
        np.where(abs_k0 >= _MIN_VARIANCE, np.inf, 0.0),
    )
    lambda_ci_low, lambda_ci_high = map(
        float, np.quantile(lambda_samples, [0.025, 0.975], method="linear")
    )

    if not (
        isfinite(lambda_ratio) and isfinite(lambda_ci_low) and isfinite(lambda_ci_high)
    ):
        return SameBarCorrelationResult(
            kappa_0=kappa_0,
            kappa_1=kappa_1,
            kappa_1_ci_low=kappa_1_ci_low,
            kappa_1_ci_high=kappa_1_ci_high,
            lambda_ratio=None,
            lambda_ci_low=None,
            lambda_ci_high=None,
            lambda_informative=False,
            flag_audit=False,
            n_valid=n_valid,
            block_size=block_size,
            n_resamples=n_resamples,
        )

    return SameBarCorrelationResult(
        kappa_0=kappa_0,
        kappa_1=kappa_1,
        kappa_1_ci_low=kappa_1_ci_low,
        kappa_1_ci_high=kappa_1_ci_high,
        lambda_ratio=lambda_ratio,
        lambda_ci_low=lambda_ci_low,
        lambda_ci_high=lambda_ci_high,
        lambda_informative=True,
        flag_audit=bool(lambda_ci_low > lambda_threshold),
        n_valid=n_valid,
        block_size=block_size,
        n_resamples=n_resamples,
    )
