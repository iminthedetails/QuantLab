# Research Methodology & Anti-Leakage Protocol (`EXP-001`)

This document is the English technical reference for QuantLab's frozen scientific methodology (original Portuguese freeze records are preserved in [`QUANT_F00_v1.0/RESEARCH_PROTOCOL.md`](../QUANT_F00_v1.0/RESEARCH_PROTOCOL.md), [`PRE_REGISTRATION.md`](../PRE_REGISTRATION.md), [`ADENDO_F03.2B.md`](../ADENDO_F03.2B.md), [`ADENDO_OPERACIONAL_F03.6B.md`](../ADENDO_OPERACIONAL_F03.6B.md), and [`HR_CUSTODY.md`](../HR_CUSTODY.md)).

---

## 1. Research Question & Scope

> **Core question:** Does a simple causal trend-following filter and/or volatility-targeting overlay improve net risk-adjusted performance relative to comparable passive exposure in spot BTC/USDT and ETH/USDT?

- **Constraints:** Spot only, long-only, zero leverage, virtual capital (`10,000 USDT` per evaluation block), daily `1D` UTC candles, no intraday data, no derivatives, no live trading credentials.
- **Null skepticism:** Discovering economic edge is treated strictly as a falsifiable hypothesis, never a guaranteed deliverable. Infrastructure remains valuable even when candidate strategies are rejected.

---

## 2. Data Integrity & Chronological Splitting

Data source: [Binance Vision](https://data.binance.vision/) monthly spot `1D` kline archives (`BTCUSDT`, `ETHUSDT`).

### Ingestion Guarantees (`src/quantlab/ingest.py`)
1. Every monthly `.zip` archive is verified against its official `.CHECKSUM` SHA-256 before staging to disk via atomic temporary-directory replacement.
2. Strict schema validation (12 columns), monotonic UTC day continuity (no silent gap-filling, no duplicates), strict OHLCV invariants ($0 < \text{low} \le \min(\text{open}, \text{close}) \le \max(\text{open}, \text{close}) \le \text{high}$, $\text{volume} \ge 0$), and unit transition handling (milliseconds pre-2025, microseconds from `2025-01-01`).
3. Both symbols must pass full validation before normalized CSVs and the SHA-256 manifest (`binance-vision-manifest.json`) are published.

### Sample Blocks (UTC Inclusive)

| Block | Date Range (UTC) | Role |
|---|---|---|
| Warm-up | `2017-08-17` – `2018-01-24` | Causal indicator warm-up (161 closes / 160 complete daily returns); excluded from PnL |
| **IS** (In-Sample) | `2018-01-25` – `2022-12-31` | Diagnostic inspection & frozen IS volatility medians for regimes |
| **VAL** (Validation) | `2023-01-01` – `2024-12-31` | Single-pass fixed-rule candidate selection (1 per family) |
| **HR** (Retrospective Holdout) | `2025-01-01` – `2026-11-30` | Single-open final economic & statistical evaluation batch (699 days) |

Each block starts **100% in cash** (no calibrated positions carried across boundaries). Because HR covers historical public dates, it is explicitly labeled as **retrospective** rather than truly prospective; prospective evidence is gathered separately via `quantlab.paper`.

---

## 3. Frozen Hypothesis Grid (`src/quantlab/hypotheses.py`)

Both strategy families allocate `5,000 USDT` per asset into **two independent sleeves** (no cash sharing across sleeves). All decisions are strictly causal: signals are computed at confirmed UTC close $t$ and executed at open $t+1$ (or $t+2$ in delay sensitivity).

- **Family H1 (Binary Time-Series Trend):**
  $$r_{t,L} = \frac{\text{close}_t}{\text{close}_{t-L}} - 1, \qquad w_t = \begin{cases} 1 & \text{if } r_{t,L} > 0 \\ 0 & \text{otherwise} \end{cases}$$
  Trades only on directional state transitions to avoid fee-induced micro-rebalancing.
- **Family H2 (Trend + Volatility Targeting):**
  Uses the same directional filter with target weight:
  $$w_t = \min\!\left(1, \frac{\sigma_{\text{target}}}{\hat{\sigma}_{30,t}}\right)$$
  where $\hat{\sigma}_{30,t}$ is the sample standard deviation (`ddof=1`) of the trailing 30 simple daily returns annualized by $\sqrt{365}$.
  - **5 pp Decimal Rebalancing Band:** Evaluates daily at close $t$ and executes only if $|\text{Decimal}(w_t) - \text{Decimal}(w^{\text{eff}}_t)| \ge 0.05$ without tolerance rounding. Full exits ($w_t = 0$, invalid signal, or zero/invalid volatility) bypass the band unconditionally.

| Family | Lookback $L$ (days) | Annualized Vol Target | Configurations |
|---|---:|---:|---:|
| **H1** | `30, 50, 75, 110, 160` | N/A | 5 |
| **H2** | `30, 50, 75, 110, 160` | `20%`, `40%` | 10 |
| **Total** | — | — | **15** |

---

## 4. Accounting, Execution & Cost Model (`src/quantlab/execution.py`)

- **Base cost scenario:** `10 bps` fee (Binance Spot VIP 0 taker reference) + `5 bps` adverse slippage per side = **15 bps/side (30 bps round-trip)**.
- **Stress cost scenario (2x):** `20 bps` fee + `10 bps` adverse slippage per side = **30 bps/side (60 bps round-trip)**.
- **Execution delay sensitivity:** `t+2` open execution keeping the original decision queued from close $t$ without recomputing the band.
- **Numerical & accounting invariants:**
  - Fractional `float64` quantities (no synthetic historical tick/lot filters that would inject future exchange rules into past dates; explicitly noted as a simulator limitation).
  - Non-negative cash and position invariants enforced at every bar; non-finite or numerically zero equity ($\le 10^{-12}$) raises an error immediately.
  - Mark-to-market daily equity reported alongside hypothetical final liquidation equity with exit costs (`final_liquidation_value`).
  - Independent `Decimal` accounting reconciliation tests verify VectorBT `from_order_func` (`TargetPercent`, `use_numba=False`) bar-by-bar in [`tests/test_vectorbt_accounting.py`](../tests/test_vectorbt_accounting.py).

---

## 5. Baselines, Metrics & Statistical Diagnostics

### Baselines (`src/quantlab/baselines.py`)
Every asset and basket is benchmarked against:
1. `Cash` (0% yield USDT; stablecoin/inflation/tax risks explicitly excluded from MVP).
2. `Buy & Hold` (50/50 initial allocation, never rebalanced).
3. `Quarterly 50/50` (rebalanced on the first UTC open of each calendar quarter).
4. `Passive 25%`, `Passive 50%`, `Passive 75%` (fixed target basket exposure, quarterly rebalanced). The **comparable passive benchmark** is selected strictly from each strategy's mean exposure in **VAL** (never HR), choosing the lower weight on ties.
5. `Vol-Matched` (ex-post diagnostic only, capped at 100% exposure, explicitly labeled non-investable).

### Metrics (`src/quantlab/metrics.py`)
CAGR, total return, annualized Sharpe ($\sqrt{365}$, 0% reference), Sortino (zero target, downside RMS over all days), Calmar, daily-equity max drawdown (MDD), longest underwater duration (including unrecovered drawdowns), annualized turnover, fills, mean close exposure, fees/slippage breakdown, and **episode-based profit concentration** (separated into closed vs. still-open exposure episodes). Undefined metrics remain `None`/`NA`, never coerced to `0`.

### Statistical Inference (`src/quantlab/inference.py`)
- **Deflated Sharpe Ratio (DSR)** following Bailey & López de Prado (2014), computed at daily frequency with bias-corrected Fisher–Pearson skewness and Pearson kurtosis, evaluated on both `IS+VAL` and `VAL` across $N_{\text{raw}}$, $N=15$, and correlation-adjusted $N_{\text{eff}} = 1 + (M - 1)(1 - \bar{\rho})$. Treated as a selection diagnostic rather than an autocorrelation-proof significance test.
- **Paired Circular Block Bootstrap** (inspired by Ledoit & Wolf, 2008; implemented as two-sided 95% percentile intervals with linear interpolation) using a single PCG64 stream (`seed=20261213`), `2,000` replicates per block size $b \in \{20, 40, 60\}$ days, preserving cross-series alignment. Missing/degenerate replicates render the interval inconclusive (`NA`) rather than selectively discarding draws.

---

## 6. Mechanical Validation Gates & Causal Regimes

Before running historical data, the engine must pass:
1. **Strict causality tests:** Perturbing prices strictly after cutoff $t_c$ must leave all prior signals and executed orders bitwise identical.
2. **Independent `Decimal` reconciliation:** Bar-by-bar accounting checks across base/stress costs, gaps, delays, and full-exit band overrides.
3. **Zero-expected-return null gate (`src/quantlab/synthetic.py`):** 100 joint correlated paths generated via PCG64 + Cholesky using IS log-return covariance with drift $\mu_i = -\frac{1}{2}\sigma_i^2$ so $\mathbb{E}[e^{X_i}-1] = 0$, plus 4 deterministic stress regimes (`up`, `down`, `reversal`, `shocks`).
4. **Causal regime classification (`src/quantlab/experiment.py`):** Day $D$'s return is tagged using only closes up to $D-1$:
   - Trend: `close[D-1] > close[D-91]` (uptrend vs. downtrend).
   - Volatility: 30-day annualized realized volatility vs. the **frozen IS median** per asset (expanding causally during IS; frozen for VAL and HR).

---

## 7. Promotion Gates & Holdout Custody (`src/quantlab/hr.py`)

In VAL, one candidate per family is chosen by highest basket net Sharpe (tie-break: lowest annualized turnover, then fixed grid order).

In the single-open HR batch (`29` evaluations), promotion to **Eligibility for Paper Trading** requires all economic gates on the basket:
- Positive net return in both `base` and `stress` costs.
- Net Sharpe strictly above both `Buy & Hold` and its VAL-selected comparable passive benchmark in both `base` and `stress` costs.
- Base MDD strictly lower than `Buy & Hold`.
- Local stability on adjacent lookback neighbors $L$ (same vol target): non-negative base return and strictly positive Sharpe difference vs. each neighbor's comparable passive benchmark.

Holdout execution enforces exclusive persistent lockfiles (`collection.lock`, `opening.lock`), SHA-256 verification of raw ZIPs and warmup CSVs, and an append-only JSONL access log (`access.jsonl`) in a segregated vault outside the repository tree.

---

## References
- Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality*.
- Ledoit, O., & Wolf, M. (2008). *Robust Performance Hypothesis Testing with the Sharpe Ratio*.
- Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). *Time Series Momentum*. Journal of Financial Economics.
- Moreira, A., & Muir, T. (2017). *Volatility-Managed Portfolios*. Journal of Finance.
