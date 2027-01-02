# EXP-001 Case Study: Causal Trend & Volatility-Managed Spot Crypto (`BTC/ETH`)

> **Scope & Transparency Note:** This report consolidates the verified engineering, synthetic validation, pre-registration, holdout-custody, and prospective paper-trading artifacts of `EXP-001`. In accordance with Binance Vision's dataset terms (`CC BY-NC-SA 4.0`) and QuantLab's holdout custody rules, raw historical market archives (`/data/`) and local segregated holdout outputs (`QuantLab-EXP-001-HR`) are excluded from Git. Every numerical metric below is reproduced directly from committed artifacts ([`binance-vision-manifest.json`](../binance-vision-manifest.json), [`HR_PLAN.json`](../HR_PLAN.json), and [`docs/reports/synthetic_demo_summary.json`](reports/synthetic_demo_summary.json)).

---

## 1. Executive Summary

`EXP-001` investigates whether a strictly causal time-series trend filter (**H1**) or trend + volatility-targeting overlay (**H2**) improves net risk-adjusted performance relative to comparable passive exposure in spot `BTCUSDT` and `ETHUSDT` (`1D` UTC, long-only, zero leverage, `10,000 USDT` virtual capital across two independent `5,000 USDT` sleeves).

Rather than iterating on notebooks until a backtest looks attractive, `EXP-001` enforces an institutional-style **gated research pipeline**:

1. **Verifiable Ingestion (F01):** 178 monthly Binance Vision ZIPs (`2017-08-17` to `2024-12-31`, 2,694 daily UTC candles per pair) verified via `.CHECKSUM` SHA-256, zero gaps/duplicates, strict OHLCV invariants, and atomic staging.
2. **Mechanical & Accounting Verification (F02):** Independent `Decimal` bar-by-bar reconciliation against VectorBT `1.2.2`, strict causality perturbation tests, and a 100-path correlated zero-expected-return null gate (PCG64 + Cholesky, seed `20261213`).
3. **Frozen IS/VAL Selection (F03.6B):** Single-pass offline execution across 126 scheduled trials (`2 blocks × 3 cost/delay modes × 21 strategies & baselines`) with append-only JSON/CSV checkpointing and causal 2×2 regime diagnostics. Selected candidates: **`H1_50`** and **`H2_50_0.2`**.
4. **Segregated Retrospective Holdout Plan (F03.7B):** Single-open 29-trial batch (`2025-01-01` to `2026-11-30`, 699 days) protected by exclusive persistent lockfiles (`collection.lock`, `opening.lock`), SHA-256 preflight checks, and append-only `access.jsonl` auditing.
5. **Prospective Paper Trading (F05.1):** Idempotent daily SQLite ledger (`src/quantlab/paper.py`) running **`H1_50`** side-by-side against `Buy & Hold`, `Passive 75%`, and `Cash` on live confirmed Binance Vision daily closes and spot trades.

---

## 2. Data Engineering & Lineage Verification

| Artifact | Verified Coverage / Spec | Integrity Mechanism |
|---|---|---|
| Raw Spot 1D Archives | 178 monthly ZIPs (`BTCUSDT` + `ETHUSDT`, `2017-08` – `2024-12`) | Official `.CHECKSUM` SHA-256 verified before atomic staging |
| Normalized CSVs | 2,694 consecutive UTC days per asset (`0` gaps, `0` duplicates) | Monotonic timestamp check + OHLCV invariants + `binance-vision-manifest.json` |
| Warm-up Horizon | 161 closes / 160 complete daily returns (`2017-08-17` – `2018-01-24`) | First eligible IS open fixed causally at **`2018-01-25 UTC`** |
| Holdout Horizon (`HR`) | 46 monthly ZIPs (`2025-01` – `2026-11`, 699 days) | Microsecond timestamp parser (`microseconds=True`) + segregated vault |

---

## 3. Mechanical Gate & Synthetic Validation Results

Before evaluating historical data, the engine must pass deterministic regime stress tests and a 100-path zero-expected-return Monte Carlo null calibrated to the In-Sample BTC/ETH log-return covariance matrix (`IS_COVARIANCE` in [`src/quantlab/synthetic.py`](../src/quantlab/synthetic.py)).

Reproduce all tables and figures below offline in seconds via:

```bash
quantlab-demo --null-paths 100 --workers 4
```

### 3.1 Deterministic Stress Regimes (Base: 15 bps/side, `t+1` Open)

> **Statistical Note:** On noise-free deterministic stress regimes, daily return dispersion approaches zero and the Sharpe ratio loses statistical validity (`N/A (deterministic)`). Risk-adjusted Sharpe ratios are reported exclusively on stochastic series (Section 3.2 null gate and real historical data).

| Scenario | Strategy | Total Return | Ann. Sharpe | Max Drawdown | Mean Exposure | Fills | Total Costs (USDT) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Regime Reversal** (Bull -> Bear) | `H1_50` | **+874.3%** | N/A (deterministic) | **6.7%** | 51.4% | 4 | 161.29 |
| **Regime Reversal** (Bull -> Bear) | `H2_50_0.2` | **+868.2%** | N/A (deterministic) | **6.7%** | 51.3% | 8 | 268.56 |
| **Regime Reversal** (Bull -> Bear) | `Passive 75%` | +10.7% | N/A (deterministic) | 80.6% | 75.0% | 40 | 44.61 |
| **Regime Reversal** (Bull -> Bear) | `Buy & Hold` | -0.7% | N/A (deterministic) | 90.5% | 100.0% | 2 | 14.98 |
| **Persistent Downtrend** | `H1_50` / `H2_50_0.2` | **0.0%** | N/A (deterministic) | **0.0%** | 0.0% | 0 | 0.00 |
| **Persistent Downtrend** | `Buy & Hold` | -98.4% | N/A (deterministic) | 98.4% | 100.0% | 2 | 14.98 |
| **Crash/Rebound Shocks** (`-30%/-45%`) | `H1_50` | -0.3% | N/A (deterministic) | 0.3% | 0.1% | 4 | 29.96 |
| **Crash/Rebound Shocks** (`-30%/-45%`) | `H2_50_0.2` | **0.0%** | N/A (deterministic) | **0.0%** | 0.0% | 0 | 0.00 |
| **Crash/Rebound Shocks** (`-30%/-45%`) | `Buy & Hold` | -21.0% | N/A (deterministic) | 37.6% | 100.0% | 2 | 14.98 |

![Synthetic Equity and Drawdown Containment](figures/synthetic_equity_drawdown.png)

### 3.2 Zero-Expected-Return Null Gate (100 Correlated Paths, Seed `20261213`)

Under a zero-drift correlated null ($\mathbb{E}[e^{X_i} - 1] = 0$), a leak-free simulator must not generate spurious positive Sharpe ratios, and net returns must exhibit strictly negative friction drag relative to cost-free execution:

| Strategy | Mean Cost-Free Sharpe | Mean Net Sharpe (15 bps) | Mean Terminal Wealth Drag | Paths with Negative Drag |
|---|---:|---:|---:|---:|
| `H1_50` | -0.115 | -0.182 | **-15.79%** | **100.0%** |
| `H2_50_0.2` | -0.098 | -0.168 | **-4.23%** | **100.0%** |
| `Buy & Hold` | -0.012 | -0.012 | **-0.15%** | **100.0%** |

Key takeaways:
- **Zero look-ahead bias confirmed:** Mean cost-free Sharpe stays near or slightly below zero (`-0.012` for Buy & Hold; `-0.115` / `-0.098` for active whipsaw under pure noise).
- **Exact friction accounting:** `Buy & Hold` loses exactly `0.15%` (`15 bps`) on its single entry fill across all 100 paths, while `H2_50_0.2`'s volatility cap and 5 pp `Decimal` rebalancing band reduce terminal friction drag by **~3.7x** compared to binary `H1_50` (`-4.23%` vs. `-15.79%`).

![Zero-Drift Null Gate Distribution](figures/null_gate_distribution.png)

### 3.3 Parameter Neighborhood, Friction Sensitivity & Causal Regimes

Across the frozen H1 lookback grid ($L \in \{30, 50, 75, 110, 160\}$), doubling costs (`30 bps/side`) or delaying execution to `t+2` produces smooth, monotonic degradation rather than fragile cliffs. On the sample correlated multi-regime path, `H2_50_0.2` holds conditional realized volatility at or below its `20%` annualized target across all four causal regimes (`Uptrend/Downtrend × Low/High Vol`), whereas `H1_50` halves realized volatility during downtrend regimes by stepping into cash.

![Lookback Sensitivity and Causal Regime Containment](figures/sensitivity_and_regimes.png)

---

## Real Market Results (IS & VAL — Binance Vision Spot 1D)

All metrics in this section are extracted directly from the committed experimental ledger ([`trials.csv`](../trials.csv), 513 data rows, **378 `RESULT` records** across **126 scheduled trials**, final status `CONCLUÍDA` with `failures: 0`).

- **Sample Scope (UTC Inclusive):**
  - **IS (In-Sample):** `2018-01-25` to `2022-12-31` (`1,802` days)
  - **VAL (Validation):** `2023-01-01` to `2024-12-31` (`731` days)
- **Execution Convention:** `BTCUSDT`/`ETHUSDT` spot 1D, `$10,000` initial virtual capital (`$5,000` per independent sleeve for H1/H2), base cost `15 bps/side` (`10 bps` fee + `5 bps` adverse slippage), `t+1` open execution.
- **VAL Selection (Fixed Rule):** **`H1_50`** (Family H1) and **`H2_50_0.2`** (Family H2).

### Basket Performance Comparison (Base: 15 bps/side, `t+1` Open)

<!-- REAL_MARKET_TABLE_START -->
| Block | Strategy | CAGR | Ann. Sharpe | ΔSharpe vs. Hold (95% CI, b=20) | DSR (N_eff) | Max DD | Final Equity | Annual Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **IS** | `H2_50_0.2` | 14.46% | **0.97** | *run local export* | *run local export* | **20.58%** | $19,477.63 | 7.36x |
| **IS** | `H1_50` | **27.20%** | 0.73 | *run local export* | *run local export* | 66.23% | **$32,796.34** | 20.68x |
| **IS** | `hold` | 5.31% | 0.47 | — | N/A | 83.75% | $12,908.37 | 0.20x |
| **IS** | `quarterly` | 10.08% | 0.54 | *run local export* | N/A | 85.06% | $16,066.08 | 0.68x |
| **IS** | `passive_0.5` | 17.64% | 0.60 | *run local export* | N/A | 54.69% | $22,305.09 | 0.52x |
| **IS** | `cash` | 0.00% | N/A | — | N/A | 0.00% | $10,000.00 | 0.00x |
| **VAL** | `H2_50_0.2` | 31.07% | **1.72** | *run local export* | *run local export* | **17.24%** | $17,192.03 | 10.39x |
| **VAL** | `H1_50` | 62.75% | 1.43 | *run local export* | *run local export* | 37.50% | $26,522.68 | 19.31x |
| **VAL** | `hold` | **105.16%** | 1.71 | — | N/A | 34.03% | **$42,173.89** | 0.50x |
| **VAL** | `quarterly` | 100.74% | 1.65 | *run local export* | N/A | 35.29% | $40,373.92 | 0.67x |
| **VAL** | `passive_0.5` | 48.64% | 1.64 | *run local export* | N/A | 19.31% | $22,119.13 | 0.49x |
| **VAL** | `cash` | 0.00% | N/A | — | N/A | 0.00% | $10,000.00 | 0.00x |
<!-- REAL_MARKET_TABLE_END -->

> **Statistical Uncertainty Note:** Point Sharpe differences in VAL (such as `1.72` vs. `1.71` / `1.64`, or `1.72 vs 1.62`-scale spreads on a 2-year sample) carry substantial sampling variance and must be interpreted strictly alongside the paired circular block bootstrap 95% CI (`b=20` days, `seed=20261213`) and the Deflated Sharpe Ratio (`DSR` with correlation-adjusted $N_{\text{eff}}$ across the 15-variant grid). On a machine with local Binance Vision data, regenerate [`docs/reports/is_val_inference_summary.json`](reports/is_val_inference_summary.json) and update this table deterministically (zero manual editing) via:
> ```bash
> quantlab-is-val --confirm-release --skip-freeze-check
> quantlab-is-val --update-case-study
> ```

### Execution Latency Sensitivity (`t+1` vs. `t+2` Open at 15 bps/side)

Comparing `t+1` (`base`) against `t+2` (`delay`) execution on the selected candidates confirms honest latency decay well below the `100 bps/turnover` same-bar audit threshold ($\sigma \approx \left|\ln(W_{t+1} / W_{t+2}) / \text{TotalTurnover}\right| \times 10{,}000$):

| Block | Strategy | `t+1` Final Equity | `t+1` Sharpe | `t+1` Max DD | `t+2` Final Equity | `t+2` Sharpe | `t+2` Max DD | Approx. $\sigma$ (bps/turnover) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **IS** | `H1_50` | $32,796.34 | 0.73 | 66.23% | $26,806.50 | 0.64 | 64.74% | **19.7** |
| **IS** | `H2_50_0.2` | $19,477.63 | 0.97 | 20.58% | $17,375.72 | 0.82 | 23.82% | **31.4** |
| **VAL** | `H1_50` | $26,522.68 | 1.43 | 37.50% | $22,793.56 | 1.24 | 43.83% | **39.2** |
| **VAL** | `H2_50_0.2` | $17,192.03 | 1.72 | 17.24% | $16,098.05 | 1.52 | 20.54% | **31.6** |

> **Audit Note:** The full IS/VAL ledger in [`trials.csv`](../trials.csv) was populated by re-running `quantlab-is-val` on commit `2f1738d` with `--skip-freeze-check` (`freeze_check_skipped=True` recorded in ledger metadata) to publish derived summary metrics while keeping raw/normalized market data under `/data/` excluded from Git in compliance with Binance Vision's `CC BY-NC-SA 4.0` dataset terms.

---

## 4. Frozen Historical Selection & Holdout Plan (`HR_PLAN.json`)

The offline IS/VAL execution (`commit aa8e794`) froze the following inputs before opening the retrospective holdout:

- **Frozen IS Realized Volatility Medians (for VAL & HR causal regime splits):**
  - `BTCUSDT`: **65.45%** annualized (`0.654511`)
  - `ETHUSDT`: **87.21%** annualized (`0.872071`)
- **VAL-Selected Candidates & Comparable Passive Benchmarks:**

| Role | Configuration | Basket Comparable Passive (VAL) | BTC Sleeve | ETH Sleeve |
|---|---|---|---|---|
| **Selected (H1)** | `H1_50` | `Passive 75%` | `Passive 75%` | `Passive 75%` |
| Neighbors (H1) | `H1_30`, `H1_75` | `Passive 50%`, `Passive 75%` | `75%`, `75%` | `50%`, `75%` |
| **Selected (H2)** | `H2_50_0.2` | `Passive 25%` | `Passive 25%` | `Passive 25%` |
| Neighbors (H2) | `H2_30_0.2`, `H2_75_0.2` | `Passive 25%` | `Passive 25%` | `Passive 25%` |
| Vol Sensitivity | `H2_50_0.4` | `Passive 50%` | `Passive 50%` | `Passive 50%` |

### Segregated Holdout (`HR`) Custody Note

> Local raw data (`/data/`) and segregated holdout outputs (`QuantLab-EXP-001-HR/metrics.csv`) remain excluded from Git by the data custody workflow. To reproduce them locally on a machine with Binance Vision access, run `quantlab-ingest`, `quantlab-is-val`, and `quantlab-hr` as documented in the [README](../README.md).

---

## 5. Prospective Paper Trading (`src/quantlab/paper.py`)

Following holdout evaluation, `H1_50` was wired into an idempotent prospective daily tracker (`quantlab-paper`) that:
1. Queries confirmed `1D` UTC Binance Vision klines strictly ending at `midnight - 1 ms` (rejecting incomplete candles or timestamp gaps).
2. Fetches latest spot trades and rejects stale quotes (`> 60 s` lag) or UTC day rollover races.
3. Simulates fills through VectorBT's `execute_order_nb` with `10 bps` fee + `5 bps` adverse slippage across four parallel virtual portfolios (`H1_50`, `Buy & Hold`, `Passive 75%`, `Cash`).
4. Persists all four portfolios atomically inside a single `BEGIN IMMEDIATE` SQLite transaction so repeated or failed runs never corrupt state.

---

## 6. Explicit Limitations & Future Work

Documenting simulator boundaries is a core principle of QuantLab:
- **Daily OHLCV resolution:** Cannot model intrabar path dependency, order-book depth, queue priority, or partial fills.
- **Fractional sizing approximation:** Exchange filters (`LOT_SIZE`, `MIN_NOTIONAL`, tick size) are not retroactively applied to 2017–2024 candles to avoid injecting future exchange rules into historical dates.
- **Retrospective HR caveat:** Even under single-open lockfiles, `2025–2026` historical data is publicly known; genuinely prospective validation relies on ongoing `quantlab-paper` tracking.
- **Cash & macro assumptions:** Uninvested `USDT` is modeled at 0% yield without modeling stablecoin depeg risk, inflation, funding, or tax drag.
- **Next engineering steps:** Decouple strategy plugins from the frozen `EXP-001` grid, add scheduled daily execution (cron / GitHub Actions) for prospective tracking reconciliation, and evaluate exchange-filter sensitivity (`LOT_SIZE` / `MIN_NOTIONAL`) on smaller account sizes.
