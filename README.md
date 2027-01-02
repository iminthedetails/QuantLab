# QuantLab

[![CI](https://github.com/iminthedetails/QuantLab/actions/workflows/ci.yml/badge.svg)](https://github.com/iminthedetails/QuantLab/actions/workflows/ci.yml)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Checked with mypy --strict](https://img.shields.io/badge/mypy-strict-2A6DB2)](pyproject.toml)
[![Linted with Ruff](https://img.shields.io/badge/ruff-lint%20%2B%20format-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Reproducible quantitative research, anti-leakage backtesting, statistical inference, and prospective paper trading engine in Python.**

QuantLab is an end-to-end quantitative engineering project built around a single principle: **treat strategy discovery as a falsifiable engineering pipeline, not an overfitted notebook.** Every stage—from SHA-256 verified market-data ingestion to `Decimal`-reconciled execution, zero-drift Monte Carlo null gates, Deflated Sharpe Ratio / block bootstrap diagnostics, timeline & accounting gates, segregated holdout custody, and atomic SQLite paper trading—is strictly typed (`mypy --strict`), automated, and verified by **159 unit and integration tests**.

---

## What This Project Demonstrates

### For Data & Software Engineering Roles
- **Verifiable Data Pipelines (`src/quantlab/ingest.py`):** Concurrent ingestion of 178 monthly Binance Vision archives with official `.CHECKSUM` SHA-256 verification, atomic temp-directory staging, strict UTC continuity checks (millisecond & microsecond schema transitions), OHLCV invariant enforcement, and reproducible JSON data manifests.
- **Fault-Tolerant Batch Execution & Checkpointing (`src/quantlab/is_val.py`, `src/quantlab/validate_synthetic.py`, `src/quantlab/synthetic_checkpoints.py`):** Multiprocessing batch runners with atomic JSON checkpoint publication, tamper-detection SHA-256 fingerprints on resume, cross-platform file locking (`fcntl` / `msvcrt`), and an append-only experimental ledger (`trials.csv`).
- **Transactional State Management (`src/quantlab/paper.py`):** Idempotent daily paper-trading engine backed by SQLite `BEGIN IMMEDIATE` transactions, schema-level C1/C2 timestamp `CHECK` constraints (`fill_ts >= decision_ts`, `credit_start_ts >= decision_ts`) with safe legacy migration, stale-quote / UTC-rollover guards, and HTTP retry with exponential backoff.
- **Engineering Hygiene:** PEP 517 packaging (`pyproject.toml`), cross-platform CI on Python 3.12 & 3.13 (`.github/workflows/ci.yml`), `mypy --strict` across both `src/` and `tests/`, `ruff` linting/formatting, strict JSON ↔ PNG parity assertions (`verify_figure_parity`), and zero external paid APIs.

### For Quantitative Research Roles
- **Strict Causality & Independent Accounting (`src/quantlab/execution.py`, `tests/test_vectorbt_accounting.py`):** Close-`t` decision to open-`t+1` (and `t+2` delay sensitivity) execution with `Decimal` 5 pp rebalancing bands, unconditional full-exit overrides, non-negative cash/position invariants, and bar-by-bar `Decimal` reconciliation against VectorBT.
- **Timeline & Accounting Gates (Chan & Lopes, SSRN 7654039):**
  - Turnover-normalized shift sensitivity ([`normalized_shift_bps`](src/quantlab/metrics.py), $\sigma$ in log-bps per unit of turnover, generalized from binary flips to continuous weights) and trigger-day intrabar asymmetry ([`trigger_day_asymmetry`](src/quantlab/metrics.py)).
  - Allocator-side contemporaneous-correlation gate ([`same_bar_correlation_gate`](src/quantlab/inference.py), $\Lambda = |\kappa_0| / |\kappa_1|$ via PCG64 moving-block bootstrap with a denominator guardrail whenever the 95% CI of $\kappa_1$ crosses zero).
  - Isolated adversarial timeline invariants ([`tests/test_timeline_invariants.py`](tests/test_timeline_invariants.py)): momentum ($\kappa_0 > 0$) and reversal ($\kappa_0 < 0$) same-bar canaries plus exact flip-neighborhood support identity $N^*$, keeping `execution.py` strictly causal.
  - Schema-level C1/C2 timestamp constraints (`fill_ts >= decision_ts`, `credit_start_ts >= decision_ts`) and `timeline_audit` in [`src/quantlab/paper.py`](src/quantlab/paper.py), `timeline_diagnostics` in IS/VAL and HR reports, and strict JSON ↔ PNG parity checks (`verify_figure_parity`) in [`src/quantlab/demo.py`](src/quantlab/demo.py).
- **Anti-Overfitting Statistical Diagnostics (`src/quantlab/inference.py`):** Daily-frequency **Deflated Sharpe Ratio (DSR)** with bias-corrected skewness/kurtosis and correlation-adjusted effective trial count $N_{\text{eff}}$ (Bailey & López de Prado, 2014), plus two-sided 95% **paired circular block bootstrap** intervals across $b \in \{20, 40, 60\}$ days (PCG64, fixed seed `20261213`).
- **Zero-Expected-Return Null Gate (`src/quantlab/synthetic.py`):** 100 correlated BTC/ETH log-normal trajectories ($\mu_i = -\frac{1}{2}\sigma_i^2 \implies \mathbb{E}[r_i] = 0$) calibrated via Cholesky decomposition to verify absence of look-ahead bias before touching real market data.
- **Causal Regime Diagnostics & Segregated Holdout Custody (`src/quantlab/experiment.py`, `src/quantlab/hr.py`, `src/quantlab/hr_evaluation.py`):** Strictly causal 2×2 trend × volatility regimes using frozen In-Sample medians, paired with a single-open holdout custody vault guarded by persistent lockfiles (`collection.lock`, `opening.lock`) and append-only JSONL access auditing.

---

## Architecture & Anti-Leakage Pipeline

```mermaid
flowchart LR
    A["Binance Vision Spot 1D\n(SHA-256 .CHECKSUM)"] --> B["ingest.py\nSchema + UTC + OHLCV\nAtomic Staging"]
    B --> C["Mechanical Gate\nDecimal Reconciliation +\n100-Path Zero-Drift Null"]
    C --> D["IS / VAL Offline Batch\nis_val.py (126 trials)\nCheckpoints + trials.csv"]
    D --> E["Frozen VAL Selection\nHR_PLAN.json\n(H1_50, H2_50_0.2)"]
    E --> F["Single-Open Holdout\nhr.py (29 trials)\nLockfiles + DSR + Bootstrap"]
    F --> G["Prospective Paper Trading\npaper.py (SQLite Ledger)\nLive Daily Tracking"]
```

---

## Visual Highlights (Offline Synthetic Validation Suite)

All charts below are generated directly from QuantLab's deterministic stress suite and 100-path correlated zero-drift null gate (`seed=20261213`, base cost `15 bps/side`, `t+1` open) with zero external downloads required. Full numerical breakdown is in [`docs/EXP-001_CASE_STUDY.md`](docs/EXP-001_CASE_STUDY.md).

### 1. Regime Stress Containment (Equity & Underwater Drawdown)
On synthetic bull-to-bear regime reversals, the causal trend filter cuts maximum drawdown from **90.5%** (`Buy & Hold`) to **6.7%** (`H1_50` / `H2_50_0.2`), while remaining cleanly in cash (`0.0%` drawdown) during persistent downtrends:

![Synthetic Equity and Drawdown](docs/figures/synthetic_equity_drawdown.png)

### 2. Zero-Drift Null Gate & Friction Accounting (100 Correlated Paths)
Under 100 zero-expected-return correlated paths, cost-free Sharpe stays near/below zero (confirming **zero look-ahead leakage**), while `H2_50_0.2`'s volatility scaling and 5 pp `Decimal` rebalancing band reduce mean terminal wealth lost to transaction costs from **-15.79%** (`H1_50`) to **-4.23%**:

![Zero-Drift Null Gate Distribution](docs/figures/null_gate_distribution.png)

### 3. Execution Friction Sensitivity & Causal Regime Volatility Control
Doubling transaction costs (`30 bps/side`) or adding a bar of execution delay (`t+2`) degrades performance monotonically across the frozen lookback grid $L \in \{30, 50, 75, 110, 160\}$. Across causal trend × volatility regimes, `H2_50_0.2` caps realized volatility near or below its **20% annualized target**:

![Sensitivity and Causal Regimes](docs/figures/sensitivity_and_regimes.png)

---

## 60-Second Quickstart

Works out of the box on **Linux, macOS, and Windows** (Python 3.12 or 3.13):

```bash
git clone https://github.com/iminthedetails/QuantLab.git
cd QuantLab

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 1. Run strict static analysis & full test suite
ruff check .
ruff format --check .
mypy
pytest -q

# 2. Run the offline synthetic validation demo & regenerate all 3 charts
quantlab-demo
```

> Use `quantlab-demo --fast` for an ~8-second smoke test (8 null paths), or `quantlab-demo --null-paths 100 --workers 4` to regenerate the full 100-path report in [`docs/reports/synthetic_demo_summary.json`](docs/reports/synthetic_demo_summary.json).

---

## CLI Reference

Installing the package (`pip install -e .`) exposes six standalone command-line tools:

| Command | Module | Purpose |
|---|---|---|
| `quantlab-demo` | [`src/quantlab/demo.py`](src/quantlab/demo.py) | Offline synthetic stress suite, null-gate Monte Carlo, JSON summary & PNG figures |
| `quantlab-ingest` | [`src/quantlab/ingest.py`](src/quantlab/ingest.py) | Download, SHA-256 verify, and normalize Binance Vision `BTCUSDT`/`ETHUSDT` 1D klines |
| `quantlab-validate` | [`src/quantlab/validate_synthetic.py`](src/quantlab/validate_synthetic.py) | Full 104-scenario synthetic validation gate with multiprocessing & atomic checkpoints |
| `quantlab-is-val` | [`src/quantlab/is_val.py`](src/quantlab/is_val.py) | Offline 126-trial IS/VAL execution, regime diagnostics, and append-only `trials.csv` ledger (enforces frozen commit by default; pass `--skip-freeze-check` for exploratory re-runs on later commits) |
| `quantlab-hr` | [`src/quantlab/hr.py`](src/quantlab/hr.py) | Segregated holdout vault (`collect` and single-use `open` with exclusive lockfiles) |
| `quantlab-paper` | [`src/quantlab/paper.py`](src/quantlab/paper.py) | Prospective daily paper trading (`init`, `daily`, `report`, optional `--db PATH`) |

Example prospective paper-trading workflow:

```bash
quantlab-paper init --db data/paper.sqlite3
quantlab-paper daily --db data/paper.sqlite3
quantlab-paper report --db data/paper.sqlite3
```

To run `quantlab-paper daily` automatically after the `00:00 UTC` daily candle close on Linux/macOS (`crontab -e`):

```cron
# 00:15 UTC daily — virtual prospective paper trading only (no real orders)
15 0 * * * cd /path/to/QuantLab && .venv/bin/quantlab-paper daily --db data/paper.sqlite3 >> data/paper.log 2>&1
```

An optional GitHub Actions workflow is also provided in [`.github/workflows/paper-daily.yml`](.github/workflows/paper-daily.yml) (`workflow_dispatch` enabled by default; `schedule` commented out so it never runs unprompted).

---

## Repository Layout

```text
QuantLab/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.12 & 3.13: ruff, mypy, pytest, demo)
├── docs/
│   ├── METHODOLOGY.md              # English specification of the research & anti-leakage protocol
│   ├── EXP-001_CASE_STUDY.md       # EXP-001 technical case study & verified synthetic results
│   ├── figures/                    # Reproducible PNG visualizations generated by quantlab-demo
│   └── reports/                    # Verified JSON summary artifacts from quantlab-demo
├── src/quantlab/
│   ├── ingest.py                   # SHA-256 verified Binance Vision ingestion & UTC normalization
│   ├── execution.py                # Causal target-weight execution engine & Decimal rebalancing band
│   ├── hypotheses.py               # Frozen H1 (trend) and H2 (trend + vol targeting) strategy grid
│   ├── baselines.py                # Cash, Buy & Hold, Quarterly, Passive 25/50/75%, Ex-post Vol-Matched
│   ├── metrics.py                  # Performance, turnover, episodes, normalized_shift_bps & trigger_day_asymmetry
│   ├── inference.py                # Deflated Sharpe Ratio (N_eff), circular block bootstrap & same_bar_correlation_gate
│   ├── synthetic.py                # PCG64/Cholesky zero-drift null & deterministic stress scenarios
│   ├── validate_synthetic.py       # Checkpointed parallel mechanical validation gate
│   ├── experiment.py               # Block evaluation, VAL selection rules, causal 2x2 regimes & timeline_diagnostics
│   ├── is_val.py                   # Offline IS/VAL runner with git/hash verification & trials ledger
│   ├── hr.py / hr_evaluation.py    # Single-open segregated holdout custody, promotion & timeline gates
│   ├── paper.py                    # Transactional SQLite paper-trading CLI with C1/C2 CHECK & timeline_audit
│   └── demo.py                     # Offline portfolio demo, matplotlib generator & JSON <-> PNG parity check
├── tests/                          # 159 pytest cases (Decimal accounting, inference & adversarial timeline invariants)
│   ├── test_timeline_invariants.py # Isolated same-bar momentum/reversal canaries, N* support & engine gate proofs
│   ├── test_inference.py           # Unit tests for same_bar_correlation_gate & denominator guardrails
│   └── test_vectorbt_accounting.py # Independent bar-by-bar Decimal reconciliation against VectorBT
├── HR_PLAN.json                    # Machine-readable frozen holdout plan & VAL selections
├── binance-vision-manifest.json    # SHA-256 manifest of the 178 ingested Binance Vision archives
├── trials.csv                      # Append-only experimental ledger (126 trials / 378 RESULT records, failures: 0)
├── requirements-dev.txt            # Historical frozen Windows x64 / Python 3.13.17 lockfile for EXP-001
├── pyproject.toml                  # PEP 517 build, cross-platform dependencies, ruff & mypy --strict
└── Makefile                        # Convenience targets (install, lint, typecheck, test, check, demo)
```

---

## Documentation & Historical Audit Trail

- **[Research Methodology (English)](docs/METHODOLOGY.md):** Full technical specification of hypotheses, accounting invariants, DSR, circular block bootstrap, causal regimes, and holdout custody.
- **[EXP-001 Case Study (English)](docs/EXP-001_CASE_STUDY.md):** Data lineage, verified synthetic validation results, empirical IS & VAL results (`378 RESULT` records / `126` trials, `failures: 0`), frozen VAL selection, prospective paper trading, and explicit simulator limitations.
- **Original Portuguese Freeze Records:** Preserved in [`QUANT_F00_v1.0/`](QUANT_F00_v1.0/), [`DATA_MANIFEST.md`](DATA_MANIFEST.md), [`PRE_REGISTRATION.md`](PRE_REGISTRATION.md), [`HR_CUSTODY.md`](HR_CUSTODY.md), [`ADENDO_F03.2B.md`](ADENDO_F03.2B.md), and [`ADENDO_OPERACIONAL_F03.6B.md`](ADENDO_OPERACIONAL_F03.6B.md) to keep the experiment's pre-registration audit trail intact.

---

## License & Data Notice

- **Code:** Licensed under the [MIT License](LICENSE).
- **Market Data:** This repository **does not redistribute** raw or normalized market data files (`/data/` is excluded via `.gitignore`). Historical spot klines fetched via `quantlab-ingest` originate from [Binance Vision](https://data.binance.vision/) and remain subject to Binance Vision's `CC BY-NC-SA 4.0` terms (personal, non-commercial research use only).
- **Disclaimer:** QuantLab is strictly a virtual-capital research and simulation platform. Nothing in this repository constitutes investment advice or authorizes live capital deployment.
