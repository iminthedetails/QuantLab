"""Paper trading diário local. init cria o caixa, daily observa o mercado e report lê o histórico."""

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from vectorbt.portfolio.enums import (
    Direction,
    Order,
    OrderStatus,
    ProcessOrderState,
    SizeType,
)
from vectorbt.portfolio.nb import execute_order_nb

from quantlab.baselines import PASSIVE_WEIGHTS
from quantlab.execution import _cost_rates
from quantlab.hypotheses import Configuration, hypothesis_targets
from quantlab.inference import SEED, same_bar_correlation_gate
from quantlab.ingest import DAY_MS, SYMBOLS
from quantlab.synthetic import WARMUP_DAYS
from quantlab.validate_synthetic import CAPITAL

DB = Path(__file__).resolve().parents[2] / "data" / "paper.sqlite3"
H1 = "H1_50"
NAMES = (H1, "Buy & Hold", "Passiva 75%", "Caixa")
FEE, SLIP = _cost_rates(False)
AUDIT_BLOCK_SIZE = 20
type Row = dict[str, Any]

_CREATE_HISTORY_SQL = (
    "CREATE TABLE IF NOT EXISTS history(day TEXT PRIMARY KEY, snapshot TEXT NOT NULL)"
)
_CREATE_FILLS_SQL = """
CREATE TABLE IF NOT EXISTS fills(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    account TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    observed_price REAL NOT NULL,
    price REAL NOT NULL,
    quantity REAL NOT NULL,
    fee REAL NOT NULL,
    slippage REAL NOT NULL,
    decision_ts TEXT NOT NULL,
    fill_ts TEXT NOT NULL,
    credit_start_ts TEXT NOT NULL,
    CHECK (fill_ts >= decision_ts AND credit_start_ts >= decision_ts)
)
"""


def _get(endpoint: str, **params: str | int) -> Any:
    url = "https://data-api.binance.vision/api/v3/" + endpoint
    if params:
        url += "?" + urlencode(params)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=10) as response:
                return json.loads(response.read(500_000))
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (
                isinstance(error, HTTPError)
                and error.code < 500
                and error.code not in (408, 429)
            ):
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("Retries exhausted")


def _time() -> int:
    return int(_get("time")["serverTime"])


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="milliseconds")


def _decision_ts_for_signal_day(signal_day: str) -> str:
    """Timestamp UTC ISO-8601 de fechamento confirmado da barra de sinal (t_W)."""
    return f"{signal_day}T23:59:59.999+00:00"


def _ensure_schema(db: sqlite3.Connection) -> None:
    """Garante tabelas history e fills com contrato C1/C2 e migração segura."""
    db.execute(_CREATE_HISTORY_SQL)
    row = db.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='fills'"
    ).fetchone()
    if row is None:
        db.execute(_CREATE_FILLS_SQL)
        _backfill_fills_from_history(db)
        return

    existing_sql = str(row[0] or "")
    columns = {
        str(info[1]) for info in db.execute("PRAGMA table_info(fills)").fetchall()
    }
    required = {"decision_ts", "fill_ts", "credit_start_ts"}
    has_check = (
        "fill_ts >= decision_ts" in existing_sql
        and "credit_start_ts >= decision_ts" in existing_sql
    )
    if required.issubset(columns) and has_check:
        return

    # Migração segura sem perda de dados para bancos antigos sem colunas/CHECK C1/C2.
    db.execute("DROP TABLE IF EXISTS fills_migrated")
    db.execute(
        _CREATE_FILLS_SQL.replace(
            "CREATE TABLE IF NOT EXISTS fills(",
            "CREATE TABLE fills_migrated(",
            1,
        )
    )
    old_rows = db.execute("SELECT * FROM fills").fetchall()
    old_cols = [
        str(info[1]) for info in db.execute("PRAGMA table_info(fills)").fetchall()
    ]
    history_meta: dict[str, tuple[str, str]] = {}
    for day_str, raw_snapshot in db.execute(
        "SELECT day, snapshot FROM history WHERE day != ''"
    ).fetchall():
        snap = json.loads(raw_snapshot)
        sig_day = str(
            snap.get(
                "signal_day",
                (date.fromisoformat(day_str) - timedelta(days=1)).isoformat(),
            )
        )
        history_meta[str(day_str)] = (
            _decision_ts_for_signal_day(sig_day),
            str(snap.get("observed", f"{day_str}T00:00:00.000+00:00")),
        )
    for raw in old_rows:
        item = dict(zip(old_cols, raw, strict=True))
        day_str = str(item["day"])
        default_dec, default_obs = history_meta.get(
            day_str,
            (
                f"{day_str}T00:00:00.000+00:00",
                f"{day_str}T00:00:00.000+00:00",
            ),
        )
        decision_ts = str(item.get("decision_ts") or default_dec)
        fill_ts = str(item.get("fill_ts") or default_obs)
        fill_ts = max(fill_ts, decision_ts)
        credit_start_ts = str(item.get("credit_start_ts") or fill_ts)
        if credit_start_ts < decision_ts:
            credit_start_ts = fill_ts
        db.execute(
            """
            INSERT INTO fills_migrated(
                day, account, symbol, side, observed_price, price,
                quantity, fee, slippage, decision_ts, fill_ts, credit_start_ts
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                day_str,
                str(item["account"]),
                str(item["symbol"]),
                str(item["side"]),
                float(item["observed_price"]),
                float(item["price"]),
                float(item["quantity"]),
                float(item["fee"]),
                float(item["slippage"]),
                decision_ts,
                fill_ts,
                credit_start_ts,
            ),
        )
    db.execute("DROP TABLE fills")
    db.execute("ALTER TABLE fills_migrated RENAME TO fills")


def _backfill_fills_from_history(db: sqlite3.Connection) -> None:
    """Popula fills a partir de history em bancos legados criados antes da tabela fills."""
    if db.execute("SELECT 1 FROM fills LIMIT 1").fetchone():
        return
    rows = db.execute(
        "SELECT day, snapshot FROM history WHERE day != '' ORDER BY day ASC"
    ).fetchall()
    for day_str, raw_snapshot in rows:
        snap: Row = json.loads(raw_snapshot)
        signal_day = str(
            snap.get(
                "signal_day",
                (date.fromisoformat(str(day_str)) - timedelta(days=1)).isoformat(),
            )
        )
        decision_ts = _decision_ts_for_signal_day(signal_day)
        observed_ts = str(snap.get("observed", f"{day_str}T00:00:00.000+00:00"))
        fill_ts = max(observed_ts, decision_ts)
        _record_snapshot_fills(db, snap, decision_ts, fill_ts, fill_ts)


def _record_snapshot_fills(
    db: sqlite3.Connection,
    snapshot: Row,
    decision_ts: str,
    fill_ts: str,
    credit_start_ts: str,
) -> None:
    day_str = str(snapshot["day"])
    for account_name, account in snapshot["accounts"].items():
        for fill in account.get("fills", []):
            db.execute(
                """
                INSERT INTO fills(
                    day, account, symbol, side, observed_price, price,
                    quantity, fee, slippage, decision_ts, fill_ts, credit_start_ts
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    day_str,
                    account_name,
                    str(fill["symbol"]),
                    str(fill["side"]),
                    float(fill["observed_price"]),
                    float(fill["price"]),
                    float(fill["quantity"]),
                    float(fill["fee"]),
                    float(fill["slippage"]),
                    str(fill.get("decision_ts", decision_ts)),
                    str(fill.get("fill_ts", fill_ts)),
                    str(fill.get("credit_start_ts", credit_start_ts)),
                ),
            )


def timeline_audit(
    db: sqlite3.Connection,
    *,
    block_size: int = AUDIT_BLOCK_SIZE,
    n_resamples: int = 1000,
    seed: int = SEED,
) -> Row:
    """Roda same_bar_correlation_gate sobre o histórico gravado em SQLite."""
    rows = db.execute(
        "SELECT snapshot FROM history WHERE day != '' ORDER BY day ASC"
    ).fetchall()
    snapshots: list[Row] = [json.loads(r[0]) for r in rows]
    n_obs = len(snapshots)
    # Pares consecutivos formam (open_u, close_u) de 24h; u >= 1 exige >= block_size + 2 dias.
    n_bars = max(0, n_obs - 1)
    n_valid = max(0, n_bars - 1)
    if n_valid < max(block_size, 2):
        return {
            "status": "insufficient_bars",
            "bars": n_bars,
            "n_valid": n_valid,
            "block_size": block_size,
            "assets": {},
        }

    prices = np.array([snap["prices"] for snap in snapshots], dtype=np.float64)
    weights = np.empty((n_obs, len(SYMBOLS)), dtype=np.float64)
    for row_idx, snap in enumerate(snapshots):
        acct = snap["accounts"][H1]
        for col in range(len(SYMBOLS)):
            invested = float(acct["positions"][col]) * float(prices[row_idx, col])
            equity = float(acct["cash"][col]) + invested
            weights[row_idx, col] = invested / equity if equity > 0.0 else 0.0

    assets: dict[str, Row] = {}
    flagged = False
    for col, symbol in enumerate(SYMBOLS):
        result = same_bar_correlation_gate(
            weights[:-1, col],
            prices[:-1, col],
            prices[1:, col],
            block_size=block_size,
            n_resamples=n_resamples,
            seed=seed,
        )
        flagged = flagged or result.flag_audit
        assets[symbol] = asdict(result)

    return {
        "status": "audit_flagged" if flagged else "ok",
        "bars": n_bars,
        "n_valid": n_valid,
        "block_size": block_size,
        "assets": assets,
    }


def signals(midnight: int) -> list[int]:
    prices = np.empty((WARMUP_DAYS, len(SYMBOLS)))
    for col, symbol in enumerate(SYMBOLS):
        rows = _get(
            "klines",
            symbol=symbol,
            interval="1d",
            limit=WARMUP_DAYS,
            endTime=midnight - 1,
        )
        if len(rows) != WARMUP_DAYS:
            raise ValueError("Aquecimento incompleto")
        for i, row in enumerate(rows):
            expected = midnight - (WARMUP_DAYS - i) * DAY_MS
            if len(row) != 12 or row[0] != expected or row[6] != expected + DAY_MS - 1:
                raise ValueError("Candle diário ausente ou sem fechamento confirmado")
            prices[i, col] = float(row[4])
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Fechamento inválido")
    # A janela inclui somente uma decisão elegível, a do último fechamento.
    targets = hypothesis_targets(prices, Configuration(50))[-1]
    return [int(x) for x in targets]


def _quotes(midnight: int, started: int) -> tuple[list[float], list[str], int]:
    prices = []
    times = []
    for symbol in SYMBOLS:
        trade = _get("trades", symbol=symbol, limit=1)[0]
        prices.append(float(trade["price"]))
        times.append(int(trade["time"]))
    observed = _time()
    if not started <= observed < midnight + DAY_MS or any(
        t < midnight or not 0 <= observed - t <= 60_000 for t in times
    ):
        raise ValueError("Cotação desatualizada ou mudança de dia UTC")
    if not all(isfinite(price) and price > 0 for price in prices):
        raise ValueError("Cotação inválida")
    return prices, [_iso(t) for t in times], observed


def _initial() -> Row:
    return {
        name: {
            "cash": [CAPITAL / 2, CAPITAL / 2] if name == H1 else [float(CAPITAL)],
            "positions": [0.0, 0.0],
            "equity": float(CAPITAL),
            "costs": 0.0,
        }
        for name in NAMES
    }


def update(
    name: str,
    account: Row,
    prices: list[float],
    signal: list[int],
    day: date,
    first: bool,
) -> Row:
    cash = list(account["cash"])
    units = list(account["positions"])
    marked = [units[i] * prices[i] for i in range(2)]
    equity = sum(cash) + sum(marked)
    quarter = day.day == 1 and day.month in (1, 4, 7, 10)
    targets: list[float | None] = [None, None]
    if name == H1:
        targets = [float(x) for x in signal]
    elif name == "Buy & Hold" and first:
        targets = [0.5, 0.5]
    elif name == "Passiva 75%" and (first or quarter):
        targets = [PASSIVE_WEIGHTS[-1] / 2] * 2
    fills = []
    costs = account["costs"]
    for i in sorted(range(2), key=lambda col: -marked[col]):
        target = targets[i]
        if target is None:
            continue
        j = i if name == H1 else 0
        if name == H1 and bool(units[i]) == bool(target):
            continue
        price = prices[i]
        value = cash[j] + marked[i] if name == H1 else equity
        amount = target * value
        if name == "Buy & Hold":
            amount /= (1 + FEE) * (1 + SLIP)
        if abs(amount - marked[i]) <= 4 * np.finfo(float).eps * amount:
            continue
        state = ProcessOrderState(cash[j], units[i], 0.0, cash[j], price, value, 0, 0)
        order = Order(
            size=target if name == H1 else amount,
            price=price,
            size_type=SizeType.TargetPercent if name == H1 else SizeType.TargetValue,
            direction=Direction.LongOnly,
            fees=FEE,
            slippage=SLIP,
            allow_partial=True,
        )
        after, fill = execute_order_nb(state, order)
        if fill.status != OrderStatus.Filled or after.cash < 0 or after.position < 0:
            raise ValueError(f"Falha de execução simulada em {name} {SYMBOLS[i]}")
        cash[j], units[i] = after.cash, after.position
        friction = abs(fill.price - price) * fill.size
        costs += fill.fees + friction
        fills.append(
            {
                "symbol": SYMBOLS[i],
                "side": "buy" if fill.side == 0 else "sell",
                "observed_price": price,
                "price": fill.price,
                "quantity": fill.size,
                "fee": fill.fees,
                "slippage": friction,
            }
        )
    return {
        "cash": cash,
        "positions": units,
        "targets": targets,
        "costs": costs,
        "fills": fills,
        "equity": sum(cash) + sum(p * q for p, q in zip(prices, units, strict=True)),
    }


def latest(db: sqlite3.Connection) -> Row:
    result = db.execute(
        "SELECT snapshot FROM history ORDER BY day DESC LIMIT 1"
    ).fetchone()
    if result is None:
        raise ValueError("Execute init primeiro")
    snapshot: Row = json.loads(result[0])
    return snapshot


def run(command: Literal["init", "daily", "report"], path: Path) -> Row:
    if command == "init":
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.is_file():
        raise ValueError("Execute init primeiro")
    with closing(sqlite3.connect(path)) as db, db:
        if command == "report":
            _ensure_schema(db)
            snapshot = latest(db)
            return {**snapshot, "timeline_audit": timeline_audit(db)}
        # Um único escritor verifica o dia e confirma as quatro carteiras juntas.
        db.execute("BEGIN IMMEDIATE")
        _ensure_schema(db)
        if command == "init":
            if db.execute("SELECT 1 FROM history LIMIT 1").fetchone():
                return latest(db)
            snapshot = {
                "day": "",
                "observed": datetime.now(UTC).isoformat(),
                "accounts": _initial(),
            }
        else:
            last = latest(db)
            now = _time()
            midnight = now - now % DAY_MS
            day = datetime.fromtimestamp(midnight / 1000, UTC).date()
            if last["day"] == day.isoformat():
                return last
            if last["day"] > day.isoformat():
                raise ValueError("Relógio anterior ao último registro")
            signal = signals(midnight)
            prices, times, observed = _quotes(midnight, now)
            first = not last["day"]
            missed = 0 if first else (day - date.fromisoformat(last["day"])).days - 1
            decision_ts = _iso(midnight - 1)
            fill_ts = _iso(observed)
            credit_start_ts = fill_ts
            snapshot = {
                "day": day.isoformat(),
                "observed": fill_ts,
                "missed_days": missed,
                "signal_day": (day - timedelta(days=1)).isoformat(),
                "signal": signal,
                "symbols": list(SYMBOLS),
                "prices": prices,
                "trade_times": times,
                "accounts": {
                    name: update(
                        name, last["accounts"][name], prices, signal, day, first
                    )
                    for name in NAMES
                },
            }
            _record_snapshot_fills(db, snapshot, decision_ts, fill_ts, credit_start_ts)
        db.execute(
            "INSERT INTO history VALUES (?,?)",
            (snapshot["day"], json.dumps(snapshot, allow_nan=False)),
        )
        return snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "daily", "report"))
    parser.add_argument(
        "--db",
        type=Path,
        default=DB,
        help="Path to the SQLite paper-trading ledger (default: data/paper.sqlite3).",
    )
    args = parser.parse_args()
    try:
        snapshot = run(args.command, args.db)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        sqlite3.Error,
    ) as error:
        print(f"Paper trading interrompido: {error}", file=sys.stderr)
        return 1
    print(
        f"UTC {snapshot['observed']} | Dias perdidos: {snapshot.get('missed_days', 0)}"
    )
    print("Carteira        Patrimônio USDT    Retorno    Custos USDT    Ordens do dia")
    for name, account in snapshot["accounts"].items():
        equity = account["equity"]
        print(
            f"{name:15} {equity:15.2f} {equity / CAPITAL - 1:10.2%} {account['costs']:14.2f} {len(account.get('fills', [])):10}"
        )
    audit = snapshot.get("timeline_audit")
    if audit is not None:
        print(
            f"Timeline audit: {audit['status']} "
            f"(bars={audit['bars']}, block_size={audit['block_size']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
