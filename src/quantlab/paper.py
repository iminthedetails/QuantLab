"""Paper trading diário local. init cria o caixa, daily observa o mercado e report lê o histórico."""

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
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
from quantlab.ingest import DAY_MS, SYMBOLS
from quantlab.synthetic import WARMUP_DAYS
from quantlab.validate_synthetic import CAPITAL

DB = Path(__file__).resolve().parents[2] / "data" / "paper.sqlite3"
H1 = "H1_50"
NAMES = (H1, "Buy & Hold", "Passiva 75%", "Caixa")
FEE, SLIP = _cost_rates(False)
type Row = dict[str, Any]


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
            return latest(db)
        # Um único escritor verifica o dia e confirma as quatro carteiras juntas.
        db.execute("BEGIN IMMEDIATE")
        if command == "init":
            db.execute(
                "CREATE TABLE IF NOT EXISTS history(day TEXT PRIMARY KEY, snapshot TEXT NOT NULL)"
            )
            if db.execute("SELECT 1 FROM history LIMIT 1").fetchone():
                return latest(db)
            snapshot: Row = {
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
            snapshot = {
                "day": day.isoformat(),
                "observed": _iso(observed),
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
