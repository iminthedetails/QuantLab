import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from quantlab import paper
from quantlab.ingest import DAY_MS
from quantlab.synthetic import WARMUP_DAYS


class Market:
    def __init__(self) -> None:
        self.midnight = (date(2000, 3, 30) - date(1970, 1, 1)).days * DAY_MS
        self.fail = False
        self.invalid = False
        self.lag = 0
        self.up = True
        self.btc = 120.0

    def get(self, endpoint: str, **params: str | int) -> Any:
        now = self.midnight + 100000
        if endpoint == "time":
            return {"serverTime": now}
        btc = params["symbol"] == "BTCUSDT"
        if endpoint == "klines":
            assert params["endTime"] == self.midnight - 1
            assert params["interval"] == "1d" and params["limit"] == WARMUP_DAYS
            rows = []
            for i in range(WARMUP_DAYS):
                opened = self.midnight - (WARMUP_DAYS - i) * DAY_MS
                close = 110 if i == WARMUP_DAYS - 1 and btc and self.up else 100
                rows.append(
                    [opened, 0, 0, 0, close, 0, opened + DAY_MS - 1, 0, 0, 0, 0, 0]
                )
            if self.invalid:
                rows[-1][6] = self.midnight
            return rows
        assert endpoint == "trades" and params["limit"] == 1
        if self.fail and not btc:
            raise ConnectionError("offline")
        return [{"time": now - self.lag, "price": str(self.btc if btc else 50)}]


def test_persistent_daily_trading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    market = Market()
    monkeypatch.setattr(paper, "_get", market.get)
    path = tmp_path / "journal.db"
    initial = paper.run("init", path)
    assert all(a["equity"] == 10000 for a in initial["accounts"].values())
    first = paper.run("daily", path)
    assert first["signal"] == [1, 0] and first["signal_day"] == "2000-03-29"
    accounts = first["accounts"]
    h1 = accounts["H1_50"]
    assert h1["cash"] == [0, 5000] and h1["positions"][1] == 0
    fill = h1["fills"][0]
    assert fill["observed_price"] == 120
    assert fill["price"] == pytest.approx(120 * 1.0005)
    assert fill["quantity"] == pytest.approx(5000 / (120 * 1.0005 * 1.001))
    assert h1["equity"] == pytest.approx(10000 - fill["fee"] - fill["slippage"])
    assert accounts["Caixa"]["equity"] == 10000
    assert accounts["Buy & Hold"]["cash"][0] == pytest.approx(0, abs=1e-9)
    assert accounts["Passiva 75%"]["cash"][0] == pytest.approx(
        10000 - 7500 * 1.0005 * 1.001
    )
    assert paper.run("init", path) == paper.run("daily", path) == first
    market.midnight += DAY_MS
    market.fail = True
    with pytest.raises(ConnectionError):
        paper.run("daily", path)
    rep = paper.run("report", path)
    assert rep["timeline_audit"]["status"] == "insufficient_bars"
    assert {k: v for k, v in rep.items() if k != "timeline_audit"} == first
    market.fail = False
    market.midnight += DAY_MS
    market.btc = 90
    market.up = False
    result = paper.run("daily", path)
    assert result["missed_days"] == 1
    assert result["day"] == "2000-04-01"
    current = result["accounts"]
    sale = current["H1_50"]["fills"][0]
    assert sale["side"] == "sell" and sale["observed_price"] == 90
    assert current["H1_50"]["positions"] == [0, 0]
    assert current["H1_50"]["equity"] == pytest.approx(
        5000 + fill["quantity"] * 90 * 0.9995 * 0.999
    )
    assert current["Buy & Hold"]["fills"] == []
    assert len(current["Passiva 75%"]["fills"]) == 2
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM history").fetchone() == (3,)
        fill_rows = db.execute(
            "SELECT decision_ts, fill_ts, credit_start_ts FROM fills"
        ).fetchall()
        assert len(fill_rows) > 0
        for dec_ts, f_ts, cred_ts in fill_rows:
            assert f_ts >= dec_ts and cred_ts >= dec_ts


def test_skip_stale_and_unconfirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "journal.db"
    market = Market()
    monkeypatch.setattr(paper, "_get", market.get)
    initial = paper.run("init", path)
    market.invalid = True
    with pytest.raises(ValueError, match="fechamento"):
        paper.run("daily", path)
    market.invalid = False
    market.lag = 60001
    with pytest.raises(ValueError, match="desatualizada"):
        paper.run("daily", path)
    rep = paper.run("report", path)
    assert rep["timeline_audit"]["status"] == "insufficient_bars"
    assert {k: v for k, v in rep.items() if k != "timeline_audit"} == initial
    market.lag = 20
    paper.run("daily", path)
    market.midnight += 3 * DAY_MS
    market.btc = 200
    row = paper.run("daily", path)
    assert row["missed_days"] == 2
    assert all(a["fills"] == [] for a in row["accounts"].values())


def test_cli_custom_db_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "custom.sqlite3"
    monkeypatch.setattr("sys.argv", ["quantlab-paper", "init", "--db", str(db_path)])
    assert paper.main() == 0
    assert db_path.is_file()
    out = capsys.readouterr().out
    assert "H1_50" in out and "10000.00" in out

    monkeypatch.setattr("sys.argv", ["quantlab-paper", "report", "--db", str(db_path)])
    assert paper.main() == 0
    report_out = capsys.readouterr().out
    assert "Timeline audit: insufficient_bars" in report_out


def test_c1_c2_check_constraint_raises_integrity_error(tmp_path: Path) -> None:
    path = tmp_path / "c1_c2.sqlite3"
    paper.run("init", path)
    insert_sql = """
        INSERT INTO fills(
            day, account, symbol, side, observed_price, price,
            quantity, fee, slippage, decision_ts, fill_ts, credit_start_ts
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """
    with closing(sqlite3.connect(path)) as db:
        # Violação C1: fill_ts < decision_ts.
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                insert_sql,
                (
                    "2026-01-02",
                    "H1_50",
                    "BTCUSDT",
                    "buy",
                    100.0,
                    100.05,
                    1.0,
                    0.1,
                    0.05,
                    "2026-01-01T23:59:59.999+00:00",
                    "2026-01-01T23:00:00.000+00:00",
                    "2026-01-02T00:01:00.000+00:00",
                ),
            )
        # Violação C2: credit_start_ts < decision_ts.
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                insert_sql,
                (
                    "2026-01-02",
                    "H1_50",
                    "BTCUSDT",
                    "buy",
                    100.0,
                    100.05,
                    1.0,
                    0.1,
                    0.05,
                    "2026-01-01T23:59:59.999+00:00",
                    "2026-01-02T00:01:00.000+00:00",
                    "2026-01-01T12:00:00.000+00:00",
                ),
            )
        # Registro causal válido é aceito.
        db.execute(
            insert_sql,
            (
                "2026-01-02",
                "H1_50",
                "BTCUSDT",
                "buy",
                100.0,
                100.05,
                1.0,
                0.1,
                0.05,
                "2026-01-01T23:59:59.999+00:00",
                "2026-01-02T00:01:00.000+00:00",
                "2026-01-02T00:01:00.000+00:00",
            ),
        )
        assert db.execute("SELECT count(*) FROM fills").fetchone() == (1,)


def test_legacy_sqlite_migration_and_report_timeline_audit(tmp_path: Path) -> None:
    import json

    # 1. Banco legado com tabela fills antiga (sem decision_ts/fill_ts/credit_start_ts).
    legacy_path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(legacy_path)) as db, db:
        db.execute("CREATE TABLE history(day TEXT PRIMARY KEY, snapshot TEXT NOT NULL)")
        db.execute(
            """
            CREATE TABLE fills(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                day TEXT NOT NULL,
                account TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                observed_price REAL NOT NULL,
                price REAL NOT NULL,
                quantity REAL NOT NULL,
                fee REAL NOT NULL,
                slippage REAL NOT NULL
            )
            """
        )
        for idx in range(24):
            day = date(2026, 1, 1 + idx)
            w_btc = 1.0 if idx % 3 != 0 else 0.0
            btc_price = 100.0 + idx * 1.5 + (2.0 if idx % 2 == 0 else -1.0)
            eth_price = 50.0 + idx * 0.8 + (-1.0 if idx % 2 == 0 else 1.5)
            snap = {
                "day": day.isoformat(),
                "observed": f"{day.isoformat()}T00:01:00.000+00:00",
                "missed_days": 0,
                "signal_day": "2025-12-31"
                if idx == 0
                else date(2026, 1, idx).isoformat(),
                "signal": [int(w_btc), 0],
                "symbols": ["BTCUSDT", "ETHUSDT"],
                "prices": [btc_price, eth_price],
                "accounts": {
                    "H1_50": {
                        "cash": [0.0 if w_btc else 5000.0, 5000.0],
                        "positions": [5000.0 / btc_price if w_btc else 0.0, 0.0],
                        "equity": 10000.0,
                        "costs": 1.0,
                        "fills": [],
                    },
                    "Buy & Hold": {
                        "cash": [0.0],
                        "positions": [50.0, 100.0],
                        "equity": 10000.0,
                        "costs": 1.0,
                        "fills": [],
                    },
                    "Passiva 75%": {
                        "cash": [2500.0],
                        "positions": [37.5, 75.0],
                        "equity": 10000.0,
                        "costs": 1.0,
                        "fills": [],
                    },
                    "Caixa": {
                        "cash": [10000.0],
                        "positions": [0.0, 0.0],
                        "equity": 10000.0,
                        "costs": 0.0,
                        "fills": [],
                    },
                },
            }
            db.execute(
                "INSERT INTO history VALUES (?,?)", (day.isoformat(), json.dumps(snap))
            )
        db.execute(
            "INSERT INTO fills(day, account, symbol, side, observed_price, price, quantity, fee, slippage) "
            "VALUES ('2026-01-01', 'H1_50', 'BTCUSDT', 'buy', 100.0, 100.05, 50.0, 5.0, 2.5)"
        )

    rep = paper.run("report", legacy_path)
    audit = rep["timeline_audit"]
    assert audit["status"] in ("ok", "audit_flagged")
    assert set(audit["assets"]) == {"BTCUSDT", "ETHUSDT"}
    assert audit["bars"] == 23

    # Verifica que dados legados foram preservados e CHECK C1/C2 agora está ativo.
    with closing(sqlite3.connect(legacy_path)) as db:
        rows = db.execute(
            "SELECT symbol, decision_ts, fill_ts, credit_start_ts FROM fills"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "BTCUSDT"
        assert rows[0][2] >= rows[0][1] and rows[0][3] >= rows[0][1]
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                """
                INSERT INTO fills(
                    day, account, symbol, side, observed_price, price,
                    quantity, fee, slippage, decision_ts, fill_ts, credit_start_ts
                ) VALUES (
                    '2026-01-02', 'H1_50', 'BTCUSDT', 'buy', 100.0, 100.05,
                    1.0, 0.1, 0.05,
                    '2026-01-02T12:00:00.000+00:00',
                    '2026-01-02T00:00:00.000+00:00',
                    '2026-01-02T12:00:00.000+00:00'
                )
                """
            )
