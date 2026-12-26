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
    assert paper.run("report", path) == first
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
    assert paper.run("report", path) == initial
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
