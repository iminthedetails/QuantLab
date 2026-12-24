"""Ingestão dos klines Spot 1D da Binance Vision para aquecimento, IS e VAL."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
FIRST_DAY = date(2017, 8, 17)
IS_START = date(2018, 1, 1)
STOP = date(2025, 1, 1)
DAY = timedelta(days=1)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
DAY_MS = 86_400_000
WARMUP_RETURNS = 160
PARSER_VERSION = "1"
FIELDS = (
    "open_time_utc",
    "open",
    "high",
    "low",
    "close",
    "base_volume",
    "close_time_utc",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
)


def next_month(month: date) -> date:
    return (month + timedelta(days=32)).replace(day=1)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                payload = cast(bytes, response.read(1_000_001))
            if len(payload) > 1_000_000:
                raise ValueError(f"Arquivo acima do limite esperado: {url}")
            return payload
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (
                isinstance(error, HTTPError)
                and error.code < 500
                and error.code not in (408, 429)
            ):
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("Tentativas esgotadas")


def verified_zip(url: str, raw_dir: Path) -> tuple[Path, str, bool]:
    filename = url.rsplit("/", 1)[-1]
    checksum = download(url + ".CHECKSUM").decode("ascii").split()
    if (
        len(checksum) != 2
        or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum[0])
        or checksum[1].removeprefix("*") != filename
    ):
        raise ValueError(f"CHECKSUM inválido para {url}")
    digest = checksum[0].lower()
    path = raw_dir / digest / filename
    if path.exists() and sha256(path.read_bytes()) == digest:
        return path, digest, True
    payload = download(url)
    if sha256(payload) != digest:
        raise ValueError(f"SHA-256 divergente para {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / filename
        staged.write_bytes(payload)
        staged.replace(path)
    return path, digest, False


def parse_month(
    path: Path, start: date, stop: date, *, microseconds: bool = False
) -> list[list[str]]:
    rows: list[list[str]] = []
    expected = start
    units_per_day = DAY_MS * (1000 if microseconds else 1)
    with ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) != 1
            or members[0].filename != path.stem + ".csv"
            or members[0].file_size > 1_000_000
        ):
            raise ValueError(f"{path.name}: esperado um único CSV mensal")
        with io.TextIOWrapper(
            archive.open(members[0]), encoding="ascii", newline=""
        ) as stream:
            for number, row in enumerate(csv.reader(stream, strict=True), 1):
                location = f"{path.name}, linha {number}"
                if len(row) != len(FIELDS):
                    raise ValueError(f"{location}: esperado esquema de 12 colunas")
                try:
                    opened, closed, trades = (int(row[index]) for index in (0, 6, 8))
                    op, high, low, close, volume, quote, taker, taker_quote = (
                        Decimal(row[index]) for index in (1, 2, 3, 4, 5, 7, 9, 10)
                    )
                except (ValueError, InvalidOperation) as error:
                    raise ValueError(f"{location}: campo numérico inválido") from error
                if (
                    expected >= stop
                    or opened != (expected - EPOCH.date()).days * units_per_day
                ):
                    raise ValueError(
                        f"{location}: lacuna, duplicata ou abertura fora de {expected}"
                    )
                if closed != opened + units_per_day - 1:
                    raise ValueError(f"{location}: fechamento diário inválido")
                if (
                    not all(
                        value.is_finite()
                        for value in (
                            op,
                            high,
                            low,
                            close,
                            volume,
                            quote,
                            taker,
                            taker_quote,
                        )
                    )
                    or not (0 < low <= min(op, close) <= max(op, close) <= high)
                    or not (0 <= taker <= volume and 0 <= taker_quote <= quote)
                    or trades < 0
                ):
                    raise ValueError(f"{location}: valores OHLCV inconsistentes")
                scale = 1 if microseconds else 1000
                row[0] = (EPOCH + timedelta(microseconds=opened * scale)).isoformat()
                row[6] = (EPOCH + timedelta(microseconds=closed * scale)).isoformat(
                    timespec="microseconds" if microseconds else "milliseconds"
                )
                rows.append(row)
                expected += DAY
    if expected != stop:
        raise ValueError(f"{path.name}: dados ausentes a partir de {expected}")
    return rows


def first_eligible_is(first_common: date) -> date:
    # 160 retornos exigem 161 fechamentos. O último só é conhecido na virada UTC.
    return max(IS_START, first_common + (WARMUP_RETURNS + 1) * DAY)


def ingest(root: Path) -> None:
    months: list[date] = []
    month = FIRST_DAY.replace(day=1)
    while month < STOP:
        months.append(month)
        month = next_month(month)

    root.mkdir(parents=True, exist_ok=True)
    normalized = root / "normalized"
    symbols: dict[str, object] = {}
    outputs: list[tuple[Path, Path]] = []
    with (
        TemporaryDirectory(dir=root) as temporary,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        stage = Path(temporary)
        for symbol in SYMBOLS:
            urls = [
                f"{BASE_URL}/{symbol}/1d/{symbol}-1d-{month:%Y-%m}.zip"
                for month in months
            ]
            raw = root / "raw" / symbol
            pending = [pool.submit(verified_zip, url, raw) for url in urls]
            archives = []
            row_count = 0
            staged_csv = stage / f"{symbol}.csv"
            with staged_csv.open("w", encoding="ascii", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(FIELDS)
                for month, url, future in zip(months, urls, pending, strict=True):
                    path, digest, reused = future.result()
                    start, stop = max(FIRST_DAY, month), next_month(month)
                    rows = parse_month(path, start, stop)
                    writer.writerows(rows)
                    row_count += len(rows)
                    archives.append(
                        {
                            "url": url,
                            "checksum_url": url + ".CHECKSUM",
                            "obtained_at_utc": datetime.fromtimestamp(
                                path.stat().st_mtime, UTC
                            ).isoformat(),
                            "verified_at_utc": datetime.now(UTC).isoformat(),
                            "source_path": path.relative_to(root).as_posix(),
                            "sha256": digest,
                            "reused": reused,
                            "first_day_utc": start.isoformat(),
                            "last_day_utc": (stop - DAY).isoformat(),
                            "rows": len(rows),
                        }
                    )
            digest = sha256(staged_csv.read_bytes())
            output = normalized / f"{symbol}-{digest}.csv"
            outputs.append((staged_csv, output))
            symbols[symbol] = {
                "archives": archives,
                "normalized_path": output.relative_to(root).as_posix(),
                "normalized_sha256": digest,
                "rows": row_count,
            }

        manifest = {
            "source": BASE_URL,
            "market": "spot",
            "interval": "1d",
            "parser_version": PARSER_VERSION,
            "schema": FIELDS,
            "source_timestamp_unit": "ms",
            "normalized_timestamp_format": "ISO 8601 UTC",
            "first_common_day_utc": FIRST_DAY.isoformat(),
            "last_common_day_utc": (STOP - DAY).isoformat(),
            "warmup_returns": WARMUP_RETURNS,
            "first_warmup_signal_candle_utc": (
                FIRST_DAY + WARMUP_RETURNS * DAY
            ).isoformat(),
            "first_eligible_is_day_utc": first_eligible_is(FIRST_DAY).isoformat(),
            "symbols": symbols,
        }
        staged_manifest = stage / "manifest.json"
        staged_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        normalized.mkdir(exist_ok=True)
        for staged_csv, output in outputs:
            staged_csv.replace(output)
        staged_manifest.replace(root / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/binance-vision"))
    args = parser.parse_args()
    ingest(args.output)
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
