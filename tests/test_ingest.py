from datetime import date
from pathlib import Path
from zipfile import ZipFile

import pytest

from quantlab import ingest

FIRST = date(2017, 8, 17)
SECOND = date(2017, 8, 18)
STOP = date(2017, 8, 19)
FIRST_ROW = "1502928000000,10,12,9,11,10,1503014399999,100,4,2,20,8733.91139481"
SECOND_ROW = "1503014400000,11,13,10,12,20,1503100799999,220,5,3,30,0"
URL = "https://example.invalid/BTCUSDT-1d-2017-08.zip"


def make_zip(path: Path, *lines: str) -> Path:
    with ZipFile(path, "w") as archive:
        archive.writestr(path.stem + ".csv", "\n".join(lines) + "\n")
    return path


def test_second_symbol_failure_preserves_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()
    previous = normalized / "previous.csv"
    previous.write_bytes(b"previous data")
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b'{"previous": true}')
    monkeypatch.setattr(ingest, "STOP", date(2017, 9, 1))
    parsed: list[str] = []

    def local_zip(url: str, raw_dir: Path) -> tuple[Path, str, bool]:
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / url.rsplit("/", 1)[-1]
        path.write_bytes(b"fixture")
        return path, ingest.sha256(b"fixture"), True

    def parse_fixture(path: Path, start: date, stop: date) -> list[list[str]]:
        assert (start, stop) == (FIRST, date(2017, 9, 1))
        parsed.append(path.parent.name)
        if path.parent.name == "ETHUSDT":
            raise ValueError("CSV inválido")
        return [FIRST_ROW.split(",")]

    monkeypatch.setattr(ingest, "verified_zip", local_zip)
    monkeypatch.setattr(ingest, "parse_month", parse_fixture)
    with pytest.raises(ValueError, match="CSV inválido"):
        ingest.ingest(tmp_path)

    assert parsed == ["BTCUSDT", "ETHUSDT"]
    assert list(normalized.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous data"
    assert manifest.read_bytes() == b'{"previous": true}'


def test_normalizes_utc_without_changing_prices(tmp_path: Path) -> None:
    path = make_zip(tmp_path / "sample.zip", FIRST_ROW, SECOND_ROW)
    rows = ingest.parse_month(path, FIRST, STOP)
    assert len(rows) == 2
    assert rows[0][0] == "2017-08-17T00:00:00+00:00"
    assert rows[0][1:6] == ["10", "12", "9", "11", "10"]
    assert rows[0][11] == "8733.91139481"
    assert rows[1][6] == "2017-08-18T23:59:59.999+00:00"


@pytest.mark.parametrize(
    ("lines", "error"),
    [
        ((FIRST_ROW, FIRST_ROW), "duplicata"),
        ((SECOND_ROW,), "lacuna"),
        ((FIRST_ROW,), "dados ausentes"),
        ((FIRST_ROW.rsplit(",", 1)[0],), "12 colunas"),
        ((FIRST_ROW.replace(",12,9,", ",10,9,"),), "OHLCV"),
        ((FIRST_ROW.replace(",4,2,20,", ",4,11,20,"),), "OHLCV"),
        ((FIRST_ROW.replace(",10,12,", ",NaN,12,"),), "OHLCV"),
        ((FIRST_ROW.replace("1503014399999", "1503014400000"),), "fechamento"),
    ],
)
def test_rejects_invalid_rows(
    tmp_path: Path, lines: tuple[str, ...], error: str
) -> None:
    path = make_zip(tmp_path / "sample.zip", *lines)
    with pytest.raises(ValueError, match=error):
        ingest.parse_month(path, FIRST, STOP)


def test_zip_reuse_and_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = make_zip(tmp_path / "fixture.zip", FIRST_ROW).read_bytes()
    digest = ingest.sha256(payload)
    calls: list[str] = []

    def download(url: str) -> bytes:
        calls.append(url)
        if url == URL + ".CHECKSUM":
            return f"{digest}  BTCUSDT-1d-2017-08.zip\n".encode("ascii")
        assert url == URL
        return payload

    monkeypatch.setattr(ingest, "download", download)
    raw = tmp_path / "raw"
    path, actual, reused = ingest.verified_zip(URL, raw)
    assert path.read_bytes() == payload
    assert actual == digest
    assert not reused
    assert ingest.verified_zip(URL, raw) == (path, digest, True)
    assert calls.count(URL) == 1
    path.write_bytes(b"corrupt")
    assert ingest.verified_zip(URL, raw) == (path, digest, False)
    assert path.read_bytes() == payload
    assert calls.count(URL) == 2


def test_rejects_mismatched_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(url: str) -> bytes:
        if url == URL + ".CHECKSUM":
            return f"{'0' * 64}  BTCUSDT-1d-2017-08.zip\n".encode("ascii")
        return b"mismatch"

    monkeypatch.setattr(ingest, "download", download)
    with pytest.raises(ValueError, match="SHA-256"):
        ingest.verified_zip(URL, tmp_path)
    assert not list(tmp_path.rglob("*.zip"))


def test_first_is_open_uses_only_completed_returns() -> None:
    assert ingest.first_eligible_is(FIRST) == date(2018, 1, 25)
    assert ingest.first_eligible_is(SECOND) == date(2018, 1, 26)
    assert ingest.first_eligible_is(date(2017, 1, 1)) == date(2018, 1, 1)
