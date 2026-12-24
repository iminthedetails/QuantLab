"""Custódia segregada do EXP-001. Coleta opaca e uma única abertura offline."""

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from uuid import uuid4

import numpy as np

from quantlab.execution import Matrix
from quantlab.experiment import Block, Row
from quantlab.hr_evaluation import (
    NEIGHBORS,
    SELECTED,
    SENSITIVITY,
    Audit,
    assess,
    schedule,
)
from quantlab.inference import BLOCKS, REPLICATES, SEED
from quantlab.ingest import (
    BASE_URL,
    DAY,
    FIELDS,
    SYMBOLS,
    next_month,
    parse_month,
    sha256,
    verified_zip,
)
from quantlab.is_val import (
    LOCK,
    MANIFEST,
    ROOT,
    _git,
    _prices,
    _publish_csv,
    _text,
    _verified,
)
from quantlab.synthetic import WARMUP_DAYS
from quantlab.synthetic_checkpoints import encoded, write_json

FIRST = date(2025, 1, 1)
END = date(2026, 12, 1)
VAULT_NAME = "QuantLab-EXP-001-HR"


def preflight(commit: str) -> Row:
    if not commit or _git("rev-parse", "HEAD") != commit:
        raise ValueError("Commit divergente")
    if _git(
        "status",
        "--porcelain",
        "--",
        "src",
        "QUANT_F00_v1.0",
        "HR_PLAN.json",
        "HR_CUSTODY.md",
        "PRE_REGISTRATION.md",
        "requirements-dev.txt",
        "ADENDO_OPERACIONAL_F03.6B.md",
        "ADENDO_F03.2B.md",
    ):
        raise ValueError("Código ou plano divergente")
    plan: Row = json.loads(_text("HR_PLAN.json"))
    if (
        plan["selected"] != list(SELECTED)
        or plan["neighbors"] != {key: list(pair) for key, pair in NEIGHBORS.items()}
        or plan["sensitivity"] != SENSITIVITY
        or plan["window"] != [FIRST.isoformat(), (END - DAY).isoformat()]
        or plan["assets"] != list(SYMBOLS)
        or plan["warmup"] != WARMUP_DAYS
        or plan["trials"] != [trial.parameters() for trial in schedule()]
        or plan["bootstrap"]
        != {
            "blocks": list(BLOCKS),
            "replicates": REPLICATES,
            "seed": SEED,
            "percentiles": [2.5, 97.5],
        }
    ):
        raise ValueError("Lote divergente")
    if (
        sha256(_text("requirements-dev.txt")) != LOCK
        or sha256(_text("binance-vision-manifest.json")) != MANIFEST
    ):
        raise ValueError("Insumos de referência divergentes")
    if sys.version_info[:3] != (3, 13, 17):
        raise ValueError("Esperado Python 3.13.17")
    for line in _text("requirements-dev.txt").decode().splitlines():
        if "==" in line:
            package, pin = line.split()[0].split("==")
            if version(package) != pin:
                raise ValueError(f"Versão divergente de {package}")
    return plan


def warmup() -> Matrix:
    manifest = json.loads(_text("binance-vision-manifest.json"))
    columns = []
    for symbol in SYMBOLS:
        item = manifest["symbols"][symbol]
        raw = _verified(item["normalized_path"], item["normalized_sha256"])
        columns.append(_prices(raw)[-WARMUP_DAYS:])
    return np.asarray(np.stack(columns, axis=1), dtype=float)


def months() -> list[tuple[str, date, str]]:
    items = []
    for symbol in SYMBOLS:
        day = FIRST
        while day < END:
            items.append(
                (symbol, day, f"{BASE_URL}/{symbol}/1d/{symbol}-1d-{day:%Y-%m}.zip")
            )
            day = next_month(day)
    return items


def reserve(path: Path, record: Row) -> None:
    with path.open("xb") as stream:
        stream.write(encoded(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def collect(vault: Path, identity: Row, audit: Audit) -> str:
    reserve(
        vault / "collection.lock", {**identity, "utc": datetime.now(UTC).isoformat()}
    )
    archives = []
    for symbol, day, url in months():
        audit("FETCH", {"url": url})
        path, digest, _ = verified_zip(url, vault / "raw" / symbol)
        entry = {
            "symbol": symbol,
            "month": day.isoformat(),
            "url": url,
            "checksum_url": url + ".CHECKSUM",
            "sha256": digest,
            "path": path.relative_to(vault).as_posix(),
            "obtained_at": datetime.now(UTC).isoformat(),
        }
        audit("STORED", entry)
        archives.append(entry)
    raw = {"identity": identity, "archives": archives}
    reserve(vault / "raw.json", raw)
    return sha256((vault / "raw.json").read_bytes())


def normalize(
    vault: Path, manifest: Row, prior: Matrix, audit: Audit
) -> tuple[Block, str]:
    rows: dict[str, list[list[str]]] = {s: [] for s in SYMBOLS}
    for (symbol, day, url), entry in zip(months(), manifest["archives"], strict=True):
        digest = entry["sha256"]
        path = vault / "raw" / symbol / digest / url.rsplit("/", 1)[-1]
        if (
            len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or entry["url"] != url
            or entry["symbol"] != symbol
            or entry["month"] != day.isoformat()
            or entry["path"] != path.relative_to(vault).as_posix()
            or path.resolve() != path
        ):
            raise ValueError("Arquivo fora do plano")
        audit("READ", entry)
        if sha256(path.read_bytes()) != digest:
            raise ValueError("ZIP divergente")
        rows[symbol].extend(parse_month(path, day, next_month(day), microseconds=True))
    columns = []
    metadata: Row = {
        "parser": "F03.7",
        "source_unit": "us",
        "timestamps": "UTC ISO 8601",
        "schema": FIELDS,
        "start": FIRST.isoformat(),
        "end": (END - DAY).isoformat(),
        "raw_manifest_sha256": sha256(encoded(manifest) + b"\n"),
        "symbols": {},
    }
    for symbol, series in rows.items():
        if len(series) != (END - FIRST).days:
            raise ValueError("Cobertura incompleta")
        stream = StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(series)
        content = stream.getvalue().encode("ascii")
        (vault / f"{symbol}.csv").write_bytes(content)
        metadata["symbols"][symbol] = {"rows": len(series), "sha256": sha256(content)}
        columns.append([(float(row[1]), float(row[4])) for row in series])
    prices = np.concatenate((prior, np.stack(columns, axis=1)))
    reserve(vault / "normalized.json", metadata)
    return Block(FIRST, prices[:, :, 0], prices[:, :, 1]), sha256(
        encoded(metadata) + b"\n"
    )


def open_once(
    vault: Path, identity: Row, expected: str, prior: Matrix, plan: Row, audit: Audit
) -> None:
    if (vault / "opening.lock").exists():
        raise FileExistsError("Abertura já consumida")
    raw = (vault / "raw.json").read_bytes()
    manifest = json.loads(raw)
    if sha256(raw) != expected or manifest["identity"] != identity:
        raise ValueError("Manifesto ou custodiante divergente")
    if prior.shape != (WARMUP_DAYS, 2, 2):
        raise ValueError("Aquecimento inválido")
    reserve(
        vault / "opening.lock",
        {**identity, "utc": datetime.now(UTC).isoformat(), "raw_sha256": expected},
    )
    audit("OPENED", {"raw_sha256": expected, "seed": SEED})
    block, dataset = normalize(vault, manifest, prior, audit)
    audit("NORMALIZED", {"dataset_sha256": dataset})
    report = assess(
        block,
        plan,
        lambda event, details: audit(event, {"dataset_sha256": dataset, **details}),
    )
    report.update(
        identity=identity,
        plan=plan,
        dataset_sha256=dataset,
        raw_sha256=expected,
        custody="LACRE NÃO COMPROVADO",
        use="Somente avaliação retrospectiva virtual",
    )
    _publish_csv(vault / "metrics.csv", report["records"])
    _publish_csv(vault / "regimes.csv", report["regimes"])
    write_json(vault / "report.json", report)
    audit(
        "COMPLETE",
        {
            name: sha256((vault / name).read_bytes())
            for name in ("report.json", "metrics.csv", "regimes.csv")
        },
    )


def custodian(vault: Path) -> str:
    if (
        sys.platform != "win32"
        or vault.resolve() != vault
        or vault.is_relative_to(ROOT)
        or not vault.is_dir()
    ):
        raise ValueError("Exigido diretório externo no perfil Windows do custodiante")
    # A ACL deve permitir acesso apenas ao SID atual e ao sistema.
    script = """
    $ErrorActionPreference='Stop'
    $sid=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $folder=Join-Path ([Environment]::GetFolderPath('UserProfile')) 'QuantLab-EXP-001-HR'
    if ($folder -ne $env:QUANTLAB_HR_VAULT) {exit 1}
    $acl=Get-Acl -LiteralPath $folder
    if (-not $acl.AreAccessRulesProtected -or $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value -ne $sid) {exit 1}
    foreach ($rule in $acl.GetAccessRules($true,$true,[System.Security.Principal.SecurityIdentifier])) {
        if ($rule.AccessControlType -eq 'Allow' -and $rule.IdentityReference.Value -notin @($sid,'S-1-5-18')) {exit 1}
    }
    Write-Output $sid
    """
    return subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        text=True,
        env={**os.environ, "QUANTLAB_HR_VAULT": str(vault)},
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "open"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if (args.action == "open") != bool(args.manifest_sha256):
        parser.error("--manifest-sha256 é exclusivo e obrigatório na abertura")
    plan = preflight(args.commit)
    vault = Path.home() / VAULT_NAME
    sid = custodian(vault)
    identity = {
        "experiment": "EXP-001",
        "block": "HR",
        "commit": args.commit,
        "plan_sha256": sha256(encoded(plan)),
        "custodian_sid": sid,
        "engine": "VectorBT",
        "engine_version": version("vectorbt"),
        "seed": SEED,
    }
    run_id = uuid4().hex
    parent_id = run_id

    def audit(status: str, details: Row) -> None:
        nonlocal parent_id
        event_id = run_id if status == "REQUEST" else uuid4().hex
        if status in {"START", "MATCH_START"}:
            parent_id = event_id
        event = {
            **identity,
            "run_id": run_id,
            "id": event_id,
            "parent_id": None
            if status == "REQUEST"
            else parent_id
            if status in {"RESULT", "MATCH_RESULT", "ABORTED"}
            else run_id,
            "utc": datetime.now(UTC).isoformat(),
            "purpose": args.action,
            "status": status,
            "details": details,
        }
        with (vault / "access.jsonl").open("ab") as stream:
            stream.write(encoded(event) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    audit("REQUEST", {"expected": args.manifest_sha256})
    try:
        if args.action == "collect":
            digest = collect(vault, identity, audit)
            audit("COLLECTED", {"manifest_sha256": digest})
            print(digest)
        else:
            open_once(vault, identity, args.manifest_sha256, warmup(), plan, audit)
    except BaseException as error:
        audit(
            "ABORTED",
            {
                "error": repr(error),
                "status": "INVALIDADA"
                if args.action == "open"
                and (vault / "opening.lock").exists()
                and not (vault / "report.json").exists()
                else "INTERROMPIDA",
            },
        )
        raise


if __name__ == "__main__":
    main()
