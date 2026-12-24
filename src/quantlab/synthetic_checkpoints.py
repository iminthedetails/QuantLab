"""Identidade e publicação atômica da validação sintética local."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from quantlab.execution import Matrix


def encoded(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def write_json(path: Path, value: object) -> None:
    """O destino anterior permanece intacto até a substituição no mesmo volume."""
    temp: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temp = Path(stream.name)
            stream.write(encoded(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run_identity(
    settings: dict[str, object], inputs: list[tuple[str, Matrix]]
) -> dict[str, object]:
    package = Path(__file__).resolve().parent
    sources = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.glob("*.py"))
    }
    dataset = [
        (name, values.shape, values.dtype.str, sha256(values.tobytes()).hexdigest())
        for name, values in inputs
    ]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=package, text=True
    ).strip()
    identity: dict[str, object] = {
        "schema": 1,
        "git_commit": commit,
        "source_sha256": sha256(encoded(sources)).hexdigest(),
        "dataset_sha256": sha256(encoded(dataset)).hexdigest(),
        "settings_sha256": sha256(encoded(settings)).hexdigest(),
        "python": sys.version,
        "dependencies": {
            key: version(key)
            for key in ("numpy", "vectorbt", "pandas", "numba", "llvmlite")
        },
    }
    identity["run_id"] = sha256(encoded(identity)).hexdigest()
    return identity


def prepare_directory(
    output: Path, manifest: dict[str, object], *, resume: bool
) -> Path:
    directory = output.with_name(output.name + ".checkpoints")
    path = directory / "manifest.json"
    if resume:
        if not path.is_file() or path.read_bytes().strip() != encoded(manifest):
            raise ValueError("Manifesto ausente ou incompatível com a execução")
    else:
        if output.exists() or path.exists():
            raise ValueError("Saída existente. Use --resume ou outro --output")
        directory.mkdir(parents=True, exist_ok=False)
        write_json(path, manifest)
    return directory
