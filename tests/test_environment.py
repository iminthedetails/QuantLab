from pathlib import Path

import quantlab


def test_imports_local_package() -> None:
    package_file = quantlab.__file__
    assert package_file is not None
    project_root = Path(__file__).resolve().parents[1]
    assert Path(package_file).resolve() == project_root / "src/quantlab/__init__.py"
