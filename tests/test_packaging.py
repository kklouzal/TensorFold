"""Every CUDA source and data file under src ships in the wheel: pyproject's package-data names it (#66)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = {".cu", ".cuh", ".cpp", ".json", ".txt"}       # what the engines read or build at run time


def unlisted(pyproject: str, src: Path) -> list[str]:
    table = tomllib.loads(pyproject)["tool"]["setuptools"]["package-data"]
    declared = {
        path
        for package, patterns in table.items()
        for pattern in patterns
        for path in src.joinpath(*package.split(".")).glob(pattern)
    }
    return [
        str(path.relative_to(src))
        for path in sorted((src / "tensorfold").rglob("*"))
        if path.is_file() and path.suffix in SHIPPED and path not in declared
    ]


def test_package_data_covers_every_runtime_file():
    assert unlisted((ROOT / "pyproject.toml").read_text(), ROOT / "src") == []
