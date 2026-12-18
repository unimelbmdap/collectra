"""Collectra is Apache-2.0, so its code must not import the AGPL YOLO packages."""

import ast
from pathlib import Path

AGPL_PACKAGES = {"ultralytics", "drawyolo"}
ROOT = Path(__file__).resolve().parents[2]


def imported_packages(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_no_module_imports_ultralytics_or_drawyolo():
    offenders = {
        str(path.relative_to(ROOT)): sorted(imported_packages(path) & AGPL_PACKAGES)
        for folder in ("collectra", "utils")
        for path in (ROOT / folder).rglob("*.py")
        if imported_packages(path) & AGPL_PACKAGES
    }
    assert offenders == {}
