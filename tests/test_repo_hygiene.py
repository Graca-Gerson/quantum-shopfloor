"""Repository hygiene checks that must hold on every operating system.

They guard the rules that keep the public repository safe and reproducible:
pinned dependencies, an ``.env.example`` with variable names only, no absolute
local paths in versioned text files, and LF line endings for data files.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".csv", ".json", ".ipynb"}


def _tracked_files() -> list[Path]:
    """Files tracked by git; falls back to a walk when git metadata is unavailable."""
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout
        files = [ROOT / line for line in out.splitlines() if line]
        if files:
            return files
    except (OSError, subprocess.CalledProcessError):
        pass
    ignored = {".git", ".venv", "__pycache__", ".pytest_cache"}
    return [p for p in ROOT.rglob("*") if p.is_file() and not ignored.intersection(p.parts)]


def test_requirements_are_fully_pinned() -> None:
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines, "requirements.txt must list the dependencies"
    unpinned = [line for line in lines if not re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[0-9][0-9A-Za-z.\-+]*", line)]
    assert unpinned == [], f"every dependency must be pinned with '==': {unpinned}"


def test_env_example_has_names_only() -> None:
    entries = [
        line.strip()
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    names = {entry.split("=", 1)[0] for entry in entries}
    assert {"IBM_QUANTUM_TOKEN", "IBM_QUANTUM_INSTANCE"} <= names
    with_values = [entry for entry in entries if entry.split("=", 1)[1:] not in ([], [""])]
    assert with_values == [], "the .env.example must not carry any value"


# Temporary-folder prefixes are assembled from parts so that this file does not itself contain
# the literal paths that the local commit hooks reject.
VAR = "/" + "var/"


@pytest.mark.parametrize(
    "pattern",
    [
        r"/Users/[A-Za-z0-9._-]+",
        r"/home/[A-Za-z0-9._-]+/",
        r"[A-Za-z]:(\\)+Users(\\)+",
        VAR + "folders/",
        "/private" + VAR,
        VAR + "tmp/",
        r"(^|[^A-Za-z0-9._-])/tmp/[A-Za-z0-9._-]",
        r"AppData(\\)+Local(\\)+Temp",
    ],
)
def test_no_absolute_local_paths(pattern: str) -> None:
    regex = re.compile(pattern)
    offenders = []
    for path in _tracked_files():
        if path.suffix.lower() not in TEXT_SUFFIXES or not path.exists():
            continue
        if path.name == "test_repo_hygiene.py":
            continue  # this file holds the patterns themselves
        if regex.search(path.read_text(encoding="utf-8", errors="ignore")):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []


def test_data_and_text_files_use_lf_in_gitattributes() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"^\*\s+text=auto\s+eol=lf\s*$", attributes, flags=re.MULTILINE)
    assert re.search(r"^\*\.csv\s+text\s+eol=lf\s*$", attributes, flags=re.MULTILINE)


def test_license_is_mit_with_author() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "Gerson Ferreira da Graca" in text


def test_every_third_party_import_of_the_code_is_a_pinned_requirement() -> None:
    # A module imported directly must be pinned directly, not reached through another package.
    import ast
    import sys
    from importlib.metadata import packages_distributions

    pinned = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            pinned.add(line.split("==")[0].lower().replace("_", "-"))
    distributions = packages_distributions()
    missing = set()
    for path in [*(ROOT / "src").glob("*.py"), *(ROOT / "scripts").glob("*.py"), *(ROOT / "app").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top in sys.stdlib_module_names or top in ("src", "scripts", "app"):
                    continue
                dists = {d.lower().replace("_", "-") for d in distributions.get(top, [top])}
                if not dists & pinned:
                    missing.add(f"{path.name}: {top}")
    assert missing == set()
