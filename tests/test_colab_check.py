"""Tests of docs/colab_check.md: its reference values are the committed notebook outputs (G2)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src import data

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "colab_check.md"
NOTEBOOKS = {
    "01": ROOT / "notebooks" / "01_lead_time_forecast.ipynb",
    "02": ROOT / "notebooks" / "02_quantum_optimization.ipynb",
}


def _outputs(path: Path) -> str:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    texts = []
    for cell in cells:
        for out in cell.get("outputs", []):
            texts.append("".join(out.get("text", "")) + "".join(out.get("data", {}).get("text/plain", "")))
    return "\n".join(texts)


def _rows(section: str) -> list[list[str]]:
    text = DOC.read_text(encoding="utf-8")
    body = text.split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in body.splitlines() if line.startswith("|") and not re.match(r"\|[:\- |]+\|$", line)]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[1:]]


def test_every_control_value_is_printed_by_its_notebook():
    # A value is a whole printed field (lines hold fields separated by " | "), or the start of one
    # up to a comma: "qubits: 1" must not pass for "qubits: 11".
    rows = _rows("Control values")
    assert len(rows) == 17
    outputs = {key: _outputs(path) for key, path in NOTEBOOKS.items()}
    for notebook, value, *_ in rows:
        match = re.fullmatch(r"`(.+)`", value)
        assert match, value
        printed = re.compile(rf"(?:^| \| ){re.escape(match.group(1))}(?=$|,| \|)", re.M)
        assert printed.search(outputs[notebook]), (notebook, match.group(1))


def test_every_control_value_waits_for_its_colab_reading():
    # The Colab column is filled by hand after a run on Colab; until then it says so.
    rows = _rows("Control values")
    for row in rows:
        assert len(row) == 3, row
        assert row[2] in ("to record", "same") or re.fullmatch(r"`[^|]+`", row[2]), row
    # A recorded column needs the commit Colab ran, written under Provenance.
    if any(row[2] != "to record" for row in rows):
        assert "commit run on Colab:" in DOC.read_text(encoding="utf-8")


def test_seed_and_size_are_the_ones_of_the_code():
    text = DOC.read_text(encoding="utf-8")
    assert f"`SEED = {data.SEED}`" in text
    assert f"`N_ORDERS = {data.N_ORDERS}`" in text


@pytest.mark.parametrize("package", ["numpy", "pandas", "scipy", "scikit-learn", "qiskit", "qiskit-aer"])
def test_versions_are_the_pinned_ones(package):
    pinned = re.search(rf"^{re.escape(package)}==(\S+)$", (ROOT / "requirements.txt").read_text(), re.M).group(1)
    assert f"`{package}=={pinned}`" in DOC.read_text(encoding="utf-8")
