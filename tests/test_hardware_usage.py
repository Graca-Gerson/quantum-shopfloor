"""Tests of the quantum time the real run used, as read from the IBM Quantum platform."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_ibm  # noqa: E402

USAGE_PATH = ROOT / "results" / "hardware_usage.json"
GUT_DOC = ROOT / "docs" / "management" / "gut_matrix.md"


@pytest.fixture(scope="module")
def usage() -> dict:
    return json.loads(USAGE_PATH.read_text(encoding="utf-8"))


def test_usage_file_has_only_the_expected_fields(usage):
    # Quota numbers only: no account, instance or organization field can slip in.
    assert set(usage) == {
        "source",
        "read_on",
        "seconds_per_ru",
        "cycle_ru",
        "used_ru",
        "remaining_ru",
        "estimated_quantum_seconds",
    }


def test_usage_is_consistent_with_the_quota_of_the_script(usage):
    assert usage["cycle_ru"] * usage["seconds_per_ru"] == run_ibm.QUOTA_SECONDS
    assert usage["used_ru"] + usage["remaining_ru"] == pytest.approx(usage["cycle_ru"])
    # The conservative estimate printed before submission was above what was used.
    assert 0 < usage["used_ru"] * usage["seconds_per_ru"] < usage["estimated_quantum_seconds"]


def _gut_r1_line() -> str:
    lines = [line for line in GUT_DOC.read_text(encoding="utf-8").splitlines() if line.startswith("- **R1")]
    assert len(lines) == 1
    return lines[0]


def test_gut_reading_of_r1_quotes_the_measured_usage(usage):
    # The numbers in the prose are checked against the data file, so they cannot drift.
    line = _gut_r1_line()
    used_s = usage["used_ru"] * usage["seconds_per_ru"]
    expected = [
        f"{usage['used_ru']:.2f} RU",
        f"about {used_s:.0f} s",
        f"{usage['estimated_quantum_seconds']:.1f} s",
        f"{usage['remaining_ru']:.2f} RU",
    ]
    for text in expected:
        assert text in line, text
    # No other number of seconds or RU is typed by hand on that line.
    quoted = set(re.findall(r"\d+(?:\.\d+)? (?:RU|s)\b", line))
    assert quoted <= {e.removeprefix("about ") for e in expected} | {f"{usage['cycle_ru']:.0f} RU"}
