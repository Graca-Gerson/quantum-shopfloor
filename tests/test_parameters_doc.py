"""Doc-versus-code drift test for docs/parameters.md (quality gate G2, parameters part).

Every table row of the form | `module.NAME` | value | reason | must match the constant in
the code. A parameter changed in the code without updating its documented reason fails here.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "parameters.md"
ROW = re.compile(r"^\|\s*`(?P<ref>[a-z_]+\.[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])?)`\s*\|\s*`(?P<value>[^`]+)`\s*\|(?P<why>[^|]+)\|", re.M)

# Constants that must be documented (one row each).
REQUIRED = {
    "data": ["SEED", "N_ORDERS", "START_DATE", "END_DATE", "FAMILY_PROBS", "TIER_PROBS", "DUE_BUFFER_DAYS",
             "LOAD_KNEE_PCT", "LOAD_EFFECT", "SUPPLIER_PASS_THROUGH", "OPS_EFFECT_DAYS", "QUANTITY_EFFECT_DAYS",
             "NOISE_SD_FRACTION", "MIN_LEAD_FRACTION", "FAMILIES", "QUANTITY_MIN", "QUANTITY_MAX", "QUANTITY_MEDIAN",
             "QUANTITY_LOG_SD", "LOAD_MIN", "LOAD_MAX", "LOAD_BASE_PCT", "LOAD_SEASON_AMPLITUDE_PCT", "LOAD_TREND_PCT",
             "LOAD_NOISE_SD_PCT", "SUPPLIER_DELAY_MAX", "SUPPLIER_DELAY_SHAPE", "SUPPLIER_DELAY_SCALE"],
    "forecast": ["TRAIN_SHARE", "VALIDATION_SHARE", "SUCCESS_MAE_RATIO", "FAILURE_MAE_RATIO", "SUCCESS_BA_GAIN"],
    "order_book": ["N_ORDERS_IN_BOOK", "N_BOOKS", "BLOCK_HOURS", "CAPACITY_BLOCKS", "OPERATIONS_PER_BLOCK",
                   "MAX_BLOCKS", "DAYS_SAVED_PER_BLOCK", "DELAY_COST_BY_TIER"],
}


def _rows() -> dict[str, tuple[str, str]]:
    return {m["ref"]: (m["value"].strip(), m["why"].strip()) for m in ROW.finditer(DOC.read_text(encoding="utf-8"))}


def test_every_required_constant_is_documented() -> None:
    rows = _rows()
    missing = [f"{mod}.{name}" for mod, names in REQUIRED.items() for name in names if f"{mod}.{name}" not in rows]
    assert missing == []


@pytest.mark.parametrize("ref", sorted(_rows()))
def test_documented_value_matches_code(ref: str) -> None:
    value, why = _rows()[ref]
    module_name, name = ref.split(".", 1)
    actual = getattr(importlib.import_module(f"src.{module_name}"), name)
    assert ast.literal_eval(value) == actual, f"{ref}: doc says {value}, code has {actual!r}"
    assert len(why) >= 25, f"{ref}: the reason must be written out"
