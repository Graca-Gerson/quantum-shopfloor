"""Tests for the synthetic order history (src/data.py).

The data are fictional. These tests pin reproducibility (same bytes on every OS),
valid ranges, and the distribution properties the rest of the project relies on.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data

ROOT = Path(__file__).resolve().parents[1]

# SHA-256 of data.to_canonical_csv(data.generate_orders()). Pinned on macOS arm64 and
# confirmed by CI on Ubuntu and Windows. A change here means the generator changed.
EXPECTED_SHA256 = "965f3f9d0d35bee376e376bc0becfe4c0eb3be33abdfd74f5b9e87432ae322ab"


@pytest.fixture(scope="module")
def orders() -> pd.DataFrame:
    return data.generate_orders()


def test_has_expected_size_and_columns(orders: pd.DataFrame) -> None:
    assert len(orders) == data.N_ORDERS == 2000
    assert list(orders.columns) == data.COLUMNS


def test_is_deterministic(orders: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(orders, data.generate_orders())


def test_different_seed_changes_data(orders: pd.DataFrame) -> None:
    assert not orders.equals(data.generate_orders(seed=data.SEED + 1))


def test_canonical_csv_hash_is_pinned(orders: pd.DataFrame) -> None:
    text = data.to_canonical_csv(orders)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != EXPECTED_SHA256:
        # Diagnose instead of failing blind: show the first line that differs from the versioned file
        # (a one-ULP difference in log/sin/gamma across platforms would show up at a rounding boundary).
        reference = (ROOT / "data" / "orders.csv").read_text(encoding="utf-8").splitlines()
        for i, (got, want) in enumerate(zip(text.splitlines(), reference, strict=True)):
            if got != want:
                pytest.fail(f"hash changed; first differing line {i}:\n generated: {got}\n versioned: {want}")
    assert digest == EXPECTED_SHA256


def test_versioned_csv_matches_generator(orders: pd.DataFrame) -> None:
    on_disk = (ROOT / "data" / "orders.csv").read_bytes().decode("utf-8")
    assert on_disk == data.to_canonical_csv(orders)


def test_order_ids_follow_release_order(orders: pd.DataFrame) -> None:
    assert orders["order_id"].is_unique
    assert orders["release_date"].is_monotonic_increasing
    assert orders["order_id"].tolist() == [f"OP-{i:05d}" for i in range(1, len(orders) + 1)]


def test_release_window(orders: pd.DataFrame) -> None:
    release = pd.to_datetime(orders["release_date"])
    assert release.min() >= pd.Timestamp(data.START_DATE)
    assert release.max() <= pd.Timestamp(data.END_DATE)
    expected_day = (release - pd.Timestamp(data.START_DATE)).dt.days
    assert (orders["release_day"] == expected_day).all()


def test_valid_ranges(orders: pd.DataFrame) -> None:
    assert orders["quantity"].between(data.QUANTITY_MIN, data.QUANTITY_MAX).all()
    assert orders["shop_load_pct"].between(data.LOAD_MIN, data.LOAD_MAX).all()
    assert orders["supplier_delay_days"].between(0, data.SUPPLIER_DELAY_MAX).all()
    assert set(orders["customer_tier"]) == set(data.TIER_PROBS)
    assert set(orders["family"]) == set(data.FAMILIES)
    for family, spec in data.FAMILIES.items():
        rows = orders[orders["family"] == family]
        assert rows["n_operations"].between(spec["ops_min"], spec["ops_max"]).all(), family
        assert (rows["registered_lead_time_days"] == spec["registered_lead_time_days"]).all(), family
    assert (orders["due_days"] >= 1).all()
    assert (orders["real_lead_time_days"] > 0).all()


def test_dates_are_consistent(orders: pd.DataFrame) -> None:
    release = pd.to_datetime(orders["release_date"])
    due = pd.to_datetime(orders["due_date"])
    assert ((due - release).dt.days == orders["due_days"]).all()
    late = orders["real_lead_time_days"] > orders["due_days"]
    assert (orders["late"] == late).all()
    delay = (orders["real_lead_time_days"] - orders["due_days"]).clip(lower=0).round(2)
    assert np.allclose(orders["actual_delay_days"], delay)


def test_registered_lead_time_underestimates_on_average(orders: pd.DataFrame) -> None:
    ratio = orders["real_lead_time_days"] / orders["registered_lead_time_days"]
    assert 1.05 <= ratio.mean() <= 1.35


def test_late_share_is_a_real_problem_but_not_the_norm(orders: pd.DataFrame) -> None:
    assert 0.25 <= orders["late"].mean() <= 0.50


def test_shop_load_effect_is_nonlinear(orders: pd.DataFrame) -> None:
    gap = orders["real_lead_time_days"] - orders["registered_lead_time_days"]
    # Contiguous bands covering the whole range: [40, 70), [70, 85), [85, 100].
    load = orders["shop_load_pct"]
    low = gap[load < 70].mean()
    mid = gap[(load >= 70) & (load < 85)].mean()
    high = gap[load >= 85].mean()
    assert (load < 70).sum() + ((load >= 70) & (load < 85)).sum() + (load >= 85).sum() == len(orders)
    assert low < mid < high
    # Convex: the step from mid to high load is larger than from low to mid.
    assert (high - mid) > (mid - low)


def test_supplier_and_complexity_push_lead_time_up(orders: pd.DataFrame) -> None:
    gap = orders["real_lead_time_days"] - orders["registered_lead_time_days"]
    assert np.corrcoef(orders["supplier_delay_days"], gap)[0, 1] > 0.2
    excess_ops = orders["n_operations"] - orders["family"].map(
        {f: (s["ops_min"] + s["ops_max"]) / 2 for f, s in data.FAMILIES.items()}
    )
    assert np.corrcoef(excess_ops, gap)[0, 1] > 0.05


def test_noise_keeps_the_problem_honest(orders: pd.DataFrame) -> None:
    # Even the true generating rule cannot explain every order: noise is part of the design.
    assert 0.0 < data.NOISE_SD_FRACTION < 0.3


def test_tier_shares(orders: pd.DataFrame) -> None:
    shares = orders["customer_tier"].value_counts(normalize=True)
    for tier, prob in data.TIER_PROBS.items():
        assert abs(shares[tier] - prob) < 0.04, tier
