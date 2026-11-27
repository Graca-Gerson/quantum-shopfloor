"""Synthetic order history for the fictional "Example Factory".

Every value here is invented. The generating rule below is a hypothesis written by the
author to make the "registered lead time" problem visible: the real lead time drifts away
from the master-data value because of shop load (non-linearly), late raw material,
order complexity and plain noise. A model trained on these data may simply learn this
rule back, so its accuracy says nothing about real factories.

Units: days for every time quantity. Values are rounded to 2 decimals so the canonical
CSV is byte-identical on every operating system.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 2026
N_ORDERS = 2000
START_DATE = "2025-01-02"
END_DATE = "2026-10-30"

# Product families: registered lead time (master data, fixed per family) and the usual
# range of routing operations.
FAMILIES: dict[str, dict[str, int]] = {
    "brackets": {"registered_lead_time_days": 6, "ops_min": 3, "ops_max": 5},
    "shafts": {"registered_lead_time_days": 8, "ops_min": 4, "ops_max": 7},
    "housings": {"registered_lead_time_days": 10, "ops_min": 5, "ops_max": 9},
    "assemblies": {"registered_lead_time_days": 14, "ops_min": 8, "ops_max": 14},
}
FAMILY_PROBS = {"brackets": 0.30, "shafts": 0.25, "housings": 0.25, "assemblies": 0.20}

TIER_PROBS = {"A": 0.20, "B": 0.50, "C": 0.30}
# Extra days quoted on top of the registered lead time, by customer tier (inclusive range).
# Strategic customers (A) get tighter promises.
DUE_BUFFER_DAYS = {"A": (0, 2), "B": (1, 4), "C": (2, 6)}

QUANTITY_MIN = 10
QUANTITY_MAX = 500
QUANTITY_MEDIAN = 100.0  # lognormal median (pieces)
QUANTITY_LOG_SD = 0.6  # lognormal spread
LOAD_MIN = 40.0
LOAD_MAX = 100.0
LOAD_BASE_PCT = 72.0  # average shop load
LOAD_SEASON_AMPLITUDE_PCT = 12.0  # yearly cycle
LOAD_TREND_PCT = 6.0  # slow growth over the whole history
LOAD_NOISE_SD_PCT = 7.0  # day-to-day variation
SUPPLIER_DELAY_MAX = 8.0
SUPPLIER_DELAY_SHAPE = 2.0  # gamma shape
SUPPLIER_DELAY_SCALE = 0.8  # gamma scale (days); mean = shape x scale = 1.6 days

# Generating rule (hypothesis of the simulated base).
LOAD_KNEE_PCT = 70.0  # congestion starts to bite above this load
LOAD_EFFECT = 0.6  # fraction of the registered lead time added at 100 % load (quadratic)
SUPPLIER_PASS_THROUGH = 0.7  # share of the supplier's historical delay that reaches the order
OPS_EFFECT_DAYS = 0.35  # days per operation above the family's typical routing
QUANTITY_EFFECT_DAYS = 0.6  # days per unit of log(quantity / 100)
NOISE_SD_FRACTION = 0.12  # noise sd as a fraction of the registered lead time
MIN_LEAD_FRACTION = 0.5  # a real lead time never drops below half of the registered one

COLUMNS = [
    "order_id",
    "family",
    "quantity",
    "n_operations",
    "shop_load_pct",
    "supplier_delay_days",
    "customer_tier",
    "release_date",
    "release_day",
    "due_days",
    "due_date",
    "registered_lead_time_days",
    "real_lead_time_days",
    "completion_date",
    "actual_delay_days",
    "late",
]

# Fields that only exist after the order is finished. Never usable as forecast features.
POST_RELEASE_COLUMNS = ["real_lead_time_days", "completion_date", "actual_delay_days", "late"]


def _shop_load(release_day: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shop load at release (%): yearly seasonality, a slow upward trend and daily noise.

    Parameters
    ----------
    release_day : numpy.ndarray
        Day index of each release, counted from ``START_DATE``.
    rng : numpy.random.Generator
        Random generator (consumed in a fixed order, so the data are reproducible).

    Returns
    -------
    numpy.ndarray
        Load in percent, clipped to ``[LOAD_MIN, LOAD_MAX]``.
    """
    season = LOAD_SEASON_AMPLITUDE_PCT * np.sin(2.0 * np.pi * release_day / 365.0)
    trend = LOAD_TREND_PCT * release_day / release_day.max()
    noise = rng.normal(0.0, LOAD_NOISE_SD_PCT, size=release_day.size)
    return np.clip(LOAD_BASE_PCT + season + trend + noise, LOAD_MIN, LOAD_MAX)


def generate_orders(seed: int = SEED, n_orders: int = N_ORDERS) -> pd.DataFrame:
    """Generate the fictional order history, sorted by release date.

    Parameters
    ----------
    seed : int, optional
        Seed of every random draw (default 2026).
    n_orders : int, optional
        Number of orders (default 2,000).

    Returns
    -------
    pandas.DataFrame
        One row per order with the columns in ``COLUMNS``. Times are in days; dates are ISO
        strings. ``POST_RELEASE_COLUMNS`` are only known after the order finishes.

    Notes
    -----
    The real lead time is the hypothesis of this simulated base::

        real = registered + congestion + 0.7 * supplier delay + complexity + size + noise

    floored at half the registered lead time. Each term is explained where it is computed.
    The order of the random draws is part of the data's identity (a test pins the CSV hash),
    so new draws must go at the end.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(START_DATE)
    span = (pd.Timestamp(END_DATE) - start).days

    release_day = np.sort(rng.integers(0, span + 1, size=n_orders))
    families = rng.choice(list(FAMILY_PROBS), size=n_orders, p=list(FAMILY_PROBS.values()))
    tiers = rng.choice(list(TIER_PROBS), size=n_orders, p=list(TIER_PROBS.values()))

    quantity = np.clip(
        np.round(rng.lognormal(np.log(QUANTITY_MEDIAN), QUANTITY_LOG_SD, size=n_orders)), QUANTITY_MIN, QUANTITY_MAX
    )
    ops_min = np.array([FAMILIES[f]["ops_min"] for f in families])
    ops_max = np.array([FAMILIES[f]["ops_max"] for f in families])
    n_ops = rng.integers(ops_min, ops_max + 1)
    load = np.round(_shop_load(release_day, rng), 1)
    supplier = np.round(
        np.clip(rng.gamma(SUPPLIER_DELAY_SHAPE, SUPPLIER_DELAY_SCALE, size=n_orders), 0.0, SUPPLIER_DELAY_MAX), 2
    )
    registered = np.array([FAMILIES[f]["registered_lead_time_days"] for f in families], dtype=float)

    # Congestion: queues barely grow below the knee (70 % load) and grow quadratically above
    # it, up to LOAD_EFFECT x registered at 100 % load. This is the non-linear effect that the
    # registered lead time ignores and a model can learn.
    congestion = LOAD_EFFECT * registered * (np.maximum(load - LOAD_KNEE_PCT, 0.0) / (100.0 - LOAD_KNEE_PCT)) ** 2
    # Complexity: each operation above the family's typical routing (the middle of its range)
    # adds queue and setup time; a shorter routing than usual saves time.
    complexity = OPS_EFFECT_DAYS * (n_ops - (ops_min + ops_max) / 2.0)
    # Size: bigger batches take longer, with a diminishing (logarithmic) effect; zero at the
    # median order of 100 pieces.
    size_effect = QUANTITY_EFFECT_DAYS * np.log(quantity / QUANTITY_MEDIAN)
    # Noise proportional to the registered lead time: long orders vary more in absolute days,
    # and even the true rule cannot predict every order.
    noise = rng.normal(0.0, NOISE_SD_FRACTION * registered)
    # Late raw material: 70 % of the supplier's historical delay reaches the order (the rest is
    # absorbed by slack in the routing). The floor keeps noise from producing absurdly short
    # lead times.
    real = registered + congestion + SUPPLIER_PASS_THROUGH * supplier + complexity + size_effect + noise
    real = np.round(np.maximum(real, MIN_LEAD_FRACTION * registered), 2)

    # Due date = registered lead time + a buffer by customer tier. Because the promise is built
    # on the registered value plus a non-negative buffer, the registered lead time alone never
    # predicts a delay: that is why its balanced accuracy is exactly 0.50.

    low = np.array([DUE_BUFFER_DAYS[t][0] for t in tiers])
    high = np.array([DUE_BUFFER_DAYS[t][1] for t in tiers])
    due_days = registered.astype(int) + rng.integers(low, high + 1)

    release = start + pd.to_timedelta(release_day, unit="D")
    due = release + pd.to_timedelta(due_days, unit="D")
    completion = release + pd.to_timedelta(np.ceil(real), unit="D")

    frame = pd.DataFrame(
        {
            "order_id": [f"OP-{i:05d}" for i in range(1, n_orders + 1)],
            "family": families,
            "quantity": quantity.astype(int),
            "n_operations": n_ops.astype(int),
            "shop_load_pct": load,
            "supplier_delay_days": supplier,
            "customer_tier": tiers,
            "release_date": release.strftime("%Y-%m-%d"),
            "release_day": release_day.astype(int),
            "due_days": due_days.astype(int),
            "due_date": due.strftime("%Y-%m-%d"),
            "registered_lead_time_days": registered.astype(int),
            "real_lead_time_days": real,
            "completion_date": completion.strftime("%Y-%m-%d"),
            "actual_delay_days": np.round(np.maximum(real - due_days, 0.0), 2),
            "late": real > due_days,
        }
    )
    return frame[COLUMNS]


def to_canonical_csv(frame: pd.DataFrame) -> str:
    """Serialize with fixed formatting and LF line endings (same bytes on every OS).

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`generate_orders`.

    Returns
    -------
    str
        CSV text with two-decimal floats and LF line endings.
    """
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.2f")


def write_orders(path: str = "data/orders.csv") -> None:
    """Regenerate the versioned CSV.

    Parameters
    ----------
    path : str, optional
        Destination (default ``data/orders.csv``).
    """
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(to_canonical_csv(generate_orders()))


if __name__ == "__main__":
    write_orders()
