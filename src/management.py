"""Project management records: ``docs/management/tasks.csv`` is the single source.

The schedule (Gantt), the GUT matrix and every other management table are generated from
this file, and a test fails when a document drifts from it. The CSV holds three kinds of
record: ``task`` (QS-NN), ``deliverable`` (EN) and ``risk`` (RN).

Dates are ISO calendar dates. ``baseline_*`` keeps the date first planned; ``planned_*`` is
the current plan (equal to the baseline while nothing is re-planned). Statuses record the
state after the pull request that ships the file is merged.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANAGEMENT_DIR = ROOT / "docs" / "management"
TASKS_PATH = MANAGEMENT_DIR / "tasks.csv"

KINDS = ("task", "deliverable", "risk")
WORKSTREAMS = ("foundation", "ai", "quantum", "demo-docs", "publication")
SESSIONS = ("S1", "S2")
LEVELS = ("low", "medium", "high", "critical")
# Allowed status per kind: tasks and deliverables move to "done"; risks are closed.
STATUSES = {
    "task": ("pending", "in_progress", "done"),
    "deliverable": ("pending", "done"),
    "risk": ("open", "mitigated", "closed"),
}
GUT_MIN, GUT_MAX = 1, 5


@dataclasses.dataclass(frozen=True)
class Record:
    """One row of ``tasks.csv``.

    Attributes
    ----------
    kind : str
        ``"task"``, ``"deliverable"`` or ``"risk"``.
    code : str
        Unique code (``QS-NN``, ``EN`` or ``RN``).
    title : str
        Short description in English.
    workstream : str
        One of :data:`WORKSTREAMS`.
    session : str or None
        Working session (``"S1"``, ``"S2"``) or None when the task is not a coding session.
    baseline_start, baseline_end, planned_start, planned_end : datetime.date
        First planned and current dates (a deliverable or risk uses its deadline for both).
    status : str
        One of :data:`STATUSES` for the kind.
    priority : str or None
        Task priority (one of :data:`LEVELS`); None for deliverables and risks.
    probability, impact : str or None
        Risk probability and impact (one of :data:`LEVELS`); None for the other kinds.
    gravity, urgency, tendency : int or None
        GUT scores from 1 to 5, risks only.
    """

    kind: str
    code: str
    title: str
    workstream: str
    session: str | None
    baseline_start: dt.date
    baseline_end: dt.date
    planned_start: dt.date
    planned_end: dt.date
    status: str
    priority: str | None
    probability: str | None
    impact: str | None
    gravity: int | None
    urgency: int | None
    tendency: int | None


def _optional(value: str) -> str | None:
    return value or None


def _optional_int(value: str) -> int | None:
    return int(value) if value else None


def load_records(path: Path = TASKS_PATH) -> list[Record]:
    """Read ``tasks.csv`` into records, in file order.

    Parameters
    ----------
    path : pathlib.Path, optional
        CSV file; defaults to :data:`TASKS_PATH`.

    Returns
    -------
    list of Record
        One record per row. Values are parsed but not validated (see :func:`validate`).
    """
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        Record(
            kind=row["kind"],
            code=row["code"],
            title=row["title"],
            workstream=row["workstream"],
            session=_optional(row["session"]),
            baseline_start=dt.date.fromisoformat(row["baseline_start"]),
            baseline_end=dt.date.fromisoformat(row["baseline_end"]),
            planned_start=dt.date.fromisoformat(row["planned_start"]),
            planned_end=dt.date.fromisoformat(row["planned_end"]),
            status=row["status"],
            priority=_optional(row["priority"]),
            probability=_optional(row["probability"]),
            impact=_optional(row["impact"]),
            gravity=_optional_int(row["gravity"]),
            urgency=_optional_int(row["urgency"]),
            tendency=_optional_int(row["tendency"]),
        )
        for row in rows
    ]


def validate(records: list[Record]) -> None:
    """Check every record against the vocabulary and the date rules.

    Parameters
    ----------
    records : list of Record
        Records as read by :func:`load_records`.

    Raises
    ------
    ValueError
        On the first broken rule, naming the record code and the field.
    """
    seen: set[str] = set()
    for r in records:
        if r.code in seen:
            raise ValueError(f"{r.code}: duplicate code")
        seen.add(r.code)
        if r.kind not in KINDS:
            raise ValueError(f"{r.code}: kind {r.kind!r} not in {KINDS}")
        if r.workstream not in WORKSTREAMS:
            raise ValueError(f"{r.code}: workstream {r.workstream!r} not in {WORKSTREAMS}")
        if r.session is not None and r.session not in SESSIONS:
            raise ValueError(f"{r.code}: session {r.session!r} not in {SESSIONS}")
        if r.status not in STATUSES[r.kind]:
            raise ValueError(f"{r.code}: status {r.status!r} not in {STATUSES[r.kind]}")
        for start, end in ((r.baseline_start, r.baseline_end), (r.planned_start, r.planned_end)):
            if end < start:
                raise ValueError(f"{r.code}: end {end} before start {start}")
        # Each kind carries its own fields and nothing else, so a value never lands in the wrong column.
        _check_level(r, "priority", required=r.kind == "task")
        _check_level(r, "probability", required=r.kind == "risk")
        _check_level(r, "impact", required=r.kind == "risk")
        for name in ("gravity", "urgency", "tendency"):
            score = getattr(r, name)
            if r.kind != "risk":
                if score is not None:
                    raise ValueError(f"{r.code}: {name} is only for risks")
            elif score is None or not GUT_MIN <= score <= GUT_MAX:
                raise ValueError(f"{r.code}: {name} {score!r} outside {GUT_MIN}..{GUT_MAX}")


def _check_level(record: Record, name: str, *, required: bool) -> None:
    value = getattr(record, name)
    if required and value not in LEVELS:
        raise ValueError(f"{record.code}: {name} {value!r} not in {LEVELS}")
    if not required and value is not None:
        raise ValueError(f"{record.code}: {name} is not used for a {record.kind}")
