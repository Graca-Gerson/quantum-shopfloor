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
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANAGEMENT_DIR = ROOT / "docs" / "management"
TASKS_PATH = MANAGEMENT_DIR / "tasks.csv"
DIAGRAMS_PATH = MANAGEMENT_DIR / "diagrams.toml"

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
# Code format per kind: QS-01..QS-99, E1.., R1..
CODE_PATTERNS = {"task": r"QS-\d{2}", "deliverable": r"E\d+", "risk": r"R\d+"}

ISHIKAWA_CATEGORIES = ("Method", "Machine", "Material", "Manpower", "Measurement", "Environment")
MODELED_FLAGS = ("yes", "partly", "no")
RACI_ROLES = ("Product owner", "Developer", "Reviewer", "IBM Quantum hardware provider", "CI")
RACI_CELLS = ("R", "A", "C", "I", "A/R", "-")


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
        if not re.fullmatch(CODE_PATTERNS[r.kind], r.code):
            raise ValueError(f"{r.code}: code does not match {CODE_PATTERNS[r.kind]} for a {r.kind}")
        if ":" in r.title:
            # Mermaid reads a colon as the end of a Gantt task name; write ratios as 16x9.
            raise ValueError(f"{r.code}: a colon in the title breaks the Mermaid task name")
        if "#" in r.title or ";" in r.title:
            # "#" starts an entity code and ";" ends a statement in Mermaid.
            raise ValueError(f"{r.code}: '#' or ';' in the title breaks the Mermaid chart")
        if r.kind == "task" and r.session is None and r.workstream != "publication":
            # Tasks outside a coding session are drawn in the Publication section of the Gantt.
            raise ValueError(f"{r.code}: a task without a session must be in the publication workstream")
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


# ---------------------------------------------------------------- generated blocks

# Gantt sections, in display order: S1 (build), S2 (real hardware), then the tasks outside a
# coding session (publication), and the deliverables as milestones at the end.
GANTT_SECTIONS = {"S1": "S1 build", "S2": "S2 real hardware", None: "Publication", "deliverable": "Deliverables"}

# Each document and the generated blocks it carries, between ``<!-- generated:NAME -->`` markers.
DOC_BLOCKS: dict[str, tuple[str, ...]] = {
    "schedule.md": ("gantt",),
    "gut_matrix.md": ("gut",),
    "ishikawa.md": ("ishikawa",),
    "macro_process.md": ("project_process", "as_is", "to_be"),
    "raci.md": ("raci",),
}


def _gantt_section(record: Record) -> str:
    return GANTT_SECTIONS["deliverable" if record.kind == "deliverable" else record.session]


def gantt_mermaid(records: list[Record]) -> str:
    """Mermaid Gantt chart of the tasks and deliverables, with their status.

    Tasks are grouped by session (:data:`GANTT_SECTIONS`) and sorted by planned start, then
    code. A task lasts ``planned_end - planned_start + 1`` days (both ends inclusive); a
    deliverable is a zero-day milestone on its deadline. Tags: ``done`` (status done),
    ``active`` (in progress), ``crit`` (critical priority), ``milestone`` (deliverable).
    Risks are not drawn (they live in the GUT matrix).

    Parameters
    ----------
    records : list of Record
        Records from :func:`load_records`.

    Returns
    -------
    str
        A fenced ```` ```mermaid ```` block, without a trailing newline.

    Raises
    ------
    ValueError
        If a title contains a colon, which Mermaid reads as the end of the task name.
    """
    # With nothing left open the plan is closed; while anything is open it is a re-plan.
    closed = all(r.status in ("done", "closed") for r in records)
    title = f"Plan as of {plan_as_of().isoformat()} ({'closed' if closed else 'replanned'})"
    lines = ["```mermaid", "gantt", f"    title {title}", "    dateFormat YYYY-MM-DD", "    axisFormat %d/%m"]
    shown = [r for r in records if r.kind in ("task", "deliverable")]
    for section in GANTT_SECTIONS.values():
        members = sorted((r for r in shown if _gantt_section(r) == section), key=lambda r: (r.planned_start, r.code))
        if not members:
            continue
        lines.append(f"    section {section}")
        for r in members:
            if ":" in r.title:
                raise ValueError(f"{r.code}: a colon in the title breaks the Mermaid task name")
            tags = [
                tag
                for tag, on in (
                    ("crit", r.priority == "critical"),
                    ("done", r.status == "done"),
                    ("active", r.status == "in_progress"),
                    ("milestone", r.kind == "deliverable"),
                )
                if on
            ]
            days = 0 if r.kind == "deliverable" else (r.planned_end - r.planned_start).days + 1
            prefix = "".join(f"{t}, " for t in tags)
            task_id = r.code.lower().replace("-", "")
            lines.append(f"    {r.code} {r.title} :{prefix}{task_id}, {r.planned_start}, {days}d")
    lines.append("```")
    return "\n".join(lines)


def gut_rows(records: list[Record]) -> list[dict]:
    """Risks ranked by GUT score (gravity x urgency x tendency, each 1..5), closed risks last.

    Parameters
    ----------
    records : list of Record
        Records from :func:`load_records`; only risks are used.

    Returns
    -------
    list of dict
        Keys ``rank, code, title, gravity, urgency, tendency, score, status``. Open and
        mitigated risks come first, by score (highest first) and then by code, so ties have
        a stable order; closed risks follow in the same order.
    """
    risks = [r for r in records if r.kind == "risk"]
    # Open risks first: a closed risk is history (nothing left to act on) and goes last.
    scored = sorted(risks, key=lambda r: (r.status == "closed", -(r.gravity * r.urgency * r.tendency), r.code))
    return [
        {
            "rank": rank,
            "code": r.code,
            "title": r.title,
            "gravity": r.gravity,
            "urgency": r.urgency,
            "tendency": r.tendency,
            "score": r.gravity * r.urgency * r.tendency,
            "status": r.status,
        }
        for rank, r in enumerate(scored, start=1)
    ]


def gut_table(records: list[Record]) -> str:
    """Markdown table of :func:`gut_rows`.

    Parameters
    ----------
    records : list of Record
        Records from :func:`load_records`.

    Returns
    -------
    str
        Header, separator and one row per risk, without a trailing newline.
    """
    lines = [
        "| Rank | Code | Risk | G | U | T | Score (G×U×T) | Status |",
        "|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|",
    ]
    lines += [
        f"| {row['rank']} | {row['code']} | {row['title']} | {row['gravity']} | {row['urgency']} | "
        f"{row['tendency']} | {row['score']} | {row['status']} |"
        for row in gut_rows(records)
    ]
    return "\n".join(lines)


def load_diagrams(path: Path = DIAGRAMS_PATH) -> dict:
    """Read the content of the Ishikawa, macro-process and RACI diagrams.

    Parameters
    ----------
    path : pathlib.Path, optional
        TOML file; defaults to :data:`DIAGRAMS_PATH`.

    Returns
    -------
    dict
        Tables ``plan``, ``ishikawa``, ``macro_process`` and ``raci`` as parsed by
        :mod:`tomllib`, with every placeholder of a text (``{n_orders}``) filled from
        :func:`diagram_values`.

    Raises
    ------
    KeyError
        If a text names a placeholder that :func:`diagram_values` does not define.
    """
    with path.open("rb") as f:
        content = tomllib.load(f)
    values = diagram_values()

    # Numbers in the diagrams are written as placeholders, so a change in the code changes the
    # figures and tables at the next generation, and the drift tests catch a stale PNG.
    def fill(node):
        if isinstance(node, dict):
            return {k: fill(v) for k, v in node.items()}
        if isinstance(node, list):
            return [fill(v) for v in node]
        if isinstance(node, str):
            return node.format_map(values)
        return node

    return fill(content)


def diagram_values() -> dict[str, float | int]:
    """Values the diagram texts may name as placeholders.

    Returns
    -------
    dict
        ``load_knee_pct`` (:data:`src.data.LOAD_KNEE_PCT`), ``block_hours``
        (:data:`src.order_book.BLOCK_HOURS`), ``n_orders``
        (:data:`src.order_book.N_ORDERS_IN_BOOK`) and ``n_qubits`` (:data:`src.qubo.N_QUBITS`).
    """
    from src import data, order_book, qubo

    return {
        "load_knee_pct": data.LOAD_KNEE_PCT,
        "block_hours": order_book.BLOCK_HOURS,
        "n_orders": order_book.N_ORDERS_IN_BOOK,
        "n_qubits": qubo.N_QUBITS,
    }


def scores_as_of(path: Path = DIAGRAMS_PATH) -> dt.date:
    """Day the GUT scores of the risks were last set.

    Parameters
    ----------
    path : pathlib.Path, optional
        TOML file; defaults to :data:`DIAGRAMS_PATH`.

    Returns
    -------
    datetime.date
        ``[plan] scores_as_of``; the note of the GUT figure shows it next to :func:`plan_as_of`.
    """
    with path.open("rb") as f:
        return tomllib.load(f)["plan"]["scores_as_of"]


def plan_as_of(path: Path = DIAGRAMS_PATH) -> dt.date:
    """Day of the last re-plan or close of the plan, and of the statuses.

    Parameters
    ----------
    path : pathlib.Path, optional
        TOML file; defaults to :data:`DIAGRAMS_PATH`.

    Returns
    -------
    datetime.date
        ``[plan] as_of``; the Gantt title and the note of the GUT figure show it.
    """
    with path.open("rb") as f:
        return tomllib.load(f)["plan"]["as_of"]


def validate_diagrams(diagrams: dict) -> None:
    """Check the diagram content against the fixed vocabularies.

    Rules: the six categories of the 6M in :data:`ISHIKAWA_CATEGORIES` order, each cause
    flagged with one of :data:`MODELED_FLAGS`; the RACI roles equal :data:`RACI_ROLES`, one
    cell per role from :data:`RACI_CELLS`, exactly one accountable and at least one
    responsible per activity.

    Parameters
    ----------
    diagrams : dict
        Content from :func:`load_diagrams`.

    Raises
    ------
    ValueError
        On the first broken rule.
    """
    names = tuple(c["name"] for c in diagrams["ishikawa"]["category"])
    if names != ISHIKAWA_CATEGORIES:
        raise ValueError(f"ishikawa categories {names} differ from {ISHIKAWA_CATEGORIES}")
    for category in diagrams["ishikawa"]["category"]:
        for cause in category["causes"]:
            if cause["modeled"] not in MODELED_FLAGS:
                raise ValueError(f"{category['name']}: modeled {cause['modeled']!r} not in {MODELED_FLAGS}")
    if tuple(diagrams["raci"]["roles"]) != RACI_ROLES:
        raise ValueError(f"raci roles differ from {RACI_ROLES}")
    for activity in diagrams["raci"]["activity"]:
        cells = activity["letters"]
        if len(cells) != len(RACI_ROLES) or not set(cells) <= set(RACI_CELLS):
            raise ValueError(f"{activity['name']}: cells must be one of {RACI_CELLS} per role")
        if sum("A" in cell for cell in cells) != 1:
            raise ValueError(f"{activity['name']}: needs exactly one accountable")
        if not any("R" in cell for cell in cells):
            raise ValueError(f"{activity['name']}: needs a responsible")


def _table(header: list[str], align: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def ishikawa_table(diagrams: dict) -> str:
    """Markdown table of the Ishikawa causes, one row per cause.

    Parameters
    ----------
    diagrams : dict
        Content from :func:`load_diagrams`.

    Returns
    -------
    str
        Columns: category, cause, modeled in this project.
    """
    rows = [
        [category["name"], cause["text"], cause["modeled"]]
        for category in diagrams["ishikawa"]["category"]
        for cause in category["causes"]
    ]
    return _table(["Category (6M)", "Cause", "Modeled in this project"], ["---", "---", ":---:"], rows)


def macro_tables(diagrams: dict) -> dict[str, str]:
    """Markdown tables of the project process and of the business process AS IS / TO BE.

    Parameters
    ----------
    diagrams : dict
        Content from :func:`load_diagrams`.

    Returns
    -------
    dict of str to str
        Blocks ``project_process``, ``as_is`` and ``to_be``; steps are numbered from 1.
    """
    mp = diagrams["macro_process"]
    return {
        "project_process": _table(
            ["#", "Step", "Output"],
            [":---:", "---", "---"],
            [[str(i), s["step"], s["output"]] for i, s in enumerate(mp["project"], start=1)],
        ),
        "as_is": _table(
            ["#", "Step", "Who", "Problem"],
            [":---:", "---", "---", "---"],
            [[str(i), s["step"], s["actor"], s["problem"]] for i, s in enumerate(mp["as_is"], start=1)],
        ),
        "to_be": _table(
            ["#", "Step", "Who", "What changes"],
            [":---:", "---", "---", "---"],
            [[str(i), s["step"], s["actor"], s["change"]] for i, s in enumerate(mp["to_be"], start=1)],
        ),
    }


def raci_table(diagrams: dict) -> str:
    """Markdown RACI matrix, one row per activity and one column per role.

    Parameters
    ----------
    diagrams : dict
        Content from :func:`load_diagrams`.

    Returns
    -------
    str
        A ``-`` cell means the role takes no part in the activity.
    """
    roles = list(diagrams["raci"]["roles"])
    rows = [[a["name"], *a["letters"]] for a in diagrams["raci"]["activity"]]
    return _table(["Activity", *roles], ["---"] + [":---:"] * len(roles), rows)


def render_blocks(records: list[Record] | None = None, diagrams: dict | None = None) -> dict[str, str]:
    """Every generated block, by name, from the CSV and the diagram file.

    Parameters
    ----------
    records : list of Record, optional
        Defaults to :func:`load_records` (validated).
    diagrams : dict, optional
        Defaults to :func:`load_diagrams` (validated).

    Returns
    -------
    dict of str to str
        Block name to Markdown content (no surrounding newlines).
    """
    if records is None:
        records = load_records()
        validate(records)
    if diagrams is None:
        diagrams = load_diagrams()
        validate_diagrams(diagrams)
    return {
        "gantt": gantt_mermaid(records),
        "gut": gut_table(records),
        "ishikawa": ishikawa_table(diagrams),
        **macro_tables(diagrams),
        "raci": raci_table(diagrams),
    }


def _markers(name: str) -> tuple[str, str]:
    return f"<!-- generated:{name} -->", f"<!-- /generated:{name} -->"


def extract_block(text: str, name: str) -> str:
    """Content between the markers of block ``name``.

    Parameters
    ----------
    text : str
        Document text.
    name : str
        Block name.

    Returns
    -------
    str
        The content, without the newline after the opening marker and before the closing one.

    Raises
    ------
    ValueError
        If either marker is missing or they are out of order.
    """
    start, end = _markers(name)
    i, j = text.find(start), text.find(end)
    if i < 0 or j < 0 or j < i:
        raise ValueError(f"marker of block {name!r} missing or out of order")
    return text[i + len(start) : j].strip("\n")


def replace_block(text: str, name: str, content: str) -> str:
    """Replace the content of block ``name`` and keep the rest of the text.

    Parameters
    ----------
    text : str
        Document text with both markers.
    name : str
        Block name.
    content : str
        New content (no surrounding newlines).

    Returns
    -------
    str
        The document with the block replaced.

    Raises
    ------
    ValueError
        If a marker is missing (see :func:`extract_block`).
    """
    extract_block(text, name)  # raises when a marker is missing
    start, end = _markers(name)
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{content}\n{end}{tail}"


def update_docs(directory: Path = MANAGEMENT_DIR) -> list[Path]:
    """Rewrite the generated blocks of every document in :data:`DOC_BLOCKS`.

    Parameters
    ----------
    directory : pathlib.Path, optional
        Folder of the documents; defaults to :data:`MANAGEMENT_DIR`.

    Returns
    -------
    list of pathlib.Path
        Documents whose text changed.
    """
    blocks = render_blocks()
    changed = []
    for doc, names in DOC_BLOCKS.items():
        path = directory / doc
        old = path.read_text(encoding="utf-8")
        new = old
        for name in names:
            new = replace_block(new, name, blocks[name])
        if new != old:
            path.write_text(new, encoding="utf-8", newline="\n")
            changed.append(path)
    return changed


def main() -> None:
    """Rewrite the generated blocks and print the documents that changed."""
    for path in update_docs():
        print(f"updated {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
