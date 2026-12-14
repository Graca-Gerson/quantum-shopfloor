"""Tests of the management documents: tasks.csv as the single source, and the generated blocks."""

from __future__ import annotations

import datetime as dt
import re

import pytest

from src import management

# Expected counts of each kind of record (20 tasks, 5 deliverables, 6 risks).
EXPECTED_KINDS = {"task": 20, "deliverable": 5, "risk": 6}


@pytest.fixture(scope="module")
def records() -> list[management.Record]:
    return management.load_records()


def _by_code(records: list[management.Record]) -> dict[str, management.Record]:
    return {r.code: r for r in records}


# ---------------------------------------------------------------- tasks.csv as data


def test_csv_has_the_expected_number_of_each_kind(records):
    counts = {kind: sum(r.kind == kind for r in records) for kind in EXPECTED_KINDS}
    assert counts == EXPECTED_KINDS


def test_codes_are_unique(records):
    codes = [r.code for r in records]
    assert len(codes) == len(set(codes))


def test_task_codes_run_from_qs01_to_qs20(records):
    tasks = sorted(r.code for r in records if r.kind == "task")
    assert tasks == [f"QS-{i:02d}" for i in range(1, 21)]


def test_shipped_csv_passes_validation(records):
    management.validate(records)


# Baseline planned on 2026-11-26/27, frozen: a re-plan changes only the planned_* columns.
ORIGINAL_BASELINE = {
    "QS-01": ("2026-11-26", "2026-11-26"),
    "QS-02": ("2026-11-26", "2026-11-27"),
    "QS-03": ("2026-11-27", "2026-11-27"),
    "QS-04": ("2026-11-27", "2026-11-28"),
    "QS-05": ("2026-11-28", "2026-11-28"),
    "QS-06": ("2026-11-28", "2026-11-29"),
    "QS-07": ("2026-11-29", "2026-11-29"),
    "QS-08": ("2026-11-29", "2026-11-29"),
    "QS-09": ("2026-11-29", "2026-11-30"),
    "QS-10": ("2026-11-30", "2026-11-30"),
    "QS-11": ("2026-11-30", "2026-11-30"),
    "QS-12": ("2026-11-30", "2026-12-01"),
    "QS-13": ("2026-12-01", "2026-12-01"),
    "QS-14": ("2026-12-02", "2026-12-03"),
    "QS-15": ("2026-12-04", "2026-12-05"),
    "QS-16": ("2026-12-05", "2026-12-06"),
    "QS-17": ("2026-11-29", "2026-11-29"),
    "QS-18": ("2026-11-29", "2026-11-29"),
    "QS-19": ("2026-11-29", "2026-11-29"),
    # Added on 2026-12-09, after the post: its baseline is the plan of the day it was created.
    "QS-20": ("2026-12-11", "2026-12-11"),
    "E1": ("2026-12-01", "2026-12-01"),
    "E2": ("2026-12-01", "2026-12-01"),
    "E3": ("2026-12-03", "2026-12-03"),
    "E4": ("2026-12-06", "2026-12-06"),
    "E5": ("2026-11-29", "2026-11-29"),
    "R1": ("2026-12-03", "2026-12-03"),
    "R2": ("2026-11-30", "2026-11-30"),
    "R3": ("2026-11-30", "2026-11-30"),
    "R4": ("2026-12-06", "2026-12-06"),
    "R5": ("2026-12-01", "2026-12-01"),
    "R6": ("2026-12-06", "2026-12-06"),
}

# Plan of 2026-12-02 (re-plan after the buffer of risk R6 was used up): code -> planned dates.
REPLANNED_2026_12_02 = {
    "QS-13": ("2026-12-02", "2026-12-02"),
    "QS-14": ("2026-12-03", "2026-12-03"),
    "QS-11": ("2026-12-03", "2026-12-04"),
    "QS-12": ("2026-12-03", "2026-12-04"),
    "QS-15": ("2026-12-05", "2026-12-06"),
    "QS-16": ("2026-12-07", "2026-12-07"),
    "E3": ("2026-12-03", "2026-12-03"),
    "E4": ("2026-12-07", "2026-12-07"),
    "R6": ("2026-12-08", "2026-12-08"),
}

# Plan of 2026-12-04 (the real run slipped from 2026-12-03 to 2026-12-04): code -> planned dates.
# The video recording starts on the day of the real run, because the run itself is recorded.
REPLANNED_2026_12_04 = {
    "QS-11": ("2026-12-04", "2026-12-04"),
    "QS-12": ("2026-12-04", "2026-12-04"),
    "QS-14": ("2026-12-04", "2026-12-04"),
    "E3": ("2026-12-04", "2026-12-04"),
    "QS-15": ("2026-12-04", "2026-12-07"),
    "QS-16": ("2026-12-08", "2026-12-08"),
    "E4": ("2026-12-08", "2026-12-08"),
    "R5": ("2026-12-08", "2026-12-08"),
}

# Check of the English post: published on 2026-12-11, checked and recorded on 2026-12-14.
REPLANNED_2026_12_14 = {
    "QS-20": ("2026-12-11", "2026-12-14"),
}

# Current plan: every re-plan, the latest one winning.
CURRENT_PLAN = {**REPLANNED_2026_12_02, **REPLANNED_2026_12_04, **REPLANNED_2026_12_14}


def test_baseline_is_the_original_plan(records):
    # The baseline is never edited: it is what the re-plans are measured against.
    actual = {r.code: (r.baseline_start.isoformat(), r.baseline_end.isoformat()) for r in records}
    assert actual == ORIGINAL_BASELINE


def test_only_the_replanned_records_moved_away_from_the_baseline(records):
    moved = {r.code for r in records if (r.baseline_start, r.baseline_end) != (r.planned_start, r.planned_end)}
    assert moved == {code for code, dates in CURRENT_PLAN.items() if dates != ORIGINAL_BASELINE[code]}


def test_r2_is_recorded_as_materialized_and_closed(records):
    r2 = _by_code(records)["R2"]
    assert r2.status == "closed"
    assert "materialized" in r2.title.lower()


def test_r5_is_the_ai_assistant_session_quota(records):
    assert "AI assistant session quota" in _by_code(records)["R5"].title


def test_gut_scores_exist_only_on_risks(records):
    for r in records:
        scores = (r.gravity, r.urgency, r.tendency)
        if r.kind == "risk":
            assert all(isinstance(s, int) and 1 <= s <= 5 for s in scores), r.code
        else:
            assert scores == (None, None, None), r.code


def test_planned_dates_follow_the_order_of_2026_12_04(records):
    # Order of 04/12: QS-13 kit (02/12) -> S2 (QS-14, 04/12) -> PR with the hardware results
    # (QS-11/12, 04/12) -> QS-15 video (04-07/12, it starts with the recorded run) -> QS-16 post
    # (08/12), on the last day of the R6 margin: no buffer is left.
    by = _by_code(records)
    for code, (start, end) in CURRENT_PLAN.items():
        assert (by[code].planned_start.isoformat(), by[code].planned_end.isoformat()) == (start, end), code
    assert by["QS-13"].planned_end < by["QS-14"].planned_start
    assert by["QS-14"].planned_start <= by["QS-11"].planned_start == by["QS-12"].planned_start
    assert by["QS-14"].planned_start <= by["QS-15"].planned_start
    assert max(by["QS-11"].planned_end, by["QS-12"].planned_end) <= by["QS-15"].planned_end
    assert by["QS-15"].planned_end < by["QS-16"].planned_start
    assert by["E4"].planned_end == by["QS-16"].planned_end <= by["R6"].planned_end
    assert by["R5"].planned_end == by["R6"].planned_end  # the assistant quota matters to the end


def test_r6_records_the_buffer_used_up(records):
    # Re-plan of 02/12: the one-day buffer was consumed, so the risk became likely and more urgent.
    # Closed on 2026-12-09: the post went out one day after the margin, with no impact.
    r6 = _by_code(records)["R6"]
    assert (r6.status, r6.probability, r6.impact) == ("closed", "high", "high")
    assert (r6.gravity, r6.urgency, r6.tendency) == (4, 5, 4)


def test_titles_of_open_work_carry_no_date(records):
    # A planned date lives only in the planned_* columns; a date in a title goes stale at the next
    # re-plan. Closed or finished records may keep a date as history (R2 "materialized on ...").
    iso_date = re.compile(r"\d{4}-\d{2}-\d{2}")
    for r in records:
        if r.status not in ("done", "closed"):
            assert not iso_date.search(r.title), r.code


def test_recording_kit_and_real_run_are_recorded_as_done(records):
    # QS-13 is the internal recording kit (done on 2026-12-02); QS-14 is the real run and E3 its
    # result (done on 2026-12-04, two jobs on ibm_kingston).
    by = _by_code(records)
    assert [by[c].status for c in ("QS-13", "QS-14", "E3")] == ["done"] * 3


def test_readmes_quality_gates_and_publication_are_done(records):
    # Video and posts published on 2026-12-09 (Portuguese) and 2026-12-11 (English); the check of
    # the English post (QS-20, 2026-12-14) was the last task of the publication workstream, so E4 closed.
    by = _by_code(records)
    assert [by[c].status for c in ("QS-11", "QS-12")] == ["done"] * 2
    assert [by[c].status for c in ("QS-15", "QS-16", "QS-20", "E4")] == ["done"] * 4


def test_risk_decisions_of_2026_12_04(records):
    # R1 did not happen: the real run used a small part of the quota (see hardware_usage.json).
    # R3 was mitigated by declaring the limitation in the READMEs and the claims; R5 lasted to the end.
    # R3, R5 and R6 were closed on 2026-12-09, with the project published.
    by = _by_code(records)
    assert by["R1"].status == "closed"
    assert (by["R3"].planned_start.isoformat(), by["R3"].planned_end.isoformat()) == ORIGINAL_BASELINE["R3"]
    assert [by[c].status for c in ("R3", "R5", "R6")] == ["closed"] * 3


def test_r4_is_closed_because_the_repository_is_public(records):
    # R4 (CI minutes while the repository is private) could no longer happen once the repository
    # was made public on 2026-12-04: CI of a public repository uses no minutes. Closed on 2026-12-14.
    assert _by_code(records)["R4"].status == "closed"


def test_nothing_is_left_open(records):
    # Project closed: every task and deliverable done, every risk closed, on the date of the plan.
    assert {r.status for r in records} <= {"done", "closed"}
    assert management.plan_as_of() == dt.date(2026, 12, 14)


def test_management_tasks_close_with_this_pull_request(records):
    # The CSV records the status after the management pull request is merged.
    by = _by_code(records)
    assert [by[c].status for c in ("QS-17", "QS-18", "QS-19", "E5")] == ["done"] * 4


# ---------------------------------------------------------------- validation rejects bad rows


def _replace(record: management.Record, **changes) -> management.Record:
    import dataclasses

    return dataclasses.replace(record, **changes)


@pytest.mark.parametrize(
    ("code", "changes", "message"),
    [
        ("QS-01", {"status": "concluida"}, "status"),
        ("QS-01", {"priority": "urgent"}, "priority"),
        ("QS-01", {"workstream": "quantico"}, "workstream"),
        ("QS-01", {"planned_end": dt.date(2026, 11, 1)}, "before"),
        ("R1", {"gravity": 6}, "gravity"),
        ("R1", {"probability": None}, "probability"),
        ("QS-02", {"gravity": 3}, "gravity"),
        ("E1", {"status": "open"}, "status"),
        ("QS-10", {"title": "Figures in 16:9"}, "colon"),
        ("QS-10", {"title": "Figures #1"}, "Mermaid"),
        ("QS-10", {"title": "Figures; preview"}, "Mermaid"),
        ("QS-11", {"session": None}, "publication"),
        ("QS-01", {"code": "QS-1"}, "code"),
        ("E1", {"code": "D1"}, "code"),
        ("R1", {"code": "QS-99"}, "code"),
    ],
)
def test_validation_rejects_a_bad_value(records, code, changes, message):
    bad = [_replace(r, **changes) if r.code == code else r for r in records]
    with pytest.raises(ValueError, match=message):
        management.validate(bad)


def test_validation_rejects_duplicate_codes(records):
    with pytest.raises(ValueError, match="duplicate"):
        management.validate([*records, records[0]])


# ---------------------------------------------------------------- Gantt generated from the CSV

GANTT_LINE = (
    r"^    (?P<code>[A-Z]+-?\d+) (?P<title>[^:]+) :(?P<tags>(?:[a-z]+, )*)"
    r"(?P<id>[a-z0-9]+), (?P<start>\d{4}-\d\d-\d\d), (?P<days>\d+)d$"
)


def _gantt_lines(records):
    import re

    text = management.gantt_mermaid(records)
    return text, {m["code"]: m for m in (re.match(GANTT_LINE, line) for line in text.splitlines()) if m}


def test_gantt_is_a_mermaid_block(records):
    text = management.gantt_mermaid(records)
    assert text.startswith("```mermaid\ngantt\n")
    assert text.endswith("```")
    assert "dateFormat YYYY-MM-DD" in text


def test_every_task_and_deliverable_appears_once_with_its_csv_dates(records):
    text, lines = _gantt_lines(records)
    shown = [r for r in records if r.kind in ("task", "deliverable")]
    assert sorted(lines) == sorted(r.code for r in shown)
    for r in shown:
        line = lines[r.code]
        assert text.count(f"    {r.code} ") == 1
        assert line["start"] == r.planned_start.isoformat()
        expected_days = 0 if r.kind == "deliverable" else (r.planned_end - r.planned_start).days + 1
        assert int(line["days"]) == expected_days, r.code


def test_gantt_tags_follow_status_and_priority(records):
    _, lines = _gantt_lines(records)
    for r in records:
        if r.kind == "risk":
            continue
        tags = set(lines[r.code]["tags"].replace(",", " ").split())
        assert ("done" in tags) == (r.status == "done"), r.code
        assert ("active" in tags) == (r.status == "in_progress"), r.code
        assert ("crit" in tags) == (r.priority == "critical"), r.code
        assert ("milestone" in tags) == (r.kind == "deliverable"), r.code


def test_gantt_sections_follow_the_session_order(records):
    text = management.gantt_mermaid(records)
    sections = [line.strip() for line in text.splitlines() if line.strip().startswith("section ")]
    assert sections == [f"section {name}" for name in management.GANTT_SECTIONS.values()]
    # QS-13 (recording kit) is drawn in S1 and the real run QS-14 in S2.
    s1, s2 = text.index("section S1"), text.index("section S2")
    assert s1 < text.index("    QS-13 ") < s2 < text.index("    QS-14 ")


def test_gantt_title_reads_the_date_of_the_last_replan(records):
    # The date is data (diagrams.toml, [plan] as_of), not code: a re-plan edits one field.
    # With nothing left open the plan is closed; while anything is open it is a re-plan.
    import dataclasses

    as_of = management.plan_as_of().isoformat()
    assert f"    title Plan as of {as_of} (closed)\n" in management.gantt_mermaid(records)
    reopened = [dataclasses.replace(r, status="pending") if r.code == "QS-20" else r for r in records]
    assert f"    title Plan as of {as_of} (replanned)\n" in management.gantt_mermaid(reopened)
    assert not hasattr(management, "GANTT_TITLE")


def test_plan_date_is_not_after_any_open_work(records):
    # Everything still open is planned to end on or after the day of the last re-plan; a date
    # left behind by a re-plan would be caught here.
    as_of = management.plan_as_of()
    assert isinstance(as_of, dt.date)
    for r in records:
        if r.status in ("pending", "in_progress", "open"):
            assert r.planned_end >= as_of, r.code


def test_gantt_does_not_detail_the_screen_recording(records):
    # Decision of 29/11: the public schedule shows S2 and QS-15/16 only.
    assert "screen" not in management.gantt_mermaid(records).lower()


def test_gantt_rejects_a_title_with_a_colon(records):
    import dataclasses

    bad = [dataclasses.replace(r, title="a: b") if r.code == "QS-01" else r for r in records]
    with pytest.raises(ValueError, match="colon"):
        management.gantt_mermaid(bad)


# ---------------------------------------------------------------- GUT matrix generated from the CSV


def test_gut_score_is_the_product_and_rows_are_ranked(records):
    rows = management.gut_rows(records)
    # Open and mitigated risks first, by score; closed risks (history, nothing left to act on) last,
    # also by score. Every risk is closed since 2026-12-14: R2 materialized (100), R6 (80), R5 (36),
    # R3 (27), R1 did not happen (20) and R4 could no longer happen (12).
    assert [row["code"] for row in rows] == ["R2", "R6", "R5", "R3", "R1", "R4"]
    for row in rows:
        assert row["score"] == row["gravity"] * row["urgency"] * row["tendency"]
    assert [row["rank"] for row in rows] == list(range(1, 7))


def test_gut_ties_are_broken_by_code():
    import dataclasses

    base = management.load_records()
    tied = [dataclasses.replace(r, gravity=2, urgency=2, tendency=2) if r.kind == "risk" else r for r in base]
    # Tied scores: by code among the tracked risks (none left), then by code among the closed ones.
    assert [row["code"] for row in management.gut_rows(tied)] == ["R1", "R2", "R3", "R4", "R5", "R6"]


def test_gut_table_lists_every_risk_with_its_status(records):
    table = management.gut_table(records)
    for r in (r for r in records if r.kind == "risk"):
        row = next(line for line in table.splitlines() if f"| {r.code} |" in line)
        assert r.title in row and r.status in row


# ---------------------------------------------------------------- documents carry the generated blocks


@pytest.mark.parametrize(("doc", "block"), [(d, b) for d, bs in management.DOC_BLOCKS.items() for b in bs])
def test_document_block_matches_the_sources(doc, block):
    text = (management.MANAGEMENT_DIR / doc).read_text(encoding="utf-8")
    assert management.extract_block(text, block) == management.render_blocks()[block], (
        f"{doc} drifted from its source; run: python -m src.management"
    )


def test_replace_block_only_touches_the_marked_region():
    text = "intro\n<!-- generated:x -->\nold\n<!-- /generated:x -->\noutro\n"
    expected = "intro\n<!-- generated:x -->\nnew\n<!-- /generated:x -->\noutro\n"
    assert management.replace_block(text, "x", "new") == expected


def test_replace_block_requires_the_markers():
    with pytest.raises(ValueError, match="marker"):
        management.replace_block("no markers here\n", "x", "new")


# ---------------------------------------------------------------- diagrams.toml (Ishikawa, macro process, RACI)


@pytest.fixture(scope="module")
def diagrams() -> dict:
    return management.load_diagrams()


def test_diagram_texts_take_their_numbers_from_the_code(diagrams):
    from src import data, order_book, qubo

    def texts(node):
        if isinstance(node, dict):
            for v in node.values():
                yield from texts(v)
        elif isinstance(node, list):
            for v in node:
                yield from texts(v)
        elif isinstance(node, str):
            yield node

    every = "\n".join(texts(diagrams))
    assert f"about {data.LOAD_KNEE_PCT:.0f}%" in every
    assert f"{order_book.BLOCK_HOURS}-hour blocks" in every
    assert f"Books of {order_book.N_ORDERS_IN_BOOK} orders" in every
    assert f"{qubo.N_QUBITS}-qubit problem" in every
    assert "{" not in every and "}" not in every


def test_diagram_file_has_no_typed_number():
    # Every number in a diagram text is a placeholder filled from the code (G2).
    for line in management.DIAGRAMS_PATH.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#") or line.startswith(("as_of", "scores_as_of")):  # [plan] dates
            continue
        assert not re.search(r"\d", re.sub(r"\{[a-z_]+(:[^}]*)?\}", "", line)), line


def test_ishikawa_has_the_six_m_in_order(diagrams):
    names = [c["name"] for c in diagrams["ishikawa"]["category"]]
    assert names == list(management.ISHIKAWA_CATEGORIES)


def test_every_ishikawa_cause_says_whether_the_project_models_it(diagrams):
    flags = [cause["modeled"] for c in diagrams["ishikawa"]["category"] for cause in c["causes"]]
    assert set(flags) <= set(management.MODELED_FLAGS)
    assert all(len(c["causes"]) >= 2 for c in diagrams["ishikawa"]["category"])
    # Honesty: the diagram also shows what the project leaves out.
    assert "no" in flags


def test_raci_uses_the_approved_roles(diagrams):
    assert tuple(diagrams["raci"]["roles"]) == management.RACI_ROLES


def test_every_raci_activity_has_one_accountable_and_a_responsible(diagrams):
    for activity in diagrams["raci"]["activity"]:
        cells = activity["letters"]
        assert len(cells) == len(management.RACI_ROLES), activity["name"]
        assert set(cells) <= set(management.RACI_CELLS), activity["name"]
        assert sum("A" in cell for cell in cells) == 1, activity["name"]
        assert any("R" in cell for cell in cells), activity["name"]


def test_the_hardware_provider_only_takes_part_in_the_real_run(diagrams):
    column = management.RACI_ROLES.index("IBM Quantum hardware provider")
    involved = [a["name"] for a in diagrams["raci"]["activity"] if a["letters"][column] != "-"]
    assert involved == ["Real run on IBM Quantum hardware"]


def test_to_be_process_names_the_rule_that_wins_today(diagrams):
    # Lesson c): a simple greedy rule wins today; the TO BE process must not suggest that only QAOA works.
    text = " ".join(step["change"] for step in diagrams["macro_process"]["to_be"]).lower()
    assert "greedy" in text and "qaoa" in text


def test_validate_diagrams_rejects_two_accountables(diagrams):
    import copy

    bad = copy.deepcopy(diagrams)
    bad["raci"]["activity"][0]["letters"] = ["A", "A/R", "-", "-", "-"]
    with pytest.raises(ValueError, match="accountable"):
        management.validate_diagrams(bad)


def test_validate_diagrams_rejects_an_unknown_modeled_flag(diagrams):
    import copy

    bad = copy.deepcopy(diagrams)
    bad["ishikawa"]["category"][0]["causes"][0]["modeled"] = "maybe"
    with pytest.raises(ValueError, match="modeled"):
        management.validate_diagrams(bad)


def test_every_block_is_used_by_exactly_one_document():
    used = [b for blocks in management.DOC_BLOCKS.values() for b in blocks]
    assert sorted(used) == sorted(management.render_blocks())


# ---------------------------------------------------------------- the hand-written parts of the documents

FIGURE_OF_DOC = {
    "macro_process.md": "macro_process.png",
    "ishikawa.md": "ishikawa.png",
    "gut_matrix.md": "gut_matrix.png",
    "raci.md": "raci.png",
}


@pytest.mark.parametrize(("doc", "png"), sorted(FIGURE_OF_DOC.items()))
def test_document_shows_its_figure(doc, png):
    text = (management.MANAGEMENT_DIR / doc).read_text(encoding="utf-8")
    assert f"](figures/{png})" in text
    assert (management.MANAGEMENT_DIR / "figures" / png).exists()


@pytest.mark.parametrize("doc", sorted(management.DOC_BLOCKS))
def test_document_has_a_title_and_says_how_to_update(doc):
    text = (management.MANAGEMENT_DIR / doc).read_text(encoding="utf-8")
    assert text.startswith("# ")
    assert "python -m src.management" in text
    assert "placeholder" not in text.lower()
