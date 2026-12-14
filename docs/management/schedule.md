# Schedule

Gantt chart of the project, generated from [`tasks.csv`](tasks.csv), the single source of every
task, deliverable and risk. A test fails when this chart and the CSV disagree.

## How to read it

- **Sections.** `S1 build` holds the coding sessions up to the quality gates and the recording kit;
  `S2 real hardware` is the run on IBM Quantum hardware; `Publication` is the video and the post;
  `Deliverables` are the milestones.
- **Bars.** Dates are the current plan, the `planned_*` columns of the CSV (both ends inclusive),
  re-planned on 2026-12-02 and again on 2026-12-04, and closed on 2026-12-14. The baseline planned on 2026-11-26/27 stays untouched in the
  `baseline_*` columns, so every move can be measured against it. Work that finished earlier or
  later than planned keeps its bar; the status says where it stands. The one exception is QS-20,
  the check of the English post, added after the post: its bar ends on the day it was done.
- **Tags.** `done` finished, `active` in progress, `crit` critical priority.
- **Status.** As recorded after the pull request that ships the CSV is merged.

<!-- generated:gantt -->
```mermaid
gantt
    title Plan as of 2026-12-14 (replanned)
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    section S1 build
    QS-01 Skeleton, hooks and CI :done, qs01, 2026-11-26, 1d
    QS-02 Pre-registered experiment plan (criteria before results) :crit, done, qs02, 2026-11-26, 2d
    QS-03 Synthetic order history (TDD, same hash on every system) :done, qs03, 2026-11-27, 1d
    QS-04 Lead-time forecast without leakage and delay risk :done, qs04, 2026-11-27, 2d
    QS-05 Daily order book and batch evaluation of the rules :done, qs05, 2026-11-28, 1d
    QS-06 Own QUBO and Ising (TDD, mutation check) :crit, done, qs06, 2026-11-28, 2d
    QS-07 QAOA on the ideal and noisy simulators (fake Heron) :crit, done, qs07, 2026-11-29, 1d
    QS-08 Real-hardware script (simulate mode tested) :done, qs08, 2026-11-29, 1d
    QS-09 Plan-of-the-day demo (vertical 1080x1920) :done, qs09, 2026-11-29, 2d
    QS-17 Schedule (Gantt) and GUT matrix :done, qs17, 2026-11-29, 1d
    QS-18 Macro process (AS IS / TO BE) and Ishikawa 6M :done, qs18, 2026-11-29, 1d
    QS-19 RACI matrix by roles :done, qs19, 2026-11-29, 1d
    QS-10 Figures in 16x9 and 9x16 and social preview :done, qs10, 2026-11-30, 1d
    QS-13 Recording kit :done, qs13, 2026-12-02, 1d
    QS-11 READMEs in Portuguese and English :done, qs11, 2026-12-04, 1d
    QS-12 Quality gates G1-G7 :crit, done, qs12, 2026-12-04, 1d
    section S2 real hardware
    QS-14 Real run on IBM Quantum hardware (S2) :crit, done, qs14, 2026-12-04, 1d
    section Publication
    QS-15 Video recording and editing :done, qs15, 2026-12-04, 4d
    QS-16 Post text and publication :crit, done, qs16, 2026-12-08, 1d
    QS-20 Check the English post and answer the comments :done, qs20, 2026-12-11, 4d
    section Deliverables
    E5 Management documents (schedule, macro process, Ishikawa, GUT, RACI) :done, milestone, e5, 2026-11-29, 0d
    E1 Repository with the AI and QUBO/QAOA tested :done, milestone, e1, 2026-12-01, 0d
    E2 Demo and figures :done, milestone, e2, 2026-12-01, 0d
    E3 Result of the real-hardware run :done, milestone, e3, 2026-12-04, 0d
    E4 Video and post published :done, milestone, e4, 2026-12-08, 0d
```
<!-- /generated:gantt -->

## Order of the last steps

Re-plan of 2026-12-02. Pull request 5 (planned for 2026-11-30 to 2026-12-01) and the recording
kit (planned for 2026-12-01) were still to do, and the one-day buffer of risk R6 was used up. New
order: recording kit (2026-12-02) → run on real hardware, S2 (morning of 2026-12-03) → pull
request 5, READMEs and quality gates, with the hardware results (2026-12-03/04) → repository made
public (2026-12-04) → video (2026-12-05/06) → post (2026-12-07), with the margin of risk R6 to
2026-12-08.

Re-plan of 2026-12-04. The real run slipped one day and took place on 2026-12-04 (two jobs on
ibm_kingston). Current order: real run, S2 (2026-12-04) → pull request with the hardware
results, READMEs and quality gates (2026-12-04) → video, which starts with the recorded run
(2026-12-04 to 2026-12-07) → post (2026-12-08), on the last day of the margin of risk R6 (see the
[GUT matrix](gut_matrix.md)).

Close of 2026-12-14. The video was ready on 2026-12-05. The post in Portuguese went out on
2026-12-09, one day after the margin, with no impact; the post in English went out on
2026-12-11. Task QS-20, the check of the English post, was added on 2026-12-09 and done on
2026-12-14; it was the last task of the publication workstream, so deliverable E4 closed with
it. Risks R3, R5 and R6 were closed on 2026-12-09, and R4 on 2026-12-14. Nothing is left open.

## How to update

Edit `tasks.csv`, then run `python -m src.management` to rewrite the chart above.
