# Schedule

Gantt chart of the project, generated from [`tasks.csv`](tasks.csv), the single source of every
task, deliverable and risk. A test fails when this chart and the CSV disagree.

## How to read it

- **Sections.** `S1 build` holds the coding sessions up to the quality gates and the recording kit;
  `S2 real hardware` is the run on IBM Quantum hardware; `Publication` is the video and the post;
  `Deliverables` are the milestones.
- **Bars.** Dates are the baseline planned on 2026-11-26/27 (both ends inclusive). Work that
  finished earlier than planned keeps its baseline bar; the status says where it stands.
- **Tags.** `done` finished, `active` in progress, `crit` critical priority.
- **Status.** As recorded after the management pull request is merged.

<!-- generated:gantt -->
```mermaid
gantt
    title Quantum Shopfloor schedule (status after the management pull request)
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
    QS-17 Schedule (Gantt) and GUT matrix, checked against the task board :done, qs17, 2026-11-29, 1d
    QS-18 Macro process (AS IS / TO BE) and Ishikawa 6M :done, qs18, 2026-11-29, 1d
    QS-19 RACI matrix by roles :done, qs19, 2026-11-29, 1d
    QS-10 Figures in 16x9 and 9x16 and social preview :done, qs10, 2026-11-30, 1d
    QS-11 READMEs in Portuguese and English :qs11, 2026-11-30, 1d
    QS-12 Quality gates G1-G7 :crit, qs12, 2026-11-30, 2d
    QS-13 Recording kit :qs13, 2026-12-01, 1d
    section S2 real hardware
    QS-14 Real run on IBM Quantum hardware (S2) :crit, qs14, 2026-12-02, 2d
    section Publication
    QS-15 Video recording and editing :qs15, 2026-12-04, 2d
    QS-16 Post text and publication by 2026-12-06 :crit, qs16, 2026-12-05, 2d
    section Deliverables
    E5 Management documents (schedule, macro process, Ishikawa, GUT, RACI) :done, milestone, e5, 2026-11-29, 0d
    E1 Repository with the AI and QUBO/QAOA tested :done, milestone, e1, 2026-12-01, 0d
    E2 Demo and figures :done, milestone, e2, 2026-12-01, 0d
    E3 Result of the real-hardware run :milestone, e3, 2026-12-03, 0d
    E4 Video and post published :milestone, e4, 2026-12-06, 0d
```
<!-- /generated:gantt -->

## Order of the last steps

Pull request 5 (READMEs and quality gates) → recording kit → run on real hardware (S2) →
repository made public → video and post, by 2026-12-06. The one-day buffer before the post is
the mitigation of risk R6 (see the [GUT matrix](gut_matrix.md)).

## How to update

Edit `tasks.csv`, then run `python -m src.management` to rewrite the chart above.
