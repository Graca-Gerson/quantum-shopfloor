# GUT matrix

The project risks, ranked by GUT (gravity × urgency × tendency), open risks first, then closed ones. Scores and
statuses come from [`tasks.csv`](tasks.csv); the table and the figure are generated from it.

![GUT matrix of the project risks](figures/gut_matrix.png)

## How the scores were given

| Note | Gravity (how bad if it happens) | Urgency (how soon to act) | Tendency (how it evolves if ignored) |
|:---:|---|---|---|
| 5 | Blocks the publication or the thesis | Act now | Gets worse fast |
| 4 | Changes a headline result | Act this session | Gets worse |
| 3 | Costs a day of work | Act before the next pull request | Stays the same, slowly worse |
| 2 | Costs a few hours | Act before publication | Stays the same |
| 1 | Cosmetic | No deadline | Fades by itself |

## Matrix

<!-- generated:gut -->
| Rank | Code | Risk | G | U | T | Score (G×U×T) | Status |
|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | R2 | Noisy QAOA below the planning rules (materialized on 2026-11-27) | 4 | 5 | 5 | 100 | closed |
| 2 | R6 | Publication deadline | 4 | 5 | 4 | 80 | closed |
| 3 | R5 | AI assistant session quota runs out in the middle of a step | 3 | 4 | 3 | 36 | closed |
| 4 | R3 | AI model relearns the rule of the simulated data | 3 | 3 | 3 | 27 | closed |
| 5 | R1 | IBM Quantum hardware access or quota unavailable for the real run | 5 | 2 | 2 | 20 | closed |
| 6 | R4 | CI minutes run out while the repository is private | 2 | 2 | 3 | 12 | closed |
<!-- /generated:gut -->

## Reading the matrix

- **R2 is closed because it happened.** QAOA did not beat the planning rules; the result was
  reported as measured, against the criteria registered before any run, and the thesis was
  adjusted to "AI predicts. Quantum doesn't decide yet, and I measured why." It stays in the
  list, after the open risks, as the record of the largest risk of the project.
- **R6, publication deadline:** the one-day buffer was used up (pull request 5 and the recording
  kit slipped past 2026-12-01). Re-planned on 2026-12-02: probability raised from medium to high
  and urgency from 4 to 5. Re-planned again on 2026-12-04: the real run slipped one day, to
  2026-12-04; the video starts that same day, because the run itself is recorded, and the post
  moves to 2026-12-08, the last day of the margin. No buffer is left; the scores stay at 80.
  Closed on 2026-12-09: the post went out that day, one day after the margin, with no impact.
- **R5, AI assistant session quota:** open until publication. Every stop of a session left a
  written restart point. Closed on 2026-12-09, with the project published.
- **R3, the model relearns the rule of the simulated data:** mitigated by declaring it as a
  limitation in the READMEs and in [`docs/claims.md`](../claims.md): accuracy on these data says
  nothing about a real factory. Closed on 2026-12-09, with the project published and the
  limitation declared.
- **R1, IBM Quantum hardware access or quota unavailable for the real run:** closed, it did not happen. The real run of 2026-12-04 used 0.29 RU (about 17 s of quantum time), against the conservative estimate of 113.8 s printed before submission; 9.71 RU of the 10 RU cycle were left. Source: [`results/hardware_usage.json`](../../results/hardware_usage.json).
- **R4, CI minutes while the repository is private:** macOS ran only on manual dispatch. Closed
  on 2026-12-14: the repository is public since 2026-12-04, and CI of a public repository uses no
  minutes. With R4 closed, every risk of the project is closed.

## How to update

Edit the scores or the status in `tasks.csv`, then run `python -m src.management` (table) and
`python scripts/make_management_figures.py` (figure).
