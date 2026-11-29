# RACI matrix

Who does what, by role. This is a one-person project: the author holds the product-owner and
developer roles, and every pull request passes an independent review before the merge. The content lives in
[`diagrams.toml`](diagrams.toml); the table and the figure are generated from it.

![RACI matrix by role](figures/raci.png)

## Legend

| Letter | Meaning |
|:---:|---|
| R | Responsible: does the work |
| A | Accountable: approves and answers for the result (one per activity) |
| A/R | Accountable and doing the work |
| C | Consulted before or during the work |
| I | Informed of the result |
| - | No part in the activity |

## Roles

| Role | Who |
|---|---|
| Product owner | The author: problem framing, decisions and merges |
| Developer | The author, with the help of AI assistants |
| Reviewer | An AI assistant in a fresh session, guided and checked by the author, before each pull request |
| IBM Quantum hardware provider | Runs the submitted jobs on real hardware (S2 only) |
| CI | Tests, lint and secret scan on every pull request |

## Matrix

<!-- generated:raci -->
| Activity | Product owner | Developer | Reviewer | IBM Quantum hardware provider | CI |
|---|:---:|:---:|:---:|:---:|:---:|
| Problem framing and thesis | A | R | C | - | - |
| Pre-registered experiment plan | A | R | C | - | - |
| Synthetic data and lead-time forecast | A | R | C | - | I |
| QUBO and Ising formulation with mutation check | A | R | C | - | I |
| QAOA on the ideal and noisy simulators | A | R | C | - | I |
| Real run on IBM Quantum hardware | A | R | I | R | - |
| Demo and figures | A | R | C | - | I |
| Management documents | A | R | C | - | I |
| Tests, lint and secret scan on every pull request | I | A | C | - | R |
| Independent review before each pull request | A | C | R | - | - |
| Merge of each pull request | A/R | I | I | - | C |
| Video, post and publication | A/R | C | C | - | - |
<!-- /generated:raci -->

## How to update

Edit `diagrams.toml`, then run `python -m src.management` (table) and
`python scripts/make_management_figures.py` (figure).
