# Macro process

Two views: how the project itself ran, and the daily overtime decision of the fictional Example
Factory before (AS IS) and after (TO BE) the forecast. The content lives in
[`diagrams.toml`](diagrams.toml); the tables and the figure are generated from it.

![Macro process of the project and of the daily plan](figures/macro_process.png)

## Part 1: project process

<!-- generated:project_process -->
| # | Step | Output |
|:---:|---|---|
| 1 | Pre-register the success criteria | Experiment plan, written before any model or circuit |
| 2 | Generate the synthetic order history | Orders file with a fixed seed and a fixed hash |
| 3 | Forecast lead time and delay risk | Forecast metrics on a temporal test split |
| 4 | Build the daily order books | Books of 7 orders, rule plans and the exact optimum |
| 5 | Formulate QUBO and Ising | 11-qubit problem checked by mutation tests |
| 6 | Run QAOA on the ideal and noisy simulators | Results read against the pre-registered criteria |
| 7 | Run on real IBM Quantum hardware | Job IDs, backend, shots and counts |
| 8 | Demo, figures and documents | Plan-of-the-day demo, figures and management documents |
| 9 | Quality gates and publication | Public repository and post |
<!-- /generated:project_process -->

## Part 2: business process, the daily overtime decision

### AS IS

<!-- generated:as_is -->
| # | Step | Who | Problem |
|:---:|---|---|---|
| 1 | Register the order with the master-data lead time | Sales and planning | The promise ignores shop load, routing length and late material |
| 2 | Place the day's overtime by earliest due date | Production planner | The rule looks at dates only, not at how much each block saves |
| 3 | Find the delay when the order is already late | Production and customer service | No time left to act |
<!-- /generated:as_is -->

### TO BE

<!-- generated:to_be -->
| # | Step | Who | What changes |
|:---:|---|---|---|
| 1 | Forecast the real lead time and the delay risk of each open order | AI model | Risk comes from forecast errors measured on past orders, not from the master data |
| 2 | Price one overtime block per order | Planning rule | Value = risk removed by the overtime x delay cost of the customer |
| 3 | Choose the overtime plan | Production planner | A simple greedy value-per-block rule is used today; QAOA stays an experiment and does not decide yet |
| 4 | Review and release the plan of the day | Production planner | The decision stays with a person, with the numbers on one screen |
<!-- /generated:to_be -->

## Why the TO BE process does not use QAOA yet

The measured results say so: a simple greedy value-per-block rule comes close to the exact optimum
on these order books, while QAOA learns which plans fit the overtime but not which plan is best.
QAOA stays in the process as an experiment, not as the decision.

## How to update

Edit `diagrams.toml`, then run `python -m src.management` (tables) and
`python scripts/make_management_figures.py` (figure).
