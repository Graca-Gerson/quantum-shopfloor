# quantum-shopfloor

[Versão em português](README.md)

**AI predicts. Quantum doesn't decide yet, and I measured why.**

[![Open in Colab: forecast](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Graca-Gerson/quantum-shopfloor/blob/main/notebooks/01_lead_time_forecast.ipynb) lead-time forecast ·
[![Open in Colab: QAOA](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Graca-Gerson/quantum-shopfloor/blob/main/notebooks/02_quantum_optimization.ipynb) QUBO, Ising and QAOA

A fictional factory, synthetic data and a real planning question: **which open orders should get today's few overtime hours, so that late deliveries cost as little as possible?** Classical AI forecasts the lead time and the risk of delay; a quantum algorithm (QAOA) tries to choose where the overtime goes. The answer is honest: the forecast works, and QAOA, on an ideal simulator, on a noisy simulator and on a real IBM quantum computer, does not decide better than chance at this size. Every success criterion was written down before the experiment it judges.

- **Built:** a lead-time forecast with classical machine learning, the overtime decision written as a QUBO and an Ising Hamiltonian on 11 qubits, QAOA on an ideal simulator, a noisy simulator and the real ibm_kingston, and a vertical demo.
- **Measured:** the forecast cuts the error from 1.63 days to 1.01 days. QAOA puts no more probability on the best plan than a uniform draw, in all three layers. A simple greedy rule finds the best plan in 88.5 % of the 200 books, where "earliest due date first" misses it in 85.5 %.
- **Learned:** why QAOA fails here, measured: it learns to respect the overtime limit, not to find valuable plans, and on hardware one layer already costs 194 CZ gates.

> **Fictional factory.** "Example Factory", its orders, products and customers are invented. No real company or data is used anywhere in this repository.

## The question

Every morning a production planner has a book of open orders and a little overtime: here, 16 h, sold in blocks of 2 h (8 blocks). Each order needs a few blocks to gain time. Putting overtime on an order lowers its risk of being late; each customer tier has its own cost of delay. The planner must choose the orders that save the most expected delay cost without going over the overtime available.

## The pipeline

- **Data.** 2,000 orders generated from a fixed seed, with the effects a planner knows: shop load (queues grow fast when it passes about 70 %), supplier delay, number of operations and quantity. Due dates are promised from the lead time registered in the product master data plus a buffer.
- **Forecast.** Linear regression and gradient boosting predict the real lead time at release, with a temporal split and no leakage (a model only sees what was known at that moment). The risk of delay comes from the empirical residuals.
- **Book of the day.** Books of 7 orders still open on the plan date; the value of each order is how much delay cost its overtime saves.
- **QUBO and Ising.** The choice becomes a knapsack with a quadratic penalty and 4 slack bits: 11 qubits. The Ising Hamiltonian is built by hand and checked by brute force.
- **QAOA in three layers.** Ideal simulator, noisy simulator (FakeKingston, the IBM Heron model with the lowest median errors) and the real ibm_kingston.
- **Demo.** A vertical Streamlit page, "Plano do dia", in Portuguese, made for the phone and for the video.

The reasons for every parameter are in [docs/parameters.md](docs/parameters.md), checked against the code by a test. The pre-registered criteria and their change log are in [docs/experiment_plan.md](docs/experiment_plan.md).

## Results

Each number below comes from `results/` and is checked by a test; [docs/claims.md](docs/claims.md) classifies every statement as measured result, hypothesis of the simulated data, or opinion.

### AI predicts

On the test split, the forecast's mean absolute error is **1.01 days, against 1.63 days for the registered lead time**. The linear model ties the boosting model (1.00 days against 1.01 days): the gain is against the registered lead time, not between the two models.

The registered lead time has a balanced accuracy of **0.50** for the late class because **it never flags a delay**: the due date is the registered lead time plus a buffer, so by construction it always predicts "on time". The forecast reaches 0.77.

Caveat: the author wrote the rule that generates this data. The model may be learning that rule back, and its accuracy here says nothing about a real factory.

![Forecast against the registered lead time](figures/fig1_forecast_16x9.png)

### Quantum doesn't decide yet

In plain words: in every layer, QAOA put no more probability on the best plan than a uniform draw would.

The metric is probability concentration: how much of the measured probability falls on the best allocation, P(optimum), against 0.781 % for a uniform draw over the allocations of 7 orders. P(feasible) is the probability of an allocation that fits the overtime. A "book" is one day's set of open orders. The verdicts follow the criteria written before each run.

| Layer | Books | Median P(optimum) | Median P(feasible) | Decision = optimum | Pre-registered verdict |
|---|---|---|---|---|---|
| Uniform draw | 20 books | 0.781 % | 0.59 | — | — |
| Ideal simulator, p = 1 | 20 books | 0.783 % | 0.88 | 0 of 20 | partial success (indistinguishable from chance) |
| Ideal simulator, same books | 6 books | 0.625 % | 0.902 | — | — |
| Noisy simulator (FakeKingston) | 6 books | 0.659 % | 0.882 | 0 of 6 | failure |
| **ibm_kingston, without mitigation** | 6 books | **0.525 %** | 0.886 | 0 of 6 | **failure** |
| ibm_kingston, dynamical decoupling + twirling | 6 books | 0.757 % | 0.839 | 0 of 6 | failure |

The hardware runs on the 6 books of the noisy layer, not on the 20 books of the ideal layer. On those 6 books a uniform draw has a P(feasible) of 0.633, and the ideal simulator is already below chance (0.625 %): the hardware "failure" is inherited from the ideal distribution. On a distribution this close to uniform, P(optimum) cannot show how much the hardware noise costs; the gate count below is the hardware lesson.

**Real run:** ibm_kingston, chosen by the pre-registered rule (lowest median CZ error of the day), on 2026-12-04, 4,096 shots per circuit, two jobs: `dc9cm206hquc73a5pkvg` (without mitigation) and `dc9cm3247qes73bjbvd0` (with dynamical decoupling and Pauli twirling). The circuits use the angles found on the ideal simulator, as planned; they were not optimized again on hardware. The two jobs used 0.29 RU (about 17 s of quantum time; RU is IBM's unit of quota), against a conservative estimate of 113.8 s. Counts, circuits and metrics are in [results/hardware_run.json](results/hardware_run.json).

Three lessons, all measured:

- **QAOA learns the rule, not the quality.** On the ideal simulator, P(feasible) rises well above chance (0.88 against 0.59), while P(optimum) stays at chance level. It gets there by asking for fewer overtime blocks (5.71 against 7.75 for chance), and its decision never uses more than 4 of 8 blocks. On hardware P(feasible) is also high (0.886, or 0.839 with twirling), but it is not evidence of the same lesson: readout errors and relaxation push measured qubits toward the "not selected" state, that is, toward fewer orders with overtime, which fit more easily. Twirling evens out the readout bias, so 0.839 is the more conservative figure.
- **The cost on hardware.** The penalty that enforces the overtime limit couples every qubit with every other. On a chip where each qubit talks only to its neighbours, a single QAOA layer (p = 1) becomes 194 CZ gates and a depth of 300 to 306, as the noisy simulator predicted.
- **A simple greedy rule wins today.** Value per overtime block finds the optimum in 88.5 % of the 200 books (mean gap 0.6 %), while "earliest due date first", the rule a planner often uses, misses it in 85.5 % (mean gap 29.5 %). A brute-force search solves this size instantly.

![QAOA against a random choice](figures/fig2_qaoa_vs_random_16x9.png)

![Cost of the circuit on hardware](figures/fig4_circuit_cost_16x9.png)

**Showcase book.** The demo and the video use the first book of the batch in which "earliest due date first" misses the optimum, a criterion chosen before any QAOA run. On hardware the decision there looks good (expected cost 4.83 against 5.48 for a random plan that fits), but it is a tie of counts (87 against 83) on a nearly flat distribution: exploratory, not a QAOA gain. Sampling QAOA and keeping only what fits loses to a random fitting plan in 20 of 20 books on the ideal simulator.

**Transparency.** An error of mine in the angle search was found by a monotonicity test and corrected; both results are recorded (first run 0.75 % and 1 of 20). A secondary analysis with the CVaR objective, decided after the primary result, helps little (0.93 % at p = 3) and needs 666 CZ gates; it did not go to hardware.

**No quantum advantage is claimed.** In the author's opinion, forecasting is already ground that classical AI covers well, and combinatorial decisions at scale are where quantum computing may matter one day.

**Next experiment (not run):** an unbalanced penalty without slack bits, with 7 qubits instead of 11 qubits and a shallower circuit.

## How to run

You need [Python 3.13](https://www.python.org/downloads/) and [git](https://git-scm.com/downloads). Every command below runs in a terminal; the folder each one runs from is stated before it. Nothing here needs an IBM account except the last, optional step.

**Get the code** (from any folder you like):

```bash
git clone https://github.com/Graca-Gerson/quantum-shopfloor.git
cd quantum-shopfloor
```

From here on, every command runs **in the `quantum-shopfloor` folder** that `git clone` created.

**Create the environment and install the pinned dependencies** (a few minutes):

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -m venv .venv` after installing Python 3.13. Your prompt now starts with `(.venv)`; keep this terminal open for the next steps.

**Run the tests.** Expect a line ending in `passed`, with no `failed`:

```bash
python -m pytest -q
```

**Open the notebooks.** `jupyter` is not in the requirements; the runner below executes both notebooks and saves their outputs into the notebook files (so `git status` will show them as changed). They can also be read on GitHub as they are, or opened on Colab with the buttons at the top; the values their outputs should show are in [docs/colab_check.md](docs/colab_check.md).

```bash
python scripts/run_notebooks.py
```

**Open the demo.** Streamlit prints a local address; open it in the browser and narrow the window to phone width:

```bash
streamlit run app/streamlit_app.py
```

**Regenerate the figures** (written to `figures/` and `docs/management/figures/`):

```bash
python scripts/make_figures.py
python -m src.management
python scripts/make_management_figures.py
```

**Rehearse the hardware step on your computer** (no account): the same circuits, decoupling and twirling on the noisy simulator. The result goes to `results/hardware_rehearsal.json`.

```bash
python scripts/run_ibm.py --simulate
```

**Optional: run on real IBM hardware.** It needs **your own** IBM Quantum account and uses its quota. Credentials are read only from the environment variables `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_INSTANCE` (names in [.env.example](.env.example)); never type them on the command line or commit them. This repository already holds the author's run in `results/hardware_jobs.json`, so a new run needs `--overwrite-jobs` (without it the script stops before sending anything); `git checkout results/` brings the author's files back afterwards. In bash or zsh (the macOS default), read the credentials without showing them on screen, then run:

```bash
printf 'token: ' && read -rs IBM_QUANTUM_TOKEN && export IBM_QUANTUM_TOKEN && echo
printf 'instance: ' && read -rs IBM_QUANTUM_INSTANCE && export IBM_QUANTUM_INSTANCE && echo
python scripts/run_ibm.py --overwrite-jobs
```

In PowerShell, use `$env:IBM_QUANTUM_TOKEN = Read-Host "token" -MaskInput` and the same for `IBM_QUANTUM_INSTANCE`.

The script picks the device by the pre-registered rule, prints an estimate of the quantum time and waits for you to type `yes`. Each job ID is saved as soon as the job is sent, so `python scripts/run_ibm.py --retrieve` can fetch the result later.

## How this project was managed

An individual project, planned and tracked like a small delivery, with review at the critical steps. All documents are in [docs/management/](docs/management/), generated from one source, [tasks.csv](docs/management/tasks.csv), whose consistency the CI checks:

- [Schedule](docs/management/schedule.md): Gantt with baseline, re-plans and status.
- [GUT matrix](docs/management/gut_matrix.md) ([figure](docs/management/figures/gut_matrix.png)): project risks ranked by gravity, urgency and tendency.
- [Ishikawa](docs/management/ishikawa.md): causes of late orders, and which ones the project models.
- [Macro process](docs/management/macro_process.md): the project's process and the business AS IS / TO BE.
- [RACI](docs/management/raci.md): roles in each activity.

Quality: pre-registered criteria, tests run by CI on Ubuntu, Windows and macOS, mutation tests of the formulation (17 of 17 caught), the quality gates in [docs/quality_gates.md](docs/quality_gates.md) and the decision-to-evidence map in [docs/traceability.md](docs/traceability.md).


## Credits

Built with the help of AI assistants; problem framing, decisions and review by the author.

Learned along the FIAP Artificial Intelligence course and the Qiskit Fall Fest 2026 (immersion at FIAP).

Author: Gerson Ferreira da Graca · [GitHub](https://github.com/Graca-Gerson) · [LinkedIn](https://www.linkedin.com/in/gerson-ferreira-da-graca-a0b603150)

License: [MIT](LICENSE).
