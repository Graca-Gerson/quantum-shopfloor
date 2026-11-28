# Experiment plan (pre-registered)

**Written on 2026-11-26, before any forecasting model was trained and before any QAOA circuit was run.**
This file is committed on its own, ahead of the code that produces results. The README and the video script adapt to the outcome; the outcome does not adapt to them. Any change after this commit is recorded in the [change log](#change-log) at the end, with the date and the reason, and the original text stays visible.

The factory ("Example Factory") and every number in the data are fictional.

## 1. Questions

1. **Forecast (AI):** at the moment an order is released, can a model predict its real lead time better than the lead time registered in the product master data?
2. **Decision (quantum):** given today's book of 7 open orders and a limited number of overtime blocks, does QAOA concentrate its samples on the best allocation, first on an ideal simulator and then on a noisy simulator of an IBM Heron processor? How does that compare with the exact optimum and with simple planning rules?

A third layer, the real IBM hardware run, belongs to a later session. Its criteria are fixed here as well, so that the hardware result is judged by the same rules.

## 2. Fixed design choices

These are set before any result is seen. The exact constants live in the code, and their reasons are written in the README section "Why these parameters". A test checks that the two stay in sync.

| Item | Pre-registered choice |
|---|---|
| Random seed | 2026, for data, splits, books, optimizer starts and samplers |
| Order history | about 2,000 synthetic orders |
| Temporal split | train = first 60 % by release date, validation = next 20 %, test = last 20 % |
| Forecast reference | the registered lead time (fixed per product family) |
| Models | ordinary least squares on one-hot and numeric features; scikit-learn `HistGradientBoostingRegressor` with default hyperparameters and `random_state=2026`. No hyperparameter search. |
| Model used downstream | the one with the lower MAE on the **validation** split (the test split is never used to choose) |
| Features | only information known at release: family, quantity, number of operations, shop load at release (%), supplier's historical delay, customer tier, registered lead time, release calendar features. A test fails if any post-release field enters. |
| Delay risk | P(release + real lead time > due date), estimated from the empirical distribution of validation residuals. For an order still open on the plan date, the risk is conditioned on the order not being finished yet. |
| Plan date | release date of the last order in the book; all 7 orders must still be open on that date (test) |
| Overtime unit | blocks of 2 hours; capacity 8 blocks (16 h) |
| Effect of overtime | an order that receives its required blocks has its lead time reduced by a fixed number of days per block (constant and reason in "Why these parameters") |
| Order value | (risk without overtime − risk with overtime) × cost of delay for the customer tier |
| Book size | 7 orders taken from the test period |
| QUBO | maximize value subject to Σ blocks·x ≤ capacity; 4 slack bits with bounded binary encoding (1, 2, 4, 1), so 7 + 4 = 11 qubits; penalty λ = 1.1 × Σ values (strict separation: the smallest integer violation is one block) |
| Batch of books | 200 random books for the classical comparison; the first 20 of them (seed order) for ideal QAOA |
| QAOA | depth p ∈ {1, 2, 3}; COBYLA with 10 random starting points, seed 2026, at most 300 iterations per start; parameters optimized on the ideal simulator only |
| Choice of p | the smallest p whose median ideal P(optimum) over the 20 books is at least 90 % of the best median; ties go to fewer two-qubit gates after transpilation |
| Noisy simulator | the Heron fake backend (among FakeKingston, FakeFez, FakeMarrakesh) with the lowest median CZ error over all couplers; ties within 5 % are broken by the lowest median readout error; values read from the fake backend's own calibration snapshot |
| Transpilation | `optimization_level=3`, seed 2026; layout, depth and two-qubit gate count are recorded |
| Shots | ideal layer: exact probabilities from the statevector (no sampling noise); noisy and hardware layers: 4,096 shots per circuit (standard error ≤ 0.8 percentage points for any probability) |
| Noisy books | the showcase book plus the first 5 books of the QAOA sub-batch |

## 3. Metrics

### Forecast (test split only)

- MAE in days and mean absolute percentage error, for each model and for the registered lead time.
- Late / not late classification (late = predicted completion after the due date): balanced accuracy and recall of the late class, for each model and for the registered lead time.
- Brier score of the delay risk against what actually happened, compared with the same risk method built on the registered lead time.

### Decision (each book)

- Exact optimum by brute force over the 128 allocations.
- Value achieved by each planning rule: earliest due date first, highest risk first, and greedy by value per block. Each rule fills blocks in its order and skips an order that no longer fits.
- Gap of each rule to the optimum, and the share of books in which each rule misses it.
- For QAOA, by layer:
  - P(optimum): total probability of the bitstrings whose 7 decision bits equal the optimum (any slack);
  - P(feasible): total probability of decision bits that respect the capacity;
  - approximation ratio of the best feasible sample;
  - the QAOA decision, defined as the most probable feasible allocation, and its value compared with the optimum and with each rule.
- The uniform random baseline: P(optimum) = 1/128 ≈ 0.78 % and P(feasible) = the feasible share of the 128 allocations.
- Circuit cost after transpilation: depth, number of two-qubit gates and layout.

**Stated up front:** at 11 qubits, brute force solves a book in milliseconds, and even uniform random sampling with 4,096 shots almost surely contains the optimum (1 − (127/128)^4096 ≈ 1). The best-sample approximation ratio is therefore expected to be 1.0 for every method and is **not** treated as evidence. The meaningful QAOA metric is how much probability it concentrates on the optimum and on feasible allocations, compared with uniform sampling.

## 4. Success criteria

### Forecast

| Outcome | Condition (test split) |
|---|---|
| Success | chosen model's MAE ≤ 70 % of the registered lead time's MAE, **and** balanced accuracy of the late class at least 0.10 above the registered lead time, **and** lower Brier score |
| Partial success | MAE between 70 % and 90 % of the reference, or only one of the other two conditions met |
| Failure | MAE above 90 % of the reference, or classification no better than the reference |

Because the author wrote the rule that generates the real lead times, a model that "succeeds" may simply be learning that rule back. Success will be reported as "the model recovers the structure of the simulated data", never as evidence about real factories.

### QAOA, ideal simulator (20 books, chosen p)

| Outcome | Condition |
|---|---|
| Success | median P(optimum) ≥ 5 × uniform (≥ 3.9 %), **and** median P(feasible) above the uniform feasible share, **and** the QAOA decision equals the optimum in at least 10 of 20 books |
| Partial success | median P(optimum) above uniform, but at least one of the other conditions not met |
| Failure | median P(optimum) at or below uniform |

### QAOA, noisy simulator (showcase + 5 books, same parameters as the ideal layer)

| Outcome | Condition |
|---|---|
| Success | median P(optimum) ≥ 2 × uniform, **and** at least 50 % of the ideal P(optimum) for the same books |
| Partial success | median P(optimum) above uniform, without meeting the rest |
| Failure | median P(optimum) at or below uniform: noise has erased the signal |

### Real hardware (later session; same metrics and thresholds as the noisy layer)

Judged by the noisy-layer table, reported with and without error mitigation when the quota allows.

### Planning rules

There is no success threshold. The batch statistics (miss rate and gap of each rule) are reported as they come out.

## 5. Showcase book (chosen before any QAOA run)

The book shown in the demo and the video is **the first book of the 200-book batch, in seed order, in which the earliest-due-date rule does not reach the optimum.** The README states this criterion next to the batch statistics, so the reader can see how often the rule misses and that the showcase was not picked for a good QAOA result. If the rule never misses in the 200 books, the README says so and the showcase becomes the first book of the batch.

## 6. What will be reported in each scenario

- **Forecast success:** the error reduction against the registered lead time, plus the caveat in section 4.
- **Forecast partial success or failure:** the numbers as they are, and the likely reason (for example, noise dominating the simulated effects). The rest of the pipeline still runs, using the chosen model's risks.
- **QAOA success (ideal):** "on 11 qubits and p = …, QAOA concentrated X % of its probability on the optimum, against 0.78 % for random guessing", always next to the fact that brute force solves the same problem instantly.
- **QAOA partial success or failure (ideal):** the measured concentration, and the known reasons (a shallow circuit, and a penalty term that flattens the energy landscape). The QAOA output is not presented as a decision anyone should follow.
- **Noisy layer:** how much of the ideal concentration survives, with the transpiled depth and two-qubit gate count as the explanation.
- **Every scenario:** no claim of quantum advantage. The message is that forecasting is already classical AI territory, and that combinatorial decisions at scale are where quantum computing may matter in the future. This is the author's opinion, labeled as such.

## 7. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-11-26 | Initial version | — |
| 2026-11-26 | Training uses only orders already finished before the validation window starts (1,152 of the 1,200 released in the first 60 %); validation residuals use only orders finished before the test window (356 of 399). | Decided while writing the split, before any model was trained: an order still open has no known lead time at that moment, so using it would leak future labels. The censoring effect was checked afterwards and is negligible (validation residual mean 0.042 labelled vs 0.049 all). |
| 2026-11-26 | Books contain only orders that are still open **and not yet past their due date** on the plan date. | Decided while writing the book sampler, before the batch was generated: overtime cannot save an order whose due date has already passed, so it is not part of the decision. |
| 2026-11-26 | The reasons for each parameter live in `docs/parameters.md` (section 2 says "README section \"Why these parameters\""); the README will link to it. | One source of truth, checked against the code by a test. |
| 2026-11-26 | Interpretation of the forecast "partial success" row: any outcome that is neither success nor failure, including MAE ≤ 70 % with a balanced-accuracy gain between 0 and 0.10 and a worse Brier score. | The table did not cover that combination; this is the reading implemented in `src/forecast.py::verdict`, written down before the PR was reviewed. |
| 2026-11-27 | QAOA objective: the expected energy of the cost Hamiltonian. Of the 10 starts, the one with the lowest expected energy is kept. | The plan named the optimizer but not its objective. Choosing the start by P(optimum) would use the known optimum, so the choice uses only the energy. Written before any QAOA run. |
| 2026-11-27 | The cost Hamiltonian is divided by its largest absolute Pauli coefficient before the circuit is built; starting angles are drawn from γ ∈ [0, π] and β ∈ [0, π/2]. | Rescaling the Hamiltonian only rescales γ: the ground state and the meaning of every probability are unchanged. It lets one range of starting angles suit every book, whose energies differ in scale. Written before any QAOA run. |
| 2026-11-27 | Ideal row "median P(feasible) above the uniform feasible share" is read per book: the median over the 20 books of (P_QAOA(feasible) − that book's uniform feasible share) must be above 0. | Each book has its own feasible share; a paired comparison judges each book against its own baseline. Written before any QAOA run. |
| 2026-11-27 | Noisy row "at least 50 % of the ideal P(optimum) for the same books" is read as: the median over the noisy books of P_noisy(optimum) / P_ideal(optimum) is at least 0.5. | Same paired reading as above. Written before any QAOA run. |
| 2026-11-27 | Noisy books: the showcase (book 1 of the batch) plus the first 5 *other* books of the sub-batch, that is books 0 to 5 (six books). | The showcase turned out to be among the first 5 books, so the literal reading would give only five distinct books; this keeps the six books the plan intended. Written before any QAOA run. |
| 2026-11-27 | Ideal-layer best-sample approximation ratio: 4,096 shots drawn from the exact probabilities with seed 2026. The noisy layer runs only the chosen p, with the ideal-layer parameters. | The ideal layer has exact probabilities, so a sample is drawn to give the "best sample" its usual meaning (it is still not treated as evidence, see section 3). Written before any QAOA run. |
| 2026-11-27 | **Execution defect found and corrected after the first ideal run.** First run (commit `6979d34`): verdict *failure*, median P(optimum) 0.75 % against 0.78 % uniform, decision equal to the optimum in 1 of 20 books. Two checks of the execution (not of the formulation or the criteria) found: (a) the best expected energy got *worse* with depth in 15 of 20 books, although depth p + 1 contains depth p; (b) every starting β was drawn from [0, π/2], which with γ ≥ 0 covers only half a period of the landscape: E(γ, β) = E(−γ, −β) and E(γ, β + π) = E(γ, β), and for this sign convention every good minimum lies at β in (π/2, π) (book 3: the search stopped at −0.05 against a grid minimum of −1.47). Correction: β drawn from [0, π); each depth p > 1 also starts from INTERP of depth p − 1 (Zhou et al., 2020) and from the depth p − 1 angles padded with a zero layer (exactly the previous energy), on top of the 10 random starts; each start keeps the better of its starting and final point. Tests: the p = 1 search reaches a fine-grid minimum, and the best energy never increases with depth (all 20 books). Corrected run: verdict *partial success* (median P(optimum) 0.783 % against 0.781 % uniform; decision equal to the optimum in 0 of 20 books; chosen p = 1). The QUBO, λ, the criteria and the books are unchanged. The corrected run is the official one. | Requested by the author before accepting the first result; the defect is in the execution, so the result had to be measured again. |
| 2026-11-27 | **Secondary analysis, decided after seeing the primary result:** the same QAOA with the CVaR objective (Barkoutsos et al., Quantum 4, 256, 2020) at α = 0.1 instead of the expected energy. Same QUBO, λ, 11 qubits, books, depths, initial points (10 random plus INTERP and padded for p > 1), rule for p, fake backend, shots and success tables. It is reported next to the primary result and never replaces it. | The primary result showed QAOA concentrating on feasible allocations but not on good ones; CVaR optimizes only the best α share of the distribution and is a standard response to that. Written before any CVaR run. |
| 2026-11-27 | **Readings of the real-hardware row, recorded before the hardware run.** Only the primary QAOA goes to hardware, at the chosen p = 1 with the ideal-layer angles, on the six noisy-layer books, 4,096 shots; the CVaR analysis does not. The device is chosen among ibm_kingston, ibm_fez and ibm_marrakesh by the same rule as the fake backend, on that day's calibration. Circuits are transpiled on the day (level 3, seed 2026) and their depth, two-qubit gate count and layout are recorded at submission. "With and without error mitigation" means each circuit runs twice: without error suppression, and with dynamical decoupling (XY4) plus Pauli twirling of gates and measurements, the options SamplerV2 offers in qiskit-ibm-runtime 0.52.1. The official verdict is read from the run without mitigation; the other is reported next to it. | The hardware row said only "reported with and without error mitigation"; these readings are fixed in `scripts/run_ibm.py` and written here before the run they affect, as the independent review asked. |
| 2026-11-27 | Best-sample approximation ratio in the measured layers (noisy simulator, hardware): taken from the shots actually observed, not from a new sample of their frequencies. | Clarified after the independent review; the resample was meant only for the ideal layer, which has exact probabilities. It is not evidence (section 3) and no verdict depends on it. |
| 2026-11-28 | **Descriptive measure, added after the results (not a criterion):** the overtime blocks a measured allocation asks for on average (`qaoa.mean_blocks`), from the official ideal run at p = 1, simulated again from its stored angles (a test checks that this gives back the recorded P(optimum), P(feasible) and decision of all 20 books). Median over the 20 books: 5.71 blocks for QAOA against 7.75 for random guessing (half of each book's blocks), lower in every book; the QAOA decision never uses more than 4 of the 8 blocks. Values in `results/demo_plan.json`. | Asked during the review of the demo: on the showcase book the QAOA decision (3 of 8 blocks) loses almost as much as no overtime at all. The measure shows how P(feasible) rises (by asking for fewer blocks, not by finding valuable plans). The verdicts, criteria and recorded results are unchanged. |
