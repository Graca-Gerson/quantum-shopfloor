# Claims and their evidence

Every statement the READMEs make is listed here with its class and its source:

- **Measured result**: a number produced by the code and saved in `results/`.
- **Hypothesis**: something that holds in this simulated data and may not hold anywhere else.
- **Opinion**: the author's reading, labelled as such.
- **Exploratory**: a measure computed after a pre-registered verdict. It describes the result
  and never changes the verdict.

The criteria were written in [experiment_plan.md](experiment_plan.md) before each run. Every
number in this file is recomputed from `results/` by `src/claims.py`, and `tests/test_claims.py`
fails if a number here does not come from there.

There is **no quantum advantage** in this project, and none is claimed.

## The thesis

AI predicts. Quantum doesn't decide yet, and I measured why.

| Claim | Class | Evidence |
|---|---|---|
| The lead-time forecast beats the registered lead time: mean absolute error of 1.01 days against 1.63 days on the test split. | Measured result | `results/forecast_metrics.json` |
| The linear model ties the boosting model on the test split (1.00 days against 1.01 days). The gain is against the registered lead time, not between the two models. | Measured result | `results/forecast_metrics.json` |
| The registered lead time has a balanced accuracy of 0.50 for the late class because it never flags a delay: in this data the due date is the registered lead time plus a buffer, so by construction it always predicts "on time". The forecast reaches 0.77. | Measured result | `results/forecast_metrics.json`, `src/data.py` |
| The forecast may be learning back the rule the author wrote to generate the data. Its accuracy here says nothing about a real factory. | Hypothesis | `docs/experiment_plan.md` (forecast success criteria) |
| QAOA on 11 qubits (7 orders, 4 slack bits) did not decide better than chance on the ideal simulator, the noisy simulator or real hardware. | Measured result | The three sections below |
| Forecasting is already ground that classical AI covers well; combinatorial decisions at scale are where quantum computing may matter one day. | Opinion | — |

## QAOA: pre-registered results

The metric of every QAOA verdict is probability concentration: how much of the measured
probability falls on the optimal allocation, P(optimum), against 0.781 % for a uniform draw over
the allocations of 7 orders. It is the quantity the criteria were written on, and the reason the
decision row of the table is also reported: a concentration slightly above chance does not
become a usable decision.

| Layer | Books | Median P(optimum) | Median P(feasible) | Decision = optimum | Verdict |
|---|---|---|---|---|---|
| Uniform draw | 20 books | 0.781 % | 0.59 | — | — |
| Ideal simulator, p = 1 | 20 books | 0.783 % | 0.88 | 0 of 20 | partial success (indistinguishable from chance) |
| Uniform draw | 6 books | 0.781 % | 0.633 | — | — |
| Ideal simulator, same books | 6 books | 0.625 % | 0.902 | — | — |
| Noisy simulator (FakeKingston) | 6 books | 0.659 % | 0.882 | 0 of 6 | failure |
| **ibm_kingston, without mitigation (official)** | 6 books | **0.525 %** | 0.886 | 0 of 6 | **failure** |
| ibm_kingston, dynamical decoupling + twirling | 6 books | 0.757 % | 0.839 | 0 of 6 | failure |

| Claim | Class | Evidence |
|---|---|---|
| Ideal simulator: the verdict falls in the "partial success" row only because 0.783 % is above 0.781 %. The two are indistinguishable, and the decision matched the optimum in 0 of 20 cases. It is reported as a partial success by the rule, never as a success. | Measured result | `results/qaoa_ideal.json` |
| The hardware run gives the pre-registered verdict **failure** in both runs: median P(optimum) 0.525 % without mitigation and 0.757 % with dynamical decoupling and Pauli twirling, both at or below 0.781 %. It confirms the noisy-simulator result. | Measured result | `results/hardware_run.json` |
| The hardware failure is inherited from the ideal distribution: on these books the ideal simulator is already below chance (0.625 %), and the median hardware P(optimum) is 0.98 of the ideal without mitigation and 1.10 with it. On a distribution this close to uniform, P(optimum) cannot measure what the hardware noise costs; the gate count is the hardware lesson. | Measured result | `results/hardware_run.json`, `src/claims.py` (`hardware_summary`) |
| The hardware books are the 6 books of the noisy layer (the showcase and five others), not the 20 books of the ideal layer. On those same 6 books the ideal simulator gives 0.625 %, so the hardware is compared with 0.625 % and 0.659 %, not with the 0.783 % of the 20 books. | Measured result | `results/qaoa_ideal.json`, `results/qaoa_noisy.json`, `results/hardware_run.json` |
| QAOA learns the rule, not the quality: on the ideal simulator P(feasible) rises well above chance (0.88 against 0.59), while P(optimum) stays at chance level. | Measured result | `results/qaoa_ideal.json` |
| On hardware P(feasible) is also high (0.886 without mitigation, 0.839 with twirling, against 0.633), but it is not evidence of the same lesson: readout errors and relaxation push measured qubits toward the "not selected" state, which means fewer orders with overtime and plans that fit more easily. Twirling evens out the readout bias, so 0.839 is the more conservative figure. | Measured result (descriptive; the physical reading is a hypothesis) | `results/hardware_run.json` |
| It rises by asking for fewer overtime blocks, not by finding valuable plans: the measured allocations ask for 5.71 blocks on average against 7.75 for chance (medians over 20 books), and the QAOA decision never uses more than 4 of 8 overtime blocks. | Measured result (descriptive measure added after the results; see the change log) | `results/demo_plan.json` |
| Hardware cost: the penalty that enforces the overtime limit couples every qubit with every other. On a chip where each qubit talks only to its neighbours, that becomes 194 CZ gates and a depth of 300 to 306 for a single QAOA layer (p = 1), the same as the noisy simulator predicted (194 CZ, depth 300). | Measured result | `results/hardware_run.json`, `results/qaoa_noisy.json` |
| Real run: ibm_kingston, chosen by the pre-registered rule (lowest median CZ error on the day), 2026-12-04, 4,096 shots per circuit, two jobs: dc9cm206hquc73a5pkvg (without mitigation) and dc9cm3247qes73bjbvd0 (dynamical decoupling + twirling). The circuits use the angles found on the ideal simulator, as planned, not angles optimized again on hardware. The two jobs used 0.29 RU (about 17 s of quantum time), against a conservative estimate of 113.8 s. | Measured result | `results/hardware_jobs.json`, `results/hardware_usage.json` |
| An error of mine in the angle search was found by a monotonicity test and corrected. The first ideal run gave 0.75 % and 1 of 20; the corrected run is the official one. Both results are recorded. | Measured result | Change log of `docs/experiment_plan.md`, `results/qaoa_ideal_first_run.json` |
| Secondary analysis, decided after the primary result: the CVaR objective (α = 0.1) helps little (0.93 % at p = 3 on the ideal simulator; 0.818 % on the noisy simulator) and the deeper circuit needs 666 CZ gates. It does not change the picture and did not go to hardware. | Measured result | `results/qaoa_cvar_ideal.json`, `results/qaoa_cvar_noisy.json` |
| A brute-force search solves the same problem instantly; QAOA here is a measured experiment, not a tool anyone should use to decide. | Opinion | — |

## Planning rules (200 books)

| Claim | Class | Evidence |
|---|---|---|
| A simple greedy rule (value per overtime block) finds the optimum in 88.5 % of the 200 books, with a mean gap of 0.6 %. "Earliest due date first", the rule a planner often uses, misses the optimum in 85.5 % of the books, with a mean gap of 29.5 %. The greedy rule wins today, by far. | Measured result | `results/order_book_batch.json` |
| These planning numbers come from the simulated data and its cost model; on a real shop floor the gap between the two rules may be different. | Hypothesis | `src/order_book.py` |

## Exploratory, after the verdicts

These measures were computed after the pre-registered verdicts, kept apart from them, and change
none of them.

| Claim | Class | Evidence |
|---|---|---|
| Showcase book on hardware: the decision of both runs has an expected delay cost of 4.83, below the 5.48 of a random plan that fits. It is not a QAOA gain: the decision beats the runner-up by 87 against 83 counts without mitigation and 67 against 64 with it, a tie within sampling noise. The distribution is nearly flat, and P(optimum) on this book is 0.562 % and 0.415 %. | Exploratory | `results/hardware_run.json`, `src/claims.py` (`hardware_showcase`) |
| Sampling QAOA and keeping only the plans that fit loses more than drawing a random plan that fits. Ideal simulator: in 20 of 20 books (showcase 5.65 against 5.48). Hardware, showcase: 5.69 without mitigation and 5.64 with it, against 5.48. | Exploratory | `src/claims.py` (`ideal_feasible_sample_losses`, `hardware_showcase`) |
| On the showcase book, the ideal P(optimum) is also below chance: 0.525 % against 0.781 % (by coincidence the same rounded value as the hardware median without mitigation; they are different measures). | Exploratory | `results/demo_plan.json` |
| The uniform baseline of the criteria is lenient to QAOA: it draws over every allocation, feasible or not. A uniform draw among the plans that fit would find the optimum of the showcase with probability 1.12 %, a stricter bar that QAOA does not reach either. | Exploratory | `results/demo_plan.json` |
| The run with dynamical decoupling and twirling has a higher median than the run without (0.757 % against 0.525 %). The rule does not test this difference, and it does not change the verdict. | Exploratory | `results/hardware_run.json` |

## Next experiment (not run)

An unbalanced penalty without slack bits would use 7 qubits instead of 11 qubits, and a shallower
circuit. It is a direction to test, not a result.

## How this project was built

Built with the help of AI assistants; problem framing, decisions and review by the author.

| Claim | Class | Evidence |
|---|---|---|
| The QUBO formulation is checked by 17 of 17 mutations caught by its tests. | Measured result | `results/mutation_check.json` |
| The factory ("Example Factory"), its orders and its customers are fictitious; no real data is used. | Measured result | `src/data.py` |
