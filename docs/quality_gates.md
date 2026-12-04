# Quality gates

Seven gates, passed before the last pull request of the build and before publication. Each one
says what it checks, how, and where its evidence is. The numbers quoted here come from
`results/` through `src/claims.py`, like the READMEs.

| Gate | What it checks | How | Result |
|---|---|---|---|
| G1 Clean clone | A reader with no context can follow "How to run" | A fresh clone in an empty temporary folder, with no environment, cache or file outside the repository, following `README.en.md` command by command on macOS: environment, install, tests, notebooks, demo, figures and the hardware rehearsal | Passed on 2026-12-04: every step ran as written (tests all passed, both notebooks ran, the demo answered, figures and rehearsal ran). Afterwards only run metadata differed from the repository (execution times, and new IDs and dates in the rehearsal file): the outputs of the notebooks and the figures were identical |
| G2 Documents against code | Every number of the READMEs and of `docs/` matches its source | `tests/test_claims.py`, `tests/test_readmes.py`: every number must be produced by a named fact, or the test fails (a membership check: a number typed by hand is caught; a value moved to another row whose fact has the same text would not be; the pairings that matter most, the 0.50 with its reason and the greedy rule with the earliest-due-date rule, are checked in the same paragraph by `tests/test_readmes.py`). `tests/test_docs_numbers.py`: the pre-registered thresholds equal the constants of the verdicts, the change log equals the result files, the schedule and the R6 note follow `tasks.csv`, every relative link exists. `tests/test_parameters_doc.py`: every parameter value equals the code. `tests/test_management.py`: the diagrams hold placeholders filled from the code, and the generated blocks equal their sources | Passed. Dates of past decisions are records and are left as written |
| G3 Traceability | Each decision has a place and an evidence | [traceability.md](traceability.md), checked by `tests/test_docs_numbers.py::test_every_traceability_row_names_existing_files_and_tests` | Passed: every row names files and tests that exist |
| G4 Independent review | A reader from outside understands the project and finds no flaw | A reviewer with a clean context, in two roles: a recruiter or manager with two minutes, and a technical reviewer of quantum computing and machine learning | Done in the review before the pull request; its findings and how each was handled are listed in the pull request |
| G5 Mutation of the formulation | The tests of the QUBO and Ising formulation catch a broken formulation | `scripts/mutation_check.py`: sign of the penalty, λ, slack bits, linear and quadratic terms, qubit order, capacity, Ising conversion and more | Passed: 17 of 17 mutations caught (`results/mutation_check.json`, run again for this pull request with the same result) |
| G6 Claims | Each statement is classified, with no quantum advantage | [claims.md](claims.md): measured result, hypothesis of the simulated data, opinion, or exploratory; it states the risk of learning the rule of the data back, why the registered lead time never flags a delay, how close the greedy rule is to the optimum, probability concentration as the metric, and the AI-help statement | Passed, checked by `tests/test_claims.py` |
| G7 Visual check | Figures and screens read well on a phone | Every figure, the demo screens and the social preview opened and looked at: legibility, contrast, cuts, overlaps | Passed. In this pull request only the GUT figure changed, and it was checked; the demo and the result figures are unchanged since their last check, and their tests pin them byte for byte |

## Code review rules applied at every gate

- Test first: every change of code started from a failing test.
- A failing test, hook or CI step is investigated down to its cause before anything is changed.
- No test is loosened to pass; a wrong expectation is corrected with the reason in the commit.
