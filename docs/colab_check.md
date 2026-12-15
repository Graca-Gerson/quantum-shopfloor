# Colab check

The two notebooks open on Colab from the buttons at the top of the READMEs. This page lists the
control values: lines the notebooks print that show the run on Colab reproduces the run of the
repository. A test checks that every reference value below is printed, word for word, in the
committed outputs of its notebook.

## Provenance

- **Reference:** the outputs committed in `notebooks/` (last run on 2026-12-04, commit `f73c88f`),
  produced on macOS arm64 with Python 3.13 and the pinned dependencies of `requirements.txt`.
- **What Colab runs:** the first cell clones the current `main` branch, not that commit. A change
  in `src/` after it can move a value; record the commit Colab ran with the reading.
- **Colab run of 2026-12-04, by the author:** Python 3.13; both notebooks ran to the end with no
  error, from the buttons of `README.md` and of `README.en.md`. The printed values were not
  recorded on that day: the Colab column below says "to record" until they are.

## Inputs that fix the results

- Data: `SEED = 2026` and `N_ORDERS = 2000` in `src/data.py`; the same seed drives the order books,
  the QAOA starting points and the transpilation.
- Pinned versions that change numbers: `numpy==2.5.5`, `pandas==3.1.1`, `scipy==1.18.1` (the QAOA
  optimizer), `scikit-learn==1.9.1`, `qiskit==2.6.2`, `qiskit-aer==0.18.4`. The Colab cell installs them from `requirements.txt`.

## Control values

| Notebook | Reference (printed) | Colab |
|:---:|---|---|
| 01 | `late orders: 33.9%` | to record |
| 01 | `validation MAE: {'linear_regression': 1.16, 'gradient_boosting': 1.029}` | to record |
| 01 | `chosen model: gradient_boosting` | to record |
| 01 | `MAE vs registered lead time: 62% of the reference` | to record |
| 01 | `balanced accuracy gain (late / not late): +0.27` | to record |
| 01 | `pre-registered verdict: success` | to record |
| 02 | `qubits: 11` | to record |
| 02 | `lambda = 5.605` | to record |
| 02 | `Ising = QUBO on all 2048 states: True` | to record |
| 02 | `grid minimum -1.466 at gamma = 0.361, beta = 2.827` | to record |
| 02 | `books where the best energy never increases with depth: 20 of 20` | to record |
| 02 | `uniform: P(optimum) = 0.781%` | to record |
| 02 | `pre-registered verdict: partial success` | to record |
| 02 | `chosen: FakeKingston` | to record |
| 02 | `after transpilation (level 3) on fake_kingston: 194 CZ, depth 300` | to record |
| 02 | `median P(optimum) 0.659% against 0.781% uniform` | to record |
| 02 | `QAOA (ideal, p = 1): most probable feasible allocation = optimum in 0 of 20 books` | to record |

## How to record a Colab run

1. Open each notebook from the button in the README, run the first cell (it fetches the project
   and installs the pinned versions; restart if Colab asks, then run it again), then run all.
2. Note the date, the Python version (`!python --version`) and the commit Colab ran
   (`!git -C /content/quantum-shopfloor rev-parse --short HEAD`).
3. For each row, write `same` when the value printed on Colab is identical, or the value as printed
   between backticks when it differs. Under Provenance, add a line with the date, the Python
   version and "commit run on Colab:" followed by the commit.
4. Run `python -m pytest tests/test_colab_check.py`.

Every step is seeded, the transpilation included (`src/qaoa.py`, `transpile_for`). A seed fixes
the random choices, not the floating-point arithmetic: Colab runs on x86_64 Linux and the reference
on macOS arm64, so a difference in the last digits of the MAE, the grid minimum, P(optimum) or the
transpiled CZ count and depth can come from the platform, and the notebooks are not run by CI on
Linux. A verdict that changes, or a large difference, deserves a look: first the commit, the
Python and the package versions, then the notebook.
