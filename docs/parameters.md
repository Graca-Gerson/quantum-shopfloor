# Why these parameters

Every parameter that shapes a result is listed here with its value and the reason behind it. A test (`tests/test_parameters_doc.py`) reads this table and fails if any value differs from the code, so the reasons cannot fall behind the code. All data are fictional, and every choice below was fixed before the results it affects were seen (see `docs/experiment_plan.md`).

## Synthetic data (`src/data.py`)

| Parameter | Value | Why |
|---|---|---|
| `data.SEED` | `2026` | One fixed seed for every random step, so anyone can reproduce the exact same data, books and optimizer starts. |
| `data.N_ORDERS` | `2000` | Large enough for a 60/20/20 temporal split with hundreds of orders in each part; small enough to train in seconds on an 8 GB laptop. |
| `data.START_DATE` | `'2025-01-02'` | Almost two years of releases, so the yearly load cycle appears in training and again in validation and test. |
| `data.END_DATE` | `'2026-10-30'` | Ends before the project date, so the whole history is in the past. |
| `data.FAMILY_PROBS` | `{'brackets': 0.3, 'shafts': 0.25, 'housings': 0.25, 'assemblies': 0.2}` | A product mix where simple parts are common and long assemblies are rarer, as in a typical job shop. |
| `data.TIER_PROBS` | `{'A': 0.2, 'B': 0.5, 'C': 0.3}` | A small strategic group (A), a large core (B) and occasional customers (C). |
| `data.DUE_BUFFER_DAYS` | `{'A': (0, 2), 'B': (1, 4), 'C': (2, 6)}` | Promises are the registered lead time plus a buffer; strategic customers get the tightest promises, which is where delays hurt most. |
| `data.LOAD_KNEE_PCT` | `70.0` | Queues grow slowly at moderate load and sharply near full capacity; 70 % is where the simulated congestion starts. |
| `data.LOAD_EFFECT` | `0.6` | At 100 % load an order takes up to 60 % longer than registered. The effect is quadratic above the knee, so it is non-linear on purpose. |
| `data.SUPPLIER_PASS_THROUGH` | `0.7` | Part of a late raw-material delay is absorbed by slack in the routing; 70 % reaches the order. |
| `data.OPS_EFFECT_DAYS` | `0.35` | Each operation above the family's typical routing adds a third of a day of queue and setup. |
| `data.QUANTITY_EFFECT_DAYS` | `0.6` | Bigger orders take longer, with diminishing effect (logarithmic in quantity). |
| `data.NOISE_SD_FRACTION` | `0.12` | Noise of 12 % of the registered lead time keeps the problem honest: even the true rule cannot predict every order. |
| `data.MIN_LEAD_FRACTION` | `0.5` | A floor so that noise never produces an implausibly short lead time. |
| `data.FAMILIES` | `{'brackets': {'registered_lead_time_days': 6, 'ops_min': 3, 'ops_max': 5}, 'shafts': {'registered_lead_time_days': 8, 'ops_min': 4, 'ops_max': 7}, 'housings': {'registered_lead_time_days': 10, 'ops_min': 5, 'ops_max': 9}, 'assemblies': {'registered_lead_time_days': 14, 'ops_min': 8, 'ops_max': 14}}` | Four families from simple machined parts to assemblies. Registered lead times of 6 to 14 days are typical of a make-to-order job shop, and longer routings go with longer lead times. These values also set the reference forecast and, through the operations, the overtime blocks. |
| `data.QUANTITY_MIN` | `10` | Smallest order worth releasing as a production order. |
| `data.QUANTITY_MAX` | `500` | Largest batch the fictional shop takes in one order; it caps the long tail of the lognormal. |
| `data.QUANTITY_MEDIAN` | `100.0` | Typical order of about 100 pieces; also the size at which the quantity effect is zero. |
| `data.QUANTITY_LOG_SD` | `0.6` | Lognormal spread that places most orders between roughly 40 and 250 pieces, with a few large ones. |
| `data.LOAD_MIN` | `40.0` | A running shop is rarely below 40 % load; it bounds the simulated series. |
| `data.LOAD_MAX` | `100.0` | Load cannot exceed full capacity. |
| `data.LOAD_BASE_PCT` | `72.0` | Average load slightly above the congestion knee, so delays are a common problem but not constant. |
| `data.LOAD_SEASON_AMPLITUDE_PCT` | `12.0` | A visible yearly peak and valley of about 12 points, so busy and quiet periods both appear in every split. |
| `data.LOAD_TREND_PCT` | `6.0` | Slow growth over the two years; the test period is slightly busier than training, which a model has to cope with. |
| `data.LOAD_NOISE_SD_PCT` | `7.0` | Day-to-day variation around the seasonal curve. |
| `data.SUPPLIER_DELAY_MAX` | `8.0` | Upper bound on a supplier's historical average delay. |
| `data.SUPPLIER_DELAY_SHAPE` | `2.0` | Gamma shape giving a right-skewed delay: most suppliers are close to on time, a few are often late. |
| `data.SUPPLIER_DELAY_SCALE` | `0.8` | Gamma scale; together with the shape, an average historical delay of 1.6 days. |

## Forecast (`src/forecast.py`)

| Parameter | Value | Why |
|---|---|---|
| `forecast.TRAIN_SHARE` | `0.6` | Pre-registered temporal split: the past trains the model. |
| `forecast.VALIDATION_SHARE` | `0.2` | The next 20 % chooses the model and provides the residuals for the risk; the last 20 % is only for reporting. |
| `forecast.SUCCESS_MAE_RATIO` | `0.7` | Pre-registered: success needs at least a 30 % error reduction against the registered lead time. |
| `forecast.FAILURE_MAE_RATIO` | `0.9` | Pre-registered: less than a 10 % reduction counts as failure. |
| `forecast.SUCCESS_BA_GAIN` | `0.1` | Pre-registered: success needs 10 points more balanced accuracy on "late / not late" than the registered lead time. |

The gradient-boosting model uses scikit-learn defaults with `random_state = data.SEED`. No hyperparameter search was run, so the test split could not leak into the model choice.

## Daily order book (`src/order_book.py`)

| Parameter | Value | Why |
|---|---|---|
| `order_book.N_ORDERS_IN_BOOK` | `7` | Seven decision bits plus four slack bits make 11 qubits: small enough to simulate exactly and with noise on a laptop, and to fit a short hardware run. |
| `order_book.N_BOOKS` | `200` | Enough books for the miss rate of each rule to be stable to a few percentage points; brute force over 128 allocations per book takes milliseconds. |
| `order_book.BLOCK_HOURS` | `2` | Overtime is planned in 2-hour blocks, a common granularity for an extra half-shift slot. It also keeps the capacity at 8 units, which needs exactly 4 slack bits. |
| `order_book.CAPACITY_BLOCKS` | `8` | 16 hours of overtime: the books ask for 10 to 19 blocks, so capacity always binds and there is a real choice to make. |
| `order_book.OPERATIONS_PER_BLOCK` | `4` | Orders with longer routings need more overtime at the bottleneck: one block per four operations, rounded up. |
| `order_book.MAX_BLOCKS` | `4` | No single order can take more than half of the day's overtime. |
| `order_book.DAYS_SAVED_PER_BLOCK` | `0.5` | One block is 2 hours of a two-person crew at the bottleneck, 4 person-hours, roughly half of an 8-hour bottleneck day for that order. So each block recovers about half a day of lead time. |
| `order_book.DELAY_COST_BY_TIER` | `{'A': 10.0, 'B': 5.0, 'C': 2.0}` | Relative cost of a late order by customer tier, in arbitrary units. Only the ratios matter to the decision. |

Orders enter a book only if they are still open and not yet past their due date on the plan date. A planner can see both facts that day, and an order already past due cannot be saved by overtime.

## QUBO and Ising (`src/qubo.py`)

| Parameter | Value | Why |
|---|---|---|
| `qubo.PENALTY_FACTOR` | `1.1` | λ = 1.1 × the sum of the values. With integer blocks, any bitstring that breaks the capacity (or uses the wrong slack) pays at least λ, which puts it at least 0.1 × Σv above every feasible allocation. A larger factor would also separate them but would flatten the objective further relative to the penalty. Tested by brute force on all 2,048 states. |
| `qubo.N_SLACK_BITS` | `4` | Bounded binary slack with weights 1, 2, 4, 1 represents exactly 0 to 8 blocks, the full capacity, and nothing above it, so no slack setting can hide a violation. |
| `qubo.N_QUBITS` | `11` | 7 decision qubits plus 4 slack qubits; qubit q is variable q (decisions first, Qiskit little-endian). Small enough for exact and noisy simulation on an 8 GB laptop and for a short hardware run. |

## QAOA (`src/qaoa.py`)

| Parameter | Value | Why |
|---|---|---|
| `qaoa.SEED` | `2026` | The project seed also fixes the optimizer's random starting points, the transpiler and the simulators. |
| `qaoa.P_VALUES` | `(1, 2, 3)` | Pre-registered depths: deep enough to see whether more layers help, shallow enough that the transpiled circuit has a chance on today's hardware. |
| `qaoa.N_STARTS` | `10` | Pre-registered: ten random starts per depth reduce the chance of reporting a poor local minimum. Depths above 1 add two more starts (INTERP and the padded previous angles). |
| `qaoa.MAX_ITER` | `300` | Pre-registered COBYLA limit per start; with at most 6 angles the search settles well within it. |
| `qaoa.GAMMA_RANGE` | `(0.0, 3.141592653589793)` | With the Hamiltonian divided by its largest coefficient, the official p = 1 angles of the 20 books have |γ| between 0.35 and 0.50, well inside this range. Negative γ is covered by the symmetry E(γ, β) = E(−γ, −β). |
| `qaoa.BETA_RANGE` | `(0.0, 3.141592653589793)` | One full period of the mixer: E(γ, β + π) = E(γ, β). Half a period, the first choice, missed every good minimum (they lie at β in (π/2, π)); a monotonicity test found it. See the plan's change log. |
| `qaoa.N_IDEAL_BOOKS` | `20` | Pre-registered sub-batch: the first 20 books of the batch, enough for a median that one odd book cannot move much. |
| `qaoa.N_NOISY_OTHER_BOOKS` | `5` | Pre-registered: the showcase plus five other books for the noisy layer (and the hardware), so six circuits. |
| `qaoa.SHOTS` | `4096` | Standard error of any probability at most 0.8 percentage points (√(0.25 / 4096)); also the hardware shot count, which keeps the quantum time well inside the quota. |
| `qaoa.P_CHOICE_FRACTION` | `0.9` | Pre-registered rule for p: the smallest depth within 90 % of the best median P(optimum), because every extra layer costs many two-qubit gates on hardware. |
| `qaoa.IDEAL_SUCCESS_MULTIPLE` | `5.0` | Pre-registered: ideal success needs a median P(optimum) of at least 5 × uniform (3.9 %), a clear concentration rather than noise. |
| `qaoa.IDEAL_MIN_OPTIMUM_HITS` | `10` | Pre-registered: the QAOA decision must equal the optimum in at least half of the 20 books. |
| `qaoa.NOISY_SUCCESS_MULTIPLE` | `2.0` | Pre-registered: under noise, at least 2 × uniform, a lower bar because noise pushes every distribution towards uniform. |
| `qaoa.NOISY_MIN_FRACTION_OF_IDEAL` | `0.5` | Pre-registered: at least half of the ideal P(optimum) must survive the noise. |
| `qaoa.FAKE_BACKENDS` | `('FakeKingston', 'FakeFez', 'FakeMarrakesh')` | The three Heron r2 processors of the account's plan, as fake backends with their own calibration snapshots. |
| `qaoa.FAKE_TIE_TOLERANCE` | `0.05` | Pre-registered: median CZ errors within 5 % count as a tie, broken by the lower median readout error. Measured: Kingston 0.00183, Marrakesh 0.00329, Fez 0.00390, so no tie. |
| `qaoa.OPTIMIZATION_LEVEL` | `3` | Pre-registered: the heaviest preset transpilation, which scores layouts by calibrated error and cancels gates; the depth and CZ count it produces are reported. |
| `qaoa.CVAR_ALPHA` | `0.1` | Secondary analysis, decided after the primary result: CVaR over the best 10 % of the distribution, the value used by Barkoutsos et al. (2020). |
| `qaoa.UNIFORM_P_OPTIMUM` | `0.0078125` | Derived, not tuned: random guessing finds the one optimal allocation with probability 1 / 2^7 = 1/128 ≈ 0.78 %, since a book has seven yes-or-no decisions (the slack bits are summed out). It is the bar every pre-registered verdict multiplies (5 × ideal, 2 × noisy), computed from `order_book.N_ORDERS_IN_BOOK` so it cannot drift from the book size. |

## Hardware run (`scripts/run_ibm.py`)

| Parameter | Value | Why |
|---|---|---|
| `run_ibm.HARDWARE_BACKENDS` | `('ibm_kingston', 'ibm_fez', 'ibm_marrakesh')` | The real devices behind the three fake backends; the same calibration rule picks one on the day of the run. |
| `run_ibm.SIMULATED_BACKEND` | `'FakeKingston'` | The fake backend chosen by the pre-registered rule, used for the local rehearsal. |
| `run_ibm.CHANNEL` | `'ibm_quantum_platform'` | The current IBM Quantum channel name in qiskit-ibm-runtime 0.52.1. |
| `run_ibm.SHOTS` | `4096` | Same shots as the noisy layer, so the hardware is judged on the same footing. |
| `run_ibm.QUOTA_SECONDS` | `600.0` | Open Plan: 10 minutes of quantum time every 28 days. The script stops before submitting if the estimate exceeds it, unless forced explicitly. |
| `run_ibm.PUB_OVERHEAD_SECONDS` | `2.0` | Allowance per circuit for loading and compiling on the device, on top of the shots. |
| `run_ibm.JOB_OVERHEAD_SECONDS` | `10.0` | Allowance per job for setup. |
| `run_ibm.SAFETY_FACTOR` | `2.0` | The estimate is our own model, not IBM's meter, so it is doubled. |
| `run_ibm.MITIGATION_SETTINGS` | `{'none': {'dynamical_decoupling': False, 'twirling': False}, 'dd_twirling': {'dynamical_decoupling': True, 'twirling': True}}` | Every circuit is run without and with dynamical decoupling (XY4) plus Pauli twirling of gates and measurements, the error-suppression options SamplerV2 offers in qiskit-ibm-runtime 0.52.1, so the result is reported both ways. |
| `run_ibm.FINAL_JOB_STATES` | `('DONE', 'CANCELLED', 'ERROR')` | Mirrors `RuntimeJobV2.JOB_FINAL_STATES` in qiskit-ibm-runtime 0.52.1. `--retrieve` reads the status first and fetches results only from a DONE job, because `result()` waits with no time limit and a queued job would keep it waiting indefinitely. |
