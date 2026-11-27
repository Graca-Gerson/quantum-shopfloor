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
