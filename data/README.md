# Data: fictional order history

`orders.csv` holds 2,000 **fictional** production orders of the fictional "Example Factory". No row comes from a real company. The file is produced by `src/data.py` with seed 2026 and is byte-identical on Ubuntu, Windows and macOS: a test pins its SHA-256, and another test checks that the versioned file matches the generator.

Regenerate it from the repository root with:

```
python -m src.data
```

## Columns

| Column | Known at release? | Meaning |
|---|---|---|
| `order_id` | yes | `OP-00001` … in release order |
| `family` | yes | product family: brackets, shafts, housings, assemblies |
| `quantity` | yes | pieces in the order (10 to 500) |
| `n_operations` | yes | operations in the routing (range depends on the family) |
| `shop_load_pct` | yes | shop load when the order was released (40 to 100 %) |
| `supplier_delay_days` | yes | historical average delay of the raw-material supplier (0 to 8 days) |
| `customer_tier` | yes | A (strategic), B, C |
| `release_date`, `release_day` | yes | release date and days since 2025-01-02 |
| `due_days`, `due_date` | yes | promised delivery: registered lead time plus a tier buffer |
| `registered_lead_time_days` | yes | lead time in the product master data, fixed per family |
| `real_lead_time_days` | **no** | what actually happened |
| `completion_date` | **no** | release date plus the real lead time, rounded up to a whole day |
| `actual_delay_days` | **no** | days late (0 when on time) |
| `late` | **no** | real lead time above the promised days |

The four columns marked **no** are only known after the order is finished. A test makes sure none of them is ever used as a forecasting feature.

## How the real lead time is generated (a hypothesis, not a fact)

```
real = registered
     + 0.6 · registered · (max(load − 70, 0) / 30)²   congestion, convex above 70 % load
     + 0.7 · supplier_delay                          late raw material
     + 0.35 · (operations − typical for the family)  complexity
     + 0.6 · ln(quantity / 100)                      order size
     + noise ~ Normal(0, 0.12 · registered)
real = max(real, 0.5 · registered)
```

This is the author's hypothesis for the simulated base, chosen to make the "registered lead time" problem visible: on average the real lead time is about 21 % above the registered one, and about a third of the orders end up late. Because the author also wrote this rule, a model that predicts these data well may just be learning the rule back. Good accuracy here says nothing about real factories.

The reason behind each constant is in [docs/parameters.md](../docs/parameters.md) ("Why these parameters"), checked against the code by a test.
