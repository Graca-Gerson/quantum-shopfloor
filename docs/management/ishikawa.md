# Ishikawa diagram (6M)

Why orders end up late in the daily plan of the fictional Example Factory, by category, and which
causes this project models. The content lives in [`diagrams.toml`](diagrams.toml); the table and
the figure are generated from it.

![Ishikawa diagram of late orders](figures/ishikawa.png)

## Causes by category

`yes`: simulated by the data generator or used by the plan. `partly`: only in part. `no`: left out
on purpose.

<!-- generated:ishikawa -->
| Category (6M) | Cause | Modeled in this project |
|---|---|:---:|
| Method | Overtime placed by a fixed rule (earliest due date first) | yes |
| Method | Due date promised from the registered lead time plus a buffer | yes |
| Method | No re-planning during the day | no |
| Machine | Queues grow fast when the shop load passes about 70% | yes |
| Machine | Breakdowns and maintenance stops | no |
| Material | Late raw material from suppliers | yes |
| Material | Material shortages and quality rejects | no |
| Manpower | Overtime limited to a few 2-hour blocks per day | yes |
| Manpower | Operator skills and absences | no |
| Measurement | Registered lead time ignores load, routing length and batch size | yes |
| Measurement | Plan judged by a forecast risk learned from simulated data, not by real outcomes | partly |
| Environment | Yearly cycle and slow growth of the shop load | yes |
| Environment | Urgent orders arriving during the day | no |
<!-- /generated:ishikawa -->

## What this means for the results

The forecast and the overtime plan can only react to causes marked `yes`. Breakdowns, shortages,
absences, re-planning during the day and urgent orders are not in the data, so the measured gains
hold for the simulated factory only. The data are synthetic: a model trained on them may simply
learn the generating rule back (risk R3 in the [GUT matrix](gut_matrix.md)).

## How to update

Edit `diagrams.toml`, then run `python -m src.management` (table) and
`python scripts/make_management_figures.py` (figure).
