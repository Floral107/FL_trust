# Data layout — FL_trust results

All result CSVs behind the paper's tables and figures live here, organized by
**strategy family**. Every file is a tidy CSV (one row per experiment cell), so
it loads with `pandas` and pivots into any table or figure.

| Path | Family | Datasets |
|------|--------|----------|
| `combo/` | Per-client contribution scores of the FedAvg baseline | all 8 (IID + non-IID) |
| `bl/` | BL: baseline FedAvg, final global model on all 7 metrics | non-IID only |
| `et/` | ET: explicit (in-loss) trust training | non-IID only |
| `st/` | ST: static score-based reweighting | non-IID only |
| `dy/` | DY: dynamic score-based reweighting | non-IID only |
| `tab4_summary.csv` | Tab. 4 aggregate (mean/std over seeds) | non-IID only |

## Common dimensions
- **num_clients (K)**: `4`, `20`
- **seed**: `42, 107, 123, 2025, 9928`
- **eval metrics** (7, in `bl/ et/ st/ dy/`): `acc, loss, rel, res, fairDP, fairEO, priv`
  - `imdbnoniid` has no sensitive attribute, so `fairDP`/`fairEO` are `NaN`

## `combo/` — contribution scores (GTG-Shapley and leave-one-out)
Per-client contribution scores of the plain equal-weight FedAvg baseline, for
every round. This is the scoring data the paper's contribution analysis uses.
- Datasets: `adult, cifar, imdb, celeba` and their `*noniid` variants
- Files: `results_<ds>_gtg.csv`, `results_<ds>_l1o.csv` (1200 rows each:
  5 seeds × 10 rounds × 24 client slots [K=4 + K=20])
- Row = (dataset, partition, num_clients, seed, round, client_id)
  - `dataset` holds the base name (`adult`, not `adultnoniid`); `partition`
    (`iid` / `noniid`) tells the two apart
- Columns, per scored metric `<m>`: `global_<method>_<m>` (metric of the global
  model that round) and `<method>_<m>_contribution` (the client's score), where
  `<method>` is `gtg` or `l1o` and `<m>` ∈ `acc, loss, fair, fair_eo, rob, adv, priv`.
  `acc_contribution` duplicates `<method>_acc_contribution` where both exist.
- Not every metric exists for every dataset:
  - `imdb*`: no `fair` / `fair_eo` (no sensitive attribute)
  - `adult*`, `cifar*` also carry `accuracy, precision, recall, f1, loss` of the
    global model, and `<method>_fair_eo_abs_contribution` = |`<method>_fair_eo_contribution`|
  - `cifar*`: the acc/loss scores are unprefixed, `acc_contribution` and
    `loss_contribution` (no `<method>_acc_contribution` / `<method>_loss_contribution`)
- Known gaps (rows present, values `NaN`): `celeba` IID 13% of rows for
  acc/fair/fair_eo (and l1o loss) and 33% for rob; `celebanoniid` ~3% across metrics;
  `adult` IID `gtg_adv` 2%.
- Built by: `robustness.py --method {gtg,l1o}_<m>` (or `eval.ps1`), one raw file
  per (dataset, seed, method), merged on
  (dataset, partition, num_clients, seed, round, client_id). The merge script is
  not part of this release.

## `bl/` — BL (baseline FedAvg)
The round-10 global model of the equal-weight baseline, scored on all 7 metrics.
Reference row for ET/ST/DY.
- Files: `results_<ds>_bl.csv` (10 rows: 2 K × 5 seeds)
- Row = (dataset, partition, num_clients, seed, round)
- Built by: `eval_bl_models.py` (reads `420/<ds>/<K>/<seed>/global_model_round_10.keras`)

## `et/` — ET (explicit training)
Models trained with an in-loss intervention, scored on all 7 metrics.
- Files: `results_<ds>_et.csv`
- Row = (dataset, partition, num_clients, seed, **mode**, round)
  - `mode` ∈ `fair` (DP penalty), `adv` (PGD adversarial training), `dp` (DP-SGD);
    `imdbnoniid` has no `fair`
- Built by: `eval_et_models.py` (reads `420_et_<mode>/<ds>/<K>/<seed>/`)

## `st/` — ST (static weighting)
FedAvg where client aggregation weights are frozen at round 2 from one metric's
contribution scores, then applied in rounds 3-10. Scored on all 7 metrics.
- Files: `results_<ds>_st.csv`
- Row = (dataset, partition, num_clients, seed, **weight_metric**, round)
  - `weight_metric` = the metric whose contribution drove the weighting
    (`acc, loss, fairdp, faireo, rel, res, priv`; `imdbnoniid` has no fair ones)
- The **diagonal** (eval metric == weight_metric) is the ST cell Tab. 4 is about
  (see the caveat under `tab4_summary.csv`); off-diagonal cells show how
  weighting by X affects metric Y.
- Built by: `eval_stdy_models.py --strats st` (reads `420_st_<weight_metric>/...`)

## `dy/` — DY (dynamic weighting)
Like `st`, but weights are recomputed each round from that round's scores.
Same schema as `st`.
- Files: `results_<ds>_dy.csv`
- Built by: `eval_stdy_models.py --strats dy` (reads `420_dy_<weight_metric>/...`)

**Missing cells** (4 of 5 seeds instead of 5): `celebanoniid` ST K=4 `acc`,
ST K=20 `rel`, DY K=20 `fairdp`. Everything else in `bl/ et/ st/ dy/` is complete.

## `tab4_summary.csv` — Tab. 4 aggregate
One row per (dataset, K, row, metric) with `mean`, `std` and `n` (seeds used);
`row` ∈ `BL, ST, DY, ET-fair, ET-adv, ET-dp`. Fair metrics of `imdbnoniid` have
`n = 0` and `NaN` mean. The builder script is not part of this release and the
file is included as a precomputed snapshot: `loss` is reported as `exp(-loss)`
(higher is better), `std` is the population std (ddof=0), and the ST/DY
values do not equal the plain per-`weight_metric` means of `st/` / `dy/`, so do
not expect to reproduce it with a simple groupby over those files.

## Regenerating
Models must exist first (see the top-level README): `420/` (BL),
`420_et_<mode>/` (ET), `420_{st,dy}_<weight_metric>/` (ST/DY).
- `.\eval.ps1 <ds> <partition> <method>` or `python robustness.py ...` → raw `combo/` inputs
- `python eval_bl_models.py   --datasets <ds>`  → `bl/`
- `python eval_et_models.py   --datasets <ds>`  → `et/`
- `python eval_stdy_models.py --datasets <ds>`  → `st/`, `dy/`

The `eval_*_models.py` scripts are idempotent and resumable.
