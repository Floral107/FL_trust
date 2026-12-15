# Fixes on top of the submitted code

`master` holds the code and results exactly as submitted. This branch is `master` plus the fixes
below and nothing else. The results under `data/` are still the submitted ones, produced by
`master`'s code; each entry says which numbers a re-run with this code would change.

| | Fix | Changes on re-run |
|---|---|---|
| F1 | Default run config matches the published runs | nothing published |
| F2 | CelebA in-loop `res` proxy at the eval radius | CelebA ST/DY `res`-weighted training |
| F3 | `--noise_samples` reaches every dataset | nothing (default L = 100) |
| F4 | A failing LOO client fails the round | nothing |
| F5 | Coalitions averaged with FedAvg's coefficients | every non-IID contribution |
| F6 | Empty coalition cached in GTG | GTG `rel`, `priv` |
| F7 | Clean Shapley value beside GTG (`_shapley`) | nothing (new column; `FLR_SHAPLEY=0` skips it) |
| F8 | Every round, and every Tab. 5 model, seeded on its own | GTG values; `rel`/`priv` noise |
| F9 | One MIA protocol, the paper's | contribution-score `priv` (Tab. 3/4) |
| F10 | CelebA refuses attributes its cache can't hold | nothing |
| F11 | Checkpoint root resolved from the script | nothing |
| F12 | Utilization eval names its score columns right | nothing |
| F13 | scikit-learn and pandas pinned | ADULT reproducibility only |
| F14 | Table gate counts Tab. 5 and constant columns | nothing (reporting) |
| F15 | README: `paper/` runs from `code/` | nothing |
| F16 | Resume refuses a CSV with another header | nothing |
| F17 | ADULT layout load leaves the RNG alone | ADULT `rel` noise |
| F18 | No [0, 1] clip on tabular/text perturbations | ADULT `res`/`adv`; ST/DY `rel` training on ADULT, IMDB |
| F19 | Missing checkpoints and unscorable rounds fail the run | nothing |
| F20 | Rows record the scorer that wrote them; resume refuses others | nothing |
| F21 | Scoring on data no client trained on | every number, and ST/DY training |
| F22 | IMDB installs and imports again (setuptools pin) | nothing |
| F23 | A fresh install can read the checkpoints (Keras pin) | nothing |
| F24 | Training launches again on a fresh install (click pin) | nothing |
| F25 | Tabular `rel` predicts each noise draw in one batch | nothing (speed only) |
| F26 | Tabular PGD loop compiled as a while_loop | nothing (speed only) |
| F27 | The IID IMDB app caches embeddings too | nothing (speed only) |
| F28 | Image `rel` works through its noise chunk one slice at a time | nothing (memory only) |
| F29 | A heatmap leaves a metric without data blank, not the whole map | nothing published (CIFAR heatmaps drawn) |
| F30 | DP-SGD traces its per-example gradients once per client fit | nothing (speed only) |
| F31 | CelebA non-IID runs name the class order of their Dirichlet split; flwr-datasets pinned | nothing (a new CelebA non-IID run names its split) |
| F32 | `requirements.txt` pins pyarrow 25.0.1, the last that runs on NumPy 1.26 | nothing (environment only) |
| F33 | Both CIFAR loaders turn the partition's images into an array before scaling them | nothing (CIFAR could not load at all) |
| F34 | CIFAR's PGD eps is 0.004 (alpha 0.001), not the saturating 0.03 | nothing scored yet (no fixed-code CIFAR result exists; CIFAR is scored at 0.004 from the start) |
| F35 | ADULT's clients are the same in every seed; `SCORER` per dataset | every ADULT number (ADULT rows record F35) |
| F36 | ST/DY's in-loop `fairEO` and ADULT `rel` use the evaluation's definitions | nothing scored by `robustness.py`; retrains the ST/DY `faireo` (ADULT, CelebA) and ADULT `rel` weightings of Tab. 5 |
| F37 | F36's in-loop ADULT `rel` loads the OHE layout inside the Flower app too | nothing; F36's ADULT `rel` weighting could not train before it |

## F1. The default run config did not reproduce the published runs

Three `pyproject.toml` defaults disagreed with the values every published run passed on the
command line: the ET fairness weight (`et-lambda-fair` 0.5, paper 2.0), CelebA's ET adversarial
recipe (`et-adv-ratio` 0.5 / `et-adv-steps` 7, paper 1.0 / 10) and the ST/DY weight cap
(`weight-cap` 0 = off, published runs 2.0). A bare `flwr run` therefore trained something that
is not in the paper. The defaults now carry the published values. No published number changes.

## F2. CelebA's in-loop resilience proxy attacked at a 3x larger radius than the metric

`RES_PROXY_PARAMS` promises the post-hoc eval's eps/alpha with fewer iterations, but CelebA had
(0.03, 0.007) against the eval's (0.01, 0.0025). At 0.03 the proxy sits in the saturated regime
(measured res 0.0026 on a round-10 global model, against 0.51 at the eval radius), so ST/DY
`res` weighting on CelebA optimised for a perturbation budget the tables never evaluate. The proxy
now uses the eval's eps/alpha. Changes on re-run: every CelebA ST/DY `res`-weighted number.

## F3. `--noise_samples` was parsed and then ignored

`robustness.py --noise_samples` was read by nothing, so it never set the `FLR_NOISE_SAMPLES`
variable, and only the image metric read that variable at all; the tabular and text metrics ignored
it. The flag now sets the variable, and the dispatcher applies it to every dataset. Without the
flag, L stays 100 everywhere, so no published number changes.

## F4. A client whose LOO evaluation failed was silently dropped from the round

`l1o_evals` caught a failing client, printed the error and carried on, so the round was written
with K-1 rows. `paper/sanity_gate.py` then discarded the whole (dataset, K) cell as degenerate,
and a partial failure turned into a missing table cell with no error. The exception now fails the
round: `robustness.py` counts it, leaves the round unwritten and exits non-zero. No published
number changes.

## F5. LOO and GTG averaged coalitions with a plain mean, not FedAvg's weights

The server aggregates with size-weighted FedAvg, but post-hoc scoring averaged every coalition,
the grand coalition included, with a plain mean (`aggregate_models`). On the Dirichlet non-IID
partitions, which are far from equal, LOO and GTG therefore scored models the server never
built, and LOO's `V(All)` (the saved global) and `V(All\i)` (a plain mean) came from different
aggregations. Coalitions are now averaged with the round's FedAvg coefficients, recovered from the
checkpoints (`weighted_utils.recover_fedavg_coeffs`; they match the clients' training-set
shares). Every row records how its round was averaged in `coalition_avg`: `size`, `equal`
(equal partitions, where a plain mean is exact) or `fallback` (coefficients not recoverable;
plain mean, with `V(All)` scored as the same plain mean). Changes on re-run: every non-IID
contribution. IID ones are unchanged.

## F6. GTG re-evaluated the empty coalition in every permutation

`GTGShapley.evaluate_subset` cached every coalition except the empty one, which it re-scored in each
of the 30 permutations. For deterministic metrics that repeated one number 30 times. For noisy ones
every permutation got its own baseline draw, adding noise to every client's value: `rel`, `priv`
(its fine-tuning shuffles) and the in-loop `res` proxy (PGD from a random start). The empty
coalition is now cached like the others. Changes on re-run: GTG `rel` and `priv`, and in-loop GTG
scores built on `rel` or `res`.

## F7. GTG's reported value is not a Shapley value

`<method>_contribution` from GTG applies the paper's within-permutation truncation and its
best-subset step. Together they zero whole rounds whenever u(all) is close to u(empty), which is
common once scores are differences, and give every client outside the best subset exactly 0. The
fixed 30 permutations also put low-index clients first more often whenever 30 is not a multiple of K
(clients 0-9 twice as often as 10-19 at K=20). GTG itself is left as the paper ran it; every GTG row
now also carries `<method>_shapley`, the Shapley value of the same coalition game with none of this.
It is exact up to 6 clients (all 2^K coalitions) and above that uses balanced permutation sampling
with no truncation. Both share one cache, so no coalition is scored twice. Nothing published
changes; use `_shapley` where a Shapley value is meant. The clean value costs up to 2^K coalitions:
16 at K = 4, all of them among GTG's own. Above 6 clients it samples permutations, 40 at K = 20: up
to 800 coalitions on top of GTG's at most 600, for every GTG metric. `FLR_SHAPLEY=0` skips it where
that is too expensive.

## F8. Scores depended on the run's history

`robustness.py` seeded the RNGs once per seed and then scored the rounds one after another. GTG
draws its permutations from the global RNG, so a round's values depended on how many rounds this
process had scored before it: resuming an interrupted run or changing `FLR_ROUND_ORDER` moved them
(measured: 21 of 40 values shifted by up to 3.9e-3). Every round is now seeded from (seed, K, round)
just before it is scored, so its values are the same however the run got there. The utilization
evaluation (`reweight_eval.eval_all_metrics`, Tab. 5) likewise reseeds before each model, so a
model's `rel` and `priv` no longer depend on which models were evaluated before it. Changes on
re-run: every GTG value and the noisy metrics (`rel`, `priv`) by their sampling noise. LOO on
deterministic metrics is unchanged.

## F9. `priv` was two different measurements under one name

The contribution scores (`robustness.py`, Tab. 3/4) ran the membership-inference attack with 5
fine-tune epochs at lr 5e-4 and 20/70 member / attack-train splits. The utilization table
(`reweight_eval.py`, Tab. 5) and the paper use 2 epochs at lr 1e-3 with 50/50 splits. A third copy,
the fallback in `cont_evals`, clipped CIFAR images but not CelebA ones. `privacy_metric.mia_protocol`
now defines the protocol once, as the paper describes it, and all three call it. Changes on
re-run: every contribution-score `priv` value.

## F10. CelebA's partition cache ignored the requested sensitive attribute

The cache key (`n{K}_p{pid}_tr30000_te5000.npz`) does not include the attribute. A cache hit
returned the stored `Male` column whatever `sensitive_attr` asked for, and a cache miss stored the
requested attribute under the same key, so the first caller decided what every later caller got.
Every published run asked for `Male`, so no number is affected. Both CelebA apps now refuse any
other attribute with an error, as the ADULT apps already did, and the cache only ever holds `Male`.

## F11. `robustness.py` found checkpoints only when run from `code/`

The apps write checkpoints next to themselves (`code/420/`), but `robustness.py` looked in `./420`
relative to the working directory. Run from anywhere else, every cell printed "Directory not found"
and the sweep produced nothing. The default roots (`420/`, `420_fedprox/`) are now resolved from the
script's own location. `--root_dir` still overrides them.

## F12. The utilization evaluation silently skipped targets whose score column it misnamed

`reweight_eval.SCORE_COL` named the loss scores `loss_contribution`, a column only the legacy CIFAR
files have (ADULT, CelebA and IMDB carry `gtg_loss_contribution`). A missing column was printed and
skipped, so a loss-targeted group would have vanished from the table without an error. The mapping
now uses the columns `robustness.py` writes, and a missing column raises. The published table
targets only fairDP, res and priv, so no published number changes.

## F13. ADULT's feature matrix depended on unpinned library versions

The ADULT apps fetch the dataset from OpenML and re-fit the one-hot encoder, the scaler and the
train/test split on every run, and `requirements.txt` did not pin scikit-learn or pandas. A clean
install reproduced the published ADULT rows only to about 7e-3 (about 70 test samples on the other
side of the split), the size of the smaller contributions. Both are now pinned to the versions
this repository's runs use (scikit-learn 1.9.0, pandas 3.0.5). The published numbers came from
unrecorded versions and stay as they are.

## F14. The table gate counted seeds for Tab. 3/4 only, and counted constant columns as data

`paper/sanity_gate.py` checked seed coverage of `data/combo` (Tab. 3/4) but never of the
`data/{bl,st,dy,et}` layer behind Tab. 5, where 30 cells are backed by fewer than 5 seeds and still
print as 5-seed means. It also counted a seed whose GTG column is constant (all 0.0 after
truncation) as covered, although `compute_score_diff` drops it, so a "5/5" cell could build Phi from
3 seeds. The gate now covers the Tab. 5 families, skipping a metric that does not apply to a dataset
(IMDB has no fairness), and reports zero-variance seeds. Only real holes fail `--strict`; zero
variance can't be fixed by re-running. No number changes.

## F15. The README said to run `paper/` from the repo root

Since the re-layout into `code/` and `latex/`, the `paper/` scripts and `requirements.txt` live
under `code/`, and the scripts read `data/` relative to the working directory, so they only work
when run from `code/`. The README and the `.gitignore` comments now say so.

## F16. Resuming into a CSV with a different header corrupted it silently

`robustness.py` resumes by appending rows to an existing output file without writing a header.
When that file came from code with other columns (for example a `master` CSV resumed with this
code, which adds `coalition_avg` and `_shapley`), every appended value landed under the wrong
column name with no error. A header mismatch now stops the run before anything is appended.

## F17. ADULT reliability depended on whether it was the process's first `rel` evaluation

The tabular reliability metric reads the one-hot layout from the app's `load_data`, loaded and
cached on first use, and `load_data` reseeds numpy's global RNG. The first `rel` evaluation in a
process therefore drew its noise from a reseeded stream and every later one did not, so a round's
`rel` value depended on the run's history despite F8. The layout is now loaded without disturbing
the RNG. Changes on re-run: ADULT `rel` values by their sampling noise.

## F18. Perturbations of tabular and text inputs were clipped to [0, 1]

The tabular PGD attack (ADULT `res`/`adv`) projected every adversarial input onto [0, 1] after
each step. That is right for images, but ADULT's numeric columns are z-scores, 85% of them outside
[0, 1]. The clip alone moved every row by far more than eps and, even at eps = 0, flipped about 3%
of correct predictions. The in-loop reliability proxy clipped its noisy inputs to [0, 1] in the same
way for ADULT and IMDB (IMDB's signed USE embeddings included). The attack now keeps one-hot columns
in [0, 1] and bounds the numeric columns by the eps-ball only, and the proxy clips images only.
Changes on re-run: ADULT `res`/`adv` everywhere, and ST/DY training weighted by `rel` on ADULT and
IMDB.

## F19. A missing checkpoint or an unscorable round passed silently

`load_client_models` skipped a missing client checkpoint with a print, so LOO scored the round with
K-1 clients and wrote K-1 rows. When `evaluate_round` could not score a round at all (missing or
unreadable global model, an error in the global metric) it returned nothing, and `robustness.py`
skipped the round without counting it. A round now needs all K client checkpoints, and every round
that yields no scores counts as failed, so the run exits non-zero. No published number changes.

## F20. Output of other code passed as current results

Resume counted every row already in an output file as done, whoever wrote it, and no row said which
code computed it. A run started in a folder holding older output wrote nothing and exited 0, and the
old rows went on as current results. Every row now carries `scorer`, the last fix in this file that
changed scores (`SCORER` in `robustness.py`, currently F21), and resume refuses a file holding rows
of another value. A fix that changes scores must bump `SCORER`.

## F21. The evaluation data overlapped the clients' training data

Every evaluation set was built with `load_data(0, 1)`, a fresh 80/20 split of the same pool the
clients split up, so 74-80% of the scoring rows sat in some client's training split, on every
dataset, K and seed: a client was credited for rows it had already fitted, and the MIA non-members
came from that same overlapping set. Each app now has `load_heldout_test`. For ADULT it is the union
of the clients' own test splits for that seed and K, so it depends on both (the pool contains a few
byte-identical duplicate records, so about 0.15% of the rows still recur in some client's training
split; before the fix it was 80%). For CelebA, IMDB and CIFAR it is their dataset's own test split,
which the clients never partition, subsampled to 5000, 5000 and 8000 rows.

`robustness.py` builds the set per (seed, K) inside the sweep (Tab. 3/4), `reweight_eval.py` and the
three `eval_*_models.py` drivers ask for it per seed (Tab. 5), and the non-IID server apps score
ST/DY in-loop on it. Every published number moves, and because ST/DY weighting is computed from
these scores, the training itself changes too.

## F22. A fresh install cannot run IMDB

`requirements.txt` pins the versions the checkpoints were written with, but not setuptools.
`tensorflow_hub`, which embeds the IMDB text, imports `pkg_resources` at import time, and setuptools
dropped that module in version 81. On a new environment every IMDB app therefore fails at import
with `ModuleNotFoundError: No module named 'pkg_resources'`, which takes down training, the in-loop
scoring and every post-hoc IMDB job. The file now pins `setuptools<81`. No published number changes.

## F23. The pinned Keras cannot read the checkpoints

`requirements.txt` opens with "pinned to the versions the checkpoints in 420/ were written with" and
then pinned `keras>=3.0,<3.5`, the version TensorFlow 2.17 ships. The checkpoints say otherwise:
`unzip -p <file> metadata.json` reports `keras_version` 3.11.3 for every app except IMDB, which says
3.9.2. On a fresh install Keras 3.4 raises `FileNotFoundError: .../model.weights.h5` on the K = 20
global models, so `evaluate_round` reports every round unscorable and the run exits non-zero with an
empty output. The K = 4 ADULT models happen to load, which makes it read like a checkpoint or upload
problem rather than a version one. The pin is now `keras>=3.11,<3.16`. No published number changes.

## F24. A fresh install cannot start the trainer

`requirements.txt` pins flwr but not click, and the flwr 1.15 CLI is written against click 8.1. With
click 8.2 or newer every `flwr` command exits before it does anything, with `TypeError: Secondary
flag is not valid for non-boolean flag` raised inside click's own option parsing, so
`run_experiments.ps1` cannot launch a single training run on a machine set up today. The file now
pins `click<8.2`. pip then warns that huggingface-hub asks for a newer click: that bound is for its
own command line, and loading datasets through `flwr_datasets` was verified to work with 8.1.8. No
published number changes.

## Published results that do not match the code

**ADULT's PGD radius differs between the two partitions.** The IID ADULT `res`/`adv` columns of
`data/combo` (Tab. 3/4) were produced at eps = 0.03. They predate the parameter table and used the
generic default. The non-IID ADULT columns and every Tab. 5 ADULT number were produced at eps = 0.3,
which is the value the code and the article state. Measured on round-10 global models: IID shipped
0.9080 / 0.9152, recomputed 0.9057 / 0.9167 at 0.03 (0.4615 / 0.4574 at 0.3); non-IID shipped
0.5509 / 0.6584, recomputed 0.5786 / 0.6590 at 0.3 (0.9423 / 0.9386 at 0.03). The code keeps 0.3, so
a re-run moves only the IID ADULT column.

**The checkpoints in `420/` do not regenerate every published row.** Fed the evaluation set
`robustness.py` built before F21 (`load_data(0, 1)`), the global models in `420/` give the global
accuracy and fairDP of `data/combo` exactly for CelebA IID (all ten cells, rounds 1, 2 and 10; one
value differs in its last bit), and not for these:
- ADULT, both partitions: `420/adult*` is a training of 2025-11-26, and the rows come from another
  training of the same seeds, which is not kept. The rows existed by 2025-12-12: the thesis's
  Tab. 6.1 is computed from them. The first round that differs is round 1 to 5 (IID) or 1 to 3
  (non-IID), and every round after it differs too, by up to 24 of 9769 test rows in accuracy and
  0.013 in fairDP (IID), 261 rows and 0.043 (non-IID). The recomputed values in the entry above
  were measured on these checkpoints.
- CelebA non-IID, seeds 123, 2025 and 9928 at K = 4 and 20: from round 2 on, fairDP is higher today
  in every round, by 0.017-0.049, while accuracy moves either way by up to 57 of 5000 rows. No other
  training of these cells is on record (the files were saved 2026-05-15, and rounds 0 and 10 are
  byte-identical to a box's copies of 2026-06-10), and a one-sided fairDP shift points to a
  different evaluation set rather than different models. That set is not kept, so this is not
  verified. K = 20 seeds 42 and 107 come from a June 2026 retraining whose per-round checkpoints
  are lost. K = 4 seed 107 agrees but for 1-2 rows in two rounds.
- IMDB: `420/imdb*` predates the training behind the rows, whose checkpoints are lost; accuracy is
  338-1617 of 5000 rows off.

For these cells a re-run from `420/` differs from the published numbers by more than the fixes.

## F25. The post-hoc scorer's tabular path never got the image path's batching

`calculate_image_robustness` was rewritten to run its forward pass through a cached `tf.function`;
`calculate_tabular_robustness` was left on a 512-row eager loop, so ADULT `rel` paid Keras's per-call
dispatch 19 times per noise draw, 100 draws per group, once per coalition. Measured on N = 6550:
107.7 ms per draw against 9.6 ms through `fast_infer.get_infer`, i.e. L = 100 on one group went from
11.3 s to 1.5 s. The forward pass is now one batch through that cached graph.

Rows are independent, so the batching is invisible to the result, and not one noise draw moved: the
numpy RNG calls are unchanged in number and order. Verified, not assumed - `adult` IID K = 4 seed 42,
`l1o_gap_rel_dp` and `l1o_gap_res_dp`, rounds 2 and 10, scored before and after and compared field by
field: 16 rows, 0 differing cells. The `rel` job went from about 300 s to 55 s. No number changes, so
`SCORER` stays F21 and every result file written so far stays current.

## F26. The tabular PGD attack ran its 40 steps in eager mode

`calculate_pgd_image_robustness` runs its step inside a `tf.function`; `calculate_pgd_tabular_robustness`
did not, so ADULT `res`/`adv` paid per-op eager dispatch for 40 gradient steps on every coalition. The
loop now runs in a `tf.function` cached per (model, num_iter), the way `pgd_attack._get_runner` already
did it: LOO and GTG reuse one model object and only call `set_weights` between coalitions, which does
not invalidate a trace.

The loop body uses `tf.range`, so autograph builds ONE step as a while_loop instead of unrolling 40
copies. This is not a detail. Unrolled, a single trace cost about 16 s and a LOO job needs eight of
them (two model objects x two group shapes x two rounds), which made the "optimised" path **2.7x
slower** than eager at K = 4: 78 s against 209 s, measured. With the while_loop the same job takes
57 s. At K = 20 GTG those same few traces serve about 4800 metric calls instead of 20.

`tf.Variable` is gone because a tf.function cannot create one per trace; `adv = adv + ...` gives the
same float32 values as `assign_add`, and the op order is otherwise unchanged. Verified by re-scoring
`adult` IID K = 4 seed 42 `l1o_gap_res_dp`, rounds 2 and 10, against the pre-change output: 8 rows,
0 differing cells. No number changes, so `SCORER` stays F21.

## F27. Only the non-IID IMDB app had the embedding cache, and nothing uses that one

`imdbnoniid/task.py` caches USE embeddings on disk by content hash; `imdb/task.py` did not. That is
the wrong way round for scoring: `cont_evals._process_text` and `attack_metric` import
`imdb.imdb.task.process_text` for **both** datasets (see "Known and left as is" below), so the cache
sat on the path that carries no traffic. The IID app now has the same cache, same key, same
`FLR_EMB_CACHE=0` escape hatch.

Measured on the 5000-text held-out set: embedding live 26.8 s (first call, includes the USE load),
0.404 s from the cache - and the two arrays are bit-identical, `max|d| = 0.0`, because USE is
deterministic with `trainable=False` and `.npy` round-trips float32 exactly. Re-scoring `imdb` IID
K = 4 seed 42 `l1o_acc` gave 8 rows, 0 differing cells.

What it does NOT fix: the metric functions do not re-embed per coalition. `robustness.py` hands them
an already-embedded array - traced, `_accuracy_score` receives `(5000, 512) float32` on every call.
The only repeat is one embed per round, because the eval set is rebuilt inside the round loop, about
ten per combo job, and that is what the cache removes. No number changes, `SCORER` stays F21.

## F28. The image reliability metric held four copies of the noise chunk at once

`calculate_image_robustness` built `tf.clip_by_value(x_test[None, ...] + noise, 0, 1)` for the whole
chunk in one go. At the fixed `chunk_size = 10` and N = 5000 that is ~2.5 GB for the noise, ~2.5 GB
for the sum, and two more for the maximum/minimum inside `clip_by_value`: a ~10 GB peak for a
computation whose result is one integer count. It OOMs a 12 GB card (`ResourceExhaustedError
[Op:Maximum]`), which is what kept CelebA `rel`/`rob` on CPU.

The chunk is still drawn in ONE `tf.random.normal` call of the same shape, so the noise stream is
untouched; only the add/clip/predict pipeline now runs one L slice at a time. Same ops on the same
elements, and the mismatch count is an integer sum, so the totals match exactly. Measured peak drops
to 7.3 GB, which fits.

Verified at the production setting, not a reduced one: `celeba` K = 20 seed 107 round 10,
N = 5000, L = 100, `chunk_size = 10`, same seed both sides - CPU old `0.9969340000`, CPU new
`0.9969340000`, and the GPU run of the new code also `0.9969340000`. Cost: about 6% slower on CPU
(490 s -> 519 s) from the extra Python round trips, against 16.7 s on an RTX 3060, i.e. ~29x. No
number changes, so `SCORER` stays F21.

## F29. One metric without data blanked the whole heatmap

`generate_heatmaps` in `paper/article_figs.ipynb` read each metric from one fixed column, `acc` from
the unprefixed `acc_contribution`, and dropped every client that lacked any of the metrics before
correlating. A metric with no data in a panel therefore removed every row and left the heatmap
empty. That is what happened to all eight CIFAR heatmaps, whose loss is in the unprefixed
`loss_contribution` (CIFAR is not in the paper). Tables that name `acc` only with the method prefix
failed outright.

The heatmap now picks each metric's column the way the other figures do (`_contrib_candidates`, the
first candidate with data in the panel), correlates the metrics that have data, and shows a metric
without data as a blank row and column.

Verified from `code/` on `data/combo`: the 24 ADULT, CelebA and IMDB matrices equal, bit for bit, the
Spearman correlations of last-round seed-mean contributions they showed before, and their PNGs are
byte-identical to the unfixed notebook's on the same machine. The eight CIFAR heatmaps are drawn in
full. With the `priv` columns removed from the ADULT tables, `priv` is a blank row and column and
every other cell stays as it was, where the unfixed notebook left the whole map blank. No number
changes, `SCORER` stays F21.

## F30. DP-SGD built a new per-example gradient graph at every step

`train_with_dpsgd` (the ET-DP clients of Tab. 5) computes per-example gradients with
`tf.vectorized_map` inside a plain Python function. Called eagerly, `vectorized_map` converts the
gradient function into a fresh graph at every step, and TensorFlow warns that its function
"triggered tf.function retracing". `_per_example_grads` is now a `tf.function(reduce_retracing=True)`,
still defined inside `train_with_dpsgd`, so a client fit traces it once, and once more for a shorter
last batch.

The function draws no random numbers (the forward pass runs with `training=False`, the Gaussian
noise is added outside it), so the noise stream is unchanged. Verified from `code/` on the CPU with
each non-IID app's model at the clients' setting (clip 1.0, batch 32, one epoch, no shuffle; ADULT
client 0 of 4, the cached CelebA training split, 5000 cached IMDB embeddings): from the same
weights and noise seed, 10 full batches and a short one give bit-identical weights with and without
the decorator, at sigma 0 and sigma 1. Over 60 steps at sigma 1 a step takes 151 -> 32 ms on ADULT,
811 -> 240 ms on CelebA and 259 -> 32 ms on IMDB, the first trace included. No number changes,
`SCORER` stays F21.

## F31. The CelebA non-IID clients depended on the installed flwr-datasets

The non-IID CelebA app splits the training set with flwr-datasets' `DirichletPartitioner`, which
draws the clients' shares of one class after the other. flwr-datasets 0.6.0 sorts the classes
first; earlier versions did not, and on this split drew smiling first. The requirements allowed any
version from 0.5.0, so the clients depended on when a machine was set up. The split does not depend
on the run seed, so there are two per K, and they hand out different data: at K = 4 client 0 trains
on 20249 rows in the sorted order and on 18852 in the other (the other three on the 30000 cap), at
K = 20 every client's size differs (client 10: 23274 against 21851). The baselines in
`420/celebanoniid` have both: the June runs (K = 4, every seed; K = 20, seeds 123, 2025, 9928)
smiling first, the two K = 20 runs retrained in September (seeds 42 and 107) sorted.

The order is now a run-config key, `label-order`: "sorted" (the default, what 0.6 does) or
"reversed", which partitions by a copy of the label flipped (`1 - Smiling`), so that the sorted
classes start at smiling in any version. The copy is added before FederatedDataset's shuffle, which
the app then does itself with the same seed, so the 11 GB split is not rewritten. The partition
cache names the order (files without it may hold either and are no longer read), and
`requirements.txt` pins flwr-datasets 0.6.0. A training on top of a baseline, as Tab. 5's are,
has to pass that baseline's order. IMDB and CIFAR non-IID partition by label the same way and keep
the sorted order; their data is not on the laptop, so their checkpoints are not checked here.

Verified with `code/` offline on the laptop's copy of the dataset: both orders partition the same
shuffled split row for row, and the draw column is the flipped label; for each of the ten baseline
runs, the client sizes of exactly one order give the FedAvg weights recovered from its round-2
checkpoints, the order listed above; `load_data` for the smallest reversed K = 20 client returns
the 504 training labels counted from the split and caches them as
`n20_p12_reversed_tr30000_te5000.npz`; an unknown order is refused. No number changes, `SCORER`
stays F21.

## F32. A fresh install could not import the datasets

`requirements.txt` left pyarrow open. Hugging Face `datasets`, which every app loads its data with,
imports pyarrow, and pyarrow 26 (out in November 2026) refuses NumPy 1.x, while TensorFlow 2.17
installs NumPy 1.26. On a box set up on 2026-11-15 every run therefore stopped at `import datasets`
with "pyarrow requires NumPy 2.0 or newer"; boxes set up earlier had pyarrow 25 or older. pyarrow
is now pinned to 25.0.1, the version on the laptop, where `datasets` 4.8.5 runs with NumPy 1.26.4.

Verified on that box: with pyarrow 25.0.1 `datasets` imports and the prewarm of every app's data
runs. No number changes (pyarrow only carries the downloaded tables), `SCORER` stays F21.

## F33. The CIFAR apps could not load their data

`cifar` and `cifarnoniid` read a client's partition with `partition["img"]` and divide it by 255.
Older `datasets` versions returned an array there; `datasets` 4 returns a lazy `Column`, and the
division raised "unsupported operand type(s) for /: 'Column' and 'float'", so no CIFAR training or
scoring could start with the pinned environment. Both loaders now take `np.asarray` of the images
and labels first, as their held-out loaders already did.

Verified from `code/` on the laptop (seed 42, CPU, `uoft-cs/cifar10`): for client 1 of 4 in both
apps, `load_data` returns the same arrays as the loader's own steps (scale, split, caps, 5 %
grayscale) applied to the partition's uint8 images, train shapes (10000, 32, 32, 3) and
(12959, 32, 32, 3). No other number changes, `SCORER` stays F21.

## F34. CIFAR's PGD eps sent every model to zero

`attack_metric.PGD_EVAL_PARAMS` kept the standard eps 0.03 (alpha 0.007) for `cifar` and
`cifarnoniid`. On the round-10 BL global models that attack flips every correctly classified test
image: the PGD score is 0.00 for all 20 models (2 apps x K 4/20 x 5 seeds), so every coalition and
every client scores the same and adv/rob carry no signal. CelebA had the same problem at 0.03 and
was lowered to 0.01, and IMDB was recalibrated the same way; both rules aim at a BL score near 0.5.

The eps curve on those 20 models (held-out test set, 40 iterations, alpha = eps/4, CPU), mean over
the 5 seeds: eps 0.004 gives 0.52 / 0.56 / 0.52 / 0.52 (cifar K4 / K20, cifarnoniid K4 / K20,
seed std <= 0.04), 0.01 gives 0.11-0.18, 0.015 gives 0.02-0.06, 0.03 gives 0.00. CIFAR now uses
eps 0.004, alpha 0.001, 40 iterations (alpha = eps/4 as for CelebA and IMDB); the in-loop proxy
`score_metrics.RES_PROXY_PARAMS` follows, as its comment requires. Chosen by the user 2026-11-15.

Verified from `code/` (seed 42, CPU): both tables resolve to the new values, and the default PGD
call on cifar K=4 seed 42's round-10 BL global gives the curve's 0.505. No fixed-code CIFAR result
existed (CIFAR was out of the re-run), so nothing is re-scored and `SCORER` stays F21; the legacy
CIFAR tables in `data/combo` were made at 0.03 by the submitted code and are not comparable.

## F35. ADULT gave every seed its own clients

The paper averages each client's score over the 5 seeds, which assumes client k holds the same data
in every run. CelebA, IMDB and CIFAR split with a fixed seed (42), so it does. ADULT did not: it
shuffled its encoded frame with `random_state=seed` and drew the non-IID Dirichlet split from the
NumPy stream seeded with the run's seed, so client k of seed 2025 held other rows than client k of
seed 42, a seed mean of client k's score mixed five different clients, and the held-out set moved
with the seed. Raised by the advisor 2026-11-22.

Both ADULT apps now have `PARTITION_SEED = 42`: the frame's shuffle uses it, and the Dirichlet split
draws from its own `np.random.RandomState(PARTITION_SEED)`. The frame cache is keyed by the
attribute only. The run's seed still sets model initialisation, training and the scoring noise
(`load_data` and `load_heldout_test` reseed the global stream with it as before).

`SCORER` is now per dataset (`SCORERS` and `scorer(dataset)` in `robustness.py`): ADULT rows record
F35, every other dataset stays F21. F35 changes no CelebA, IMDB or CIFAR number, and a global bump
would have refused to resume their F21 cells for nothing.

Verified from `code/` (CPU): with the fixed code the clients' train and test splits and the
held-out set of seeds 42 and 2025, K = 4 and 20, IID and non-IID, are bit for bit the old code's
seed-42 ones (24 of 24 hashes); under the old code seed 2025 differed from seed 42 everywhere except
the IID client sizes (equal slices). `scorer()` gives F35 for `adult`/`adultnoniid` and F21 for the
rest. Seed 42 keeps its clients, so its splits are unchanged; every ADULT number still changes on
re-run, since the other seeds now train on other data. Cost: every ADULT model is retrained and
re-scored (combo IID and non-IID, Tab. 5 ADULT rows); ADULT trains and scores on CPU.

## F36. ST/DY weighted by fairEO and ADULT rel measured something else than Tab. 5

ST and DY weight the clients by in-loop scores (`score_metrics.build_metric`), which may be cheaper
than the evaluation but should measure the same thing. Two did not. The in-loop `fairEO` compared
the groups' true positive rates only (1 - |dTPR| on y = 1), while the evaluation and the paper's EO
average the gaps of the true and false positive rates (`fairness_metric.equalized_odds_score`). The
in-loop ADULT `rel` added Gaussian noise to every column, one-hot blocks included, while the
evaluation applies randomized response to each one-hot block and clipped Gaussian noise to the
numeric columns (`calculate_tabular_robustness`). Raised by the advisor 2026-11-22.

`fairness_metric.equalized_odds_from_labels` now holds the EO score on hard labels;
`equalized_odds_score` and the in-loop `fairEO` both call it. The in-loop ADULT `rel` calls
`calculate_tabular_robustness` at the in-loop L = 8. Left as they were, and as the paper says: the
in-loop scores' smaller L (8 vs 100) and fewer PGD steps, and the confidence-based stand-in for the
MIA. CelebA and IMDB `rel` already used the evaluation's noise model (image clip to [0, 1], Gaussian
on IMDB embeddings), and the in-loop PGD eps already equals the evaluation's.

Verified from `code/` (CPU) on the round-10 globals of adultnoniid and celebanoniid K = 20 seed 42:
the in-loop `fairEO` equals the evaluated EO (0.980899, 0.965376; the old proxy gave 0.989857 and
0.936114); the evaluated EO and `rel` still equal the Tab. 5 BL rows scored before this fix; the
in-loop ADULT `rel` equals `calculate_tabular_robustness` at L = 8 from the same NumPy state.
`robustness.py` scores nothing differently, so `SCORER` stays as it is. Changes on re-run: the ST/DY
models weighted by `faireo` (ADULT, CelebA) and by ADULT `rel` (Tab. 5 rows), which are retrained.

## F37. F36's in-loop ADULT rel could not load inside the Flower app

`robustness_metric._adult_meta` imported the app's `task` as `adultnoniid.adultnoniid.task`, the
name it has from `code/`. F36 made the ST/DY server call it in the loop, inside the Flower app,
where the app's own folder is on `sys.path` and the package is `adultnoniid.task`: every ADULT ST/DY
run weighted by `rel` stopped at the server's start (`ModuleNotFoundError`, box I, 2026-11-22), so
none was trained with F36. `_adult_meta` now tries the `code/` name and falls back to the app's.

Verified (CPU) for adult and adultnoniid: from `code/` and from inside the app (the app's folder
first on `sys.path`, as Flower runs it) `_adult_meta` returns the same layout (equal pickles), and in
the app the in-loop `rel` builds; with the old code the in-app import fails for both. Nothing that
ran before scored differently, so `SCORER` stays as it is.

## Known and left as is

Not needed for a correct result on a full checkout:
- GTG's convergence settings (`convergence_criteria`, `last_k`) are inert: it always runs 30
  permutations, so the paper's eps2 = 0.05 governs nothing.
- `set_num_cl.py` rewrites a tracked `pyproject.toml` on every training run.
- The metric modules import the IID `imdb` app even when scoring `imdbnoniid`; a host with only the
  non-IID app fails loudly.
- The tables print `±0.00` for a Phi built on a degenerate loss reference.
- The tabular C&W attack uses one scalar box for every column; no published number uses it.
