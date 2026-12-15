# Fairness Scores for Federated Client Evaluations

Code and results of the paper. A client is scored by how it changes the gap between two groups
(demographic parity and equalized odds) in accuracy, loss, reliability (Gaussian noise) and
resilience (PGD), with Leave-One-Out and GTG-Shapley, on ADULT and CelebA (IID and non-IID
Dirichlet(0.5), 4 and 20 clients, five seeds: 42, 107, 123, 2025, 9928). MIT licensed.

| Path (under `code/`) | What it is |
|---|---|
| `adult/ adultnoniid/ celeba/ celebanoniid/` | Flower client and server apps per dataset and partition |
| `gap_metrics.py` | The fairness scores: the group gap of a metric, as a utility `1 - gap` |
| `fairness_metric.py robustness_metric.py attack_metric.py pgd_attack.py privacy_metric.py` | The base metrics |
| `score_metrics.py gtg_shap.py cont_evals.py fast_infer.py` | Leave-One-Out and GTG-Shapley |
| `robustness.py` | The scoring driver: `--method {l1o,gtg}_gap_{acc,loss,rel,res}_{dp,eo}` |
| `direction_b/run_jobs.sh`, `direction_b/fold_in.py` | Run a list of scoring jobs; merge their CSVs into the tables |
| `direction_b/client_shares.py` | What each client trained on |
| `direction_b/figs.py` | The paper's figures from the tables |
| `data/direction_b/` | The fairness scores of every client, rounds 2 and 10, and the figures (`plots/W_*`) |
| `data/direction_b/base/`, `data/rerun_f21/combo/` | The trustworthiness scores they are compared with (ADULT, CelebA) |

In the code, `rel` / `rob` is reliability, `res` / `adv` is resilience, and `l1o` is Leave-One-Out.

## Running

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r code/requirements.txt
cd code && python direction_b/figs.py wice      # redraw the paper's figures from the tables
```

Training: set the seed in the `seed` environment variable (the apps read it at import), set the number
of clients with `python set_num_cl.py --data=<dataset> --clients=<K>`, then run the Flower app in its
folder; the per-round models go to `code/420/<dataset>/<K>/<seed>/` (not included, tens of GB).
Scoring: `direction_b/run_jobs.sh <jobfile>` with one job per line, `<dataset> <iid|noniid> <K> <seed> <method>`.
Every `*_contribution` and `*_shapley` column is higher = better, loss included; the paper reads round 10.
