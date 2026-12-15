# Result tables of TIST v2: the fixed code (path B)

TIST v2 takes every number from the code on `fixes` (user, 2026-11-14). This folder holds those
tables. The rest of `code/data/` keeps the submitted ones.

- `combo/`: the client scores of Tab. 3 and 4 and of the S, SD, H, SR and SE figures
  (`latex/TIST/figs_v2/`), re-run with the fixed code: scorer F35 for ADULT, F21 for CelebA and IMDB.
  The base is `direction-b`'s `code/data/rerun_f21/combo/` at ca41f8f (`code/RERUN.md` there describes
  that run). Folded in on 2026-11-26 (advisor), all from box I (2026-11-22..26, `direction-b` 8bf6844 =
  `fixes` 20f0588 + direction B) unless named:
  - ADULT, both partitions, every metric including `priv`: re-scored on CPU on the F35 retrainings;
    these tables replace the F21 ones.
  - `priv`: CelebA on GPU (34 of 40 cells), non-IID K = 20 GTG seed 42 on CPU, IID K = 4 LOO seed 42
    from the 2026-09-22 run (box 38.49.42.120), four IID K = 4 cells on CPU (below); IMDB GTG on CPU;
    IMDB LOO from the 2026-09-21/22 run (box 38.64.28.7), except IID K = 20 seeds 2025 and 9928.
  - CelebA IID K = 4 `priv`, LOO seeds 107, 123 and 2025 and GTG seed 42: box I's CPU scored rounds
    6-10, 9-10, 7-10 and 3-10 (it resumed files of the 2026-09-22 run). The earlier rounds were
    re-scored on woland on 2026-11-28 with box I's code and library versions, single-threaded on CPU
    like box I; woland reproduces box I bit for bit (one LOO and one GTG round scored on both machines
    agree in every column). The 2026-09-22 rows they replace differed by up to 0.11 in a client's
    contribution.
  - IMDB IID K = 20 seeds 2025 and 9928: retrained on woland on 2026-11-23 (the old checkpoints were
    incomplete and the old training does not reproduce), every metric re-scored on the new models
    (`code/420_retrained/imdb/20/`).
  - CelebA K = 20 GTG `rob` and `adv`, rounds 1-9 (missing before): per round from boxes D, H and I;
    round 10 from box E (2026-10-10).
  - CIFAR (`results_cifar*`, folded 2026-11-28; TIST v2 shows no CIFAR): box I, every metric, on the
    F34 PGD eps (0.004). `rob` and `adv` per round on box I's GPUs, the other metrics on its CPU.
    Against the submitted CIFAR tables: K = 4 accuracy is 0.03-0.10 lower (F21's held-out evaluation
    set), K = 20 unchanged; `adv` rose from about 0.05 to 0.53 (F34), `priv` from about 0.63 to 0.84.

  One exception to one cell from one machine: the CelebA K = 20 GTG `rob` and `adv` cells mix GPU
  machines across rounds. PGD differs by up to 9e-4 between GPU models. Only Tab. 3's CelebA K = 20
  `rel` and `res` cells read rounds 1-9 of these cells. Re-scoring them on one machine would take
  about 500 GPU-hours.

  `priv` depends on the machine and device: the MIA fine-tuning draws from its process's random
  stream. So the LOO and the GTG table of one model can disagree on the global `priv` (CelebA up to
  0.10, IMDB 0.016); each machine is bit-reproducible, and LOO and GTG are never compared.
  Audit (2026-11-26): every folded file has 10 rounds x K rows, the dataset's scorer and no NaN; the
  deterministic globals agree between the LOO and GTG tables (CelebA `rob` 6e-6 and non-IID `adv`
  4e-4 between GPUs); box I recomputed every ADULT global from the checkpoints (2000/2000 rounds within
  3e-8); `code/paper/sanity_gate.py --strict` passes. CIFAR (2026-11-28): every file has 10 rounds x K
  rows, F21 and no NaN; the LOO and GTG globals agree exactly; the acc, loss, fairDP and fairEO globals
  of every round, recomputed from the checkpoints on the laptop, agree within 1e-6 in 1592 of 1600
  values; the other 8 belong to two models where one test image flips (acc 1.25e-4, fairEO 7e-5, loss
  within 3e-7), and woland, with box I's library versions, reproduces those two models' stored values
  exactly. Built from `code/` with
  `paper/compute_score_diff.py data/rerun_f21/combo`, `paper/compute_score_fluct.py data/rerun_f21/combo`
  and `paper/_run_figs.py data/rerun_f21/combo`.
- `bl/`, `st/`, `dy/`, `et/`: Tab. 5. Each model's round-10 global, scored on the held-out set by the
  fixed code's `eval_bl_models.py`, `eval_stdy_models.py` and `eval_et_models.py`, 5 seeds x K = 4, 20.
  - Box I (2026-11-22..24), copied from `archive/boxes/I_1.208.108.242/tab5_eval/results/data`: all of
    ADULT (`bl/`, `st/`, `dy/`, `et/`), the CelebA ST/DY `faireo` rows, and the ST/DY `priv` rows of
    CelebA and IMDB. ADULT was retrained because F35 gave every seed the same clients, the `faireo`
    rows because F36 gave the in-loop fairEO the evaluation's definition; `priv` weighting is new.
    Trained with `fixes` 428efd4 (F36) or 20f0588 (F37, which only lets the ADULT `rel` weighting run),
    scored with 20f0588. CelebA trained on GPU, the rest on CPU; every eval on CPU. ADULT ET-DP at
    sigma = 1.0; the ADULT baselines are the F35 combo retrainings.
    The ADULT baselines match the round-10 globals of box I's F35 combo cells: acc, loss, fairDP,
    fairEO and res exactly, rel within 4e-4 (rel draws its own noise). `priv` differs by up to 0.04:
    the MIA fine-tuning draws from its process's random stream, seeded per run and round in the
    scorer and the same way for every model in the eval. Each side is bit-reproducible (an eval
    rerun on box I matched all seven columns).
  - Everything else (CelebA and IMDB `bl/` and `et/`, their ST/DY rows by acc, loss, rel, res and
    CelebA fairDP): trained and scored on box H (2026-11-15..16, `fixes` 1d8b91e + F32), copied from
    `archive/boxes/H_154.64.231.142/tab5/results/data`. CelebA ET-fair at lambda = 0.5, CelebA ET-DP at
    sigma = 0.1 (the largest of 1.0/0.5/0.3/0.1 with held-out acc >= 0.75 at both K, seed 42; the sweep
    is in `.../tab5/results/tune_dp_s*`). CelebA trainings replay each seed's BL split (F31).
    The CelebA baselines match `combo/` exactly on acc, loss, fairDP and fairEO; res differs by at most
    9e-4 (PGD on a different GPU model).
  - Every cell averages all five seeds. No model predicts a single class any more (before F35, seven
    ADULT K = 4 seed-2025 ST/DY models did, and `reweight_eval`'s guard nulled their `res`). IMDB has
    no fairness columns.
- `tab5_cross_effect.csv`: `code/paper/build_cross_effect.py`'s cells (the appendix cross-effect figure).
