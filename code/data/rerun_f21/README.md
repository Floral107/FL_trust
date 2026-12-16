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
  - CelebA non-IID K = 20, seeds 42 and 107 (replaced whole on 2026-12-16): these two baselines were
    trained on another client split than the other eight CelebA non-IID ones (`code/FIXES.md` F31), so
    they were retrained with `label-order="reversed"` (box J, 2026-12-15, `fixes` 20f0588), and every
    metric is re-scored on the new models with `direction-b` b3db242. Every seed now has the same
    clients. `rob`, `adv` and `priv` come from box J's GPUs (RTX 3060), the other metrics of seed 42
    from its CPU, those of seed 107 from woland's CPU (two LOO rounds scored on both machines agree in
    every column). Their GTG `_shapley` columns are empty: the K = 20 round units skip that estimate,
    and nothing in TIST v2 reads it.
    Audit: 10 rounds x 20 clients, F21, no NaN; the LOO and GTG globals agree exactly, `priv` included;
    the laptop recomputed every acc, loss, fairDP and fairEO global from the checkpoints (160 values,
    within 3e-8).
  - `priv`: CelebA on GPU (35 of 40 cells), IID K = 4 LOO seed 42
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
  - CelebA K = 20 GTG `rob` and `adv`, except the two retrained seeds: rounds 1-9 (missing before) per
    round from boxes D, H and I, round 10 from box E (2026-10-10).
  - CIFAR (`results_cifar*`, the CIFAR-10 appendix; replaced on 2026-12-16): all ten non-IID and nine
    of the ten IID baselines were retrained on box J's CPU (2026-12-15, `fixes` 20f0588; all clients in
    all 10 rounds). The old non-IID ones split the clients differently in every seed, and the old
    ones lack the L2 term (5e-4) that the code and the paper state (IID K = 20 seed 42 only on its last
    layer). IID K = 4 seed 42 has it (retrained 2026-11-23) and keeps its model and its box I scores. Every metric is re-scored with
    `direction-b` b3db242 on the F34 PGD eps (0.004): `rob` and `adv` on box J's GPUs (RTX 3060); the
    others on its CPU for IID and for six non-IID K = 20 LOO cells (seed 42 all five, seed 107 `acc`),
    on woland's CPU for the rest of non-IID. One machine per cell.
    K = 20 GTG holds round 10 only, the round the heatmaps read: rounds 1-9 were not re-scored, and the
    old models' rows are gone. Its `_shapley` columns are empty, as above.
    Audit: K rows per round, F21, no NaN; the LOO and GTG globals agree exactly, `priv` included; the
    laptop recomputed every acc, loss, fairDP and fairEO global from the checkpoints (19 models,
    960 stored values), within 8e-7 except one model where one test image flips (acc 1.3e-4, fairEO 6e-5).

  One exception to one cell from one machine: the CelebA K = 20 GTG `rob` and `adv` cells mix GPU
  machines across rounds. PGD differs by up to 9e-4 between GPU models. Only Tab. 3's CelebA K = 20
  `rel` and `res` cells read rounds 1-9 of these cells. Re-scoring them on one machine would take
  about 500 GPU-hours.

  `priv` depends on the machine and device: the MIA fine-tuning draws from its process's random
  stream. So the LOO and the GTG table of one model can disagree on the global `priv` (CelebA up to 0.10,
  IMDB 0.016; not for the two retrained seeds); each machine is bit-reproducible, and LOO and GTG are
  never compared.
  Audit (2026-11-26): every folded file has 10 rounds x K rows, the dataset's scorer and no NaN; the
  deterministic globals agree between the LOO and GTG tables (CelebA `rob` 6e-6 and non-IID `adv`
  4e-4 between GPUs); box I recomputed every ADULT global from the checkpoints (2000/2000 rounds within
  3e-8); `code/paper/sanity_gate.py --strict` passes. Built from `code/` with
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
  - Box J (2026-12-15..16), copied from `archive/boxes/J/tab5/results/data`: CelebA
    K = 20, seeds 42 and 107, in all four families (2 + 14 + 14 + 6 rows). They sit on the two retrained
    baselines above, so every training was repeated with `label-order="reversed"` (`fixes` 20f0588, the
    settings of boxes H and I, GPU; all 20 clients in all 10 rounds) and scored on CPU. The baselines match
    the combo cells exactly on acc, loss, fairDP and fairEO, rel within 4e-4, res within 6e-4 (PGD on CPU
    against GPU); `priv` differs by up to 0.05.
  - Everything else (CelebA and IMDB `bl/` and `et/`, their ST/DY rows by acc, loss, rel, res and
    CelebA fairDP): trained and scored on box H (2026-11-15..16, `fixes` 1d8b91e + F32), copied from
    `archive/boxes/H_154.64.231.142/tab5/results/data`. CelebA ET-fair at lambda = 0.5, CelebA ET-DP at
    sigma = 0.1 (the largest of 1.0/0.5/0.3/0.1 with held-out acc >= 0.75 at both K, seed 42; the sweep
    is in `.../tab5/results/tune_dp_s*`). Every CelebA training uses one split (F31: the K = 4 runs and the
    K = 20 seeds 123, 2025 and 9928 replay their baseline's, which is the reversed order).
    The CelebA baselines match `combo/` exactly on acc, loss, fairDP and fairEO; res differs by at most
    9e-4 (PGD on a different GPU model).
  - Every cell averages all five seeds. No model predicts a single class any more (before F35, seven
    ADULT K = 4 seed-2025 ST/DY models did, and `reweight_eval`'s guard nulled their `res`). IMDB has
    no fairness columns.
- `tab5_cross_effect.csv`: `code/paper/build_cross_effect.py`'s cells (the appendix cross-effect figure).
