"""fold_in.py - fold direction-B raw result CSVs into the result tables, NaN-only.

    cd _direction_b && python ../code/direction_b/fold_in.py            # dry run: report only
    cd _direction_b && python ../code/direction_b/fold_in.py --apply    # back up, then write

`--target <dir>` folds into another table folder instead (the combo re-scoring uses
`--target ../code/data/rerun_f21/combo`); the tables are keyed and merged the same way.

Reads results_<ds>_<seed>_<method>[_K<K>]_fedavg.csv from the cwd (the run folder) and writes
code/data/direction_b/results_<ds>_<l1o|gtg>.csv: one row per (K, seed, round, client), one column
group per method. Files, rows and columns are created as runs arrive. A cell is only ever filled,
never overwritten, and an incoming value that differs from a kept one is counted and reported.
A table holds the output of one scorer (the `scorer` column, fix F20): files without one, or
of another scorer than the table's, are refused.
"""
import datetime, glob, os, re, shutil, sys
import numpy as np, pandas as pd

TARGET = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "direction_b"))
if "--target" in sys.argv:
    TARGET = os.path.abspath(sys.argv[sys.argv.index("--target") + 1])
KEY = ["num_clients", "seed", "round", "client_id"]
PAT = re.compile(r"^results_(adult|celeba|imdb|cifar)(noniid)?_(\d+)_((?:gtg|l1o)_[a-z0-9_]+?)(?:_K\d+)?_fedavg\.csv$")
APPLY = "--apply" in sys.argv
PARTS = ("m_a", "m_b", "m_a_y1", "m_b_y1", "m_a_y0", "m_b_y0")  # gap_metrics.part_names of every filter
PER_METHOD = ("shapley",) + tuple(f"{k}_{n}" for k in ("shapley", "contribution") for n in PARTS)
GROUP = ("group_a",) + tuple("n_group" + n[1:] for n in PARTS)  # differ between filters, so stored per method


def differing(old, new):
    """How many kept cells the incoming values disagree with."""
    try:
        return int((np.abs(old.to_numpy(dtype=float) - np.asarray(new, dtype=float)) > 1e-9).sum())
    except (TypeError, ValueError):
        return int((old.astype(str).to_numpy() != np.asarray(new).astype(str)).sum())


runs = {}
for fp in sorted(glob.glob("results_*_fedavg.csv")):
    m = PAT.match(os.path.basename(fp))
    if not m:
        print(f"  [skip] unrecognised name: {fp}"); continue
    base, noniid, seed, method = m.group(1), m.group(2) or "", m.group(3), m.group(4)
    fam = "gtg" if method.startswith("gtg") else "l1o"
    runs.setdefault(f"{base}{noniid}_{fam}", []).append((fp, method))

if APPLY and os.path.isdir(TARGET):
    bak = os.path.join("backups", f"{os.path.basename(TARGET)}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    shutil.copytree(TARGET, bak); print(f"backup -> {os.path.abspath(bak)}\n")

total = conflicts = 0
for target, items in sorted(runs.items()):
    tgt = os.path.join(TARGET, f"results_{target}.csv")
    # round_trip: pandas' default float parser can move a value by one ULP, and the tables must hold
    # the raw values exactly
    table = pd.read_csv(tgt, float_precision="round_trip") if os.path.exists(tgt) else None
    scorer = None if table is None else set(table["scorer"].dropna().astype(str))
    if scorer is not None and len(scorer) != 1:
        print(f"  [skip] {tgt}: holds no single scorer ({sorted(scorer)})"); continue
    scorer = None if scorer is None else scorer.pop()
    srcs = {}
    for fp, method in items:
        src = pd.read_csv(fp, float_precision="round_trip")
        mine = set(src["scorer"].astype(str)) if "scorer" in src.columns else set()
        if len(mine) != 1:
            print(f"  [skip] {fp}: no single scorer ({sorted(mine) or 'no scorer column: older code'})"); continue
        mine = mine.pop()
        if scorer not in (None, mine):
            print(f"  [skip] {fp}: scorer {mine}, the table holds {scorer}; fold it into a fresh table"); continue
        scorer = mine
        srcs[fp] = (method, src)
    if not srcs:
        continue
    keys = pd.concat([s[["dataset", "partition"] + KEY] for _, s in srcs.values()]).drop_duplicates(KEY)
    if table is not None:
        new = keys[~keys.set_index(KEY).index.isin(table.set_index(KEY).index)]
        table = pd.concat([table, new], ignore_index=True)
    else:
        table = keys.reset_index(drop=True)
    filled_here = 0
    for fp, (method, src) in sorted(srcs.items()):
        pairs = [(f"global_{method}", f"global_{method}"), (f"{method}_contribution", f"{method}_contribution")]
        pairs += [(c, c) for c in [f"{method}_{e}" for e in PER_METHOD]
                  + [f"global_{method}_{n}" for n in PARTS] + ["coalition_avg", "scorer"] if c in src.columns]
        pairs += [(c, f"{method}_{c}") for c in GROUP if c in src.columns]
        idx = table.set_index(KEY).index
        s = src.set_index(KEY)
        for src_col, dst_col in pairs:
            if src_col not in src.columns:
                print(f"  [warn] {fp}: no column {src_col}"); continue
            if dst_col not in table.columns:
                table[dst_col] = float("nan")
            vals = s[src_col].reindex(idx)
            # measure BEFORE writing, else every cell just filled reads back as "already present"
            hole = table[dst_col].isna() & vals.notna().to_numpy()
            both = table[dst_col].notna() & vals.notna().to_numpy()
            overlap = int(both.sum())
            differ = differing(table.loc[both, dst_col], vals.to_numpy()[both.to_numpy()]) if overlap else 0
            conflicts += differ
            n = int(hole.sum())
            if n:
                if table[dst_col].dtype != vals.dtype:
                    table[dst_col] = table[dst_col].astype(object)
                table.loc[hole, dst_col] = vals.to_numpy()[hole.to_numpy()]
                filled_here += n
            print(f"  {os.path.basename(fp):52s} -> {dst_col:32s} fill {n:4d} | kept {overlap:4d}"
                  + (f" | DIFFERENT {differ}" if differ else ""))
    if filled_here:
        total += filled_here
        if APPLY:
            os.makedirs(TARGET, exist_ok=True)
            table.to_csv(tgt, index=False)
            print(f"[WROTE] {tgt}: {filled_here} cells\n")
        else:
            print(f"[DRY]   {tgt}: would fill {filled_here} cells\n")

print(f"{'FILLED' if APPLY else 'WOULD FILL'} {total} cells total")
if conflicts:
    print(f"[WARN] {conflicts} kept cells differ from the incoming values; the old values were kept")
if not APPLY:
    print("(dry run - pass --apply to write)")
