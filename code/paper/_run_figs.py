"""_run_figs.py — regenerate the article figures from a folder of Tab. 3/4 tables using
article_figs.ipynb's plotting code (already advisor-spec-compliant). Execs all
code cells in order (skipping the Colab download cell + bare functions() call),
then runs both gtg + l1o. Output -> <folder>/plots/.

    python paper/_run_figs.py                         # data/combo, the submitted tables
    python paper/_run_figs.py data/rerun_f21/combo    # the F21 re-run (RERUN.md)

Only the tables the folder holds are read. A figure whose panel has no data for one of its
metrics says so below the plot ("no data: ..."), so a gap is never mistaken for a result.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure
import glob, json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # paper/
REPO = os.path.dirname(HERE)                                # repo root
nb = json.load(open(os.path.join(HERE, "article_figs.ipynb"), encoding="utf-8"))
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

os.chdir(os.path.join(REPO, sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "combo")))
os.makedirs("plots", exist_ok=True)

g = {}
for src in code_cells:
    if "google.colab" in src or "!zip" in src:      # skip Colab download cell
        continue
    if 'read_csv("results_' in src or "pd.concat([adult_data" in src:
        continue                                    # the tables are read below, whichever exist
    src = "\n".join(l for l in src.split("\n") if l.strip() != "functions()")
    try:
        exec(src, g)
    except Exception as e:
        print(f"[cell exec ERR] {e}")

g["df_gtg"], g["df_loo"] = (pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results_*_{m}.csv"))])
                            for m in ("gtg", "l1o"))

# --- column-resolution fix --------------------------------------------------
# The notebook concatenates ALL datasets into one df, so the union of columns
# contains both the bare 'acc_contribution'/'loss_contribution' (cifar) and the
# method-prefixed 'gtg_acc_contribution'/'gtg_loss_contribution' (adult/imdb/
# celeba). The original contrib_columns picked the FIRST *present* candidate,
# which for adult/imdb is the bare column that is all-NaN there -> acc/loss were
# silently skipped. Re-bind it to pick the first candidate that is present AND
# actually has data, so every metric (incl. acc & loss) renders for every dataset.
if "_contrib_candidates" in g:
    _cand = g["_contrib_candidates"]
    def contrib_columns(df, method, include_fair=True):
        out = []
        for key, cands in _cand(method):
            if not include_fair and key in ("fairDP", "fairEO"):
                continue
            col = next((c for c in cands if c in df.columns and df[c].notna().any()), None)
            if col is not None:
                out.append((key, col))
        return out
    g["contrib_columns"] = contrib_columns

# --- gap note -----------------------------------------------------------------
# The figure's name says its panel; any of the panel's metrics without data in these
# tables (not scored) is listed under the plot. Legends carry no note.
DS = {"A": "adult", "C": "celeba", "CI": "cifar", "I": "imdb"}
GLOBAL = [("loss", "loss"), ("acc", "acc"), ("fairDP", "fair"), ("fairEO", "fair_eo"),
          ("rel", "rob"), ("res", "adv"), ("priv", "priv")]

def missing(name):
    p = name[:-4].split("_")
    if p[0] == "SE":                                  # SE_<ds>_<K>_<part>, drawn from the current METHOD
        fam, ds, K, part, m = p[0], p[1], p[2], p[3], g["METHOD"]
    elif p[0] == "S" and len(p) == 5:                 # S_<ds>_<K>_<part>_<m>
        fam, ds, K, part, m = p
    elif p[0] in ("H", "SD", "SR") and len(p) == 5:   # <fam>_<K>_<ds>_<part>_<m>
        fam, K, ds, part, m = p
    else:
        return []
    df = g["df_gtg"] if m == "gtg" else g["df_loo"]
    sub = df[(df["dataset"] == DS[ds]) & (df["partition"] == {"I": "iid", "N": "noniid"}[part])
             & (df["num_clients"] == int(K))]
    has = lambda cols: any(c in sub.columns and sub[c].notna().any() for c in cols)
    if fam == "SE":
        keys = [(k, [f"global_{m}_{s}"]) for k, s in GLOBAL]
    else:
        keys = list(g["_contrib_candidates"](m))
    return [k for k, cols in keys if not (DS[ds] == "imdb" and k in ("fairDP", "fairEO")) and not has(cols)]

_savefig = matplotlib.figure.Figure.savefig
def savefig(fig, fname, *a, **k):
    gap = missing(os.path.basename(str(fname)))
    if gap:
        fig.text(0.5, 0.0, "no data: " + ", ".join(gap), ha="center", va="top", fontsize=10, color="#b00000")
        k["bbox_inches"] = "tight"                   # keep the note inside the saved image
    return _savefig(fig, fname, *a, **k)
matplotlib.figure.Figure.savefig = savefig

FUNCS = ["global_metric_evolutions", "imdb_boxplots_3metrics_4cli",
         "adult_celeba_boxplots_4metrics_4cli", "imdb_boxplots_4metrics_20cli",
         "adult_celeba_boxplots_4metrics_20cli", "generate_heatmaps",
         "distribution_scores", "client_rank_slopes"]
ok, err = 0, 0
for m in ["gtg", "l1o"]:
    g["METHOD"] = m
    for fn in FUNCS:
        try:
            g[fn](method=m); ok += 1
        except Exception as e:
            err += 1; print(f"ERR {fn} {m}: {e}")
print(f"\nDONE: {ok} fn-runs ok, {err} errors. PNGs: {len([f for f in os.listdir('plots') if f.endswith('.png')])}")
