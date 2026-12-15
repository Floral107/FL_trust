"""build_cross_effect.py - what steering one dimension does to the other six.

Tab. 5 (build_tab5.py) reports each ST/DY/ET run on its targeted metric only. The
same files, data/rerun_f21/{bl,st,dy,et} (TIST v2, path B), hold all seven metrics of every round-10 model.
Here: one heatmap per K, rows = the weightings (ST and DY per target metric, ET
fair/adv/dp), columns = the seven metrics of each dataset, cell = the model's score
minus the size baseline's (BL), paired by seed and averaged over the seeds present.
loss is exp(-CE) as in Tab. 5, so a positive cell is an improvement everywhere.

Run from code/:  python paper/build_cross_effect.py [out_dir]
Writes <out_dir>/SX_<K>.png (default ../latex/TIST/figs) and
data/rerun_f21/tab5_cross_effect.csv (mean, sd and seed count of every cell).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

# As in build_tab5.py (a script without a main guard, so not importable).
DS = ["adultnoniid", "celebanoniid", "imdbnoniid"]
KS = [4, 20]
SEEDS = {42, 107, 123, 2025, 9928}


def load(fam, ds):
    d = pd.read_csv(f"data/rerun_f21/{fam}/results_{ds}_{fam}.csv")
    return d[d.seed.isin(SEEDS)]


METRICS = ["loss", "acc", "fairDP", "fairEO", "rel", "res", "priv"]
ET_TARGET = {"fair": "fairDP", "adv": "res", "dp": "priv"}   # as in Tab. 5
ET_NAME = {"fairDP": "fair", "res": "adv", "priv": "DP"}      # row labels of the ET runs
NAME = {"adultnoniid": "ADULT", "celebanoniid": "CelebA", "imdbnoniid": "IMDB"}
VMAX = 0.20                                                   # colour saturates here


def scores(fam, ds):
    d = load(fam, ds).copy()
    d["loss"] = np.exp(-pd.to_numeric(d["loss"], errors="coerce"))
    return d


def cross_effect():
    """Long table: one row per (dataset, K, scheme, target, metric)."""
    out = []
    for ds in DS:
        metrics = [m for m in METRICS if not ("imdb" in ds and m.startswith("fair"))]
        bl = scores("bl", ds).set_index(["num_clients", "seed"])[metrics]
        runs = []
        for fam in ("st", "dy"):
            d = scores(fam, ds)
            by_name = {m.lower(): m for m in metrics}
            d["target"] = d["weight_metric"].str.lower().map(by_name)
            runs.append(d.assign(scheme=fam.upper()))
        d = scores("et", ds)
        runs.append(d.assign(scheme="ET", target=d["mode"].map(ET_TARGET)))
        d = pd.concat(runs).dropna(subset=["target"])
        for (K, scheme, target), g in d.groupby(["num_clients", "scheme", "target"]):
            g = g.set_index("seed")[metrics]
            diff = g - bl.loc[K].reindex(g.index)             # paired by seed
            for m in metrics:
                v = diff[m].dropna()
                out.append(dict(dataset=ds, K=K, scheme=scheme, target=target, metric=m,
                                mean=v.mean(), sd=v.std(ddof=0), seeds=len(v)))
    return pd.DataFrame(out)


def draw(t, K, path):
    """One figure per K: rows = weightings, three column blocks = the datasets."""
    rows = [(s, m) for s in ("ST", "DY") for m in METRICS] + [("ET", m) for m in ET_TARGET.values()]
    rows = [r for r in rows if r in set(zip(t.scheme, t.target))]   # no runs (priv weighting) -> no row
    cell = t.set_index(["dataset", "scheme", "target", "metric"])
    cols = []                                                 # (dataset, metric), None = gap
    for ds in DS:
        cols += [(ds, m) for m in METRICS if not ("imdb" in ds and m.startswith("fair"))] + [None]
    cols = cols[:-1]
    grid = np.full((len(rows), len(cols)), np.nan)
    for i, (s, tg) in enumerate(rows):
        for j, c in enumerate(cols):
            if c and (c[0], s, tg, c[1]) in cell.index:
                grid[i, j] = cell.loc[(c[0], s, tg, c[1]), "mean"]
    fig, ax = plt.subplots(figsize=(5.5, 0.12 * len(rows) + 0.55))   # the text width, fonts at true size
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-VMAX, vmax=VMAX, aspect="auto")
    for i, (s, tg) in enumerate(rows):
        for j, c in enumerate(cols):
            v = grid[i, j]
            if np.isnan(v):
                continue
            txt = f"{v:.2f}".replace("0.", ".").replace("-", "−") if abs(v) >= 0.005 else "0"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.5,
                    color="white" if abs(v) > 0.6 * VMAX else "black")
            if cell.loc[(c[0], s, tg, c[1]), "seeds"] < 5:    # four seeds only
                ax.plot(j + .36, i - .3, ".", ms=2.2, color="black")
            if c[1] == tg:                                    # the targeted metric (Tab. 5)
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=0.9, ec="black"))
    ax.set_xticks([j for j, c in enumerate(cols) if c], [c[1] for c in cols if c],
                  fontsize=6, rotation=45, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [f"{s} {ET_NAME.get(tg, tg) if s == 'ET' else tg}" for s, tg in rows],
                  fontsize=6)
    for b in [i for i in range(1, len(rows)) if rows[i][0] != rows[i - 1][0]]:   # ST | DY | ET
        ax.axhline(b - .5, color="black", lw=0.6)
    for ds in DS:                                             # dataset name under its block
        js = [j for j, c in enumerate(cols) if c and c[0] == ds]
        ax.text(np.mean(js), len(rows) - .3, NAME[ds], ha="center", va="top", fontsize=7)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "../latex/TIST/figs"
    t = cross_effect()
    t.to_csv("data/rerun_f21/tab5_cross_effect.csv", index=False, float_format="%.6f")
    for K in KS:
        draw(t[t.K == K], K, f"{out_dir}/SX_{K}.png")
    print(f"wrote data/rerun_f21/tab5_cross_effect.csv ({len(t)} cells) and SX_4.png, SX_20.png to {out_dir}")
