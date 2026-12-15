"""figs.py - direction B's figures from its result tables, into data/direction_b/plots/.

    cd code && python direction_b/figs.py
    cd code && python direction_b/figs.py wice   # only the paper's figures (wice()), at print size

Every figure shows round 10, D also round 2; the tables hold rounds 2 and 10.

A_<ds>.png  Which group is ahead: each group's global value, M(A) for women and M(B) for men, per
            metric, over all samples (dp) and over each label half of eo (y = 1, the old eop, and
            y = 0), mean +- sd over the seeds. These are the global models, which LOO and GTG score
            alike: at round 10 the two tables hold the same values bit for bit, except CelebA's rel eo
            (up to 2.1e-3 per group), where the two cells reused different shares of their dp
            partner's noise draws. The figure reads the LOO table.
The heatmaps (B, D, E, G, H) show one fairness notion each, named last in the
file name, dp or eo; over acc, loss, rel and res, without ppr.
H_<ds>_<iid|noniid>_<notion>.png  Spearman over the clients of one run between two gap scores, for
            every pair of gap utilities, mean +- sd over the seeds: the paper's heatmaps for u.
B_<ds>_<iid|noniid>_<notion>.png  Spearman over the clients of one run between a gap score and a client's
            score for a base metric itself, from the combo re-run (data/rerun_f21/combo; ADULT: data/direction_b/base), mean +- sd
            over the seeds: is a gap score more than the ordinary score of its metric? Both tables
            come from the same checkpoints and evaluation set; ppr dp reproduces fair, which an assert
            checks to verify the join. At K = 20 the combo re-run skipped GTG's Shapley pass and holds
            `_shapley` only where a cell was scored before; `_contribution` is no stand-in (F7).
D_<ds>_<notion>.png  Spearman over the clients of one run between a client's gap score at round 2 and at
            round 10, mean +- sd over the seeds: does a client keep its rank? The one figure that
            reads round 2.
E_<ds>_<notion>.png  Spearman over the clients of one run between a client's LOO contribution and its GTG
            Shapley value for the same gap utility, round 10, mean +- sd over the seeds.
G_<ds>_<notion>.png  Spearman over clients between a client's share of women in its own training data and
            its gap score (LOO contribution, GTG Shapley), non-IID, averaged over the seeds whose
            rebuilt partition matches the checkpoints (client_shares.py); beside it the same
            against its share of positives, which the Dirichlet partition over the label sets.
S_<ds>_<iid|noniid>_<notion>_K<K>.png  Slopecharts over the five seeds: per LOO | GTG x metric, the
            clients ordered by their combo re-run score for the metric (left), and the rank of where
            the client at each base rank lands by the gap score of the same metric, averaged over
            the seeds (right); the title gives B's boxed cell. No figure shows a single seed.
B_forest_<notion>.png  B's boxed cells only (each gap against its own metric's base score) for
            all four dataset x partition settings, one notion per figure, mean +- sd over the seeds, over a grey band: the range the
            seed-mean rho of unrelated rankings stays in with probability 95% (chance_band).
            data/direction_b/B_forest_<notion>.csv holds every cell with its band.
W_fair_slopes_noniid_l1o_K20.png  Seed-averaged slopecharts between two fairness scores of the same
            clients and notion (FAIR_SLOPES), Fig. 3.
P_<ds>_<iid|noniid>_K<K>_<fam>.png  The clients of all five runs: each client's gap score (DP row,
            EO row) against its accuracy score, shaded by its share of women; the titles give the
            mean +- sd over the seeds of the per-run Spearman.
data/direction_b/own_counts.csv  Per setting, how the clients' gap score and their own base score agree: the share
            of runs whose best client by base score is the best / the last by gap score, and the
            share of clients that help the metric but widen its gap.
data/direction_b/size_share.csv  Per non-IID dataset and K, the seed-mean Spearman between a client's
            training size and its share of women: a third covariate behind G.
data/direction_b/dims.csv  Per setting, K and metric, the seed-mean Spearman between the DP and the EO
            client fairness score (same estimator) and between the LOO and the GTG one (same notion);
            not in the paper (dims()).

A client's score is its LOO `_contribution` or its GTG `_shapley`.
"""
import functools
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "direction_b")
OUT = os.path.join(DATA, "plots")
METRICS = ("acc", "loss", "rel", "res", "ppr")
# A's rows: all samples, and the two label halves of eo (the y = 1 half is the old eop filter)
A_ROWS = {"dp": ("dp", ""), "eo y=1": ("eo", "_y1"), "eo y=0": ("eo", "_y0")}
TITLE = {"acc": "acc", "loss": "loss  (e$^{-CE}$)", "rel": "rel  (L = 100, $\\sigma$ = 0.1)",
         "res": "res  (PGD)", "ppr": "ppr  (share predicted positive)"}
NAME = {"adult": "ADULT", "celeba": "CelebA"}
FAMILY = {"l1o": "LOO", "gtg": "GTG"}
PART = {"iid": "IID", "noniid": "NIID"}
WOMEN, MEN = "#D55E00", "#0072B2"
L = 100  # reliability noise draws
ROUND = 10  # the round the figures show
# the heatmaps' and slopecharts' gap metrics, one fairness notion per figure;
# ppr left out.
GAP_METRICS = ("acc", "loss", "rel", "res")
NOTIONS = ("dp", "eo")
NOTION = {"dp": "DP", "eo": "EO"}
# B's columns: the combo re-run's metrics, and each gap metric's own one among them
COMBO = os.path.join(os.path.dirname(DATA), "rerun_f21", "combo")
# ADULT's base scores after F35 (every seed the same clients): the combo cells plus the GTG
# K = 20 round-10 `_shapley` pass. A table here replaces the combo re-run's.
BASE = os.path.join(DATA, "base")
BASES = {"dp": ("acc", "loss", "rob", "adv", "fair"), "eo": ("acc", "loss", "rob", "adv", "fair_eo")}
BASE_LABEL = {"rob": "rob (= rel)", "adv": "adv (= res)", "fair": "fair (DP)", "fair_eo": "fair_eo (EO)"}
OWN = {"acc": "acc", "loss": "loss", "rel": "rob", "res": "adv"}


def table(ds, part, fam, folder=DATA):
    return pd.read_csv(os.path.join(folder, f"results_{ds}{'noniid' if part == 'noniid' else ''}_{fam}.csv"))


def score_col(fam, m, f):
    return f"{fam}_gap_{m}_{f}_{'shapley' if fam == 'gtg' else 'contribution'}"


def rel_noise(run, fam, f):
    """Monte Carlo sd of one evaluation of u_rel in one run (rows of one seed, K and round). A group's
    rel over L draws per sample has variance sum p_i(1 - p_i) / (L N^2) <= (1 - rel) / (L N), with
    p_i sample i's flip rate; the two groups' draws are independent. eo averages the gaps of its two
    label halves, four independent groups: half the root of their summed variances."""
    r = run.iloc[0]
    halves = ("_y1", "_y0") if f == "eo" else ("",)
    return np.sqrt(sum((1 - r[f"global_{fam}_gap_rel_{f}_m_{g}{y}"]) / (L * r[f"{fam}_gap_rel_{f}_n_group_{g}{y}"])
                       for g in "ab" for y in halves)) / len(halves)


def fig_a(ds):
    rows = [(K, r) for K in (4, 20) for r in A_ROWS]
    fig, axes = plt.subplots(2, len(METRICS), figsize=(19, 2.5 + 1.25 * len(rows)), sharey=True)
    for i, part in enumerate(("iid", "noniid")):
        t = table(ds, part, "l1o")
        t = t[t["round"] == ROUND]
        g = t.groupby(["num_clients", "seed"]).first().reset_index()
        pos = {grp: (g[f"l1o_gap_acc_eo_n_group_{grp}_y1"] / g[f"l1o_gap_acc_dp_n_group_{grp}"]).mean() for grp in "ab"}
        for j, m in enumerate(METRICS):
            ax = axes[i, j]
            for y, (K, r) in enumerate(rows):
                s = g[g.num_clients == K]
                f, half = A_ROWS[r]
                a, b = s[f"global_l1o_gap_{m}_{f}_m_a{half}"], s[f"global_l1o_gap_{m}_{f}_m_b{half}"]
                ax.plot([a.mean(), b.mean()], [y, y], color="0.75", lw=1.5, zorder=1)
                ax.errorbar(a.mean(), y, xerr=a.std(ddof=0), fmt="o", color=WOMEN, ms=7, capsize=3, zorder=2)
                ax.errorbar(b.mean(), y, xerr=b.std(ddof=0), fmt="s", color=MEN, ms=6, capsize=3, zorder=2)
                if a.count() < 5 or b.count() < 5:
                    ax.annotate(f"n={min(a.count(), b.count())}", (max(a.mean(), b.mean()), y),
                                xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
            ax.axhline(len(A_ROWS) - 0.5, color="0.6", lw=0.8)  # K = 4 | K = 20
            ax.grid(axis="x", ls=":", alpha=0.6)
            if i == 0:
                ax.set_title(TITLE[m], fontsize=12)
            if m == "rel":
                sd = {f: max(rel_noise(run, "l1o", f) for _, run in t.groupby(["num_clients", "seed"]))
                      for f in NOTIONS}
                ax.set_xlabel(f"Monte Carlo sd of one evaluation of the gap <= {sd['dp']:.1e} (dp), {sd['eo']:.1e} (eo)",
                              fontsize=8, color="0.3")
        axes[i, 0].set_yticks(range(len(rows)), [f"K={K}  {r}" for K, r in rows], fontsize=10)
        axes[i, 0].set_ylabel(f"{PART[part]}\npositives: women {pos['a']:.0%}, men {pos['b']:.0%}", fontsize=11)
    axes[0, 0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", color=WOMEN, ms=7, label="women (group A)"),
               plt.Line2D([], [], marker="s", ls="", color=MEN, ms=6, label="men (group B)")]
    fig.legend(handles=handles, loc="upper right", ncol=2, fontsize=11, frameon=False)
    same = ("the same in the LOO and GTG tables, except rel eo (up to 2.1e-3, different noise draws)" if ds == "celeba"
            else "the same in the LOO and GTG tables")
    fig.suptitle(f"{NAME[ds]}, round {ROUND}: each group's value per metric, mean $\\pm$ sd over 5 seeds\n"
                 f"global models: {same}\n"
                 "dp = every sample of the group, eo y=1 / y=0 = its true positives / negatives; "
                 "ppr dp is the paper's DP, ppr at y=1 / y=0 the TPR / FPR behind its EO",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(OUT, f"A_{ds}.png"), dpi=150)
    plt.close(fig)


def rho_of(x, y):
    """Spearman over the clients whose two scores are defined; None for fewer than 3 or a constant one."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() >= 3 and x[ok].std() > 0 and y[ok].std() > 0:
        return spearmanr(x[ok], y[ok]).correlation
    return None


def draw_rho(ax, rho, cmap):
    """A heatmap cell per rho[a][b], the list of one Spearman per run: the mean, below it the sd and
    (n) when fewer than 5 seeds. None leaves a cell blank; [] (no run defined it) shows a dash."""
    mean = np.array([[np.mean(v) if v else np.nan for v in row] for row in rho])
    ax.imshow(mean, cmap=cmap, vmin=-1, vmax=1)
    for (a, b), v in np.ndenumerate(mean):
        vals = rho[a][b]
        if vals is None:
            continue
        if not vals:
            ax.text(b, a, "–", ha="center", va="center", fontsize=11, color="0.4")
            continue
        c = "white" if abs(v) > 0.6 else "black"
        ax.text(b, a - 0.14, f"{v:+.2f}", ha="center", va="center", fontsize=10, color=c)
        ax.text(b, a + 0.24, f"±{np.std(vals):.2f}" + (f" ({len(vals)})" if len(vals) < 5 else ""),
                ha="center", va="center", fontsize=7, color=c)


def fig_h(ds, part, notion):
    k = len(GAP_METRICS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 11.5), layout="constrained")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.9")
    for j, fam in enumerate(("l1o", "gtg")):
        t = table(ds, part, fam)
        for i, K in enumerate((4, 20)):
            ax = axes[i, j]
            rho = [[None] * k for _ in GAP_METRICS]
            for a in range(k):
                for b in range(a + 1, k):
                    rho[a][b] = rho[b][a] = []
            noise, spread, res_ok = [], [], []
            for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed"):
                run = run.sort_values("client_id")
                x = [run[score_col(fam, m, notion)].to_numpy() for m in GAP_METRICS]
                for a in range(k):
                    for b in range(a + 1, k):
                        if (v := rho_of(x[a], x[b])) is not None:
                            rho[a][b].append(v)
                # one client's rel score: a u evaluation (LOO), a difference of two (GTG)
                noise.append(rel_noise(run, fam, notion) * (np.sqrt(2) if fam == "gtg" else 1.0))
                spread.append(run[score_col(fam, "rel", notion)].std(ddof=0))
                res_ok.append(int(run[score_col(fam, "res", notion)].notna().sum()))
            draw_rho(ax, rho, cmap)
            ax.set_yticks(range(k), GAP_METRICS, fontsize=11)
            ax.set_xticks(range(k), GAP_METRICS, fontsize=11)
            sub = f"rel noise / client spread: {np.mean(noise) / np.mean(spread):.2f}"
            if min(res_ok) < K:  # gap_res left NaN where undefined
                partial = [n for n in res_ok if 0 < n < K]
                have = [f"all clients in {res_ok.count(K)} seeds"] if K in res_ok else []
                span = f"{min(partial)}-{max(partial)}" if partial and min(partial) < max(partial) else f"{partial[0]}" if partial else ""
                have += [f"{span} of {K} clients in {len(partial)}"] if partial else []
                have += [f"no client in {res_ok.count(0)}"] if 0 in res_ok else []
                sub += "\nres defined: " + ", ".join(have)
            ax.set_title(f"{FAMILY[fam]}, K = {K}\n{sub}", fontsize=12)
    fig.suptitle(f"{NAME[ds]} {PART[part]}, round {ROUND}: {NOTION[notion]} client fairness score vs {NOTION[notion]} client fairness score",
                 fontsize=14)
    fig.savefig(os.path.join(OUT, f"H_{ds}_{part}_{notion}.png"), dpi=130)
    plt.close(fig)


def with_combo(ds, part, fam):
    """The gap table joined with the combo re-run's, per run, round and client. ppr dp reproduces
    fair at round 10, which checks that the join pairs the right rows."""
    keys = ["num_clients", "seed", "round", "client_id"]
    sfx = "shapley" if fam == "gtg" else "contribution"
    f = f"results_{ds}{'noniid' if part == 'noniid' else ''}_{fam}.csv"
    base = table(ds, part, fam, BASE if os.path.exists(os.path.join(BASE, f)) else COMBO)
    t = table(ds, part, fam).merge(base, on=keys, suffixes=("", "_combo"))
    r = t[t["round"] == ROUND]
    # ppr dp is the paper's DP and acc eo its EO (accuracy on y = 0 is 1 - FPR)
    for gap, base in ((score_col(fam, "ppr", "dp"), "fair"), (score_col(fam, "acc", "eo"), "fair_eo")):
        x, y = r[gap], r[f"{fam}_{base}_{sfx}"]
        ok = x.notna() & y.notna()
        assert np.allclose(x[ok], y[ok], rtol=0, atol=1e-5), f"{ds} {part} {fam}: {gap} != {base}, the join is off"
    return t


def fig_b(ds, part, notion, fams=("l1o", "gtg"), Ks=(4, 20)):
    gaps, bases = GAP_METRICS, BASES[notion]
    fig, axes = plt.subplots(len(Ks), len(fams), figsize=(5.5 * len(fams), 5.25 * len(Ks)), layout="constrained",
                             squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.9")
    for j, fam in enumerate(fams):
        sfx = "shapley" if fam == "gtg" else "contribution"
        t = with_combo(ds, part, fam)
        for i, K in enumerate(Ks):
            ax = axes[i, j]
            rho = [[[] for _ in bases] for _ in gaps]
            for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed"):
                for a, m in enumerate(gaps):
                    for b, base in enumerate(bases):
                        if (v := rho_of(run[score_col(fam, m, notion)], run[f"{fam}_{base}_{sfx}"])) is not None:
                            rho[a][b].append(v)
            draw_rho(ax, rho, cmap)
            for a, m in enumerate(gaps):  # box each gap's own base metric
                b = bases.index(OWN[m])
                if rho[a][b]:
                    ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec="black", lw=2.2))
            ax.set_yticks(range(len(gaps)), [f"gap {m}" for m in gaps], fontsize=11)
            ax.set_xticks(range(len(bases)), [BASE_LABEL.get(c, c) for c in bases], fontsize=11, rotation=45, ha="right")
            empty = [BASE_LABEL.get(c, c) for b, c in enumerate(bases) if not any(rho[a][b] for a in range(len(gaps)))]
            what = "every metric" if len(empty) == len(bases) else ", ".join(empty)
            ax.set_title(f"{FAMILY[fam]}, K = {K}" + (f"\nno data: {what}" if empty else ""), fontsize=12,
                         color="#b00000" if empty else "black")
    fig.suptitle(f"{NAME[ds]} {PART[part]}, round {ROUND}: {NOTION[notion]} client fairness score vs client trustworthiness score", fontsize=14)
    tag = "" if (len(fams), len(Ks)) == (2, 2) else "_" + "-".join(fams) + "_K" + "-".join(map(str, Ks))
    fig.savefig(os.path.join(OUT, f"B_{ds}_{part}_{notion}{tag}.png"), dpi=130)
    plt.close(fig)


def gap_axes(ax, rho, cmap, xlabels):
    """D's and E's panel: the gap metrics down, two K = 4 | K = 20 or IID | non-IID halves across."""
    draw_rho(ax, rho, cmap)
    ax.axvline(len(xlabels) / 2 - 0.5, color="black", lw=1.2)
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=11)
    ax.set_yticks(range(len(GAP_METRICS)), GAP_METRICS, fontsize=11)


def fig_d(ds, notion):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.9")
    cols = [(K, fam) for K in (4, 20) for fam in ("l1o", "gtg")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
    for ax, part in zip(axes, ("iid", "noniid")):
        rho = [[[] for _ in cols] for _ in GAP_METRICS]
        for c, (K, fam) in enumerate(cols):
            t = table(ds, part, fam)
            for a, m in enumerate(GAP_METRICS):
                rho[a][c] = round_rhos(t, fam, K, m, notion)
        gap_axes(ax, rho, cmap, [f"K={K}\n{FAMILY[fam]}" for K, fam in cols])
        ax.set_title(PART[part], fontsize=13)
    fig.suptitle(f"{NAME[ds]}: {NOTION[notion]} client fairness score at round 2 vs round {ROUND}", fontsize=14)
    fig.savefig(os.path.join(OUT, f"D_{ds}_{notion}.png"), dpi=130)
    plt.close(fig)


def fig_e(ds, notion):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.9")
    cols = [(part, K) for part in ("iid", "noniid") for K in (4, 20)]
    keys = ["num_clients", "seed", "round", "client_id"]
    rho = [[[] for _ in cols] for _ in GAP_METRICS]
    for c, (part, K) in enumerate(cols):
        t = table(ds, part, "l1o").merge(table(ds, part, "gtg"), on=keys, suffixes=("", "_gtg"))
        for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed"):
            for a, m in enumerate(GAP_METRICS):
                if (v := rho_of(run[score_col("l1o", m, notion)], run[score_col("gtg", m, notion)])) is not None:
                    rho[a][c].append(v)
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    gap_axes(ax, rho, cmap, [f"{PART[part]}\nK={K}" for part, K in cols])
    fig.suptitle(f"{NAME[ds]}, round {ROUND}: {NOTION[notion]} client fairness score, LOO vs GTG", fontsize=14)
    fig.savefig(os.path.join(OUT, f"E_{ds}_{notion}.png"), dpi=130)
    plt.close(fig)


def fig_g(ds, shares, notion, covs=("share_a", "share_pos")):
    sh = shares[(shares.dataset == ds) & (shares.partition == "noniid")]
    cols = [(K, fam) for K in (4, 20) for fam in ("l1o", "gtg")]
    tabs = {fam: table(ds, "noniid", fam) for fam in ("l1o", "gtg")}
    ver = {K: sh[(sh.num_clients == K) & sh.matches_checkpoints] for K in (4, 20)}
    label_of = {"share_a": "share of women", "share_pos": "share of positives"}
    fig, axes = plt.subplots(1, len(covs), figsize=(7 * len(covs), 5), layout="constrained", squeeze=False)
    for ax, cov in zip(axes[0], covs):
        label = label_of[cov]
        mean = np.full((len(GAP_METRICS), len(cols)), np.nan)
        nseeds = np.zeros_like(mean, dtype=int)
        for jc, (K, fam) in enumerate(cols):
            ok = ver[K]
            for im, m in enumerate(GAP_METRICS):
                score = score_col(fam, m, notion)
                rhos = []
                for seed, c in ok.groupby("seed"):
                    t = tabs[fam]
                    s = t[(t.num_clients == K) & (t.seed == seed) & (t["round"] == ROUND)].set_index("client_id")[score]
                    if (v := rho_of(c.set_index("client_id")[cov].reindex(s.index), s)) is not None:
                        rhos.append(v)
                if rhos:
                    mean[im, jc], nseeds[im, jc] = np.mean(rhos), len(rhos)
        ax.imshow(mean, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for (im, jc), v in np.ndenumerate(mean):
            if np.isnan(v):
                why = "partition\nnot rebuilt" if ver[cols[jc][0]].empty else "undefined"
                ax.text(jc, im, why, ha="center", va="center", fontsize=7, color="0.45")
            else:
                ax.text(jc, im, f"{v:+.2f}" + (f"\nn={nseeds[im, jc]}" if nseeds[im, jc] < 5 else ""),
                        ha="center", va="center", fontsize=9, color="white" if abs(v) > 0.6 else "black")
        ax.set_xticks(range(len(cols)), [f"K={K}\n{FAMILY[fam]}" for K, fam in cols], fontsize=10)
        ax.set_yticks(range(len(GAP_METRICS)), [f"gap {m}" for m in GAP_METRICS], fontsize=10)
        ax.axvline(1.5, color="black", lw=1.2)  # K = 4 | K = 20
        ax.set_title(f"Spearman(client's {label}\nin its training data, its {NOTION[notion]} client fairness score)", fontsize=11)
    fig.suptitle(f"{NAME[ds]} non-IID, round {ROUND}: client composition vs {NOTION[notion]} client fairness score", fontsize=13)
    tag = "" if len(covs) == 2 else "_women" if covs == ("share_a",) else "_positives"
    fig.savefig(os.path.join(OUT, f"G_{ds}_{notion}{tag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_s(ds, part, notion, K, cols=None):
    """Slopecharts over the five seeds. Per LOO | GTG x
    gap metric: within each run, the clients are ordered by their base score (rank 1 = highest, on
    the left). For each base rank, its position by the gap score is averaged over the runs, and the
    right side ranks these averages from 1 to K. It shows the average reordering, not its
    strength: a weak one looks as full as a strong one, which the title's rho tells apart. A client
    index names different data in every seed, so the runs are matched by base rank, not by client. Runs with an undefined gap score for some client are left out. A
    line's colour is how far it moves, blue up and red down; the title gives B's boxed cell."""
    tag = "_" + "_".join(f"{fam}-{m}" for fam, m in cols) if cols else ""
    cols = cols or [(fam, m) for fam in ("l1o", "gtg") for m in GAP_METRICS]
    fig, axes = plt.subplots(1, len(cols), figsize=(0.9 * len(cols) + 0.4, 1.9 if K == 4 else 3.0), sharey=True,
                             layout="constrained")
    cmap = plt.get_cmap("coolwarm")
    tabs = {fam: with_combo(ds, part, fam) for fam in ("l1o", "gtg")}
    for ax, (fam, m) in zip(axes, cols):
        base_col = f"{fam}_{OWN[m]}_{'shapley' if fam == 'gtg' else 'contribution'}"
        t = tabs[fam]
        landed = []  # per run: the gap rank of the client at each base rank
        for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed"):
            base, gap = run[base_col].to_numpy(float), run[score_col(fam, m, notion)].to_numpy(float)
            if np.isnan(base).any() or np.isnan(gap).any():
                continue
            landed.append(rankdata(-gap, method="average")[np.argsort(-base, kind="stable")])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(K + 0.6, 0.4)
        ax.set_xticks([0, 1], [OWN[m], f"gap {m}"], fontsize=6.5)
        ticks = [1, 2, 3, 4] if K == 4 else [1, 5, 10, 15, 20]
        ax.set_yticks(ticks, [str(k) for k in ticks], fontsize=6.5)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        rho = own_rhos(t, fam, K, m, notion)
        head = f"{FAMILY[fam]} {m}"
        if not landed:
            ax.set_title(head, fontsize=7)
            ax.text(0.5, (K + 1) / 2, "no data", ha="center", va="center", fontsize=8, color="#b00000")
            continue
        # the rank of each base rank's mean landing position
        right = rankdata(np.mean(landed, axis=0), method="average")
        for r in np.argsort(np.abs(right - np.arange(1, K + 1)), kind="stable"):  # big movers drawn last, on top
            ax.plot([0, 1], [r + 1, right[r]], color=cmap(0.5 + 0.5 * (right[r] - (r + 1)) / (K - 1)), lw=1.2,
                    marker="o", ms=2, zorder=2)
        n = f" ({len(landed)} seeds)" if len(landed) < 5 else ""
        ax.set_title(f"{head}\nρ = {np.mean(rho):+.2f}{n}", fontsize=7)
    axes[0].set_ylabel("rank", fontsize=7)
    fig.suptitle(f"{NAME[ds]} {PART[part]}, K = {K}, round {ROUND}:\ntrustworthiness rank → {NOTION[notion]} fairness rank, averaged over the seeds",
                 fontsize=8, x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, f"S_{ds}_{part}_{notion}_K{K}{tag}.png"), dpi=200)
    plt.close(fig)


@functools.lru_cache
def chance_band(K, n=5, alpha=0.05):
    """The range chance stays in: the smallest t with P(|mean of n rhos| <= t) >= 1 - alpha when, in
    every run, the clients' two rankings are unrelated (a uniform random permutation; ties ignored).
    The figures' own statistic calibrated, not a new one. Exact at K = 4, where one rho takes 11
    values 0.2 apart (their pmf convolved n times); Monte Carlo above, the same quantile."""
    d = np.arange(K)
    if K == 4:
        one = np.array([1 - 6 * ((np.array(p) - d) ** 2).sum() / (K * (K * K - 1)) for p in itertools.permutations(d)])
        pmf = np.bincount(np.rint(one * 5).astype(int) + 5, minlength=11) / len(one)
        tot = pmf
        for _ in range(n - 1):
            tot = np.convolve(tot, pmf)
        mean = (np.arange(len(tot)) - 5 * n) / (5 * n)  # the sum of n rhos in steps of 0.2, over n
        return float(min(t for t in np.unique(np.abs(mean)) if tot[np.abs(mean) <= t + 1e-9].sum() >= 1 - alpha))
    rng = np.random.default_rng(0)
    perm = np.argsort(rng.random((100_000 * n, K)), axis=1)
    rho = 1 - 6 * ((perm - d) ** 2).sum(1) / (K * (K * K - 1))
    return float(np.quantile(np.abs(rho.reshape(-1, n).mean(1)), 1 - alpha))


# CelebA's partition does not depend on the seed (DirichletPartitioner(seed=42) in its task.py), so its
# five runs share the clients' data and chance_band's independent runs do not hold. Measured
# 2026-11-06: shuffle one score's clients the same way in every seed, 95% quantile of |mean rho|
# pooled over every pair of scores at round 10. IID CelebA gives the usual range back (0.211, 0.52);
# non-IID CelebA needs a wider one. Since F35 ADULT's partition does not depend on the seed either
# (PARTITION_SEED = 42); measured the same way 2026-11-25, 10 000 shuffles per pair, both partitions widen.
SHARED_BAND = {("celeba", "noniid", 20): 0.254, ("celeba", "noniid", 4): 0.76,
               ("adult", "iid", 20): 0.283, ("adult", "iid", 4): 0.68,
               ("adult", "noniid", 20): 0.368, ("adult", "noniid", 4): 0.84}


def band_for(ds, part, K):
    """The chance range of a setting: chance_band(K), or the measured one where the seeds share data."""
    return SHARED_BAND.get((ds, part, K), chance_band(K))


def own_rhos(t, fam, K, m, notion):
    """B's boxed cell from a with_combo table: per run, Spearman between the gap score of m and the
    client's base score for m itself."""
    sfx = "shapley" if fam == "gtg" else "contribution"
    r = t[(t.num_clients == K) & (t["round"] == ROUND)]
    rhos = [rho_of(run[score_col(fam, m, notion)], run[f"{fam}_{OWN[m]}_{sfx}"]) for _, run in r.groupby("seed")]
    return [v for v in rhos if v is not None]


def round_rhos(t, fam, K, m, notion):
    """D's cell: per run, Spearman between a client's gap score at round 2 and at round ROUND."""
    col, rhos = score_col(fam, m, notion), []
    for _, run in t[t.num_clients == K].groupby("seed"):
        s = run.set_index(["round", "client_id"])[col]
        if (v := rho_of(s.loc[2], s.loc[ROUND].reindex(s.loc[2].index))) is not None:
            rhos.append(v)
    return rhos


def fig_forest(notion, parts=("iid", "noniid"), fams=("l1o", "gtg"), kind="base", width=None):
    """Over the chance band, for every dataset x partition and one fairness notion: B's boxed cells
    (kind "base", B_forest_*) or D's cells, a gap score at round 2 against round 10 (kind "rounds",
    D_forest_*). A cell that fewer seeds define says so in data/direction_b/<prefix>_<notion>.csv,
    not on the figure. `width` draws a narrow variant for half a page (file name ending in _narrow)."""
    base = kind == "base"
    prefix = {"base": "B_forest", "rounds": "D_forest"}[kind]
    rhos = {"base": own_rhos, "rounds": round_rhos}[kind]
    # K = 4 and K = 20 are two scenarios, not a comparison: a panel each; one
    # colour, as DP and EO are separate figures anyway
    facets = [(ds, part, K) for ds in ("adult", "celeba") for part in parts for K in (4, 20)]
    st = dict(marker="o", color="0.15", mfc="0.15")
    rows = [(m, fam) for m in GAP_METRICS for fam in fams]  # top to bottom
    cells = []
    fig, axes = plt.subplots(1, len(facets), figsize=(width or 1.2 * len(facets) + 0.96, 0.9 + 0.145 * len(rows)),
                             sharey=True, layout="constrained")
    for ax, (ds, part, K) in zip(axes, facets):
        tabs = {fam: (with_combo if base else table)(ds, part, fam) for fam in fams}
        b = chance_band(K)
        ax.axvspan(-b, b, color="0.9", lw=0, zorder=0)
        for y, (m, fam) in enumerate(rows):
            v = rhos(tabs[fam], fam, K, m, notion)
            if not v:
                continue
            mu, sd = np.mean(v), np.std(v)
            cells.append(dict(dataset=ds, partition=part, notion=notion, family=fam, K=K, metric=m, seeds=len(v),
                              mean=mu, sd=sd, band=chance_band(K, len(v)), beyond=abs(mu) > chance_band(K, len(v)) + 1e-9))
            ax.errorbar(mu, y, xerr=sd, fmt=st["marker"], color=st["color"], mfc=st["mfc"],
                        ms=3.8, mew=0.9, elinewidth=0.8, capsize=0, zorder=3)
        if len(fams) > 1:
            for k in range(1, len(GAP_METRICS)):  # metric blocks
                ax.axhline(k * len(fams) - 0.5, color="0.6", lw=0.6)
        ax.axvline(0, color="0.5", lw=0.7, zorder=1)
        ax.set_xlim(-1.05, 1.05)
        where = "" if len(parts) == 1 else f" {PART[part]}"
        if width:
            ax.set_xticks([-1, 0, 1], ["-1", "0", "+1"], fontsize=6.5)
            ax.set_title(f"{NAME[ds]}{where}\nK = {K}", fontsize=7)
        else:
            ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["-1", "-.5", "0", "+.5", "+1"], fontsize=7)
            ax.set_title(f"{NAME[ds]}{where}, K = {K}", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    if len(fams) > 1:
        axes[0].set_yticks(range(len(rows)), [f"{m}, {FAMILY[fam]}" for m, fam in rows], fontsize=6.5)
    else:
        axes[0].set_yticks(range(len(rows)), [m for m, _ in rows], fontsize=6.5)
    if width:
        fig.supxlabel("Spearman's ρ, mean ± sd over the seeds;\ngrey: reached by chance", fontsize=7)
    else:
        for ax in axes:
            ax.set_xlabel("Spearman's ρ over a run's clients", fontsize=7)
        # the band's meaning as a legend at reading size, in plain words
        handles = [plt.Line2D([], [], marker=st["marker"], color=st["color"], mfc=st["mfc"], ms=3.8, mew=0.9, lw=0.8,
                              label="mean ± sd over 5 seeds"),
                   plt.matplotlib.patches.Patch(color="0.9", label="within chance (95% of random rankings)")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    who = ("" if len(fams) > 1 else f", {FAMILY[fams[0]]}") + ("" if len(parts) > 1 else f", {PART[parts[0]]}")
    title = (f"{NOTION[notion]}{who}: fairness score vs client score" if base
             else f"{NOTION[notion]} fairness score{who}: round 2 vs round {ROUND}")
    fig.suptitle(title, fontsize=7.5 if width else 8, x=0.01, ha="left")
    tag = ("" if len(parts) == 2 else f"_{parts[0]}") + ("" if len(fams) == 2 else f"_{fams[0]}") + ("_narrow" if width else "")
    fig.savefig(os.path.join(OUT, f"{prefix}_{notion}{tag}.png"), dpi=200)
    plt.close(fig)
    if not tag:
        pd.DataFrame(cells).to_csv(os.path.join(DATA, f"{prefix}_{notion}.csv"), index=False)


def fig_clients(ds, part, K, fam, shares, metrics=GAP_METRICS):
    """The clients of all five runs: gap score (DP row, EO row) against the accuracy score, shaded by
    the client's share of women; the titles give the per-run Spearman, mean +- sd over the seeds."""
    import matplotlib.colors as mcolors
    t = with_combo(ds, part, fam)
    t = t[(t.num_clients == K) & (t["round"] == ROUND)].sort_values(["seed", "client_id"])
    x = f"{fam}_acc_{'shapley' if fam == 'gtg' else 'contribution'}"
    cells = [(n, m) for n in NOTIONS for m in metrics]
    rho = [[v for _, run in t.groupby("seed") if (v := rho_of(run[score_col(fam, m, n)], run[x])) is not None]
           for n, m in cells]
    sh = shares[(shares.dataset == ds) & (shares.partition == part) & (shares.num_clients == K)]
    assert sh.matches_checkpoints.all(), f"{ds} {part} K={K}: a partition is not rebuilt"
    share = sh.set_index(["seed", "client_id"]).share_a.reindex(pd.MultiIndex.from_frame(t[["seed", "client_id"]])).to_numpy()
    cmap = mcolors.LinearSegmentedColormap.from_list("women", ["#fbe3d3", WOMEN, "#5a2600"])
    norm = mcolors.Normalize(share.min(), share.max())
    fig = plt.figure(figsize=(1.75 * len(metrics) + 0.16, 3.6), layout="constrained")
    subs = fig.subfigures(len(NOTIONS), 1)
    axes = np.array([sf.subplots(1, len(metrics), sharex=True) for sf in subs])
    for ax, (n, m), r in zip(axes.flat, cells, rho):
        ax.axhline(0, color="0.75", lw=0.6, zorder=0)
        ax.axvline(0, color="0.75", lw=0.6, zorder=0)
        ax.scatter(t[x] * 1e3, t[score_col(fam, m, n)] * 1e3, c=share, cmap=cmap, norm=norm, s=12,
                   edgecolors="0.2", linewidths=0.4, alpha=0.9, zorder=2)
        ax.set_title(f"{TT[m]}:  ρ = {short(np.mean(r))} ± {np.std(r):.2f}".replace("0.", "."), fontsize=7)
        ax.tick_params(labelsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # each row's message, read off the signs of its rho
    for i, (sf, n) in enumerate(zip(subs, NOTIONS)):
        axes[i, 0].set_ylabel(f"{NOTION[n]} client fairness\nscore (×10⁻³)", fontsize=7.5)
        mean = {m: np.mean(r) for (n2, m), r in zip(cells, rho) if n2 == n}
        say = lambda ms: " and ".join([", ".join(ms[:-1]), ms[-1]] if len(ms) > 1 else ms)
        higher, lower = [TT[m] for m in metrics if mean[m] > 0], [TT[m] for m in metrics if mean[m] < 0]
        msg = ", ".join(([f"higher {say(higher)}"] if higher else []) + ([f"lower {say(lower)}"] if lower else []))
        sf.suptitle(f"{NOTION[n]}: clients that raise the accuracy have {msg} fairness scores", fontsize=7,
                    fontweight="bold", x=0.01, ha="left")
    fig.supxlabel(f"the client's accuracy score ({FAMILY[fam]}, ×10⁻³)", fontsize=7.5)
    handles = [plt.Line2D([], [], ls="", label="share of women:")]
    handles += [plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=cmap(norm(v)), mec="0.2", mew=0.5, label=f"{v:.0%}")
                for v in np.round(np.linspace(share.min(), share.max(), 3), 2)]
    fig.legend(handles=handles, loc="outside upper right", ncol=4, fontsize=8.5, frameon=False, handletextpad=0.2,
               columnspacing=1.0, markerscale=1.3)
    fig.suptitle(f"{NAME[ds]} {PART[part]}, K = {K}, {FAMILY[fam]}: all five runs", fontsize=8.5,
                 x=0.01, ha="left")
    tag = "" if tuple(metrics) == GAP_METRICS else "_" + "-".join(metrics)
    fig.savefig(os.path.join(OUT, f"P_{ds}_{part}_K{K}_{fam}{tag}.png"), dpi=200)
    plt.close(fig)


def own_counts():
    """Per setting: the share of runs whose best client by its own base score is also the best, or the
    last, by the gap score, and the share of clients that help the metric (base > 0) but widen its
    gap (gap score < 0). Chance: 1/K per run for best or last."""
    rows = []
    for ds in ("adult", "celeba"):
        for part in ("iid", "noniid"):
            for fam in ("l1o", "gtg"):
                sfx = "shapley" if fam == "gtg" else "contribution"
                t = with_combo(ds, part, fam)
                for K in (4, 20):
                    r = t[(t.num_clients == K) & (t["round"] == ROUND)]
                    for notion in NOTIONS:
                        for m in GAP_METRICS:
                            gap, base = score_col(fam, m, notion), f"{fam}_{OWN[m]}_{sfx}"
                            ok = r[r[gap].notna() & r[base].notna()]
                            runs = [run for _, run in ok.groupby("seed") if len(run) >= 3]
                            best = [run[base].idxmax() for run in runs]
                            rows.append(dict(dataset=ds, partition=part, notion=notion, family=fam, K=K, metric=m,
                                             runs=len(runs),
                                             top1_same=sum(run[gap].idxmax() == b for run, b in zip(runs, best)),
                                             top1_last=sum(run[gap].idxmin() == b for run, b in zip(runs, best)),
                                             help_widen=float(((ok[base] > 0) & (ok[gap] < 0)).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "own_counts.csv"), index=False)


def size_share(shares):
    """G's third covariate: per non-IID dataset and K, the seed-mean Spearman between a client's
    training size and its share of women (the share of positives moves with the latter)."""
    s = shares[(shares.partition == "noniid") & shares.matches_checkpoints]
    rows = []
    for (ds, K), g in s.groupby(["dataset", "num_clients"]):
        r = [v for _, x in g.groupby("seed") if (v := rho_of(x.n_train, x.share_a)) is not None]
        rows.append(dict(dataset=ds, K=K, seeds=len(r), rho_size_share_a=np.mean(r), band=chance_band(K, len(r))))
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "size_share.csv"), index=False)


# --- Print figures: drawn at their printed width (IEEE column 3.5 in, page
# 7.16 in) with 6-8 pt text, the message and every legend on the figure, a colour scale on heatmaps
# (overrides the 2026-10-07 no-colour-bar rule for these), mean and sd on one line, named as in the
# paper: a client's fairness score for a metric against its client score for the metric itself.
FULL = {"acc": "accuracy", "loss": "loss", "rel": "reliability", "res": "resilience"}
TT = {m: rf"$\mathtt{{{m}}}$" for m in FULL}  # the paper's symbols for the metrics
PRINT = {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False}


def rho_cmap():
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.92")
    return cmap


def short(v):
    """+0.46 -> +.46, the cell text of the print heatmaps"""
    return f"{v:+.2f}".replace("0.", ".")


def cell(v, vals):
    """A print heatmap cell (Figs. 2 and 5): the mean of the runs' rhos, below it their sd to one
    decimal; a dash where no run defines it."""
    return "–" if np.isnan(v) else f"{short(v)}\n±" + f"{np.std(vals):.1f}".replace("0.", ".")


def rho_colorbar(fig, im, axes, label="Spearman's ρ (mean over the seeds)"):
    cb = fig.colorbar(im, ax=axes, shrink=0.9, aspect=18, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["−1", "−.5", "0", "+.5", "+1"])
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7.5, length=2)
    cb.outline.set_visible(False)


def fig_w_groups(K=20):
    """Fig. 1, grouped by partition like Figs. 2 and 4: IID left, NIID right,
    a row per dataset, a panel per metric, one set of labels. The fairness scores g of the global models
    (Eqs. 1-2), mean +- sd over the seeds: DP a circle, EO a diamond, EO's two label halves N and P
    smaller diamonds beside it. The colour says for which group the metric is higher, by the sign of the
    mean difference; EO is grey when its halves favour different groups. Each dataset and metric has its
    own scale, shared by its IID and NIID panels."""
    side = lambda d: HI_W if d.mean() > 0 else HI_M
    pts, low = {}, {}
    for ds in NAME:
        for part in PART:
            t = table(ds, part, "l1o")
            g = t[(t["round"] == ROUND) & (t.num_clients == K)].groupby("seed").first()
            for m in GAP_METRICS:
                diff = lambda f, h: g[f"global_l1o_gap_{m}_{f}_m_a{h}"] - g[f"global_l1o_gap_{m}_{f}_m_b{h}"]
                dp, n, p = diff("dp", ""), diff("eo", "_y0"), diff("eo", "_y1")
                eo = 1 - (n.abs() + p.abs()) / 2
                assert np.allclose(eo, g[f"global_l1o_gap_{m}_eo"], atol=1e-6), (ds, part, m)  # Eq. 2 as scored
                eo_colour = side(n) if side(n) == side(p) else MIXED
                pts[ds, part, m] = (("N", 1 - n.abs(), side(n), False), ("P", 1 - p.abs(), side(p), False),
                                    ("DP", 1 - dp.abs(), side(dp), True), ("EO", eo, eo_colour, True))
                low[ds, m] = min([low.get((ds, m), 1.0)] + [v.mean() - v.std(ddof=0) for _, v, _, _ in pts[ds, part, m]])
    with plt.rc_context(PRINT):
        fig = plt.figure(figsize=(7.16, 2.45), layout="constrained")
        for sub, part in zip(fig.subfigures(1, 2, wspace=0.03), PART):
            draw_groups(sub, part, pts, low, first=part == "iid")
        handles = [plt.Line2D([], [], marker="s", ls="", color=c, ms=5, label=t) for c, t in
                   ((HI_W, "higher for women"), (HI_M, "higher for men"), (MIXED, "EO's halves differ"))]
        # two label sets apart: the colours on the left, the hollow shapes (the colour fills them) on the right
        handles.append(plt.Line2D([], [], ls="", label=" " * 12))
        handles += [plt.Line2D([], [], marker=SHAPE[n], ls="", mfc="none", mec="0.15", mew=0.9,
                               ms=4.2 if n == "DP" else 3.8, label=n) for n in ("DP", "EO")]
        fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False, fontsize=9, handletextpad=0.2,
                   columnspacing=1.5, markerscale=1.4)
        fig.savefig(os.path.join(OUT, f"W_groups_K{K}.png"), dpi=300)
        plt.close(fig)


MIXED = "0.55"  # fig_w_groups: EO's halves favour different groups
# fig_w_groups: a light orange and a dark blue, apart in hue and in lightness;
# DP a circle, EO a diamond as in Fig. 4, its halves N and P smaller diamonds
HI_W, HI_M = "#F28E2B", "#1F3F8F"
SHAPE = {"DP": "o", "EO": "D", "N": "D", "P": "D"}


def draw_groups(sub, part, pts, low, first):
    """One partition's half of fig_w_groups, drawn into a subfigure; the row labels only on the first."""
    X = {"DP": 0, "N": 0.8, "EO": 1.05, "P": 1.3}  # the halves close to their EO
    axes = sub.subplots(len(NAME), len(GAP_METRICS), sharex=True)
    sub.suptitle(PART[part], fontsize=9, fontweight="bold")
    for i, ds in enumerate(NAME):
        for j, m in enumerate(GAP_METRICS):
            ax = axes[i, j]
            for x, v, c, big in pts[ds, part, m]:
                ax.errorbar(X[x], v.mean(), yerr=v.std(ddof=0), fmt=SHAPE[x], color=c, capsize=0,
                            ms=(4.2 if x == "DP" else 3.8) if big else 2.4, elinewidth=1.5 if big else 0.6)
            ticks = plt.MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(low[ds, m], 1)
            ax.set_yticks(ticks, [f"{v:.3g}".replace("0.", ".") for v in ticks])
            ax.set_ylim(ticks[0], 1 + 0.04 * (1 - ticks[0]))  # 1 = equal treatment; room for a point's top
            ax.tick_params(axis="x", which="both", length=2)
        if first:
            axes[i, 0].set_ylabel(NAME[ds], fontsize=9, fontweight="bold")
    for j, m in enumerate(GAP_METRICS):
        axes[0, j].set_title(m, pad=3, fontweight="bold", fontsize=8.5, family="monospace")
        # two label levels: N and P on top, DP and EO below them
        axes[-1, j].set_xticks([X["N"], X["P"]], ["N", "P"], minor=True, fontsize=5.5)
        axes[-1, j].set_xticks([X["DP"], X["EO"]], ["DP", "EO"], fontsize=7)
        axes[-1, j].tick_params(axis="x", which="minor", pad=1.5, length=2)
        axes[-1, j].tick_params(axis="x", which="major", pad=8, length=0)
        axes[-1, j].set_xlim(-0.4, 1.55)


def draw_slope(ax, pairs, K):
    """A seed-averaged slopechart from one (left score, right score) pair per run: within
    each run the clients are ordered by the left score, the client at each rank is followed to its
    rank by the right score, that rank is averaged over the runs and the right side ranks the averages
    from 1 to K. A run with an undefined score is left out. Returns the mean landing ranks and the
    per-run Spearman."""
    landed, rho = [], []
    for left, right in pairs:
        left, right = np.asarray(left, float), np.asarray(right, float)
        if np.isnan(left).any() or np.isnan(right).any():
            continue
        landed.append(rankdata(-right, method="average")[np.argsort(-left, kind="stable")])
        rho.append(spearmanr(left, right).correlation)
    mean_landed = np.mean(landed, axis=0)
    right = rankdata(mean_landed, method="average")
    cmap = plt.get_cmap("coolwarm")
    for r in np.argsort(np.abs(right - np.arange(1, K + 1)), kind="stable"):  # big movers drawn last
        ax.plot([0, 1], [r + 1, right[r]], color=cmap(0.5 + 0.5 * (right[r] - (r + 1)) / (K - 1)), lw=1.1,
                marker="o", ms=2.2)
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(K + 0.6, 0.4)
    ax.set_yticks([1, 5, 10, 15, 20] if K == 20 else list(range(1, K + 1)))
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    return mean_landed, rho


# the slopecharts of the paper: six pairs of two fairness scores of the same
# clients under the same notion, in the setting RQ2 focuses on (ADULT non-IID, LOO, K = 20); DP rel - DP res
# replaced EO loss - EO res, bottom row first (fig_w_slope_candidates has the rest)
FAIR_SLOPES = [("adult", ("dp", "loss"), ("dp", "res")), ("adult", ("dp", "acc"), ("dp", "rel")),
               ("adult", ("eo", "rel"), ("eo", "res")), ("adult", ("dp", "rel"), ("dp", "res")),
               ("adult", ("eo", "acc"), ("eo", "loss")), ("adult", ("dp", "acc"), ("dp", "loss"))]


def fig_w_fair_slopes(panels=FAIR_SLOPES, part="noniid", K=20, fam="l1o"):
    """Slopecharts between two fairness scores of the same clients (draw_slope), one panel per
    (dataset, left score, right score); the panel title gives rho, mean +- sd over the seeds."""
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(1, 6, figsize=(7.16, 1.9), layout="constrained", squeeze=False)
        for ax, (ds, a, b) in zip(axes.flat, panels):
            t = table(ds, part, fam)
            runs = t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed")
            _, rho = draw_slope(ax, [(run[score_col(fam, a[1], a[0])], run[score_col(fam, b[1], b[0])]) for _, run in runs], K)
            ax.set_xticks([0, 1], [f"{NOTION[n]}\n{TT[m]}" for n, m in (a, b)], fontsize=6.5)
            ax.set_title(f"ρ = {short(np.mean(rho))}\n± {np.std(rho):.2f}".replace("0.", "."), fontsize=6.5)
        for ax in axes[:, 0]:
            ax.set_ylabel("rank (1 = highest score)")
        fig.savefig(os.path.join(OUT, f"W_fair_slopes_{part}_{fam}_K{K}.png"), dpi=300)
        plt.close(fig)


def fig_w_comp(cov="share_a", shares=None):
    """G at print size, one panel per notion: Spearman over a run's clients between the client's
    share of women (or of positives) in its training data and its fairness score, mean over the seeds
    whose rebuilt partition matches the checkpoints."""
    sh = shares[shares.partition == "noniid"]
    cols = [(ds, K, fam) for ds in ("adult", "celeba") for K in (4, 20) for fam in ("l1o", "gtg")]
    what = {"share_a": "share of women", "share_pos": "share of positives"}[cov]
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.75), layout="constrained")
        for ax, notion in zip(axes, NOTIONS):
            rho = [[[] for _ in cols] for _ in GAP_METRICS]
            for c, (ds, K, fam) in enumerate(cols):
                t = table(ds, "noniid", fam)
                ok = sh[(sh.dataset == ds) & (sh.num_clients == K) & sh.matches_checkpoints]
                for seed, s in ok.groupby("seed"):
                    run = t[(t.num_clients == K) & (t.seed == seed) & (t["round"] == ROUND)].set_index("client_id")
                    for a, m in enumerate(GAP_METRICS):
                        score = run[score_col(fam, m, notion)]
                        if (v := rho_of(s.set_index("client_id")[cov].reindex(score.index), score)) is not None:
                            rho[a][c].append(v)
            mean = np.array([[np.mean(v) if v else np.nan for v in row] for row in rho])
            im = ax.imshow(mean, cmap=rho_cmap(), vmin=-1, vmax=1, aspect="auto")
            for (a, c), v in np.ndenumerate(mean):
                if not np.isnan(v):
                    ax.text(c, a, short(v), ha="center", va="center", fontsize=6.2,
                            color="white" if abs(v) > 0.6 else "black")
            ax.set_xticks(range(len(cols)), [f"K={K}\n{FAMILY[fam]}" for _, K, fam in cols], fontsize=6)
            ax.set_yticks(range(len(GAP_METRICS)), [TT[m] for m in GAP_METRICS])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.axvline(3.5, color="black", lw=1.2)
            for x, ds in ((1.5, "adult"), (5.5, "celeba")):
                ax.text(x, -0.75, NAME[ds], ha="center", va="bottom", fontsize=7, fontweight="bold")
            ax.set_ylabel(f"{NOTION[notion]} client fairness score")
        rho_colorbar(fig, im, axes, label=f"ρ(client's {what},\nits client fairness score)")
        fig.suptitle(f"Non-IID: does a client with a larger {what} have a higher (red) or lower (blue) client "
                     "fairness score? Mean over the seeds", fontsize=7.5, x=0.01, ha="left")
        fig.savefig(os.path.join(OUT, f"W_comp_{cov}.png"), dpi=300)
        plt.close(fig)


SETTINGS = [(ds, part) for part in ("iid", "noniid") for ds in ("adult", "celeba")]  # grouped by partition


def draw_heat(ax, t, fam, K, band, fs):
    """One panel of fig_w_heat from one table: Spearman over a run's clients between two client
    fairness scores, mean +- sd over the seeds; DP below the diagonal, EO above it, cells within the
    chance range grey."""
    k = len(GAP_METRICS)
    vals = [[[] for _ in GAP_METRICS] for _ in GAP_METRICS]
    for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed"):
        for a in range(k):
            for b in range(k):
                if a != b and (v := rho_of(run[score_col(fam, GAP_METRICS[a], "dp" if a > b else "eo")],
                                           run[score_col(fam, GAP_METRICS[b], "dp" if a > b else "eo")])) is not None:
                    vals[a][b].append(v)
    mean = np.array([[np.mean(v) if v else np.nan for v in row] for row in vals])
    im = ax.imshow(np.where(np.abs(mean) <= band + 1e-9, np.nan, mean), cmap=rho_cmap(), vmin=-1, vmax=1,
                   aspect="equal")
    for a in range(k):
        ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), 1, 1, color="white", zorder=2))
    # the diagonal splits the notions; the top-left cell names the two sides
    ax.plot([-0.5, k - 0.5], [-0.5, k - 0.5], color="0.72", lw=0.6, zorder=4)
    ax.text(0.22, -0.22, "EO", ha="center", va="center", fontsize=fs - 0.5, fontweight="bold", zorder=4)
    ax.text(-0.22, 0.22, "DP", ha="center", va="center", fontsize=fs - 0.5, fontweight="bold", zorder=4)
    for (a, b), v in np.ndenumerate(mean):
        if a != b:
            ax.text(b, a, cell(v, vals[a][b]), ha="center", va="center", fontsize=fs, linespacing=1.0,
                    color="white" if abs(v) > max(0.6, band) else "black", zorder=3)  # grey cells: black
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig_w_heat(K, left=1.0, depth=0):
    """Fig. 2: Spearman over a run's clients between two client fairness
    scores, mean +- sd over the seeds, a row per estimator and a panel per setting; DP below the
    diagonal, EO above it. Cells within the chance range are grey."""
    k = len(GAP_METRICS)
    names = [TT[m] for m in GAP_METRICS]
    with plt.rc_context(PRINT):
        fig = plt.figure(figsize=(7.16, 3.6), layout="constrained")
        subs = fig.subfigures(1, 3, width_ratios=[left, 1, 0.22], wspace=0.01)
        parts = list(dict.fromkeys(part for _, part in SETTINGS))
        halves = {part: sub.subplots(2, 2) for part, sub in zip(parts, subs)}
        for part, sub in zip(parts, subs):
            sub.suptitle(PART[part], fontsize=9.5, fontweight="bold")
        col = {s: [ds for ds, p in SETTINGS if p == s[1]].index(s[0]) for s in SETTINGS}
        axes = np.array([[halves[p][i, col[(ds, p)]] for ds, p in SETTINGS] for i in range(2)])
        for i, fam in enumerate(FAMILY):
            for j, (ds, part) in enumerate(SETTINGS):
                ax = axes[i, j]
                im = draw_heat(ax, table(ds, part, fam), fam, K, band_for(ds, part, K), fs=7.5)
                ax.set_xticks(range(k), names if i == 1 else [""] * k)
                ax.set_yticks(range(k), names if j == 0 else [""] * k, rotation=90, va="center")
                ax.tick_params(length=0, labelsize=8.5)
                if i == 0:
                    ax.set_title(NAME[ds], fontsize=8.5, fontweight="bold")
            axes[i, 0].set_ylabel(FAMILY[fam], fontsize=9, fontweight="bold")
        cax = subs[2].add_axes([0.02, 0.12, 0.2, 0.76])
        cb = fig.colorbar(im, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
        cb.ax.set_yticklabels(["−1", "−.5", "0", "+.5", "+1"])
        cb.set_label("Spearman's ρ", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5, length=2)
        cb.outline.set_visible(False)
        fig.canvas.draw()
        wl, wr = axes[0, 0].get_window_extent().width, axes[0, 2].get_window_extent().width
        if abs(wl / wr - 1) > 0.005 and depth < 8:
            plt.close(fig)
            return fig_w_heat(K, left * wr / wl, depth + 1)
        fig.savefig(os.path.join(OUT, f"W_heat_K{K}.png"), dpi=300)
        plt.close(fig)


def fig_w_forest_metric(K):
    """Fig. 4: a client fairness score against the client trustworthiness
    score of its own metric (own_rhos), mean +- sd over the seeds; a panel per metric, a row per
    estimator, the settings along x with DP and EO side by side."""
    style = {"dp": dict(fmt="o", mfc="0.15", dx=-0.15), "eo": dict(fmt="D", mfc="white", dx=0.15)}
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(2, len(GAP_METRICS), figsize=(7.16, 3.4), sharex=True, sharey=True, layout="constrained")
        for i, fam in enumerate(FAMILY):
            for x, (ds, part) in enumerate(SETTINGS):
                t = with_combo(ds, part, fam)
                for j, m in enumerate(GAP_METRICS):
                    for notion, st in style.items():
                        if v := own_rhos(t, fam, K, m, notion):
                            axes[i, j].errorbar(x + st["dx"], np.mean(v), yerr=np.std(v), fmt=st["fmt"], ms=3.6,
                                                mfc=st["mfc"], mec="0.15", color="0.15", elinewidth=0.9, capsize=0, zorder=3)
            for j, m in enumerate(GAP_METRICS):
                ax = axes[i, j]
                for x, (ds, part) in enumerate(SETTINGS):  # each setting's own chance range
                    b = band_for(ds, part, K)
                    ax.fill_between([x - 0.5, x + 0.5], -b, b, color="0.9", lw=0, zorder=0)
                ax.axhline(0, color="0.5", lw=0.7, zorder=1)
                ax.axvline(1.5, color="0.8", lw=0.6, ls=":", zorder=1)  # IID | NIID
                if i == 0:
                    ax.set_title(m, fontsize=8.5, fontweight="bold", family="monospace")
            axes[i, 0].set_ylabel(FAMILY[fam], fontsize=9, fontweight="bold")
        axes[0, 0].set_ylim(-1.1, 1.1)
        axes[0, 0].set_yticks([-1, -0.5, 0, 0.5, 1], ["−1", "−.5", "0", "+.5", "+1"])
        # two label levels as in Fig. 1: the dataset on top, the partition below it
        axes[1, 0].set_xticks(range(len(SETTINGS)), [NAME[ds] for ds, _ in SETTINGS], minor=True)
        parts = list(dict.fromkeys(part for _, part in SETTINGS))
        axes[1, 0].set_xticks([np.mean([x for x, (_, q) in enumerate(SETTINGS) if q == part]) for part in parts],
                              [PART[part] for part in parts])
        axes[1, 0].set_xlim(-0.5, len(SETTINGS) - 0.5)
        for ax in axes[1]:
            ax.tick_params(axis="x", which="minor", labelsize=6.5, pad=1.5, length=2)
            ax.tick_params(axis="x", which="major", labelsize=7.5, pad=10, length=0)
        for ax in axes[0]:
            ax.tick_params(axis="x", which="minor", length=2)
            ax.tick_params(axis="x", which="major", length=0)
        handles = [plt.Line2D([], [], marker=st["fmt"], ls="", ms=3.6, mfc=st["mfc"], mec="0.15", label=NOTION[n])
                   for n, st in style.items()]
        handles.append(plt.matplotlib.patches.Patch(color="0.9", label="within chance"))
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, handletextpad=0.4, fontsize=9,
                   markerscale=1.4, handlelength=1.8, handleheight=1.2, columnspacing=1.5)
        fig.savefig(os.path.join(OUT, f"W_forest_K{K}.png"), dpi=300)
        plt.close(fig)


def fig_w_slope_candidates(ds="adult", part="noniid", K=20, fam="l1o"):
    """Candidates for Fig. 3, not in the paper: every pair
    of two client fairness scores under DP, under EO, and DP against EO for the same metric."""
    pairs = [((n, a), (n, b)) for n in NOTIONS for a, b in itertools.combinations(GAP_METRICS, 2)]
    pairs += [(("dp", m), ("eo", m)) for m in GAP_METRICS]
    t = table(ds, part, fam)
    runs = [run for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed")]
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(4, 4, figsize=(7.16, 8.6), layout="constrained")
        for ax, (a, b) in zip(axes.flat, pairs):
            _, rho = draw_slope(ax, [(run[score_col(fam, a[1], a[0])], run[score_col(fam, b[1], b[0])]) for run in runs], K)
            ax.set_xticks([0, 1], [f"{NOTION[n]} {TT[m]}" for n, m in (a, b)], fontsize=6)
            ax.set_title(f"ρ = {short(np.mean(rho))} ± {np.std(rho):.2f}".replace("0.", "."), fontsize=7)
        fig.suptitle(f"Candidates: {NAME[ds]}, {PART[part]}, {FAMILY[fam]}, K = {K}, averaged over the seeds; "
                     "first six: DP pairs, next six: EO pairs, last four: DP against EO", fontsize=7.5, x=0.01, ha="left")
        fig.savefig(os.path.join(OUT, f"W_slope_candidates_{ds}_{part}_{fam}_K{K}.png"), dpi=200)
        plt.close(fig)


def dims():
    """Not in the paper: one client fairness score measured two ways. Per run,
    Spearman between a metric's DP and EO score (same estimator) and between its LOO and GTG score
    (same notion); mean +- sd over the seeds, every setting and K, into data/direction_b/dims.csv."""
    keys = ["num_clients", "seed", "round", "client_id"]
    rows = []
    for ds, part in SETTINGS:
        t = table(ds, part, "l1o").merge(table(ds, part, "gtg"), on=keys, suffixes=("", "_gtg"))
        assert len(t) == len(table(ds, part, "l1o")), f"{ds} {part}: LOO and GTG rows do not pair up"
        for K in (20, 4):
            runs = [run for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed")]
            for m in GAP_METRICS:
                pairs = {f"{FAMILY[f]}: DP-EO": (score_col(f, m, "dp"), score_col(f, m, "eo")) for f in FAMILY}
                pairs |= {f"{NOTION[n]}: LOO-GTG": (score_col("l1o", m, n), score_col("gtg", m, n)) for n in NOTIONS}
                for pair, (x, y) in pairs.items():
                    r = [v for run in runs if (v := rho_of(run[x], run[y])) is not None]
                    rows.append(dict(K=K, dataset=ds, partition=part, pair=pair, metric=m, mean=np.mean(r),
                                     sd=np.std(r), seeds=len(r), band=band_for(ds, part, K)))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(DATA, "dims.csv"), index=False, float_format="%.4f")
    d["cell"] = [f"{short(v)}±{s:.2f}".replace("0.", ".") + ("*" if abs(v) > b else " ") + ("" if n == 5 else f"({n})")
                 for v, s, b, n in zip(d["mean"], d.sd, d.band, d.seeds)]
    d["setting"] = d.dataset.map(NAME) + " " + d.partition.map(PART)
    for K in (20, 4):
        print(f"\nK = {K}; *: beyond the chance range; (n): seeds where defined")
        print(d[d.K == K].pivot(index=["pair", "metric"], columns="setting", values="cell").to_string())


CROSS_LABEL = {"acc": TT["acc"], "loss": TT["loss"], "rob": TT["rel"], "adv": TT["res"],
               "fair": r"$\mathtt{fairDP}$", "fair_eo": r"$\mathtt{fairEO}$"}


def cross_runs(ds, part, fam, K):
    t = with_combo(ds, part, fam)
    return [run for _, run in t[(t.num_clients == K) & (t["round"] == ROUND)].groupby("seed")]


def draw_cross(ax, runs, fam, notion, band, fs):
    """One heatmap of fig_w_cross: every client fairness score (rows) against every client
    trustworthiness score and the label-based fairness score (columns), mean +- sd over the seeds;
    cells within the chance range grey, each fairness score's own metric boxed."""
    sfx = "shapley" if fam == "gtg" else "contribution"
    bases = BASES[notion]
    vals = [[[] for _ in bases] for _ in GAP_METRICS]
    for run in runs:
        for a, m in enumerate(GAP_METRICS):
            for b, base in enumerate(bases):
                if (v := rho_of(run[score_col(fam, m, notion)], run[f"{fam}_{base}_{sfx}"])) is not None:
                    vals[a][b].append(v)
    mean = np.array([[np.mean(v) if v else np.nan for v in row] for row in vals])
    im = ax.imshow(np.where(np.abs(mean) <= band + 1e-9, np.nan, mean), cmap=rho_cmap(), vmin=-1, vmax=1,
                   aspect="equal")
    for (a, b), v in np.ndenumerate(mean):
        ax.text(b, a, cell(v, vals[a][b]), ha="center", va="center", fontsize=fs, linespacing=1.0,
                color="white" if abs(v) > max(0.6, band) else "black", zorder=3)  # grey cells: black
    for a, m in enumerate(GAP_METRICS):  # each fairness score's own metric
        b = bases.index(OWN[m])
        ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec="black", lw=1.2, zorder=4))
    ax.set_xticks(range(len(bases)), [CROSS_LABEL[c] for c in bases])
    ax.set_yticks(range(len(GAP_METRICS)), [TT[m] for m in GAP_METRICS], rotation=90, va="center")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(len(bases) - 1.5, color="white", lw=3, zorder=5)  # the label-based fairness column apart
    return im


def cross_group_labels(ax, bases, fs, y=-0.13):
    ax.text(1.5, y, "trustworthiness\nscore", transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=fs, fontweight="bold")
    ax.text(len(bases) - 1, y, "label-based\nfairness", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=fs, fontweight="bold")


def top_colorbar(fig, im, cax=None, ax=None):
    """The rho colour scale of the Fig. 5 family: horizontal, above the heatmaps."""
    kw = dict(cax=cax) if cax is not None else dict(ax=ax, location="top", shrink=0.7, aspect=30, pad=0.02)
    cb = fig.colorbar(im, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1], **kw)
    cb.ax.set_xticklabels(["−1", "−.5", "0", "+.5", "+1"])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Spearman's ρ", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5, length=2)
    cb.outline.set_visible(False)


def fig_w_cross_all(K):
    """Appendix: fig_w_cross for every setting at K clients, laid out as
    Fig. 2: IID | NIID, each with ADULT and CelebA; a row per estimator and notion."""
    rows = [(fam, notion) for fam in FAMILY for notion in NOTIONS]
    with plt.rc_context(PRINT):
        fig = plt.figure(figsize=(7.16, 6.6), layout="constrained")
        top, body = fig.subfigures(2, 1, height_ratios=[0.1, 1], hspace=0.0)
        subs = body.subfigures(1, 2, width_ratios=[1.07, 1], wspace=0.01)
        parts = list(dict.fromkeys(part for _, part in SETTINGS))
        for part, sub in zip(parts, subs):
            sub.suptitle(PART[part], fontsize=9.5, fontweight="bold")
            axes = sub.subplots(len(rows), 2)
            for j, ds in enumerate(NAME):
                for i, (fam, notion) in enumerate(rows):
                    ax = axes[i, j]
                    im = draw_cross(ax, cross_runs(ds, part, fam, K), fam, notion, band_for(ds, part, K), fs=5.6)
                    ax.tick_params(labelsize=5.8, pad=1.5)
                    if i == 0:
                        ax.set_title(NAME[ds], fontsize=8.5, fontweight="bold")
                    if j == 0 and part == parts[0]:
                        ax.set_ylabel(f"{FAMILY[fam]} {NOTION[notion]}", fontsize=8.5, fontweight="bold")
        top_colorbar(fig, im, cax=top.add_axes([0.3, 0.08, 0.4, 0.22]))
        fig.savefig(os.path.join(OUT, f"W_cross_all_K{K}.png"), dpi=300)
        plt.close(fig)


def fig_w_cross(ds="adult", part="noniid", fam="l1o", K=20):
    """Appendix, in the style of Fig. 2: every client fairness score (rows)
    against every client trustworthiness score (columns), DP and EO side by side with one label set,
    mean +- sd over the seeds; cells within the chance range grey; boxed: each fairness score's own
    metric (the points of Fig. 4). The last column is the label-based fairness score of [1]."""
    band = band_for(ds, part, K)
    runs = cross_runs(ds, part, fam, K)
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.9), layout="constrained")  # one column: DP above EO
        for ax, notion in zip(axes, NOTIONS):
            im = draw_cross(ax, runs, fam, notion, band, fs=7.5)
            ax.tick_params(labelsize=8.5)
            ax.set_title(NOTION[notion], fontsize=9, fontweight="bold")
            cross_group_labels(ax, BASES[notion], fs=7.5)
            ax.set_ylabel("client fairness score", fontsize=8.5, fontweight="bold")
        top_colorbar(fig, im, cax=None, ax=axes)
        fig.savefig(os.path.join(OUT, f"W_cross_{ds}_{part}_{fam}_K{K}.png"), dpi=300)
        plt.close(fig)


def wice(shares):
    """The figures the paper shows."""
    for K in (20, 4):
        fig_w_groups(K)
        fig_w_heat(K)
        fig_w_forest_metric(K)
    fig_w_fair_slopes()
    fig_w_slope_candidates()  # for selecting Fig. 3, not in the paper
    dims()  # likewise: DP against EO and LOO against GTG for the same score
    fig_w_cross()
    for K in (20, 4):
        fig_w_cross_all(K)
    fig_w_comp("share_a", shares)
    fig_w_comp("share_pos", shares)
    fig_clients("adult", "noniid", 20, "l1o", shares, metrics=("acc", "loss", "res"))


if __name__ == "__main__":
    import sys
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:] == ["wice"]:  # python direction_b/figs.py wice: only the paper's figures
        wice(pd.read_csv(os.path.join(DATA, "client_shares.csv")))
        sys.exit()
    shares = pd.read_csv(os.path.join(DATA, "client_shares.csv"))
    for ds in ("adult", "celeba"):
        fig_a(ds)
        for notion in NOTIONS:
            for part in ("iid", "noniid"):
                fig_h(ds, part, notion)
                fig_b(ds, part, notion)
                for K in (4, 20):
                    fig_s(ds, part, notion, K)
            fig_d(ds, notion)
            fig_e(ds, notion)
            fig_g(ds, shares, notion)
    for notion in NOTIONS:
        fig_forest(notion)
        fig_forest(notion, kind="rounds")
        for fam in ("l1o", "gtg"):
            fig_forest(notion, fams=(fam,), kind="rounds")
            fig_forest(notion, fams=(fam,), kind="rounds", width=3.5)
    fig_clients("adult", "noniid", 20, "l1o", shares)
    # the selections the paper shows
    for ds in ("adult", "celeba"):
        for notion in NOTIONS:
            fig_g(ds, shares, notion, covs=("share_a",))
            fig_g(ds, shares, notion, covs=("share_pos",))
    for notion in NOTIONS:
        fig_forest(notion, parts=("iid",))
        for fam in ("l1o", "gtg"):
            fig_forest(notion, parts=("noniid",), fams=(fam,))
        fig_b("adult", "noniid", notion, fams=("l1o",), Ks=(20,))
    fig_s("adult", "noniid", "eo", 4, cols=[("l1o", "acc"), ("l1o", "loss"), ("gtg", "loss")])
    fig_clients("adult", "noniid", 20, "l1o", shares, metrics=("acc", "loss", "res"))
    fig_s("adult", "noniid", "eo", 20, cols=[("l1o", "acc"), ("l1o", "loss"), ("gtg", "loss")])
    own_counts()
    size_share(shares)
    print("figures ->", OUT)
