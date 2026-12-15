"""gap_metrics.py - direction B: group-gap utilities for LOO / GTG client scoring.

    u = 1 - |M(A) - M(B)|                                              (dp, eop)
    u = 1 - (|M(A|y=1) - M(B|y=1)| + |M(A|y=0) - M(B|y=0)|) / 2           (eo)

M is one of the paper's base metrics, or ppr, the positive prediction rate its
demographic parity compares, computed separately on the two sensitive groups
(A: s == 1, B: s == 0). The filter decides which test samples count:
    dp  - every sample of the group; with ppr, the paper's demographic parity
    eop - only samples whose TRUE label is positive (y == 1), as in Hardt et al.'s
          equal opportunity; with ppr, the TPR gap
    eo  - the gap on the true positives and the gap on the true negatives, averaged, as the
          paper's equalized odds averages its TPR and FPR gaps (fairness_metric.py); with
          ppr or acc, the paper's equalized odds (acc on y == 0 is 1 - FPR)

Method names are {l1o,gtg}_gap_{metric}_{filter}. The filter comes last on
purpose: cont_evals negates contributions and switches GTG to minimisation for
any name ending in "_loss", and gap utilities are higher-is-better.

Pure numpy; TensorFlow is only touched lazily, to slice CelebA's tensors.
"""
import re

import numpy as np

METRICS = ("acc", "loss", "rel", "res", "ppr")  # priv is parked until reviewer feedback; it needs a per-group MIA AUC
FILTERS = ("dp", "eop", "eo")
_NAME = re.compile(r"^(?:l1o|gtg)_gap_(%s)_(%s)$" % ("|".join(METRICS), "|".join(FILTERS)))


def gap_methods():
    return [f"{sc}_gap_{m}_{f}" for sc in ("l1o", "gtg") for m in METRICS for f in FILTERS]


def parse(method):
    """(metric, filter) for a gap method name, None for every other method."""
    m = _NAME.match(method)
    return (m.group(1), m.group(2)) if m else None


def strata(s, y, filt):
    """[(rows of group A (s == 1), rows of group B (s == 0))] for each label stratum the filter
    compares: all samples for dp, y == 1 for eop, y == 1 then y == 0 for eo."""
    s = np.asarray(s).ravel().astype(int)
    if filt == "dp":
        keeps = [np.ones(s.shape, dtype=bool)]
    else:
        pos = np.asarray(y).ravel() >= 0.5
        keeps = [pos] if filt == "eop" else [pos, ~pos]
    return [(np.flatnonzero(k & (s == 1)), np.flatnonzero(k & (s == 0))) for k in keeps]


def part_names(filt):
    """Column suffixes of a model's group values, in the order parts() returns them."""
    return ("m_a_y1", "m_b_y1", "m_a_y0", "m_b_y0") if filt == "eo" else ("m_a", "m_b")


def gap_utility(parts):
    """u from a model's group values, (A, B) per stratum: 1 minus the mean of the strata's gaps.
    A stratum with an undefined gap (res: a group with no correct sample) is left out, so eo falls
    back on the other label's gap; NaN only when no stratum is defined."""
    gaps = [abs(parts[i] - parts[i + 1]) for i in range(0, len(parts), 2)]
    gaps = [g for g in gaps if not np.isnan(g)]
    return 1.0 - float(np.mean(gaps)) if gaps else float("nan")


def _take(x, idx):
    if isinstance(x, np.ndarray):
        return x[idx]
    import tensorflow as tf  # CelebA hands over tf tensors
    return tf.gather(x, idx)


def make_gap_value(metric_fn, x, y, s, filt):
    """model -> the filter's gap utility u, with metric_fn(model, x_group, y_group) -> float.

    The returned function also has .parts(model) -> the group values, M(A) and M(B) per stratum
    (.names: their column suffixes): a gap alone can't say whether groups got equal because one
    improved or because the other got worse. Groups are sliced once here, not once per coalition.
    An empty group gives NaN, never a number: a silent 0 or 1 would read as a real measurement
    in LOO/GTG.
    """
    groups = [g for pair in strata(s, y, filt) for g in pair]
    if any(len(g) == 0 for g in groups):
        parts = lambda model: (float("nan"),) * len(groups)
    else:
        sliced = [(_take(x, g), _take(y, g)) for g in groups]
        parts = lambda model: tuple(float(metric_fn(model, xg, yg)) for xg, yg in sliced)  # A then B

    def gap_value(model):
        return gap_utility(parts(model))

    gap_value.parts, gap_value.names = parts, part_names(filt)
    return gap_value
