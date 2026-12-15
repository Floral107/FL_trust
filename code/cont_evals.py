import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import gc
import hashlib
import numpy as np
import tensorflow as tf

from robustness_metric import load_client_models, calculate_robustness_score, aggregate_models
from attack_metric import calculate_pgd_score, calculate_cw_score
from fairness_metric import calculate_fairness_score, _get_predicted_labels
from weighted_utils import fedavg_aggregate, recover_fedavg_coeffs
from gap_metrics import parse as parse_gap_method, make_gap_value, strata, part_names, gap_utility, _take
def _process_text(x):
    # Lazy import: hosts that only deploy *noniid app dirs have no imdb/ package.
    from imdb.imdb.task import process_text
    return process_text(x)
from gtg_shap import GTGShapley, shapley_values


from privacy_metric import (
    mia_protocol,
    mia_privacy_score_for_coalition,
    MIAConfig,
    MIASplits,
    prepare_mia_inputs,
)


def _build_privacy_value(method, x_test_priv, y_test, dataset, round_num, mia_seed, mia_splits, mia_config, reference_model=None):
    """Returns a privacy scoring callable, or None if method is not privacy-related.

    For GTG, pass reference_model so we can create a reusable ft_template
    (avoids clone_model overhead per coalition subset).
    """
    if method not in ("l1o_priv", "gtg_priv"):
        return None

    if mia_splits is None or mia_config is None:
        cfg, splits = mia_protocol(dataset, y_test, seed=mia_seed, round_num=round_num)
        mia_config = cfg if mia_config is None else mia_config
        mia_splits = splits if mia_splits is None else mia_splits

    prepared = prepare_mia_inputs(x_test_priv, y_test, mia_splits)

    # For GTG: create a single ft_template to reuse across all coalition evals.
    # Compile it once here so _finetune_on_cpu only resets optimizer state.
    ft_template = None
    if method == "gtg_priv" and reference_model is not None:
        units = reference_model.output_shape[-1] if len(reference_model.output_shape) >= 2 else 1
        if units == 1:
            ft_loss = tf.keras.losses.BinaryCrossentropy(from_logits=mia_config.use_logits)
        else:
            ft_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=mia_config.use_logits)
        with tf.device("/CPU:0"):
            ft_template = tf.keras.models.clone_model(reference_model)
            ft_template.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=mia_config.finetune_lr),
                loss=ft_loss,
                metrics=["accuracy"],
            )

    def _privacy_value(mdl) -> float:
        out = mia_privacy_score_for_coalition(
            mdl, x_test_priv, y_test,
            seed=mia_seed, round_num=round_num,
            splits=mia_splits, config=mia_config,
            prepared=prepared,
            ft_template=ft_template,
        )
        print(f"[MIA] round={round_num} privacy={out['privacy']:.4f} auc={out['mia_auc']:.4f} acc={out['mia_acc']:.4f}")
        return float(out["privacy"])

    return _privacy_value


def _accuracy_score(model, x_test, y_test, dataset):
    """Plain top-1 accuracy. Manual argmax/threshold avoids relying on
    `model.compile(..., metrics=['accuracy'])` which the clone_model paths
    in l1o_evals / gtg_evals don't reliably set up."""
    x_eval = _process_text(x_test) if "imdb" in dataset.lower() else x_test
    preds = model.predict(x_eval, verbose=0, batch_size=512)
    if preds.ndim >= 2 and preds.shape[-1] == 1:
        pred_labels = (preds.flatten() > 0.5).astype(np.int32)
    elif preds.ndim >= 2:
        pred_labels = np.argmax(preds, axis=-1)
    else:
        pred_labels = (preds > 0.5).astype(np.int32)
    y = y_test.numpy() if hasattr(y_test, "numpy") else np.asarray(y_test)
    return float(np.mean(pred_labels == y))


def _loss_score(model, x_test, y_test, dataset):
    """Per-sample mean cross-entropy. Uses BCE for adult (binary sigmoid head),
    SparseCategoricalCrossentropy elsewhere — matches the training-time loss.
    Computed manually so we don't depend on the model being recompiled with
    the right loss object after clone_model."""
    x_eval = _process_text(x_test) if "imdb" in dataset.lower() else x_test
    preds = model.predict(x_eval, verbose=0, batch_size=512)
    y = y_test.numpy() if hasattr(y_test, "numpy") else np.asarray(y_test)
    if "adult" in dataset.lower():
        loss_fn = tf.keras.losses.BinaryCrossentropy()
        y_in = y.astype(np.float32)
        p_in = preds.flatten() if (preds.ndim >= 2 and preds.shape[-1] == 1) else preds
        return float(loss_fn(y_in, p_in).numpy())
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    return float(loss_fn(y, preds).numpy())


def _gap_base_fn(metric, dataset):
    """Per-group base metric for a direction-B gap utility: f(model, x_group, y_group)."""
    if metric == "acc":
        return lambda model, x, y: _accuracy_score(model, x, y, dataset)
    if metric == "loss":
        # The paper's loss utility e^(-mean CE): in [0, 1] and higher-is-better. A gap
        # of raw CE is unbounded (1 - |dCE| can drop below 0), so it can't be used here.
        return lambda model, x, y: float(np.exp(-_loss_score(model, x, y, dataset)))
    if metric == "rel":
        return lambda model, x, y: float(calculate_robustness_score(model, x, dataset))
    if metric == "res":
        # PGD scores a group with no clean-correct sample as 0.0 (attack_metric). In a gap
        # that reads as a real, extreme value; the group's resilience is undefined -> NaN.
        return lambda model, x, y: (float("nan") if _accuracy_score(model, x, y, dataset) == 0.0
                                    else float(calculate_pgd_score(model, x, dataset, y)))
    if metric == "ppr":
        # Share predicted positive, labelled exactly as the paper's fairness metric labels them:
        # the dp gap is then its demographic parity score (fairness_score_demographic_parity).
        return lambda model, x, y: float(np.mean(_get_predicted_labels(model, x) == 1))
    raise ValueError(f"Unsupported gap metric: {metric}")


def _weights_key(model):
    h = hashlib.blake2b(digest_size=16)
    for w in model.get_weights():
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


class _RelShare:
    """CelebA gap_rel: the eop and eo cells reuse the noise draws of the dp cell.

    The dp cell records every model's per-sample mismatch counts over the L draws, keyed by a hash of
    the model's weights (all cells average a coalition the same way), in
    relshare/<dataset>_K<K>_<seed>_<family>_r<round>.npz; its own scores are unchanged. An eop or eo
    cell of the same round takes a model's group values from the counts of the samples its strata
    keep (eop: each group's true positives; eo: those, then the true negatives). A model the dp cell
    did not score (GTG truncates on the cell's own values), or a round without a dp file, gets fresh
    draws as before; relshare/used.tsv records how many models of each kind a round had.
    """

    def __init__(self, method, dataset, model_dir, num_clients, round_num, x, y, s):
        family, self.filt = method.split("_")[0], parse_gap_method(method)[1]
        seed = os.path.basename(os.path.normpath(model_dir))
        self.path = os.path.join("relshare", f"{dataset}_K{num_clients}_{seed}_{family}_r{round_num}.npz")
        self.method, self.dataset = method, dataset
        self.L = int(os.environ.get("FLR_NOISE_SAMPLES", 100))
        [(self.ia, self.ib)] = strata(s, y, "dp")
        self.rec, self.src, self.hit, self.fresh = {}, None, 0, 0
        filt, base = self.filt, _gap_base_fn("rel", dataset)
        if filt == "dp":
            self.xa, self.xb = _take(x, self.ia), _take(x, self.ib)
            parts = self._record
        else:
            self._fresh_parts = make_gap_value(base, x, y, s, filt).parts
            if os.path.exists(self.path):
                d = np.load(self.path)
                if int(d["L"]) == self.L and np.array_equal(d["ia"], self.ia) and np.array_equal(d["ib"], self.ib):
                    pos = []  # each stratum's rows of A and B, as positions within the dp cell's groups
                    for ea, eb in strata(s, y, filt):
                        pa, pb = np.searchsorted(self.ia, ea), np.searchsorted(self.ib, eb)
                        assert np.array_equal(self.ia[pa], ea) and np.array_equal(self.ib[pb], eb)
                        pos += [(0, pa), (1, pb)]
                    self.src = {k: tuple((a, b)[g][p] for g, p in pos)
                                for k, a, b in zip(d["keys"].tolist(), d["a"], d["b"])}
            parts = self._reuse
        if any(len(g) == 0 for pair in strata(s, y, filt) for g in pair):  # keep make_gap_value's NaN
            parts, self.filt = make_gap_value(base, x, y, s, filt).parts, "off"

        def value(model):
            return gap_utility(parts(model))
        value.parts, value.names = parts, part_names(filt)
        self.gap_value = value

    def _record(self, model):
        # the same calls, in the same order, as make_gap_value's parts: A then B
        ca, cb = [], []
        m_a = float(calculate_robustness_score(model, self.xa, self.dataset, per_sample=ca))
        m_b = float(calculate_robustness_score(model, self.xb, self.dataset, per_sample=cb))
        if ca and cb:
            self.rec[_weights_key(model)] = (ca[0], cb[0])
        return m_a, m_b

    def _reuse(self, model):
        c = self.src.get(_weights_key(model)) if self.src else None
        if c is None:
            self.fresh += 1
            return self._fresh_parts(model)
        self.hit += 1
        return tuple(1.0 - int(ci.sum()) / (self.L * len(ci)) for ci in c)

    def close(self):
        """After a scored round. dp: save its counts; eop, eo: record how many models reused them."""
        os.makedirs("relshare", exist_ok=True)
        if self.filt == "dp" and self.rec:
            keys = list(self.rec)
            tmp = self.path[:-4] + ".tmp.npz"
            np.savez(tmp, keys=np.array(keys), L=self.L, ia=self.ia, ib=self.ib,
                     a=np.stack([self.rec[k][0] for k in keys]).astype(np.uint16),
                     b=np.stack([self.rec[k][1] for k in keys]).astype(np.uint16))
            os.replace(tmp, self.path)
            print(f"[relshare] {self.method}: {len(keys)} models saved to {self.path}")
        elif self.filt in ("eop", "eo"):
            with open(os.path.join("relshare", "used.tsv"), "a") as f:
                f.write(f"{self.method}\t{os.path.basename(self.path)}\t{self.hit}\t{self.fresh}\n")
            print(f"[relshare] {self.method} {self.path}: {self.hit} models from the dp draws, {self.fresh} fresh")


def _compute_global_metric(method, global_model, x_test, y_test, dataset, fairness_wrapper, privacy_value):
    if method in ("l1o_rob", "gtg_rob"):
        return float(calculate_robustness_score(global_model, x_test, dataset))
    # adv / adv_pgd: kept together — l1o_adv / gtg_adv are backward-compat PGD aliases
    if method in ("l1o_adv", "gtg_adv", "l1o_adv_pgd", "gtg_adv_pgd"):
        return float(calculate_pgd_score(global_model, x_test, dataset, y_test))
    if method in ("l1o_adv_cw", "gtg_adv_cw"):
        return float(calculate_cw_score(global_model, x_test, dataset, y_test))
    if method in ("l1o_fair", "gtg_fair"):
        return float(fairness_wrapper(global_model, x_test, "dp"))
    if method in ("l1o_fair_eo", "gtg_fair_eo"):
        return float(fairness_wrapper(global_model, x_test, "eo"))
    if method in ("l1o_priv", "gtg_priv"):
        return float(privacy_value(global_model))
    if method in ("l1o_acc", "gtg_acc"):
        return _accuracy_score(global_model, x_test, y_test, dataset)
    if method in ("l1o_loss", "gtg_loss"):
        return _loss_score(global_model, x_test, y_test, dataset)
    return None


def _coalition_coeffs(model_dir, round_num, weights_list, global_model):
    """(coefficients, label) for averaging coalitions the way the server averaged the round.

    FedAvg weights clients by training-set size; the Dirichlet non-IID partitions are far
    from equal, so a plain mean scored every coalition against a model the server never
    built. The coefficients are recovered from the checkpoints themselves.
    Label "size": weighted. "equal": equal partitions, plain mean. "fallback": the
    checkpoints don't pin them down; plain mean, and LOO then also scores V(All) as that
    plain mean, so both sides of its difference share one aggregation.
    """
    prev_path = os.path.join(model_dir, f"global_model_round_{round_num - 1}.keras")
    if not os.path.exists(prev_path):
        print(f"[agg] round {round_num}: no previous global model, coalitions use a plain mean")
        return None, "fallback"
    prev = tf.keras.models.load_model(prev_path, compile=False)
    coeffs = recover_fedavg_coeffs(weights_list, global_model.get_weights(), prev.get_weights())
    del prev
    if coeffs is None:
        print(f"[agg] round {round_num}: FedAvg coefficients not recoverable from the checkpoints, coalitions use a plain mean")
        return None, "fallback"
    if np.ptp(coeffs) <= 1e-4:
        return None, "equal"
    return list(coeffs), "size"


def _average(weights, coeffs=None):
    """FedAvg over a coalition: size-weighted like the server when coeffs is given, else a plain mean."""
    return aggregate_models(weights) if coeffs is None else fedavg_aggregate(weights, coeffs)


def _model_with(template, weights):
    model = tf.keras.models.clone_model(template)
    model.set_weights(weights)
    return model


def _values(metric_fun, model, x_test, dataset, y_test):
    """Utility of one model as an array: [u], or [u, *group values] for a gap utility."""
    if hasattr(metric_fun, "parts"):
        parts = metric_fun.parts(model)
        return np.array([gap_utility(parts), *parts])
    return np.array([float(metric_fun(model, x_test, dataset, y_test))])


def evaluate_round(
    model_dir,
    num_clients,
    x_test,
    y_test,
    s_test,
    round_num,
    dataset,
    method,
    *,
    mia_splits: MIASplits | None = None,
    mia_config: MIAConfig | None = None,
    mia_seed: int = 42,
):
    """
    Returns:
        (global_metric, contributions_dict, info). info["coalition_avg"] says how coalitions
        were averaged ("size" / "equal" / "fallback", see _coalition_coeffs); for GTG,
        info["shapley"] is the coalition game's Shapley value (gtg_shap.shapley_values).
        Gap methods add the global model's group values, "global_<name>" for each of
        gap_metrics.part_names ("m_a", "m_b"; for eo per label), and each client's attribution of
        them ("shapley_<name>" or "contribution_<name>").
        (None, None, None) when the round can't be scored.

    Privacy (l1o_priv / gtg_priv):
      - coalition-model is cloned and fine-tuned on a fixed member split of TEST
      - combined features (loss, confidence, entropy, correctness) fed to RF attack classifier
      - privacy score is higher=better, in [0,1]
    """
    global_model_path = os.path.join(model_dir, f"global_model_round_{round_num}.keras")
    if not os.path.exists(global_model_path):
        print(f"Global model for round {round_num} not found: {global_model_path}")
        return None, None, None

    try:
        global_model = tf.keras.models.load_model(global_model_path)
    except Exception as e:
        print(f"Failed to load global model: {e}")
        return None, None, None

    client_models = load_client_models(model_dir, num_clients, round_num)
    if len(client_models) != num_clients:
        # LOO would otherwise score K-1 clients without a word
        raise FileNotFoundError(f"round {round_num}: {len(client_models)} of {num_clients} client checkpoints in {model_dir}")

    # Extract weights immediately, then free the Keras model objects.
    # For GTG/privacy we only need numpy weight arrays, not full models.
    client_weights = {cid: model.get_weights() for cid, model in client_models.items()}
    client_id_list = sorted(client_weights.keys())
    index_to_client_id = dict(enumerate(client_id_list))

    # Free client model graphs — weights are kept as numpy arrays
    del client_models
    gc.collect()

    # Embed imdb text ONCE per round. GTG/LOO call the metric on hundreds of
    # coalitions; without this each call re-ran USE over all 5000 test texts
    # (~5s/eval → ~50min/round). process_text is idempotent on already-embedded
    # (N,512) input, so every downstream metric/PGD call is now a no-op pass-through.
    if "imdb" in dataset.lower():
        x_test = _process_text(x_test)

    def fairness_wrapper(model, X, fairness_metric: str):
        return calculate_fairness_score(model, X, s_test, dataset, y_test=y_test, fairness_metric=fairness_metric)

    x_test_priv = _process_text(x_test) if "imdb" in dataset.lower() else x_test
    privacy_value = _build_privacy_value(method, x_test_priv, y_test, dataset, round_num, mia_seed, mia_splits, mia_config, reference_model=global_model)

    # Direction B: 1 - |M(A) - M(B)| over the two sensitive groups (gap_metrics.py).
    gap = parse_gap_method(method)
    gap_value = share = None
    if gap is not None:
        if s_test is None:
            raise ValueError(f"{method} needs a sensitive attribute, and {dataset} has none")
        if gap[0] == "rel" and dataset in ("celeba", "celebanoniid"):
            share = _RelShare(method, dataset, model_dir, num_clients, round_num, x_test, y_test, s_test)
            gap_value = share.gap_value
        else:
            gap_value = make_gap_value(_gap_base_fn(gap[0], dataset), x_test, y_test, s_test, gap[1])

    info = {}
    try:
        if gap_value is not None:
            global_parts = gap_value.parts(global_model)  # one evaluation gives the gap and the group values
            global_metric = gap_utility(global_parts)
            info.update({f"global_{n}": v for n, v in zip(gap_value.names, global_parts)})
        else:
            global_metric = _compute_global_metric(method, global_model, x_test, y_test, dataset, fairness_wrapper, privacy_value)
        if global_metric is None:
            print(f"Unsupported method: {method}")
            return None, None, None
    except Exception as e:
        print(f"Error computing global metric ({method}): {e}")
        return None, None, None

    try:
        coeff_list, info["coalition_avg"] = _coalition_coeffs(
            model_dir, round_num, [client_weights[c] for c in client_id_list], global_model)
        coeffs = None if coeff_list is None else dict(zip(client_id_list, coeff_list))
        metric_fun = _get_metric_fun(method, fairness_wrapper, privacy_value, gap_value)
        x_eval = x_test_priv if method in ("l1o_priv", "gtg_priv") else x_test
        if method.startswith("l1o_"):
            all_values = np.array([global_metric, *(global_parts if gap_value is not None else ())])
            if info["coalition_avg"] == "fallback":
                # The saved global isn't the plain mean these coalitions use: score V(All)
                # as that plain mean too, so both sides of the difference share one aggregation.
                all_values = _values(metric_fun, _model_with(global_model, _average(list(client_weights.values()))),
                                     x_eval, dataset, y_test)
            contribs, extras = l1o_evals(metric_fun, all_values, x_eval, y_test, dataset, client_weights, global_model, coeffs=coeffs)
        elif method.startswith("gtg_"):
            # loss is a lower-is-better metric: GTG-Shapley best-subset selection
            # must minimize (loss_flag=True), else it keeps the worst clients and
            # zeros the good ones. Env toggle FLR_GTG_LOSSFLAG=0 reproduces the
            # old (incorrect) behavior for A/B comparison.
            gtg_loss_flag = method.endswith("_loss") and os.environ.get("FLR_GTG_LOSSFLAG", "1") != "0"
            contribs, extras = gtg_evals(metric_fun, model_dir, num_clients, x_eval, y_test, round_num, dataset, client_weights, index_to_client_id, loss_flag=gtg_loss_flag, coeffs=coeffs)
        else:
            return None, None, None
        # CANONICAL SIGN CONVENTION: contribution values are higher=better for
        # EVERY metric. Loss utilities are evaluated raw (lower=better), so the
        # marginal contributions come out inverted — negate them HERE, the single
        # point the driver (robustness.py — the ONLY post-hoc driver; the stale
        # loss.py/accuracy.py with their own flips live in _archive/) routes
        # through. global_* stays raw CE. Sign logic must exist nowhere else
        # (no flips in merge/collect/plot scripts — that caused the 2026-06/07
        # double-flip mess); sanity_gate.py enforces the convention on data/combo.
        if method.endswith("_loss") and contribs is not None:
            contribs = {k: -v for k, v in contribs.items()}
            extras = {name: {k: -v for k, v in vals.items()} for name, vals in extras.items()}
        info.update(extras)
        if share is not None:
            share.close()
        return global_metric, contribs, info
    finally:
        del global_model
        gc.collect()
        tf.keras.backend.clear_session()
        gc.collect()


def _get_metric_fun(method: str, fairness_wrapper, privacy_value, gap_value=None):
    """
    Returns f(model, X, dataset, y_test) -> float
    compatible with l1o_evals / gtg_evals
    """
    # Gap utilities first: their group subsets are pre-sliced, and the suffix checks
    # below must never see them (gap_metrics.py explains the filter endings).
    if gap_value is not None:
        fun = lambda model, X, dataset, y_test: float(gap_value(model))
        # lets LOO/GTG attribute the group values from the same evaluations
        fun.parts, fun.names = gap_value.parts, gap_value.names
        return fun
    if method.endswith("_rob"):
        return lambda model, X, dataset, y_test: float(calculate_robustness_score(model, X, dataset))
    # CW is tested before the generic _adv suffix so *_adv_cw doesn't fall into the PGD branch.
    if method.endswith("_adv_cw"):
        return lambda model, X, dataset, y_test: float(calculate_cw_score(model, X, dataset, y_test))
    if method.endswith("_adv") or method.endswith("_adv_pgd"):
        return lambda model, X, dataset, y_test: float(calculate_pgd_score(model, X, dataset, y_test))
    if method.endswith("_fair_eo"):
        return lambda model, X, dataset, y_test: float(fairness_wrapper(model, X, "eo"))
    if method.endswith("_fair"):
        return lambda model, X, dataset, y_test: float(fairness_wrapper(model, X, "dp"))
    if method.endswith("_priv"):
        if privacy_value is None:
            raise ValueError("privacy_value is None for *_priv.")
        return lambda model, X, dataset, y_test: float(privacy_value(model))
    if method.endswith("_acc"):
        return lambda model, X, dataset, y_test: _accuracy_score(model, X, y_test, dataset)
    if method.endswith("_loss"):
        return lambda model, X, dataset, y_test: _loss_score(model, X, y_test, dataset)
    raise ValueError(f"Unsupported method: {method}")


def l1o_evals(metric_fun, all_values, x_test, y_test, dataset, client_weights, global_model, coeffs=None):
    """LOO: V(All) - V(All\i) per client id, with all_values = V(All) as _values returns it.

    coeffs: FedAvg coefficient per client id (see _coalition_coeffs), None for a plain mean.
    Returns (contributions, extras); for a gap utility extras also holds the same
    differences of each group value ("contribution_<name>", gap_metrics.part_names).
    """
    contributions, diffs = {}, {}

    # keep old compile behavior for safety (PGD / etc.)
    loss_fn_name = "binary_crossentropy" if "adult" in dataset.lower() else "sparse_categorical_crossentropy"

    # Clone-once: building a fresh model + compiling it is the dominant cost when
    # the per-coalition metric is cheap (fair / acc / loss). On CPU this saves
    # ~15-25% per round and scales with num_clients. We rebuild weights per
    # coalition instead of cloning the whole graph.
    temp_model = tf.keras.models.clone_model(global_model)
    temp_model.compile(optimizer="adam", loss=loss_fn_name)

    try:
        for client_id in client_weights.keys():
            others = [cid for cid in client_weights if cid != client_id]
            if not others:
                continue

            # No per-client try: a failing client fails the whole round.
            temp_model.set_weights(_average([client_weights[c] for c in others],
                                            [coeffs[c] for c in others] if coeffs else None))
            diffs[client_id] = all_values - _values(metric_fun, temp_model, x_test, dataset, y_test)  # V(All) - V(All\i)
            contributions[client_id] = float(diffs[client_id][0])
    finally:
        try:
            del temp_model
        except NameError:
            pass
        gc.collect()

    extras = {f"contribution_{n}": {c: float(d[1 + j]) for c, d in diffs.items()}
              for j, n in enumerate(getattr(metric_fun, "names", ()))}
    return contributions, extras


def gtg_evals(metric_fun, model_dir, num_clients, x_test, y_test, round_num,
              dataset, client_weights, index_to_client_id, loss_flag=False, coeffs=None):
    """(contributions, extras) per client id.

    contributions: GTG-Shapley with its truncation and best-subset step, as the paper ran it.
    extras["shapley"]: the Shapley value of the same coalition game without them,
    plus "shapley_<name>" for each group value of a gap utility (gap_metrics.part_names). Both passes share one cache, so no
    coalition is evaluated twice.
    coeffs: FedAvg coefficient per client id, None for a plain mean.
    """

    rounds_to_load = [r for r in {round_num - 1, round_num} if r >= 0]
    loaded_models = load_global_models(model_dir, rounds_to_load, dataset)

    prev_model = loaded_models.get(round_num - 1, loaded_models[round_num])
    eval_model = tf.keras.models.clone_model(loaded_models[round_num])

    cache = {}

    def game(subset):
        key = tuple(sorted(subset))
        if key not in cache:
            try:
                if key:
                    ids = [index_to_client_id[i] for i in key]
                    eval_model.set_weights(_average([client_weights[c] for c in ids],
                                                    [coeffs[c] for c in ids] if coeffs else None))
                cache[key] = _values(metric_fun, eval_model if key else prev_model, x_test, dataset, y_test)
            except Exception as e:
                # NaN, never 0.0. A 0.0 utility is indistinguishable from a real
                # measurement, and one poisoned coalition enters ~30 marginal
                # differences, silently reshaping EVERY player's Shapley value.
                # NaN propagates to the whole round instead, which is the truth.
                print(f"Error in subset {subset} utility ({dataset}): {e}")
                cache[key] = np.full(1 + len(getattr(metric_fun, "names", ())), np.nan)
        return cache[key]

    gtg = GTGShapley(num_players=num_clients, loss_flag=loss_flag)
    gtg.set_utility_function(lambda subset: float(game(subset)[0]))

    try:
        vals = gtg.compute(round_num=round_num)
        contributions = {index_to_client_id[i]: float(vals[i]) for i in range(gtg.num_players)}
        if os.environ.get("FLR_SHAPLEY", "1") == "0":  # skip the clean value where it is too costly
            return contributions, {}
        phi = shapley_values(game, gtg.num_players)
        names = ("shapley",) + tuple(f"shapley_{n}" for n in getattr(metric_fun, "names", ()))
        extras = {name: {index_to_client_id[i]: float(phi[i, col]) for i in range(gtg.num_players)}
                  for col, name in enumerate(names)}
        return contributions, extras

    finally:
        try:
            gtg.evaluated_subsets.clear()
            gtg.shapley_values.clear()
            gtg.shapley_values_best_subset.clear()
        except Exception:
            pass

        try:
            del eval_model
        except Exception:
            pass

        try:
            for m in loaded_models.values():
                del m
        except Exception:
            pass

        del loaded_models, gtg
        gc.collect()


def load_global_models(model_dir, rounds, dataset):
    loaded_models = {}
    loss_fn = "binary_crossentropy" if "adult" in dataset.lower() else "sparse_categorical_crossentropy"

    for r in rounds:
        model_path = os.path.join(model_dir, f"global_model_round_{r}.keras")
        if not os.path.exists(model_path):
            continue
        model = tf.keras.models.load_model(model_path, compile=False)
        model.compile(optimizer="adam", loss=loss_fn)
        loaded_models[r] = model

    if not loaded_models:
        raise ValueError(f"No global models found under {model_dir} for rounds={rounds}")

    return loaded_models