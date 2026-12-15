import os
import importlib
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
# NOTE: imdb's process_text and adult's load_data are imported LAZILY inside
# their dataset branches — top-level imports break hosts that only deploy a
# subset of the app dirs (e.g. the celeba eval box has no imdb/ or adult/).





def aggregate_models(models):
    """Aggregates a list of models using FedAvg."""
    avg_weights = [np.mean([model[i] for model in models], axis=0) for i in range(len(models[0]))]
    return avg_weights

def get_num_round(model_filename):
    """Extracts the round number from a client model filename."""
    parts = model_filename.split("_")
    return int(parts[-1].split(".")[0])


def load_model(model_path):
    """Loads a single Keras model from a file."""
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    else:
        print(f"Model file not found: {model_path}")
        return None

def load_client_models(model_dir, num_clients, round_num):
    """Loads all client models from the given directory."""
    client_models = {}
    for client_id in range(num_clients):
        model_filename = f"client_{client_id}_round_{round_num}.keras"
        model_files = [f for f in os.listdir(model_dir) if f == model_filename]
        if not model_files:
            print(f"No model found for Client {client_id}")
            continue
        latest_model_file = sorted(model_files, key=get_num_round)[-1]
        model_path = os.path.join(model_dir, latest_model_file)
        model = load_model(model_path)
        if model:
            client_models[client_id] = model
            print(f"Loaded model for Client {client_id}: {latest_model_file}")
    return client_models

# One-hot layout (cat_slices / n_cat) for the ADULT feature matrix. Needed by the
# tabular noise model, identical for every caller of a given app, and expensive to
# obtain (load_data re-fetches from OpenML and re-fits the encoder). LOO/GTG call
# the metric once per coalition, so cache it per app module.
_ADULT_META_CACHE = {}


def _adult_meta(dataset_name: str) -> dict:
    """OHE column layout for `dataset_name`, taken from THAT dataset's own app.

    Must match the app whose test set the caller passed in: the IID and non-IID
    ADULT apps produce different 80/20 splits (~20% row overlap), so pulling the
    layout - and previously the data itself - from adult/ while scoring
    adultnoniid measured reliability on a different test set than every other
    metric in the same row.
    """
    if dataset_name not in _ADULT_META_CACHE:
        # from code/ the app is <name>.<name>.task; inside the Flower app (ST/DY in-loop
        # scoring, fix F37) its folder is on sys.path and the package is <name>.task
        app = "adultnoniid" if dataset_name == "adultnoniid" else "adult"
        try:
            _ld = importlib.import_module(f"{app}.{app}.task").load_data
        except ModuleNotFoundError:
            _ld = importlib.import_module(f"{app}.task").load_data
        # load_data reseeds numpy's global RNG; keep that from leaking into the noise draws
        # of the evaluation that happens to trigger this first load.
        state = np.random.get_state()
        *_, meta = _ld(partition_id=0, num_partitions=1, sigma=None, return_meta=True)
        np.random.set_state(state)
        _ADULT_META_CACHE[dataset_name] = meta
    return _ADULT_META_CACHE[dataset_name]


def calculate_robustness_score(model, x_test, dataset_name, y_test = None,  sigma=0.1, L=100, per_sample=None):
    """Calculate robustness score with memory-efficient processing.

    Returns NaN on failure, never 0.0: a 0.0 is a legitimate metric value, so
    returning it on error made a failed evaluation indistinguishable from a
    genuinely non-robust model. In LOO that turned into
    `contribution = global - 0.0 = global`, i.e. the failing client scored as the
    round's largest positive contributor. NaN propagates visibly instead.

    L can be overridden for every dataset by FLR_NOISE_SAMPLES (robustness.py --noise_samples).
    per_sample: image datasets only, see calculate_image_robustness.
    """
    L = int(os.environ.get("FLR_NOISE_SAMPLES", L))
    try:
        if dataset_name in ("imdb", "imdbnoniid"):
            return calculate_text_robustness(model, x_test, L)
        elif dataset_name in ("cifar", "cifarnoniid", "celeba", "celebanoniid"):
            return calculate_image_robustness(model, x_test, sigma, L, per_sample=per_sample)
        elif dataset_name in ("adult", "adultnoniid"):
            sigma = 0.1
            # Score the test set the CALLER passed in (so --eval_subset is honoured
            # and non-IID stays non-IID); only the OHE layout comes from the app.
            return calculate_tabular_robustness(
                model=model, data=x_test, sigma=sigma, L=L,
                meta=_adult_meta(dataset_name),
            )
        else:
            print(f"Unsupported dataset: {dataset_name}")
            return float("nan")
    except Exception as e:
        print(f"Error in calculate_robustness_score: {str(e)}")
        return float("nan")



def calculate_image_robustness(model, x_test, sigma=0.1, L=100, batch_size=8192, chunk_size=10, per_sample=None):
    """GPU-optimised certified robustness.

    per_sample: a list to append each sample's mismatch count over the L draws to (an int array
    of length N), for direction B's eop and eo cells to reuse these draws (cont_evals._RelShare). It
    sums the same per-slice counts the score does, so the score and the noise stream are unchanged.

    Changes vs. the earlier version (which targeted 18-core CPU):
      - batch_size 512 → 4096. RTX 4090 has 24 GB and our CNN is small;
        8× fewer Python roundtrips per coalition is the biggest single win.
      - model.predict() → model(x, training=False) wrapped in @tf.function
        with reduce_retracing. Skips Keras's per-call wrapper overhead and
        re-uses the cached graph across coalitions (weights change is fine
        — weights aren't part of the trace key).
      - chunk_size kept at 10 (the (10, 5000, 64, 64, 3) tensor is ~2.5 GB;
        bigger chunks hit OOM on 24 GB GPUs with current intermediate usage).
    """
    x_test = tf.convert_to_tensor(x_test, dtype=tf.float32)
    N = int(x_test.shape[0])

    # JIT-compiled forward pass. tf.function caches one graph for our fixed
    # input shape (batch_size, 64, 64, 3); subsequent calls hit the cache.
    # `model` is captured by reference, so set_weights() between coalitions
    # picks up the new weights without re-tracing.
    @tf.function(reduce_retracing=True)
    def _fwd_argmax(x):
        return tf.cast(tf.argmax(model(x, training=False), axis=1), tf.int32)

    def _batched_argmax(x):
        n = int(x.shape[0])
        outs = []
        for i in range(0, n, batch_size):
            outs.append(_fwd_argmax(x[i:i + batch_size]))
        return tf.concat(outs, axis=0)

    clean_preds = _batched_argmax(x_test)

    total_mismatches = 0
    total_count = 0
    counts = None if per_sample is None else tf.zeros([N], tf.int32)
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        current_L = end - start

        # ONE draw of the whole chunk, unchanged in shape and count, so the noise stream is
        # exactly what it was. What changed is that the chunk is no longer materialised as a
        # single clipped tensor: at L_chunk = 10, N = 5000 that was ~2.5 GB for the noise plus
        # ~2.5 GB for the sum plus two more for clip_by_value's internal maximum/minimum, i.e.
        # a ~10 GB peak that OOMs a 12 GB card. Feeding the L slices through one at a time keeps
        # the same ops on the same elements (7.3 GB peak measured) and makes the GPU path fit.
        noise = tf.random.normal(shape=(current_L, *x_test.shape),
                                 mean=0.0, stddev=sigma, dtype=tf.float32)
        for l in range(current_L):
            noisy_l = tf.clip_by_value(x_test + noise[l], 0.0, 1.0)
            preds_l = _batched_argmax(noisy_l)
            miss = tf.cast(preds_l != clean_preds, tf.int32)
            # integer count: summing per slice gives the same total as one sum over the chunk
            total_mismatches += int(tf.reduce_sum(miss).numpy())
            if counts is not None:
                counts += miss
            del noisy_l, preds_l, miss
        total_count += current_L * N

        del noise

    if per_sample is not None:
        per_sample.append(counts.numpy())
    return 1.0 - total_mismatches / total_count



def calculate_tabular_robustness(
    model,
    data,
    sigma: float,
    L: int,
    meta: dict,
    delta: float = 1e-5,
):
    """
    Reliability under a mixed noise model:
      - one-hot columns: randomized response, p_keep calibrated from sigma
      - numeric columns: Gaussian noise N(0, sigma^2), clipped at 3*sigma

    The forward pass goes through fast_infer's cached `tf.function` in ONE batch, the way
    the image path already does it. Rows are independent, so batching is invisible to the
    result; the noise draws below are untouched. The old 512-row eager loop cost 107.7 ms
    per draw against 9.6 ms here (measured, N = 6550), i.e. L = 100 on one group went from
    11.3 s to 1.5 s.
    """
    import tensorflow as tf
    import numpy as np
    from fast_infer import get_infer

    data = np.asarray(data, dtype=np.float32)
    N, D = data.shape

    cat_slices = meta["cat_slices"]
    n_cat = meta["n_cat"]
    infer = get_infer(model)

    # clean predictions
    data_tf = tf.convert_to_tensor(data, dtype=tf.float32)
    preds_clean = tf.round(infer(data_tf))
    preds_clean = tf.reshape(preds_clean, [-1])

    mismatch_total = 0.0

    for _ in range(L):
        X_noisy = data.copy()

        # 1) randomized response on the one-hot blocks
        for sl in cat_slices:
            block = X_noisy[:, sl]
            X_noisy[:, sl] = random_response_one_hot_block(block, sigma=sigma, delta=delta)

        # 2) Gaussian noise on the numeric columns, if any
        if n_cat < D:
            num_part = X_noisy[:, n_cat:]
            noise = np.random.normal(loc=0.0, scale=sigma, size=num_part.shape).astype(np.float32)
            noise = np.clip(noise, -3.0 * sigma, 3.0 * sigma)
            num_part += noise
            X_noisy[:, n_cat:] = num_part

        # 3) model evaluation, one batch through the cached graph
        X_noisy_tf = tf.convert_to_tensor(X_noisy, dtype=tf.float32)
        preds_noisy = tf.reshape(tf.round(infer(X_noisy_tf)), [-1])

        mismatches = tf.reduce_sum(tf.cast(preds_noisy != preds_clean, tf.float32))
        mismatch_total += float(mismatches.numpy())

    robustness = 1.0 - mismatch_total / (L * float(N))
    return robustness




def calculate_text_robustness(model, texts, L=100, batch_size=256, noise_level=0.1):
    try:
        #L=20
        # 1. Get clean predictions
        from imdb.imdb.task import process_text
        clean_embeddings = process_text(texts)
        predictions_clean = tf.argmax(model.predict(clean_embeddings, batch_size=batch_size, verbose=0), axis=1)

        # 2. Repeat embeddings L times
        clean_embeddings_tiled = tf.repeat(clean_embeddings, repeats=L, axis=0)

        # 3. Add noise to each replicated embedding
        noisy_embeddings = add_noise(clean_embeddings_tiled, noise_level=noise_level)

        # 4. Predict on noisy embeddings
        predictions_noisy = tf.argmax(model.predict(noisy_embeddings, batch_size=batch_size, verbose=0), axis=1)

        # 5. Reshape predictions to (num_texts, L)
        predictions_noisy = tf.reshape(predictions_noisy, (len(texts), L))
        predictions_clean = tf.reshape(predictions_clean, (-1, 1))

        # 6. Compare clean vs noisy
        mismatches = tf.reduce_sum(tf.cast(predictions_noisy != predictions_clean, tf.int32))
        robustness_score = 1.0 - mismatches / (len(texts) * L)

        return robustness_score

    except Exception as e:
        print(f"Error in robustness calculation: {str(e)}")
        import traceback
        traceback.print_exc()
        return float("nan")   # never 0.0 - see calculate_robustness_score docstring


def add_noise(text, noise_level=0.1):
    noise = tf.random.normal(shape=tf.shape(text), mean=0.0, stddev=noise_level, dtype=tf.float32)
    noisy_embeddings = text + noise
    return noisy_embeddings

def random_response_one_hot_block(block: np.ndarray, sigma: float, delta: float = 1e-5) -> np.ndarray:
    """
    block: (N, d) one-hot matrix for a single categorical feature.
    sigma: Gaussian standard deviation from which p_keep is derived.
    """
    n, d = block.shape
    p_keep = calculate_p_keep(sigma=sigma, d=d, delta=delta)

    # original category indices
    y = block.argmax(axis=1)  # shape: (n,)

    # decide which rows to flip
    u = np.random.rand(n)
    flip_mask = u > p_keep   # True = flip, False = marad

    out = block.copy()

    if flip_mask.any():
        # category -> index
        # (assumes block is a valid one-hot, so y lies in 0..d-1)
        y_flip = y[flip_mask]

        # draw a different category (d-1 options)
        r = np.random.randint(0, d - 1, size=y_flip.shape[0])
        r += (r >= y_flip).astype(int)  # ha az eredetivel esne egybe, tolunk rajta 1-et

        # zero the row, then set the new hot index
        block_flipped = np.zeros_like(block[flip_mask], dtype=np.float32)
        block_flipped[np.arange(len(r)), r] = 1.0

        out[flip_mask] = block_flipped

    return out.astype(np.float32)

def calculate_p_keep(sigma: float, d: int, delta: float = 1e-5) -> float:
    """
    Retention probability p_keep for k-ary randomized response, calibrated so the
    mechanism matches the (eps, delta)-DP guarantee of a Gaussian mechanism with
    the given sigma. p = e^eps / (e^eps + d - 1) with
    eps = 2*sqrt(ln(1.25/delta)) / sigma  (Dwork & Roth, 2014, Appendix A).
    
    Args:
        sigma: The Gaussian noise scale (standard deviation).
        d: The number of categories (dimension) for the specific feature.
        delta: The privacy delta parameter (default 10^-5).
        
    Returns:
        float: The probability of keeping the true category (p).
    """
    # Calculate the numerator term: exp( (2 * sqrt(ln(1.25/delta))) / sigma )
    numerator_exponent = (2 * np.sqrt(np.log(1.25 / delta))) / sigma
    term = np.exp(numerator_exponent)
    
    # Calculate p based on the image formula: term / (term + d - 1)
    p = term / (term + d - 1)
    return p