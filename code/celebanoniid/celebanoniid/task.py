"""celebanoniid: A Flower / TensorFlow app.

Non-IID variant of CelebA — partitions by the `Smiling` label via
Dirichlet(alpha=0.5). Same target, sensitive attribute, model, and
image pipeline as the IID `celeba` app.
"""

import os
#------------------------------------#
def _require_seed() -> int:
    """Read the mandatory `seed` env var.

    Bare `int(os.environ.get("seed"))` raised
    `TypeError: int() argument must be ... not 'NoneType'` at import time, inside
    a Flower/Ray worker, where the traceback is buried in worker logs. Say what
    is actually wrong instead.
    """
    raw = os.environ.get("seed")
    if raw is None:
        raise RuntimeError(
            "environment variable 'seed' is not set. Every task.py reads it at "
            "import time. Set it before launching: PowerShell `$env:seed = '42'`, "
            "bash `export seed=42`. run_experiments.ps1 / run_et_experiments.sh "
            "do this for you."
        )
    try:
        return int(raw)
    except ValueError as e:
        raise RuntimeError(f"environment variable 'seed' must be an integer, got {raw!r}") from e


SEED = _require_seed()
#------------------------------------#

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
# Cap per-process TF threading. Without this, every Ray ClientApp actor's
# TF grabs ALL cores for tiny CNN ops → oversubscription thrash → CPU pegged
# at 100% while the GPU starves (waiting for the CPU to feed batches).
# Capping to a few threads/actor leaves CPU headroom to keep the GPU fed and
# lets multiple sims share the box. Override via FLR_TF_INTRA / FLR_TF_INTER.
try:
    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("FLR_TF_INTRA", "4")))
    tf.config.threading.set_inter_op_parallelism_threads(int(os.environ.get("FLR_TF_INTER", "2")))
except Exception:
    pass
_gpus = tf.config.list_physical_devices("GPU")
for _gpu in _gpus:
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass
from sklearn.model_selection import train_test_split
tf.random.set_seed(SEED)

from pathlib import Path
BASE_DIR = Path(__file__).parent.parent
toml_file = BASE_DIR / "pyproject.toml"

path_to_save = os.path.join(BASE_DIR.parent, "420", "celebanoniid")

# Redirect HuggingFace datasets cache to a plain ASCII path inside the project.
# The default ~/.cache/huggingface path can be an accented username on Windows
# (e.g. Flóra → FLRA~1) which causes file-lock "Access is denied" errors when
# multiple Ray workers start in parallel and all try to download/verify the
# dataset simultaneously.
_HF_CACHE = str(BASE_DIR.parent / ".hf_cache")
os.makedirs(_HF_CACHE, exist_ok=True)
os.environ.setdefault("HF_HOME", _HF_CACHE)
os.environ.setdefault("HF_DATASETS_CACHE", str(Path(_HF_CACHE) / "datasets"))
# Trust the local cache: skip the huggingface.co repo_info ping (hardcoded
# 10s timeout) that fired on every fds.load_partition() and was killing
# Ray actors on slow links. On a fresh box without the cache, override by
# exporting HF_HUB_OFFLINE=0 (and HF_DATASETS_OFFLINE=0) before launch.
if os.environ.get("HF_HUB_OFFLINE") != "0":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
if os.environ.get("HF_DATASETS_OFFLINE") != "0":
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import keras
tf.keras.utils.set_random_seed(SEED)

import toml
from keras import layers, regularizers
from keras import Sequential
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner

import numpy as np
np.random.seed(SEED)

import random
random.seed(SEED)


IMG_SIZE = 64
TARGET_ATTR = "Smiling"
SENSITIVE_ATTR = "Male"
NUM_TRAIN_SAMPLES = 30000
NUM_TEST_SAMPLES = 5000

_DISK_CACHE_DIR = BASE_DIR.parent / ".partition_cache" / "celebanoniid"
_op_determinism_set = False


def set_seed(seed: int):
    global _op_determinism_set
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if not _op_determinism_set:
        tf.config.experimental.enable_op_determinism()
        _op_determinism_set = True


set_seed(SEED)


def load_model(weight_decay=5e-4):
    l2 = regularizers.l2(weight_decay)

    model = Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, (3, 3), padding='same', use_bias=False, kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        layers.Conv2D(64, (3, 3), padding='same', use_bias=False, kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(128, (3, 3), padding='same', use_bias=False, kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(128, use_bias=False, kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dense(2, activation='softmax', kernel_regularizer=l2),
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


_fds = {}  # (num_partitions, label_order) -> FederatedDataset
_num_clients_cache: int | None = None

# The order in which the Dirichlet draw takes the two classes (FIXES.md F31). flwr-datasets 0.6
# sorts them; earlier versions did not and drew smiling first here, and the June checkpoints in
# 420/ were trained that way. The order changes the clients' data, so a run names it in its run
# config (`label-order`).
LABEL_ORDERS = ("sorted", "reversed")
_DRAW_COL = "draw_label"


def _smiling_first(dd):
    """The splits shuffled as FederatedDataset shuffles them, after adding the label flipped as a
    column of its own, whose sorted classes start at smiling. The column goes in before the
    shuffle, so the 11 GB train split is not rewritten."""
    tr = dd["train"]
    dd["train"] = tr.add_column(_DRAW_COL, 1 - np.asarray(tr[TARGET_ATTR], dtype=np.int64))
    return dd.shuffle(seed=42)


def _federated_dataset(num_partitions: int, label_order: str):
    reverse = label_order == "reversed"
    return FederatedDataset(
        dataset="flwrlabs/celeba",
        shuffle=not reverse,  # _smiling_first shuffles, after adding its column
        preprocessor=_smiling_first if reverse else None,
        partitioners={"train": DirichletPartitioner(
            num_partitions=num_partitions,
            alpha=0.5,
            partition_by=_DRAW_COL if reverse else TARGET_ATTR,
            seed=42,
        )},
    )


def _stream_partition_to_array(partition, size, _chunk=1000):
    """Memory-bounded streamed PIL→numpy.

    Peak heap = ~_chunk PIL images at once (~117 MB at _chunk=1000), versus
    list(partition["image"]) which decodes all N images at once and OOM'd
    the 23 GiB CrySyS VM at N=40k (~4.7 GB just for PIL objects).
    Returns (images_normalized_float32, y_int32, s_int32).
    """
    import gc
    n = len(partition)
    images = np.empty((n, size, size, 3), dtype=np.float32)
    y = np.asarray(partition[TARGET_ATTR], dtype=np.int32)
    s = np.asarray(partition[SENSITIVE_ATTR], dtype=np.int32)
    for start in range(0, n, _chunk):
        end = min(start + _chunk, n)
        chunk = partition.select(range(start, end))
        pil_list = list(chunk["image"])
        for i, img in enumerate(pil_list):
            if hasattr(img, "resize"):
                arr = np.asarray(img.resize((size, size)), dtype=np.float32)
            else:
                arr = tf.image.resize(np.asarray(img, dtype=np.float32), (size, size)).numpy()
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            images[start + i] = arr
        del chunk, pil_list
        gc.collect()
    images /= 255.0
    return images, y, s


def _pil_batch_to_array(pil_list, size, _chunk=2000):
    """Process PIL images in chunks, nulling out each entry after conversion
    so PIL objects can be GC'd incrementally. Pass a list you own (not a live
    HF column) so the None writes actually free the underlying PIL objects."""
    import gc
    n = len(pil_list)
    out = np.empty((n, size, size, 3), dtype=np.float32)
    for start in range(0, n, _chunk):
        end = min(start + _chunk, n)
        for i in range(start, end):
            img = pil_list[i]
            if hasattr(img, "resize"):
                arr = np.asarray(img.resize((size, size)), dtype=np.float32)
            else:
                arr = tf.image.resize(np.asarray(img, dtype=np.float32), (size, size)).numpy()
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            out[i] = arr
            pil_list[i] = None  # drop PIL reference so GC can reclaim it
        gc.collect()
    out /= 255.0
    return out


def _partition_cache_path(partition_id: int, num_partitions: int, label_order: str) -> Path:
    # SEED excluded: DirichletPartitioner(seed=42) and train_test_split(random_state=42)
    # are fully deterministic — all seeds share the same cached arrays. The label order is in
    # the name (F31); files without it may hold either order.
    return _DISK_CACHE_DIR / (f"n{num_partitions}_p{partition_id}_{label_order}"
                              f"_tr{NUM_TRAIN_SAMPLES}_te{NUM_TEST_SAMPLES}.npz")


def load_data(
    partition_id: int,
    num_partitions: int,
    return_sensitive: bool = False,
    sensitive_attr: str = SENSITIVE_ATTR,
    test_only: bool = False,
    label_order: str = "sorted",
):
    """Return (x_train, y_train, x_test, y_test[, s_train, s_test]).

    label_order is one of LABEL_ORDERS, the class order of the Dirichlet draw (F31).

    Preprocessed arrays are cached to .partition_cache/celebanoniid/ as .npz files.
    An exclusive file lock ensures only one process does the expensive
    download+PIL-resize work; all others (including parallel seed runs) block
    until the cache is ready, then load from disk.

    When test_only=True, x_train/y_train (and s_train if return_sensitive)
    are returned as None so eval scripts don't pay the ~1.5 GB cost of
    materialising the train tensor we never look at.
    """
    import gc, sys
    if sys.platform == "win32":
        import msvcrt, time
        def _acquire(fobj):
            while True:
                try:
                    msvcrt.locking(fobj.fileno(), msvcrt.LK_LOCK, 1)
                    return
                except OSError:
                    time.sleep(0.1)
    else:
        import fcntl
        def _acquire(fobj):
            fcntl.flock(fobj, fcntl.LOCK_EX)

    if return_sensitive and sensitive_attr != SENSITIVE_ATTR:
        # The partition cache is keyed without the attribute and stores SENSITIVE_ATTR only:
        # a cache hit returned it for any request, a miss stored another attribute under the
        # same key for every later caller (FIXES.md F10). Refuse, like the ADULT apps do.
        raise ValueError(f"sensitive_attr={sensitive_attr!r}: only {SENSITIVE_ATTR!r} is supported")
    if label_order not in LABEL_ORDERS:
        raise ValueError(f"label_order={label_order!r}: one of {LABEL_ORDERS}")
    cache_path = _partition_cache_path(partition_id, num_partitions, label_order)
    _DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Single dataset-wide lock (not per-partition): fds.load_partition()
    # internally calls datasets.shuffle() which writes a SHARED indices
    # cache file under HF_DATASETS_CACHE. Per-partition locks let 20 Ray
    # actors race on that shared file and corrupt it (pyarrow then sees
    # "schema message null"). Serialising the prep step across actors is
    # cheap because once the cache is warm, everyone takes the fast path.
    with open(_DISK_CACHE_DIR / "_dataset.lock", "w") as _lf:
        _acquire(_lf)
        if not cache_path.exists():
            key = (num_partitions, label_order)
            if key not in _fds:
                _fds[key] = _federated_dataset(num_partitions, label_order)
            partition = _fds[key].load_partition(partition_id, "train")
            # Streamed chunked PIL→numpy: see celeba/celeba/task.py for the
            # OOM rationale on the 23 GiB CrySyS VM.
            images, y, s = _stream_partition_to_array(partition, IMG_SIZE)
            del partition; gc.collect()

            # stratify may fail on tiny/single-class partitions under Dirichlet
            try:
                x_tr, x_te, y_tr, y_te, s_tr, s_te = train_test_split(
                    images, y, s, test_size=0.2, random_state=42, stratify=y,
                )
            except ValueError:
                x_tr, x_te, y_tr, y_te, s_tr, s_te = train_test_split(
                    images, y, s, test_size=0.2, random_state=42,
                )
            del images, y, s; gc.collect()

            np.savez_compressed(
                cache_path,
                x_train=x_tr[:NUM_TRAIN_SAMPLES], y_train=y_tr[:NUM_TRAIN_SAMPLES],
                x_test=x_te[:NUM_TEST_SAMPLES],   y_test=y_te[:NUM_TEST_SAMPLES],
                s_train=s_tr[:NUM_TRAIN_SAMPLES],  s_test=s_te[:NUM_TEST_SAMPLES],
            )

    d = np.load(cache_path)
    x_test  = tf.convert_to_tensor(d["x_test"],  dtype=tf.float32)
    y_test  = tf.convert_to_tensor(d["y_test"],  dtype=tf.int32)
    if test_only:
        x_train = y_train = None
        s_train = None
    else:
        x_train = tf.convert_to_tensor(d["x_train"], dtype=tf.float32)
        y_train = tf.convert_to_tensor(d["y_train"], dtype=tf.int32)
        s_train = d["s_train"] if return_sensitive else None
    if return_sensitive:
        return x_train, y_train, x_test, y_test, s_train, d["s_test"]
    return x_train, y_train, x_test, y_test


def get_num_clients():
    global _num_clients_cache
    if _num_clients_cache is None:
        cfg = toml.load(toml_file)
        _num_clients_cache = cfg["tool"]["flwr"]["federations"]["local-simulation"]["options"]["num-supernodes"]
    return _num_clients_cache


# NOTE: the dead module-level `config = toml.load(...)` and `set_num_clients()`
# that used to sit here were removed 2026-09-01. set_num_clients() rewrote
# pyproject.toml with toml.dump(), which quotes hyphenated keys and restructures
# table headers -- both break Flower's config reader. It had no callers; the real
# patcher is set_num_cl.py at the repo root, which does targeted regex edits.


def _resolve_save_dir(
    strategy: str = "fedavg",
    et_mode: str = "none",
    weight_mode: str = "none",
    weight_metric: str = "",
) -> str:
    """Save layout (in precedence order):
        et_mode in {fair,adv,dp}              → 420_et_<mode>/<dataset>/...
        weight_mode in {st,dy} + weight_metric → 420_<wmode>_<metric>/<dataset>/...
        strategy=="fedprox"                   → 420_fedprox/<dataset>/...
        strategy=="fedavg" (BL)               → 420/<dataset>/...
    """
    em = (et_mode or "none").lower()
    if em in ("fair", "adv", "dp"):
        return os.path.join(str(BASE_DIR.parent), f"420_et_{em}", os.path.basename(path_to_save))
    wm = (weight_mode or "none").lower()
    if wm in ("st", "dy") and weight_metric:
        wmet = str(weight_metric).lower()
        return os.path.join(
            str(BASE_DIR.parent),
            f"420_{wm}_{wmet}",
            os.path.basename(path_to_save),
        )
    s = (strategy or "fedavg").lower()
    if s == "fedavg":
        return path_to_save
    return os.path.join(str(BASE_DIR.parent), f"420_{s}", os.path.basename(path_to_save))


def save_client(model, client_num, partition_id, round_num, strategy="fedavg", et_mode="none",
                weight_mode="none", weight_metric=""):
    model_dir = os.path.join(
        _resolve_save_dir(strategy, et_mode, weight_mode, weight_metric),
        str(client_num), str(SEED),
    )
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"client_{partition_id}_round_{round_num}.keras")
    model.save(model_path)


def save_global_model(model, client_num, round_num, strategy="fedavg", et_mode="none",
                      weight_mode="none", weight_metric=""):
    model_dir = os.path.join(
        _resolve_save_dir(strategy, et_mode, weight_mode, weight_metric),
        str(client_num), str(SEED),
    )
    if round_num == 0:
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, "global_model_round_0.keras")
        model.save(path)
    else:
        model_path = os.path.join(model_dir, f"global_model_round_{round_num}.keras")
        model.save(model_path)


# ── ET training: import shared functions from project root ────────────────────
import sys as _sys
_PROJECT_ROOT = str(BASE_DIR.parent)
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)
from et_training import train_with_fair, train_with_adv, train_with_dpsgd  # noqa: E402


def train_with_proximal(model, x, y, mu, epochs, batch_size, verbose=0, shuffle=False):
    """FedProx local training: task_loss + (mu/2) * sum ||w - w_global||^2.
    Call AFTER model.set_weights(global_parameters)."""
    global_trainables = [tf.constant(v.numpy()) for v in model.trainable_weights]
    if len(model.output_shape) >= 2 and model.output_shape[-1] == 1:
        y = tf.cast(tf.reshape(y, (-1, 1)), tf.float32)
    loss_fn = tf.keras.losses.get(model.loss)
    optimizer = model.optimizer

    n = int(len(x))
    steps = max(1, int(np.ceil(n / batch_size)))

    for epoch in range(epochs):
        if shuffle:
            perm = tf.random.shuffle(tf.range(n))
            x_ep, y_ep = tf.gather(x, perm), tf.gather(y, perm)
        else:
            x_ep, y_ep = x, y
        epoch_loss = 0.0
        for step in range(steps):
            start = step * batch_size
            end = min(start + batch_size, n)
            x_batch, y_batch = x_ep[start:end], y_ep[start:end]
            with tf.GradientTape() as tape:
                preds = model(x_batch, training=True)
                task_loss = tf.reduce_mean(loss_fn(y_batch, preds))
                prox_term = tf.add_n([
                    tf.reduce_sum(tf.square(w - w_g))
                    for w, w_g in zip(model.trainable_weights, global_trainables)
                ])
                loss = task_loss + (mu / 2.0) * prox_term
            grads = tape.gradient(loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))
            epoch_loss += float(loss.numpy())
        if verbose:
            print(f"[FedProx] Epoch {epoch+1}/{epochs} - loss={epoch_loss/steps:.4f}")


def load_heldout_test(num_partitions=None, seed=None, return_sensitive=False, sensitive_attr=SENSITIVE_ATTR):
    """CelebA's own test split, which no client trains on: the clients partition the train split
    (FIXES.md F21). num_partitions and seed are taken for one shared signature across the apps and
    ignored here, because this split is the same for every run. Subsampled to NUM_TEST_SAMPLES,
    stratified by the target, and cached like the partitions are.
    """
    from flwr_datasets.partitioner import IidPartitioner as _Iid
    if return_sensitive and sensitive_attr != SENSITIVE_ATTR:
        raise ValueError(f"sensitive_attr={sensitive_attr!r}: only {SENSITIVE_ATTR!r} is supported")
    cache_path = _DISK_CACHE_DIR / f"heldout_test_{NUM_TEST_SAMPLES}.npz"
    _DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        # a FederatedDataset of its own: the module-level one is keyed to a client count
        split = FederatedDataset(dataset="flwrlabs/celeba",
                                 partitioners={"train": _Iid(num_partitions=1)}).load_split("test")
        y_all = np.asarray(split[TARGET_ATTR], dtype=np.int32)
        keep, _ = train_test_split(np.arange(len(y_all)), train_size=NUM_TEST_SAMPLES,
                                   random_state=42, stratify=y_all)
        images, y, s = _stream_partition_to_array(split.select(sorted(keep.tolist())), IMG_SIZE)
        np.savez_compressed(cache_path, x_test=images, y_test=y, s_test=s)
    d = np.load(cache_path)
    x = tf.convert_to_tensor(d["x_test"], dtype=tf.float32)
    y = tf.convert_to_tensor(d["y_test"], dtype=tf.int32)
    return (x, y, d["s_test"]) if return_sensitive else (x, y)
