"""client_shares.py - what each client trained on, by group: per (dataset, partition, K, seed, client)
the size of its training split, its share of group A (women, as scored: ADULT sex=Female, CelebA
Male=0, robustness.DEFAULT_SENSITIVE) and its share of positives. Direction B's figure G reads it.

    cd code && python direction_b/client_shares.py     # -> data/direction_b/client_shares.csv

ADULT goes through the apps' own load_data, whose partition is the same in every seed since F35. CelebA replays its
apps' partitioning on the label columns alone, so no image is decoded: IidPartitioner with the
40 000-row stratified cap, or DirichletPartitioner(alpha 0.5 over Smiling, seed 42), then the same
stratified 80/20 split and the 30 000-row cap. Neither depends on the run seed.

The partition is only rebuilt from code, so every (dataset, K, seed) is checked against its models:
FedAvg weighted each client by its training size, and `fedavg_coef` is that weight recovered from the
round-2 checkpoints. `matches_checkpoints` says the rebuilt sizes give the same weights. CelebA
non-IID matches in two ways: the models trained in June got the same Dirichlet draw with the two
label classes in the opposite order (smiling first), the two retrained in September the current
order. `label_order` records which one each run's checkpoints confirm.
"""
import importlib, os, sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)                       # code/, where the apps live
os.environ.setdefault("seed", "42")            # the apps read it at import; load_data gets each seed explicitly
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEEDS = (42, 107, 123, 2025, 9928)
KS = (4, 20)
OUT = os.path.join(CODE, "data", "direction_b", "client_shares.csv")


def adult(part):
    app = "adult" if part == "iid" else "adultnoniid"
    load = importlib.import_module(f"{app}.{app}.task").load_data
    for K in KS:
        for seed in SEEDS:
            cl = [load(c, K, return_sensitive=True, sensitive_attr="sex=Female", seed=seed) for c in range(K)]
            yield K, seed, {"": [(d[1], d[4] == 1) for d in cl]}


def celeba(part):
    import datasets
    from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner
    # what FederatedDataset hands the partitioner: every split shuffled with seed 42. The sizes the
    # checkpoints confirm do not depend on that order, the clients' rows do.
    full = datasets.load_dataset("flwrlabs/celeba").shuffle(seed=42)["train"]
    y_all, male_all = np.asarray(full["Smiling"], dtype=np.int32), np.asarray(full["Male"], dtype=np.int32)
    for K in KS:
        cands = {}
        for order in (("",) if part == "iid" else ("sorted", "reversed")):
            p = (IidPartitioner(num_partitions=K) if part == "iid" else
                 DirichletPartitioner(num_partitions=K, alpha=0.5, partition_by="Smiling", seed=42))
            # the partitioner reads the label column only; flipped labels hand its first draw to smiling
            p.dataset = datasets.Dataset.from_dict({"Smiling": 1 - y_all if order == "reversed" else y_all,
                                                    "row": np.arange(len(y_all))})
            cl = []
            for c in range(K):
                idx = np.asarray(p.load_partition(c)["row"])
                y, male = y_all[idx], male_all[idx]
                if part == "iid" and len(y) > 40000:  # celeba/task.py's OOM guard, before the split
                    keep = np.sort(train_test_split(np.arange(len(y)), train_size=40000, random_state=42, stratify=y)[0])
                    y, male = y[keep], male[keep]
                try:
                    y, _, male, _ = train_test_split(y, male, test_size=0.2, random_state=42, stratify=y)
                except ValueError:                    # celebanoniid/task.py's fallback
                    y, _, male, _ = train_test_split(y, male, test_size=0.2, random_state=42)
                cl.append((y[:30000], male[:30000] == 0))
            cands[order] = cl
        for seed in SEEDS:
            yield K, seed, cands


def fedavg_coefs(app, K, seed):
    """The clients' FedAvg weights in round 2, recovered from the checkpoints (None if they don't pin them)."""
    import tensorflow as tf
    from weighted_utils import recover_fedavg_coeffs
    root = os.path.join(CODE, "420", app, str(K), str(seed))
    w = lambda name: tf.keras.models.load_model(os.path.join(root, name), compile=False).get_weights()
    return recover_fedavg_coeffs([w(f"client_{c}_round_2.keras") for c in range(K)],
                                 w("global_model_round_2.keras"), w("global_model_round_1.keras"))


def fits(cl, coef):
    """Whether the rebuilt training sizes give the checkpoints' FedAvg weights."""
    n = np.array([len(y) for y, _ in cl], dtype=float)
    return coef is not None and np.abs(coef - n / n.sum()).max() <= 1e-6


if __name__ == "__main__":
    rows = []
    for part in ("iid", "noniid"):
        for ds, gen in (("adult", adult), ("celeba", celeba)):
            app = ds + ("noniid" if part == "noniid" else "")
            for K, seed, cands in gen(part):
                coef = fedavg_coefs(app, K, seed)
                order = next((o for o, cl in cands.items() if fits(cl, coef)), next(iter(cands)))
                ok = fits(cands[order], coef)
                for c, (y, a) in enumerate(cands[order]):
                    rows.append(dict(dataset=ds, partition=part, num_clients=K, seed=seed, client_id=c,
                                     n_train=len(y), share_a=float(np.mean(a)),
                                     share_pos=float(np.mean(np.asarray(y) >= 0.5)),
                                     fedavg_coef=np.nan if coef is None else float(coef[c]),
                                     matches_checkpoints=bool(ok), label_order=order))
                print(f"{app:13s} K={K:<2d} seed={seed:<5d} {'match' if ok else 'DO NOT match'} the checkpoints"
                      + (f" ({order} label order)" if order else ""))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{len(rows)} rows -> {OUT}")
