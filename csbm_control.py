"""
Control dataset for probing SUBLIME's structure inference mode.
Generates Contextual SBM instances with tunable feature-structure alignment
(alpha) and feature SNR (mu), against a known planted graph A*.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np


@dataclass
class CSBMConfig:
    n: int = 900
    c: int = 3
    d: int = 64
    p_in: float = 0.04
    p_out: float = 0.004
    mu: float = 1.0
    sigma: float = 1.0
    alpha: float = 1.0
    train_per_class: int = 20
    val_per_class: int = 30
    seed: int = 0

    def label(self) -> str:
        return f"csbm_n{self.n}_c{self.c}_alpha{self.alpha:g}_mu{self.mu:g}_seed{self.seed}"


def _orthogonal_centroids(c: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """c orthogonal centroid directions in R^d, each of norm sqrt(d).
    Norm sqrt(d) makes mu/sigma a direct measure of cluster separability.
    """
    g = rng.standard_normal((d, c))
    q, _ = np.linalg.qr(g)            # columns orthonormal
    return (q[:, :c].T) * np.sqrt(d)  # shape (c, d), orthogonal rows, norm sqrt(d)


def generate(cfg: CSBMConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    n, c, d = cfg.n, cfg.c, cfg.d

    y = np.repeat(np.arange(c), n // c)
    y = np.concatenate([y, rng.integers(0, c, size=n - len(y))])
    rng.shuffle(y)

    same = (y[:, None] == y[None, :])
    probs = np.where(same, cfg.p_in, cfg.p_out)
    upper = np.triu(rng.random((n, n)) < probs, k=1)
    A = (upper | upper.T).astype(np.float32)
    np.fill_diagonal(A, 0.0)

    # misaligned nodes get a feature group drawn independently of y
    aligned = rng.random(n) < cfg.alpha
    g = y.copy()
    n_mis = int((~aligned).sum())
    if n_mis > 0:
        g[~aligned] = rng.integers(0, c, size=n_mis)

    centroids = _orthogonal_centroids(c, d, rng)
    X = cfg.mu * centroids[g] + cfg.sigma * rng.standard_normal((n, d))
    X = X.astype(np.float32)

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    for cls in range(c):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        tr = idx[: cfg.train_per_class]
        va = idx[cfg.train_per_class: cfg.train_per_class + cfg.val_per_class]
        train_mask[tr] = True
        val_mask[va] = True
    test_mask[~(train_mask | val_mask)] = True

    return {
        "features": X,
        "labels": y.astype(np.int64),
        "feature_group": g.astype(np.int64),
        "adj_true": A,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "config": asdict(cfg),
    }


def cosine_knn_graph(X: np.ndarray, k: int) -> np.ndarray:
    """Symmetric top-k cosine-similarity graph, mirrors SUBLIME's kNN seed."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    knn = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros_like(S, dtype=np.float32)
    rows = np.repeat(np.arange(X.shape[0]), k)
    A[rows, knn.ravel()] = 1.0
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def edge_recovery_scores(score: np.ndarray, adj_true: np.ndarray) -> dict:
    """AUROC / AP against the specific planted edges A*.
    Upper-bounded well below 1 even for an ideal recoverer (SBM edges are random
    given community); use block_recovery_scores as the headline metric."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    n = adj_true.shape[0]
    iu = np.triu_indices(n, k=1)
    y_true = (adj_true[iu] > 0).astype(int)
    y_score = score[iu]
    out = {"edges_true": int(y_true.sum()), "pairs": int(y_true.size)}
    if y_true.sum() == 0 or y_true.sum() == y_true.size:
        out["auroc"] = float("nan"); out["ap"] = float("nan")
        return out
    out["auroc"] = float(roc_auc_score(y_true, y_score))
    out["ap"] = float(average_precision_score(y_true, y_score))
    return out


def block_recovery_scores(score: np.ndarray, labels: np.ndarray) -> dict:
    """AUROC / AP predicting whether two nodes share a community.
    Chance level is ~1/C for balanced communities."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    n = score.shape[0]
    iu = np.triu_indices(n, k=1)
    same = (labels[:, None] == labels[None, :]).astype(int)[iu]
    s = score[iu]
    out = {"chance_ap": float(same.mean())}
    if same.sum() == 0 or same.sum() == same.size:
        out["auroc"] = float("nan"); out["ap"] = float("nan")
        return out
    out["auroc"] = float(roc_auc_score(same, s))
    out["ap"] = float(average_precision_score(same, s))
    return out


def intra_inter_ratio(adj_score: np.ndarray, labels: np.ndarray,
                      threshold: Optional[float] = None) -> dict:
    same = (labels[:, None] == labels[None, :]).astype(np.float32)
    n = adj_score.shape[0]
    iu = np.triu_indices(n, k=1)
    w = adj_score[iu].copy()
    if threshold is not None:
        w = (w >= threshold).astype(np.float32)
    s = same[iu]
    total = w.sum() + 1e-12
    intra = (w * s).sum() / total
    return {"intra_frac": float(intra), "inter_frac": float(1.0 - intra)}


PRESETS = {
    "aligned":   (1.0,  2.0),
    "partial":   (0.6,  2.0),
    "weak":      (0.3,  2.0),
    "decoy":     (0.0,  2.0),   # crisp clusters orthogonal to A*
    "lowsnr":    (1.0,  0.7),
    "noise":     (1.0,  0.0),
}


def save_npz(instance: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    cfg = CSBMConfig(**instance["config"])
    path = os.path.join(out_dir, cfg.label() + ".npz")
    np.savez_compressed(
        path,
        features=instance["features"],
        labels=instance["labels"],
        feature_group=instance["feature_group"],
        adj_true=instance["adj_true"],
        train_mask=instance["train_mask"],
        val_mask=instance["val_mask"],
        test_mask=instance["test_mask"],
        config=json.dumps(instance["config"]),
    )
    return path


def build_suite(out_dir: str, base: CSBMConfig = CSBMConfig(),
                knn_k: int = 15, seeds=(0, 1, 2)) -> dict:
    manifest = {"base_config": asdict(base), "knn_k": knn_k, "instances": []}
    for name, (alpha, mu) in PRESETS.items():
        for seed in seeds:
            cfg = CSBMConfig(**{**asdict(base), "alpha": alpha, "mu": mu, "seed": seed})
            inst = generate(cfg)
            path = save_npz(inst, out_dir)

            knn = cosine_knn_graph(inst["features"], knn_k)
            rng = np.random.default_rng(seed + 999)
            rand = rng.random(knn.shape).astype(np.float32)
            rand = np.triu(rand, 1); rand = rand + rand.T

            blk_knn = block_recovery_scores(knn, inst["labels"])
            blk_rand = block_recovery_scores(rand, inst["labels"])
            rec_knn = edge_recovery_scores(knn, inst["adj_true"])
            ratio_knn = intra_inter_ratio(knn, inst["labels"])
            manifest["instances"].append({
                "preset": name, "alpha": alpha, "mu": mu, "seed": seed,
                "file": os.path.basename(path),
                "knn_block_auroc": round(blk_knn["auroc"], 4),
                "knn_block_ap": round(blk_knn["ap"], 4),
                "chance_ap": round(blk_knn["chance_ap"], 4),
                "random_block_auroc": round(blk_rand["auroc"], 4),
                "knn_intra_frac": round(ratio_knn["intra_frac"], 4),
                "knn_staredge_auroc": round(rec_knn["auroc"], 4),
            })
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--c", type=int, default=3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--p_in", type=float, default=0.04)
    ap.add_argument("--p_out", type=float, default=0.004)
    ap.add_argument("--knn_k", type=int, default=15)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    base = CSBMConfig(n=a.n, c=a.c, d=a.d, p_in=a.p_in, p_out=a.p_out)
    m = build_suite(a.out, base=base, knn_k=a.knn_k, seeds=tuple(a.seeds))
    print(f"Wrote {len(m['instances'])} instances to {a.out}/")
