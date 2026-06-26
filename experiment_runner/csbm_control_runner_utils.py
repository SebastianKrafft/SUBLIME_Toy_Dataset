
from __future__ import annotations
import numpy as np


def cosine_knn_graph_np(X: np.ndarray, k: int) -> np.ndarray:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    knn = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros(S.shape, dtype=np.float32)
    rows = np.repeat(np.arange(X.shape[0]), k)
    A[rows, knn.ravel()] = 1.0
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def topk_binary(score: np.ndarray, k: int) -> np.ndarray:
    n = score.shape[0]
    S = score.copy(); np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros_like(S)
    rows = np.repeat(np.arange(n), k)
    A[rows, idx.ravel()] = 1.0
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def intra_community_fraction(adj: np.ndarray, labels: np.ndarray) -> float:
    n = adj.shape[0]
    iu = np.triu_indices(n, k=1)
    w = adj[iu].astype(float)
    same = (labels[:, None] == labels[None, :])[iu].astype(float)
    total = w.sum()
    if total < 1e-12:
        return float("nan")
    return float((w * same).sum() / total)


def block_auroc_ap(score: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score, average_precision_score
    n = score.shape[0]
    iu = np.triu_indices(n, k=1)
    s = score[iu]
    same = (labels[:, None] == labels[None, :])[iu].astype(int)
    if same.sum() == 0 or same.sum() == same.size:
        return float("nan"), float("nan")
    return float(roc_auc_score(same, s)), float(average_precision_score(same, s))


def random_score_matrix(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = rng.random((n, n)).astype(np.float32)
    r = np.triu(r, 1); r = r + r.T
    return r
