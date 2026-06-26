"""
Loads a CSBM-control .npz into the 8-tuple SUBLIME's data_loader returns.
See setup_sublime.py for patching the official repo to accept .npz inputs.
"""
import json
import numpy as np


def load_synthetic(npz_path: str, sparse: int = 0):
    z = np.load(npz_path, allow_pickle=True)
    cfg = json.loads(str(z["config"]))

    import torch
    features = torch.FloatTensor(z["features"])
    labels = torch.LongTensor(z["labels"])
    nfeats = int(features.shape[1])
    nclasses = int(labels.max().item() + 1)
    train_mask = torch.BoolTensor(z["train_mask"])
    val_mask = torch.BoolTensor(z["val_mask"])
    test_mask = torch.BoolTensor(z["test_mask"])

    adj = z["adj_true"].astype("float32")
    if sparse:
        import scipy.sparse as sp
        from utils import sparse_mx_to_torch_sparse_tensor  # SUBLIME util
        adj = sparse_mx_to_torch_sparse_tensor(sp.csr_matrix(adj))

    return features, nfeats, labels, nclasses, train_mask, val_mask, test_mask, adj


def _selftest(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    cfg = json.loads(str(z["config"]))
    n, d = z["features"].shape
    assert z["labels"].shape == (n,)
    assert z["adj_true"].shape == (n, n)
    assert np.allclose(z["adj_true"], z["adj_true"].T), "A* must be symmetric"
    assert np.trace(z["adj_true"]) == 0, "A* must be self-loop free"
    m = (z["train_mask"] | z["val_mask"] | z["test_mask"])
    assert m.all() and not (z["train_mask"] & z["test_mask"]).any()
    print(f"OK  {npz_path}: n={n} d={d} classes={int(z['labels'].max()+1)} "
          f"alpha={cfg['alpha']} mu={cfg['mu']} "
          f"train/val/test={z['train_mask'].sum()}/{z['val_mask'].sum()}/{z['test_mask'].sum()}")


if __name__ == "__main__":
    import sys, glob
    paths = sys.argv[1:] or sorted(glob.glob("data/*.npz"))
    for p in paths:
        _selftest(p)
