import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import csbm_control as cc

OUT = "figures"; os.makedirs(OUT, exist_ok=True)
DATADIR = "data"


def load_preset(name, seed=0):
    a, mu = cc.PRESETS[name]
    for fn in glob.glob(os.path.join(DATADIR, "*.npz")):
        z = np.load(fn, allow_pickle=True)
        cfg = json.loads(str(z["config"]))
        if abs(cfg["alpha"] - a) < 1e-9 and abs(cfg["mu"] - mu) < 1e-9 and cfg["seed"] == seed:
            return z
    raise FileNotFoundError(name)


presets = ["aligned", "decoy", "noise"]
titles = {"aligned": r"aligned ($\alpha{=}1,\ \mu{=}2$)",
          "decoy":   r"decoy ($\alpha{=}0,\ \mu{=}2$)",
          "noise":   r"noise ($\mu{=}0$)"}
fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
for j, name in enumerate(presets):
    z = load_preset(name)
    X, y, g = z["features"], z["labels"], z["feature_group"]
    P = PCA(n_components=2).fit_transform(X)
    for i, (color, cname) in enumerate([(y, "true community  y"), (g, "feature group  g")]):
        ax = axes[i, j]
        ax.scatter(P[:, 0], P[:, 1], c=color, cmap="tab10", s=9, alpha=0.8, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(titles[name], fontsize=12)
        if j == 0:
            ax.set_ylabel(f"colored by\n{cname}", fontsize=11)
fig.suptitle("CSBM control — feature space (PCA).  In 'decoy', features form crisp clusters "
             "that match g but are independent of the true community y.",
             fontsize=12.5, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT, "feature_space.png"), dpi=140)
plt.close(fig)


def ordered(A, y):
    order = np.argsort(y, kind="stable")
    return A[np.ix_(order, order)]

za = load_preset("aligned"); zd = load_preset("decoy")
ya, yd = za["labels"], zd["labels"]
knn_a = cc.cosine_knn_graph(za["features"], 15)
knn_d = cc.cosine_knn_graph(zd["features"], 15)

panels = [
    (ordered(za["adj_true"], ya), "Planted graph $A^*$\n(community blocks)"),
    (ordered(knn_a, ya), "Feature-kNN seed — aligned\n(recovers the blocks)"),
    (ordered(knn_d, yd), "Feature-kNN seed — decoy\n(no block structure)"),
]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
for ax, (M, t) in zip(axes, panels):
    ax.imshow(M, cmap="Greys", interpolation="nearest", aspect="equal")
    ax.set_title(t, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Nodes ordered by true community. SUBLIME's only structural signal in inference mode "
             "is this feature-kNN seed.", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "structure_recovery.png"), dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote figures/feature_space.png and figures/structure_recovery.png")
