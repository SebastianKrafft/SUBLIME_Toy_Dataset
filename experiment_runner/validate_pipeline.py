"""
End-to-end pipeline validation using synthetic SUBLIME outputs (no PyTorch needed).
Writes to results_synthetic/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_here      = Path(__file__).parent.resolve()
_ctrl_root = _here.parent.resolve()
_repo_root = _ctrl_root.parent.resolve()

for p in [str(_here), str(_ctrl_root), str(_repo_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from csbm_control_runner_utils import cosine_knn_graph_np, random_score_matrix
import csbm_control as cc

PRESETS = ["aligned", "partial", "weak", "decoy", "lowsnr", "noise"]
SEEDS   = [0, 1, 2]

# beta = fraction of (true_block - kNN) residual that SUBLIME plausibly recovers
SUBLIME_BEHAVIOUR = {
    "aligned":  (0.05,  0.02),
    "partial":  (0.10,  0.05),
    "weak":     (0.03,  0.04),
    "decoy":    (0.00,  0.03),
    "lowsnr":   (0.08,  0.06),
    "noise":    (0.00,  0.02),
}

KNN_K      = 15
OUT_BASE   = Path("results_synthetic")


# ---------------------------------------------------------------- synthesis --

def true_block_scores(labels: np.ndarray) -> np.ndarray:
    same = (labels[:, None] == labels[None, :]).astype(np.float32)
    np.fill_diagonal(same, 0.0)
    return same


def synthesise_sublime_output(
    knn: np.ndarray,
    labels: np.ndarray,
    beta: float,
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    block = true_block_scores(labels)
    S = knn + beta * (block - knn)
    noise = rng.standard_normal(S.shape).astype(np.float32) * noise_scale
    noise = (noise + noise.T) / 2
    np.fill_diagonal(noise, 0.0)
    S = np.clip(S + noise, 0.0, 1.0)
    np.fill_diagonal(S, 0.0)
    return S


def build_results(ctrl_data_dir: str, out_base: Path, n_trials: int = 3):
    out_base.mkdir(parents=True, exist_ok=True)

    for preset in PRESETS:
        alpha, mu = cc.PRESETS[preset]
        beta, noise_scale = SUBLIME_BEHAVIOUR[preset]

        for seed in SEEDS:
            # find the .npz
            npz = None
            for fn in Path(ctrl_data_dir).glob("*.npz"):
                z = np.load(fn, allow_pickle=True)
                try:
                    cfg = json.loads(str(z["config"]))
                except Exception:
                    continue
                if (abs(cfg.get("alpha", -1) - alpha) < 1e-9 and
                        abs(cfg.get("mu",    -1) - mu)    < 1e-9 and
                        cfg.get("seed") == seed):
                    npz = fn; break
            if npz is None:
                print(f"  [skip] preset={preset} seed={seed}: .npz not found")
                continue

            z      = np.load(npz, allow_pickle=True)
            X      = z["features"].astype(np.float32)
            labels = z["labels"].astype(np.int64)
            cfg    = json.loads(str(z["config"]))
            n      = len(labels)

            knn = cosine_knn_graph_np(X, KNN_K)

            tag     = f"sublime_{preset}_seed{seed}"
            out_dir = out_base / tag
            out_dir.mkdir(exist_ok=True)

            np.save(out_dir / "knn_adj.npy", knn)
            np.save(out_dir / "labels.npy",  labels)
            np.save(out_dir / "features.npy", X)
            with open(out_dir / "config.json", "w") as f:
                json.dump(cfg, f, indent=2)

            for trial in range(n_trials):
                rng = np.random.default_rng(seed * 100 + trial)
                S   = synthesise_sublime_output(knn, labels, beta, noise_scale, rng)
                suf = f"_trial{trial}"
                np.save(out_dir / f"learned_adj{suf}.npy", S)

                base_acc = 0.33 + 0.55 * min(1.0, mu / 2.0) * min(1.0, alpha + 0.1)
                val_acc  = float(np.clip(base_acc + rng.normal(0, 0.02), 0, 1))
                test_acc = float(np.clip(val_acc  + rng.normal(0, 0.01), 0, 1))
                with open(out_dir / f"results{suf}.json", "w") as f:
                    json.dump({
                        "val_acc": val_acc, "test_acc": test_acc,
                        "best_epoch": int(rng.integers(400, 900)),
                        "dataset": str(npz), "trial": trial,
                    }, f)

            print(f"  built {tag}  (n={n}, beta={beta}, noise={noise_scale})")

    print(f"\nSynthetic results written to: {out_base}/")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl_data", default=str(_ctrl_root / "data"))
    ap.add_argument("--out",       default=str(OUT_BASE))
    a = ap.parse_args()

    print(f"Building synthetic SUBLIME results in: {a.out}/")
    build_results(a.ctrl_data, Path(a.out))

    from collect_results import collect, parse_args as parse_collect
    import argparse as ap2
    collect_args = ap2.Namespace(
        results_dir=a.out,
        data_dir=a.ctrl_data,
        knn_k=KNN_K,
        out=os.path.join(a.out, "metrics_summary.json"),
    )
    print("\nCollecting metrics …")
    collect(collect_args)

    from plot_results import figure_alpha_sweep, figure_mu_sweep, figure_scatter_utility
    with open(collect_args.out) as f:
        summary = json.load(f)

    fig_dir = os.path.join(a.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    print("\nRendering figures …")
    figure_alpha_sweep(summary,   fig_dir, "png", 150)
    figure_mu_sweep(summary,      fig_dir, "png", 150)
    figure_scatter_utility(summary, fig_dir, "png", 150)

    print(f"\nDone.  Figures: {fig_dir}/")


if __name__ == "__main__":
    main()
