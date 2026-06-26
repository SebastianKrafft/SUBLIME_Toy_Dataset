
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

_runner_dir = Path(__file__).parent.resolve()
_data_parent = (_runner_dir / "..").resolve()
sys.path.insert(0, str(_runner_dir))
sys.path.insert(0, str(_data_parent))
sys.path.insert(0, str(_data_parent.parent))

from csbm_control_runner_utils import (
    intra_community_fraction, block_auroc_ap, topk_binary, random_score_matrix
)


PRESET_ORDER = ["noise", "decoy", "weak", "partial", "aligned", "lowsnr"]
PRESET_ALPHA = {
    "aligned": 1.0, "partial": 0.6, "weak": 0.3,
    "decoy": 0.0,   "lowsnr": 1.0,  "noise": 1.0,
}
PRESET_MU = {
    "aligned": 2.0, "partial": 2.0, "weak": 2.0,
    "decoy": 2.0,   "lowsnr": 0.7,  "noise": 0.0,
}


def load_adj_true(data_dir: str, alpha: float, mu: float, seed: int) -> np.ndarray | None:
    for fn in Path(data_dir).glob("*.npz"):
        z = np.load(fn, allow_pickle=True)
        try:
            cfg = json.loads(str(z["config"]))
        except Exception:
            continue
        if (abs(cfg.get("alpha", -1) - alpha) < 1e-9 and
                abs(cfg.get("mu", -1) - mu) < 1e-9 and
                cfg.get("seed") == seed):
            return z["adj_true"].astype(np.float32)
    return None


def metrics_for_adj(score: np.ndarray, labels: np.ndarray, k: int) -> dict:
    auroc, ap = block_auroc_ap(score, labels)
    score_topk = topk_binary(score, k)
    return {
        "intra_frac":   intra_community_fraction(score,       labels),
        "intra_frac_k": intra_community_fraction(score_topk,  labels),
        "block_auroc":  auroc,
        "block_ap":     ap,
    }


def collect_trial_adjs(out_dir: str) -> list[np.ndarray]:
    adjs = []
    for fn in sorted(Path(out_dir).glob("learned_adj*.npy")):
        adjs.append(np.load(fn).astype(np.float32))
    return adjs


def collect_trial_results(out_dir: str) -> list[dict]:
    recs = []
    for fn in sorted(Path(out_dir).glob("results*.json")):
        with open(fn) as f:
            recs.append(json.load(f))
    return recs


def collect(args):
    results_dir = Path(args.results_dir)
    data_dir    = args.data_dir
    k           = args.knn_k

    summary = {"knn_k": k, "presets": {}}

    tags = sorted(p.name for p in results_dir.iterdir() if p.is_dir())
    tags = [t for t in tags if t.startswith("sublime_")]

    if not tags:
        sys.exit(f"No 'sublime_*' sub-directories found in {results_dir}. "
                 "Run run_suite.py first.")

    for tag in tags:
        out_dir = results_dir / tag
        try:
            _, preset, seed_part = tag.split("_", 2)
            seed = int(seed_part.replace("seed", ""))
        except ValueError:
            print(f"[skip] unrecognised tag: {tag}")
            continue

        alpha = PRESET_ALPHA.get(preset)
        mu    = PRESET_MU.get(preset)
        if alpha is None:
            print(f"[skip] unknown preset: {preset}")
            continue

        labels_path = out_dir / "labels.npy"
        knn_path    = out_dir / "knn_adj.npy"
        if not labels_path.exists() or not knn_path.exists():
            print(f"[skip] {tag}: missing labels.npy or knn_adj.npy")
            continue
        labels = np.load(labels_path).astype(np.int64)
        knn_adj = np.load(knn_path).astype(np.float32)
        n = len(labels)

        adj_true = load_adj_true(data_dir, alpha, mu, seed)
        trial_adjs = collect_trial_adjs(str(out_dir))
        trial_recs = collect_trial_results(str(out_dir))

        if not trial_adjs:
            sublime_per_trial = []
            print(f"[warn] {tag}: no learned_adj*.npy found — SUBLIME may not have run yet")
        else:
            sublime_per_trial = []
            for adj in trial_adjs:
                m = metrics_for_adj(adj, labels, k)
                sublime_per_trial.append(m)
            for rec in trial_recs:
                t = rec.get("trial", 0)
                if t < len(sublime_per_trial):
                    sublime_per_trial[t]["node_cls_val"]  = rec.get("val_acc")
                    sublime_per_trial[t]["node_cls_test"] = rec.get("test_acc")

        rnd_score   = random_score_matrix(n, seed=seed)
        rand_m      = metrics_for_adj(rnd_score, labels, k)
        knn_m       = metrics_for_adj(knn_adj,   labels, k)
        true_m      = metrics_for_adj(adj_true,  labels, k) if adj_true is not None else {}

        key = f"{preset}/seed{seed}"
        summary["presets"][key] = {
            "preset": preset, "seed": seed, "alpha": alpha, "mu": mu,
            "sublime_trials": sublime_per_trial,
            "knn":    knn_m,
            "random": rand_m,
            "adj_true": true_m,
        }

        intra_str = (
            f"{np.mean([t['intra_frac'] for t in sublime_per_trial]):.3f}"
            if sublime_per_trial else "N/A  (not yet run)"
        )
        print(f"  {tag:40s}  SUBLIME intra_frac={intra_str}"
              f"  kNN={knn_m['intra_frac']:.3f}  rand={rand_m['intra_frac']:.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to: {out_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data_dir",    default="csbm_control/data")
    ap.add_argument("--knn_k",       type=int, default=15)
    ap.add_argument("--out",         default="results/metrics_summary.json")
    return ap.parse_args()


if __name__ == "__main__":
    collect(parse_args())
