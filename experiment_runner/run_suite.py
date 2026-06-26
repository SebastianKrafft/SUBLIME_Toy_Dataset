
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PRESETS = ["aligned", "partial", "weak", "decoy", "lowsnr", "noise"]
PRESET_PARAMS = {
    "aligned": (1.0, 2.0),
    "partial": (0.6, 2.0),
    "weak":    (0.3, 2.0),
    "decoy":   (0.0, 2.0),
    "lowsnr":  (1.0, 0.7),
    "noise":   (1.0, 0.0),
}


def find_npz(data_dir: str, alpha: float, mu: float, seed: int) -> str | None:
    for fn in Path(data_dir).glob("*.npz"):
        z = np.load(fn, allow_pickle=True)
        try:
            cfg = json.loads(str(z["config"]))
        except Exception:
            continue
        if (abs(cfg.get("alpha", -1) - alpha) < 1e-9 and
                abs(cfg.get("mu", -1) - mu) < 1e-9 and
                cfg.get("seed") == seed):
            return str(fn)
    return None


def save_knn_baseline(npz_path: str, out_dir: str, k: int) -> None:
    from csbm_control_runner_utils import cosine_knn_graph_np
    z = np.load(npz_path, allow_pickle=True)
    knn = cosine_knn_graph_np(z["features"], k)
    np.save(os.path.join(out_dir, "knn_adj.npy"),   knn.astype(np.float32))
    np.save(os.path.join(out_dir, "labels.npy"),    z["labels"].astype(np.int64))
    np.save(os.path.join(out_dir, "features.npy"),  z["features"])
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(json.loads(str(z["config"])), f, indent=2)


def make_sublime_cmd(
    sublime_dir: str,
    npz_path: str,
    out_dir: str,
    epochs: int,
    ntrials: int,
    gpu: int,
) -> list[str]:
    abs_npz = str(Path(npz_path).resolve())
    abs_adj = str(Path(out_dir).resolve() / "learned_adj.npy")
    abs_rj  = str(Path(out_dir).resolve() / "results.json")
    return [
        sys.executable, "main.py",
        "-dataset",              abs_npz,
        "-gsl_mode",             "structure_inference",
        "-downstream_task",      "classification",
        "-type_learner",         "mlp",
        "-k",                    "15",
        "-sim_function",         "cosine",
        "-activation_learner",   "relu",
        "-epochs",               str(epochs),
        "-ntrials",              str(ntrials),
        "-eval_freq",            "10",
        "-sparse",               "0",
        "-gpu",                  str(gpu),
        "-tau",                  "0.9999",
        "-c",                    "1",
        "-maskfeat_rate_learner","0.5",
        "-maskfeat_rate_anchor", "0.5",
        "-dropedge_rate",        "0.5",
        "-hidden_dim",           "256",
        "-rep_dim",              "64",
        "-proj_dim",             "64",
        "-save_adj",             abs_adj,
        "-results_json",         abs_rj,
    ]


def run_suite(args):
    data_dir    = Path(args.data_dir).resolve()
    sublime_dir = Path(args.sublime_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    runner_dir = Path(__file__).parent.resolve()
    sys.path.insert(0, str(runner_dir))
    sys.path.insert(0, str(data_dir.parent))

    run_log = []

    for preset in args.presets:
        alpha, mu = PRESET_PARAMS[preset]
        for seed in args.seeds:
            tag = f"sublime_{preset}_seed{seed}"
            out_dir = results_dir / tag
            out_dir.mkdir(exist_ok=True)

            npz_path = find_npz(str(data_dir), alpha, mu, seed)
            if npz_path is None:
                print(f"[SKIP] {tag}: .npz not found (alpha={alpha}, mu={mu}, seed={seed})")
                run_log.append({"tag": tag, "status": "npz_not_found"})
                continue

            print(f"\n{'='*60}")
            print(f"  {tag}")
            print(f"  npz: {npz_path}")
            print(f"  out: {out_dir}")

            print("  > saving kNN baseline …", end=" ", flush=True)
            try:
                save_knn_baseline(npz_path, str(out_dir), args.knn_k)
                print("ok")
            except Exception as e:
                print(f"ERROR: {e}")

            cmd = make_sublime_cmd(
                str(sublime_dir), npz_path, str(out_dir),
                args.epochs, args.ntrials, args.gpu,
            )
            print("  > SUBLIME command:")
            print("    " + " ".join(cmd))

            entry = {"tag": tag, "preset": preset, "alpha": alpha, "mu": mu,
                     "seed": seed, "npz": npz_path, "cmd": cmd}

            if args.dry_run:
                print("  [DRY-RUN] skipping execution")
                entry["status"] = "dry_run"
            else:
                result = subprocess.run(
                    cmd,
                    cwd=str(sublime_dir),
                    capture_output=False,
                    text=True,
                )
                entry["returncode"] = result.returncode
                entry["status"] = "ok" if result.returncode == 0 else "failed"
                print(f"  > returncode: {result.returncode}")

            run_log.append(entry)

    log_path = results_dir / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(run_log, f, indent=2)
    print(f"\nRun log written to: {log_path}")
    n_ok  = sum(1 for e in run_log if e.get("status") == "ok")
    n_all = len(run_log)
    print(f"Completed: {n_ok}/{n_all} runs.")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir",    default="csbm_control/data")
    ap.add_argument("--sublime_dir", default="SUBLIME")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--epochs",  type=int, default=1000)
    ap.add_argument("--ntrials", type=int, default=3)
    ap.add_argument("--knn_k",   type=int, default=15)
    ap.add_argument("--gpu",     type=int, default=0)
    ap.add_argument("--presets", nargs="+", default=PRESETS)
    ap.add_argument("--seeds",   nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    run_suite(parse_args())
