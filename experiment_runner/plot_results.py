from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ------------------------------------------------------------------ style ---
COLORS = {
    "sublime":   "#2166ac",   # blue
    "knn":       "#d73027",   # red
    "random":    "#999999",   # grey
    "adj_true":  "#1a9641",   # green
}
LINESTYLES = {
    "sublime":   "-",
    "knn":       "--",
    "random":    ":",
    "adj_true":  "-.",
}
LABELS = {
    "sublime":   "SUBLIME (learned $S$)",
    "knn":       "kNN-seed (no learning)",
    "random":    "Random (floor)",
    "adj_true":  "Planted $A^*$ (ceiling)",
}

# ---------------------------------------------------------------- helpers ---

def _get(preset_key: str, method: str, metric: str, summary: dict) -> list[float]:
    """Return per-trial values (SUBLIME) or single value (reference methods)."""
    entry = summary["presets"].get(preset_key)
    if entry is None:
        return []
    if method == "sublime":
        return [t[metric] for t in entry.get("sublime_trials", [])
                if t.get(metric) is not None]
    val = entry.get(method, {}).get(metric)
    return [val] if val is not None else []


def _mean_std(vals: list[float]):
    if not vals:
        return float("nan"), float("nan")
    return float(np.nanmean(vals)), float(np.nanstd(vals))


def _plot_line(ax, xs, ys_by_seed: list[list[float]], method: str, **kw):
    """Plot mean±std across seeds for one method."""
    means, stds = [], []
    for vals in ys_by_seed:
        m, s = _mean_std(vals)
        means.append(m)
        stds.append(s)
    means, stds = np.array(means), np.array(stds)
    ax.plot(xs, means, color=COLORS[method], ls=LINESTYLES[method],
            lw=1.8, label=LABELS[method], **kw)
    if method == "sublime" and not np.all(np.isnan(stds)):
        ax.fill_between(xs, means - stds, means + stds,
                        color=COLORS[method], alpha=0.12)


# ------------------------------------------------------------- figure 1 ----

ALPHA_PRESETS = [
    # (preset_name, alpha_value)   — mu=2.0 throughout; order x-axis left→right
    ("decoy",   0.0),
    ("weak",    0.3),
    ("partial", 0.6),
    ("aligned", 1.0),
]
SEEDS = [0, 1, 2]
METRICS = [
    ("intra_frac",  "Intra-community edge fraction\n(chance = 1/C ≈ 0.33)", (0.28, 1.05)),
    ("block_auroc", "Block-recovery AUROC\n(chance = 0.50)",                  (0.45, 1.02)),
]


def figure_alpha_sweep(summary: dict, out_dir: str, fmt: str, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    xs = [a for _, a in ALPHA_PRESETS]

    for ax, (metric, ylabel, ylim) in zip(axes, METRICS):
        for method in ["adj_true", "sublime", "knn", "random"]:
            ys_by_seed = []
            for preset, _ in ALPHA_PRESETS:
                # aggregate over seeds
                vals_this_preset = []
                for seed in SEEDS:
                    key = f"{preset}/seed{seed}"
                    vals_this_preset += _get(key, method, metric, summary)
                ys_by_seed.append(vals_this_preset)
            _plot_line(ax, xs, ys_by_seed, method)

        ax.set_xlabel(r"Feature–structure alignment  $\alpha$", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"decoy\n(α=0)", "weak\n(α=0.3)",
                             "partial\n(α=0.6)", "aligned\n(α=1)"], fontsize=10)
        ax.grid(True, ls=":", alpha=0.4)
        if ax is axes[0]:
            ax.axhline(1 / 3, color="k", ls=":", lw=0.8, alpha=0.5)
        else:
            ax.axhline(0.5, color="k", ls=":", lw=0.8, alpha=0.5)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=len(handles), fontsize=9, framealpha=0.9)
    fig.suptitle(
        "SUBLIME structure recovery vs. feature–structure alignment (μ = 2)\n"
        r"Can SUBLIME learn beyond its feature-kNN seed?  (n=900, C=3, d=64, 3 seeds)",
        fontsize=12, y=1.01,
    )
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    path = os.path.join(out_dir, f"alpha_sweep.{fmt}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ------------------------------------------------------------- figure 2 ----

MU_PRESETS = [
    ("noise",   0.0),
    ("lowsnr",  0.7),
    ("aligned", 2.0),
]


def figure_mu_sweep(summary: dict, out_dir: str, fmt: str, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=False)
    xs = [m for _, m in MU_PRESETS]

    for ax, (metric, ylabel, ylim) in zip(axes, METRICS):
        for method in ["adj_true", "sublime", "knn", "random"]:
            ys_by_seed = []
            for preset, _ in MU_PRESETS:
                vals_this_preset = []
                for seed in SEEDS:
                    key = f"{preset}/seed{seed}"
                    vals_this_preset += _get(key, method, metric, summary)
                ys_by_seed.append(vals_this_preset)
            _plot_line(ax, xs, ys_by_seed, method)

        ax.set_xlabel(r"Feature SNR  $\mu$   (α = 1, aligned)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xlim(-0.15, 2.25)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels(["noise\n(μ=0)", "lowsnr\n(μ=0.7)", "aligned\n(μ=2)"],
                            fontsize=10)
        ax.grid(True, ls=":", alpha=0.4)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=len(handles), fontsize=9, framealpha=0.9)
    fig.suptitle(
        "SUBLIME structure recovery vs. feature SNR  (α = 1, features aligned to communities)\n"
        r"Does the kNN seed already explain the gain?  (n=900, C=3, d=64, 3 seeds)",
        fontsize=12, y=1.01,
    )
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    path = os.path.join(out_dir, f"mu_sweep.{fmt}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ------------------------------------------------------------- figure 3 ----
# Downstream accuracy vs. intra-frac scatter (structure quality vs utility)

def figure_scatter_utility(summary: dict, out_dir: str, fmt: str, dpi: int) -> None:
    """Scatter: downstream test accuracy (y) vs structure intra_frac (x)."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    cmap = plt.get_cmap("plasma")
    alphas_all = sorted({d.get("alpha") for d in summary["presets"].values()})
    norm = matplotlib.colors.Normalize(vmin=0, vmax=2.0)

    for key, entry in summary["presets"].items():
        for t in entry.get("sublime_trials", []):
            x = t.get("intra_frac")
            y = t.get("node_cls_test")
            mu = entry.get("mu", 0)
            if x is not None and y is not None:
                ax.scatter(x, y, color=cmap(norm(mu)), s=60, alpha=0.75,
                           edgecolors="k", linewidths=0.5)

    ax.set_xlabel("Intra-community edge fraction  (structure quality)", fontsize=12)
    ax.set_ylabel("Downstream test accuracy", fontsize=12)
    ax.set_title("Structure quality vs. downstream utility\n(each point = one SUBLIME trial)",
                 fontsize=11)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("μ  (feature SNR)", fontsize=10)
    ax.grid(True, ls=":", alpha=0.4)
    ax.axvline(1/3, color="k", ls=":", lw=0.8, alpha=0.5, label="chance")
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, f"scatter_utility.{fmt}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ------------------------------------------------------------------ main ---

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary",  default="results/metrics_summary.json")
    ap.add_argument("--out_dir",  default="results/figures")
    ap.add_argument("--format",   default="png", choices=["png", "pdf"])
    ap.add_argument("--dpi",      type=int, default=150)
    a = ap.parse_args()

    with open(a.summary) as f:
        summary = json.load(f)

    os.makedirs(a.out_dir, exist_ok=True)
    print(f"Writing figures to: {a.out_dir}/")

    figure_alpha_sweep(summary, a.out_dir, a.format, a.dpi)
    figure_mu_sweep(summary, a.out_dir, a.format, a.dpi)
    figure_scatter_utility(summary, a.out_dir, a.format, a.dpi)

    print("Done.")


if __name__ == "__main__":
    main()