# CSBM-Control: a controlled dataset for SUBLIME (unsupervised deep GSL)

A synthetic, ground-truth-equipped dataset for stress-testing the *structure
inference* claims of **SUBLIME** — Liu et al., *Towards Unsupervised Deep Graph
Structure Learning*, WWW'22 ([paper](https://arxiv.org/abs/2201.06367),
[code](https://github.com/TrustAGI-Lab/SUBLIME)).

This repository contains **only the dataset and its generator** (the blog
write-up is a separate later step).

---

## 1. The property being controlled

SUBLIME learns a graph `S` from data with no labels, by contrastively aligning
a *learner view* (a graph built from feature similarity) with an *anchor view*.
In the **structure inference** setting (no input graph), the official code sets

```python
anchor_adj_raw = torch.eye(features.shape[0])   # main.py
```

i.e. the anchor view carries **no structure**. Consequently the *only* source
of structural signal is **pairwise feature similarity** (a cosine-kNN graph and
metric-learning learners). The paper nonetheless claims the learned graph
"reflects the underlying correlations among data samples" and "uncovers implicit
relations between samples."

> **Controlled question.** Against a *known* planted graph, does SUBLIME's
> bootstrapping–contrastive mechanism recover the latent community structure
> *beyond the feature-kNN graph it is seeded with*, and how does that ability
> depend on how strongly the structure is encoded in the features?

This mirrors the lecture's recurring control logic — *isolate the reason for an
empirical gain*, and include degenerate baselines that should fail. The
graph-learning analogue of "frame-counting is hard to beat" already appears in
the literature: SLAPS (Fatemi et al., NeurIPS'21), which SUBLIME builds on,
reports that a plain **kNN-GCN beats learned-structure models on `Digits`**
because "the initial kNN structure is already a good structure."

**Why it is the right property.** A contextual stochastic block model
(Deshpande, Montanari, Mossel & Sen, NeurIPS'18) makes precise that latent
communities are identifiable from *features* only to the extent features
correlate with them; recovering structure orthogonal to features requires the
graph itself. By generating data where we independently tune (i) how aligned
features are with the planted communities and (ii) the feature signal-to-noise,
we can place SUBLIME anywhere on this spectrum and read off, with ground truth,
whether the mechanism adds anything over its kNN seed. Related: *Is Homophily a
Necessity for GNNs?* (Ma et al., ICLR'22) on the homophily assumption baked into
feature-similarity graphs.

---

## 2. Generator

`csbm_control.py` — a contextual SBM with two independent dials:

| symbol | name | effect |
|---|---|---|
| `alpha ∈ [0,1]` | feature–structure **alignment** | fraction of nodes whose feature cluster equals their true SBM community; the rest are assigned a cluster drawn *independently* of their community, so feature clusters cut **across** the communities |
| `mu ≥ 0` | feature **SNR** | centroid scale; with `sigma=1`, `mu` is the cluster-separation ratio (`mu=0` ⇒ pure-noise features) |

Held fixed across the suite: the planted graph `A*` (homophilic SBM,
`p_in=0.04`, `p_out=0.004`, label-homophily ≈ 0.83), so only the *features*
change between presets — the alignment factor is isolated.

Per instance we store: `features (n×d)`, `labels` (true community `y`),
`feature_group` (the possibly-decoy cluster `g`), `adj_true` (`A*`), and
`train/val/test` masks (planetoid-style, used only for the downstream metric).

### Preset suite (`data/`, 3 seeds each)

| preset | α | μ | what it isolates |
|---|---|---|---|
| `aligned` | 1.0 | 2.0 | features encode the true communities — kNN already solves it |
| `partial` | 0.6 | 2.0 | features partially informative |
| `weak`    | 0.3 | 2.0 | mostly decoy grouping |
| `decoy`   | 0.0 | 2.0 | **crisp** feature clusters statistically **independent** of `A*` |
| `lowsnr`  | 1.0 | 0.7 | aligned but faint signal |
| `noise`   | 1.0 | 0.0 | no feature information (degenerate floor) |

Reference recovery of the **feature-kNN seed** against the planted communities
(seed 0; `intra_frac` = fraction of seed edges that are within a true community,
chance = 1/3 ≈ 0.33). These ship in `data/manifest.json`:

| preset | kNN intra-frac | features→true-`y` acc |
|---|---|---|
| aligned | **1.00** | 1.00 |
| partial | 0.60 | 0.68 |
| weak    | 0.39 | 0.45 |
| decoy   | 0.33 (chance) | 0.32 (chance) |
| lowsnr  | 1.00 | 1.00 |
| noise   | 0.34 (chance) | 0.36 (chance) |

---

## 3. Examples

- `figures/feature_space.png` — PCA of features. In **decoy**, points form three
  clean clusters by `g` (bottom row) but each cluster mixes all three true
  communities (top row): a feature-only learner will confidently build a crisp
  graph that has nothing to do with `A*`.
- `figures/structure_recovery.png` — adjacency matrices ordered by true
  community: `A*` (block-diagonal), the kNN seed under **aligned** (recovers the
  blocks), and under **decoy** (structureless).

---

## 4. Evaluation protocol (for the experiments)

Treat each method's output graph as an edge scorer and measure, against ground
truth (decoupled from downstream accuracy):

1. **Intra-community edge fraction** at matched sparsity (top-`k`) — the
   headline metric; it is exactly the paper's own Fig. 6 intra/inter-class
   analysis, but against the *known* communities. Chance = 1/`C`.
2. **Block-recovery AUROC/AP** of the (weighted) learned `S` predicting whether
   two nodes share a community (`block_recovery_scores`).
3. **Downstream node-classification accuracy** (SUBLIME's own metric) for
   continuity, to show where structure-recovery and accuracy dissociate.

**Baselines / degenerate controls** (the "should-fail" anchors):

- `A*` fed to the same GCN — the ceiling.
- raw cosine-kNN graph, **no structure learning** — tests whether SUBLIME's
  mechanism is *necessary* (is it just re-weighting its seed?).
- random graph at matched density, and identity — chance floors.

Run SUBLIME across the `alpha` sweep and the degenerate presets; the dataset is
designed so that the kNN seed and SUBLIME should coincide at `alpha=1`
(mechanism unnecessary), and the `decoy`/`noise` presets establish the floor a
feature-only method cannot cross.

---

## 5. Usage

```bash
# regenerate the full suite (deterministic)
python csbm_control.py --out data --seeds 0 1 2

# custom instance
python -c "import csbm_control as c; \
inst=c.generate(c.CSBMConfig(n=1200,c=4,alpha=0.5,mu=1.5,seed=7)); \
c.save_npz(inst,'data')"

# render example figures
python visualize.py

# validate (numpy only)
python sublime_loader.py
```

Plugging into the official SUBLIME repo is a two-line patch — see the header of
`sublime_loader.py`.

## Files
```
csbm_control.py    generator + reference metrics (CLI)
sublime_loader.py  drop-in loader returning SUBLIME's 8-tuple (+ integration notes)
visualize.py       example figures
data/              18 .npz instances + manifest.json
figures/           feature_space.png, structure_recovery.png
requirements.txt
```

## References
- Liu et al. *Towards Unsupervised Deep Graph Structure Learning.* WWW 2022.
- Deshpande, Montanari, Mossel, Sen. *Contextual Stochastic Block Models.* NeurIPS 2018.
- Fatemi, El Asri, Kazemi. *SLAPS: Self-Supervision Improves Structure Learning for GNNs.* NeurIPS 2021.
- Ma, Liu, Shah, Tang. *Is Homophily a Necessity for Graph Neural Networks?* ICLR 2022.
