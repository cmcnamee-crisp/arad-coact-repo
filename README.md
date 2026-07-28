# Coactivation-graph structure does not predict SAE steerability

A reproduction of Figures 3, 4a/4b and 6 from Arad et al., *SAEs Are Good for
Steering — If You Select the Right Features* ([arXiv:2505.20063](https://arxiv.org/abs/2505.20063)),
extended with a pre-registered test of whether **coactivation-graph structure**
predicts which SAE features steer well.

**Result: a clean null.** Across two models, six graph definitions, two null
constructions and two layer slices, no coactivation-graph metric predicts
generation success — bound **|ρ| < 0.07** — while output score on the identical
feature population reaches **ρ = +0.49** and separates from a layer-matched
baseline at **+9σ**.

Along the way the reproduction turned up two things about the original analysis
that are worth their own mention: the published Fig-4 baselines can only be
matched by **excluding features above the coherence cap**, and most of Fig 4a's
apparent lift is **layer composition** rather than within-layer selection.

---

## The hypotheses

Both were registered before the data was collected (`src/degree_sparse_all.py`
docstring, and `docs/runbook.md`):

- **H1 (embeddedness).** Features with high coactivation clustering steer better.
  Motivated by a ρ = +0.18 signal at gemma-2-2b layer 20 on n=99.
- **H2 (independence).** Features with *low* degree steer better — a more
  independent feature should perturb fewer entangled directions when amplified.

**Pre-registered primary test:** `degree` at ε=0.05, direction LOW, z-scored
within layer, late layers (2b L16–25 / 9b L24–41).
**Result: ρ = +0.021 (+0.63σ)** on 2b — null, and the sign is opposite to H2's
prediction. 9b agrees.

The L20 signal that motivated H1 was n=99 noise: at n=2371 it is ρ = −0.02, and
the three metrics do not even agree in sign at L20.

---

## Headline numbers

Deviation from a **layer-matched** baseline at Arad's τ=0.01, all layers:

| selector | 2b (n=2371) | 9b (n=4022) |
|---|---|---|
| **Output score** | **+9.2σ** | **+11.8σ** |
| Soft clustering (raw φ) | −1.2σ | −1.6σ |
| Strength Σφ (raw φ) | −2.1σ | −0.4σ |
| Degree @ ε=0.05 | −1.8σ | −2.2σ |
| Clustering @ ε=0.05 | −1.9σ | −0.1σ |

Max deviation anywhere across all 70 thresholds and both filter directions:
≤2.8σ (2b) and ≤3.1σ (9b) for every graph metric.

Association with generation success, `analysis/wrapup_stats.py [3]`:

| metric | ρ pooled | ρ within-layer | 
|---|---|---|
| output score | +0.490 | **+0.347** |
| soft clustering | −0.021 | −0.071 |
| strength Σφ | −0.072 | −0.070 |
| degree @ ε=0.05 | +0.035 | −0.029 |
| clustering @ ε=0.05 | −0.020 | −0.049 |

---

## Why the null is believable

A null is only as good as its controls. Five, each reproducible from the shipped
data:

**1. A working positive control.** Output score, measured on the identical
population through the identical code path, lands at +9σ. The pipeline can
detect a real selector.

**2. Layer-matched baseline.** Layer is the confound: output score is strongly
depth-graded (ρ(layer, ·) = +0.61) and so is the outcome (+0.36). A pooled null
is blind to composition, so *any* depth-correlated selector beats it for free.
`fig4_selector_grid.py --null stratified` draws the same number of features
**per layer** as the kept set. Both versions ship; the difference is the
confound made visible.

**3. Threshold robustness.** The ε-selector picks φ\* per layer as the sparsest
cut whose giant component still covers ≥(1−ε) of alive nodes. Across ε = 0.1 →
0.01 — a 3× swing in mean degree — the degree ranking is invariant (median
within-layer ρ = 0.93–0.98). The null isn't an artifact of where the graph was
cut.

**4. Not measurement attenuation.** Sparse φ estimates could attenuate a real
correlation toward zero. Splitting by firing-rate quartile, the best-measured
quartile is as flat as the worst — no monotone recovery of signal as measurement
quality improves.

**5. Independent replication.** 9b is a separate model at 1.7× the sample size,
and the prediction of a null was recorded in the runbook before the data landed.

---

## Two findings about the original analysis

**The coherence cap acts as a feature filter.** Our first Fig 4a/4b recreations
sat ~1.22× above the published curves — a constant multiplicative offset that
moved the random baseline too. Cause: the ~3% of features whose generation
success exceeds the paper's coherence cap of 3 *at their own released optimal
factor* (102/2600 for 2b, 128/4200 for 9b, concentrated in late layers).
Excluding them collapses the offset to ~1.00 and reproduces the published
baselines (2b 0.565 vs ~0.57; 9b 0.489 vs ~0.49). Ruled out first: global
normalization, perplexity, feature set, dtype, k, generation length.

**Most of Fig 4a's lift is depth, not selection.** Against a pooled null,
output score at τ=0.01 gives 0.93 vs 0.57. Against a layer-matched null the
baseline rises to 0.81 — because output score preferentially selects later
layers, and later layers steer better. The genuine within-layer effect is
+9.2σ: decisively real, but smaller than the published framing implies.

---

## Where the extreme-degree features live

The one thing that looked like a signal: in 2b late layers, the very highest
degree features have mean gen-success 1.311 vs a population 0.866. It does not
survive.

- It is **nine features**, six of them in the final layer, spanning 0.22–2.88.
- Layer-matched permutation test: **z = +0.96, one-sided p = 0.17**. Only
  top-20 clears p<0.05 (p=0.033), non-monotonically, in a family of five cutoffs
  across two models.
- **It does not replicate.** 9b has 65 features at degree ≥200; their mean
  gen-success is 0.737 against a late-layer population mean of 0.767 — slightly
  *below*.
- Depth explains it: in the depth × degree grid, rows move a lot and columns
  barely. At 2b L25 the highest degree quartile is the *worst* (0.94 vs 1.46).

**Where the global degree extremes actually are:** all 24 of 2b's features above
the global p99 degree sit in layers 0, 1 and 2 — the layers where the ε-selector
pinned φ\* at the grid ceiling. Those layers have median degree 1–2 but p90 of
1700–2100: a hub-and-spoke graph, not a typical sparse one. This reconciles the
two figures — Fig 3 plots the *median*, which is lowest in early layers, while
the all-layers Fig 4 degree panel's high-threshold tail is composed *entirely*
of early-layer hubs, which is why its mean-layer line turns downward. Those hubs
steer badly (mean gen-success 0.344 vs 0.568). **Treat early-layer degree as a
graph-construction artifact**, not a finding — see Limitations.

---

## Reproducing

```bash
pip install -r requirements.txt
bash make_figures.sh          # every figure, from shipped data, ~2 min
python analysis/wrapup_stats.py --model 2b
python analysis/wrapup_stats.py --model 9b
```

No GPU, no model download, no cluster. `data/` holds the metric tables
restricted to the Arad Fig-4 feature population (2 MB); the figure scripts join
against the gen-success keys and never iterate the tables, so subsetting gives
byte-identical output — asserted by `verify_release_data.py`, not assumed.

### Full pipeline (cluster, from scratch)

```bash
# 1. coactivation graphs — 500k tokens of monology/pile-uncopyrighted
sbatch slurm/slurm_coact_soft_all.sh       # 2b, 26 layers, one job
sbatch slurm/slurm_coact_9b_array.sh       # 9b, 42-task array

# 2. metrics from the phi matrices  (pure numpy/igraph, no GPU)
sbatch slurm/slurm_graph_metrics.sh        # raw-phi: soft clustering, strength, eff degree
sbatch slurm/slurm_degree_sparse.sh        # sparsified: eps-selected + kNN control
python src/merge_graph_metrics.py --model_size 9b

# 3. steerability y-axis (only needed if not using released values)
sbatch slurm/slurm_gen_success_9b_array.sh
python src/apply_overcap_filter.py --in <gs>.json --out <gs>_le3.json --cap 3
```

Storage: the φ matrices are ~0.92 GB per layer (24 GB for 2b, 39 GB for 9b).
`KEEP_NPZ=0` on the 9b array deletes each after its metrics are computed.

---

## Layout

```
src/            pipeline: coactivation extraction, graph metrics, filters
figures_src/    one script per figure
slurm/          cluster job scripts (FASRC/SLURM; edit account + env paths)
analysis/       wrapup_stats.py — every number in this README
data/           metric tables (population subset), scores, receipts
results/        generated figures
docs/           runbook with the full experimental history
```

| figure | script | what it shows |
|---|---|---|
| Fig 3 | `fig3_metrics_by_layer.py` | depth profile of each metric, raw units |
| Fig 4a/4b | `fig4_selector_grid.py` | threshold vs gen-success, 5 selectors, both directions, both nulls |
| Fig 6 | `scatter_output_vs_metric.py` | output score vs each metric, linear-linear and log-log |
| — | `selector_curves.py` | x = fraction kept, the budget-matched view |

---

## Limitations

- **Early layers are not trustworthy.** In 2b layers 0–2 and 9b layers 0/3/4 the
  ε-selector pinned φ\* at the top of the search grid, producing hub-and-spoke
  graphs with mean degree 271–376 against ~27 elsewhere. All conclusions rest on
  the late-layer slices, but early-layer degree values should not be used.
- **Population coverage is 91%.** Of 2600/4200 Arad features, the over-cap filter
  removes 102/128 and the coactivation alive-mask (firing rate > 3e-4, i.e. >150
  firings in 500k tokens) removes a further 127/50. The dropped features are rare,
  not dead — at 2b L20 exactly one of 100 falls below, having fired 117 times.
  More tokens would recover them.
- **One corpus.** All graphs are built on 500k tokens of the Pile. A different
  distribution could give a different coactivation structure.
- **Binary φ only.** `cross_sum` is recorded in the npz for a continuous Pearson
  variant, but every result here uses the binary φ-coefficient.
- **gen-success@20 is a coarse proxy** for steerability, and is the ceiling on
  what any selector could correlate with here.

## Citation

Arad, Y., et al. *SAEs Are Good for Steering — If You Select the Right Features.*
arXiv:2505.20063. Original code: https://github.com/yoavgur/saes-are-good-for-steering

Coactivation extension: this repository.
