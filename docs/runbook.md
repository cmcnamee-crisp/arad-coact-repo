---
created: 2026-07-24
updated: 2026-07-25
project: gsae / arad
status: phases 0-2 DONE (2b) — raw-φ null, now sparsifying
depends_on: 2026-07-24-15_31-arad-fig4b-reproduced-overcap-filter.md
code: ~/Desktop/sparse_bottlenecks/gsae/arad/
cluster: cmcnamee@login.rc.fas.harvard.edu:/n/ba_lab/Everyone/cmcnamee/sparse_bottlenecks/gsae/arad
---

## PROGRESS (2026-07-25)

**Done:** Phase 0.1 (9b output-score diff), 0.2 (2b over-cap filter → mean 0.5651 vs published ~0.57), Phase 1 (26/26 coact npz on cluster), Phase 2 (`graph_metrics_all_layers.tsv`, 404,046 rows).

**Validation passed:** `[regression] PASS`, max |Δ soft_clustering| = **0** vs the 2026-07-20 TSV. L20 reproduces the 2026-07-10 result exactly: ρ(soft_clustering, gen-success) = **+0.177**.

**RESULT — raw-φ graph is a NULL for both hypotheses.** Joined n=2371 (94.9% coverage), z-scored within layer, SE(ρ)≈0.021:

| metric | ρ | ρ_z | z-decile mean gen-success (D1→D10) |
|---|---|---|---|
| output score | **+0.490** | +0.114 | 0.72 0.77 0.39 0.40 0.36 0.36 0.36 0.43 **0.89 1.00** |
| soft_clustering | −0.021 | −0.020 | 0.67 0.54 0.56 0.55 0.53 0.51 0.55 0.61 0.57 0.59 |
| strength | −0.072 | −0.032 | 0.69 0.59 0.54 0.47 0.51 0.52 0.67 0.65 0.56 0.49 |
| eff_degree | −0.023 | −0.034 | 0.54 0.58 0.67 0.67 0.57 0.45 0.54 0.65 0.53 0.48 |

Output score shows the Fig-4 tail effect (top deciles 0.89/1.00 vs ~0.36 middle) — so the join and the y-axis are sound. Graph metrics: flat, non-monotone, **|ρ| < 0.07** bound. The 2026-07-10 L20 signal was n=99 noise; at L20 the metrics don't even agree in sign (soft_clustering +0.18, strength **+0.15** anti-H2, eff_degree −0.14 pro-H2, all ~1.5σ).

**Why this is not yet a refutation of H2.** Median `eff_degree` ≈ **2000** of ~15.8k alive — the raw φ graph is nearly complete. `strength` sums thousands of tiny positive φ, so it measures "weakly correlated with everything" ≈ firing rate (ρ = 0.33–0.75 per layer). Degree on the raw graph does not mean "how many features I actually coactivate with". That is a measurement failure → **Phase 2b**.

**Useful side finding:** ρ(eff_degree, firing_rate) decays 0.56 (L0) → ~0.00 (L22–24). In the late layers where steering works, eff_degree is orthogonal to firing rate; strength stays confounded at ~0.3. Prefer eff_degree of the two raw metrics.

### Phase 2b RESULT (2026-07-26) — sparsification worked; the null holds

**Sparsification bit.** Mean degree now **5.6–80** across layers/ε (was ~2000 raw). L20 ε=0.05 → φ\*=0.090, mean degree 27.3 — **exactly reproducing the 2026-07-08 L20 receipt** (216,211 edges / 15,777 nodes = 27.4). Dynamic range is real, so degree finally means "how many features I actually coactivate with".

**PRIMARY PRE-REGISTERED TEST — null.** `degree_e0.05`, LOW, z-within-layer, L16–25: n=892, **ρ = +0.021 (+0.63σ)** — and the sign is *opposite* to H2's prediction. Threshold curve sits on the random null at every quantile:

| keep | n | mean gs (kept) | random null |
|---|---|---|---|
| 5% | 50 | 0.884 | 0.869 ± 0.111 |
| 10% | 96 | 0.837 | 0.866 ± 0.077 |
| 20% | 180 | 0.846 | 0.866 ± 0.055 |
| 30% | 268 | 0.836 | 0.866 ± 0.042 |
| 50% | 446 | 0.863 | 0.866 ± 0.027 |

**EXPLORATORY GRID — null.** 4 metrics × 6 graph definitions × 2 scopes: **3 of 48 comparisons exceed 2σ, against a chance expectation of 2.4.** All three are `clustering` on the kNN *control* graphs, all-layers only, and all **negative** — i.e. contradicting H1's predicted direction, and vanishing in the late-layer slice. `degree` flips sign between all-layers (−0.03) and late (+0.02): noise.

**Bound: |ρ| < ~0.07** for every metric × definition, while **output score on the identical population gives ρ = +0.49**. The coactivation graph — embeddedness or independence, raw or sparsified, six definitions — does not predict SAE steerability on gemma-2-2b.

**Caveats to carry into any write-up:**

- **Layers 0–2 are pathological:** φ\* pinned near the grid ceiling (0.19–0.24) with mean degree 271–284, and all four ε collapse to one φ\* — an abrupt percolation transition, possibly a grid-ceiling artifact. Not in the late slice, so it doesn't affect the primary test.
- **L25 ε=0.01 is NaN** (no cut reaches GCC ≥ 0.99).
- **2b only.** 9b (n=4072, late layers L24–41) is the independent higher-power replication.
- The y-axis is gen-success@20 at each feature's own released best factor — a coarse steerability proxy, and the ceiling on what any selector could correlate with.

# Runbook — Co-activation clustering + degree metrics on the Arad Fig-4 feature population

**Goal.** For the exact 100 SAE features/layer used in Arad Fig 4 (gemma-2-2b: 2600 / 26 layers; gemma-2-9b: 4200 / 42 layers), compute per-feature **soft clustering coefficient** (Zhang–Horvath) and **node degree/strength**, z-score within layer, and test each as a steerability selector against a size-matched random null — the same threshold-curve method as Fig 4.

**Hypotheses.**

- **H1 (clustering):** high soft-clustering → better steering. Weak positive at 2b L20 (ρ≈+0.18), *anti*-selected when pooled all-layers → suspected layer confound, hence the z-scoring.
- **H2 (degree, new):** **low** degree/strength → better steering. A more independent feature perturbs fewer entangled directions when amplified.

**Ordering decision.** 2b first (26 layers, cheap, and we have the L20 prior to validate against), then 9b. Both models get run; 2b is the pilot that de-risks the 9b array.

**Conventions.** `[local]` = Mac in `~/Desktop/sparse_bottlenecks/gsae/arad/`. `[cluster]` = login node in `$REMOTE_DIR/arad`. `$L` = layer index.

---

## Phase 0 — Close out the reproduction (local, ~5 min)

### 0.1 Confirm the 9b ground-truth output-score diff

```bash
# [local]
ONLY_RESULTS=1 bash arad_fresh/cluster_download_arad_fresh.sh
python diff_output_scores_9b.py
```

**Produces:** report + scatter comparing our recomputed 9b output scores against Arad's released `gemma2_9b_output_scores.json` (log-ratio, exact-match %, per-layer breakdown).

**Expect:** near-perfect agreement — exact-match high, log-ratio ≈ 0, no per-layer structure. That confirms our top-20 logit-lens set == Arad's, which closes the loop on the over-cap diagnosis (the offset was the features, not the metric). *If it does NOT match:* stop and diagnose before trusting any downstream y-axis; a mismatched top-20 set would also corrupt gen-success.

### 0.2 Build the over-cap-filtered 2b y-axis (apples-to-apples with 9b)

`data/gemma2_2b_gen_success_all.json` is unfiltered: 2600 features, mean 0.711, **102 features > 3**. The 9b y-axis is already filtered (`data_fresh/gemma2_9b_gen_success_all_gt20_le3.json`, 4072). Write a tiny reusable filter rather than another inline one-liner:

```bash
# [local] NEW SCRIPT: apply_overcap_filter.py --in <gs.json> --out <gs.json> --cap 3
python apply_overcap_filter.py \
    --in  data/gemma2_2b_gen_success_all.json \
    --out data_fresh/gemma2_2b_gen_success_all_le3.json --cap 3
```

**Produces:** 2498-key JSON (2600 − 102).

**Expect:** printed mean drops 0.711 → ≈0.565, matching Arad's published 2b baseline (~0.57). That number is the check that the filter is right.

---

## Phase 1 — 2b co-activation graphs, all 26 layers (cluster, GPU)

Already scripted end-to-end. Stage 1 builds the φ graphs, Stage 2 computes soft clustering.

```bash
# [local]
bash cluster_upload_arad.sh

# [cluster]
cd $REMOTE_DIR/arad
sbatch slurm_coact_soft_all.sh
squeue -u $USER
```

**Produces:** `results/coact_2b_pile/coact_l{0..25}.npz` (~0.92 GB each, **~24 GB total — leave on the cluster**) and `figures/2b_pile_edgedef/soft_clustering_all_layers.tsv`.

Each npz holds `firing_counts`, `coact_counts` (binary co-fire, the PRIMARY), `cross_sum` (for continuous Pearson), `act_sum`/`act_sq_sum`, `n_tokens`. Corpus = 500k tokens of `monology/pile-uncopyrighted`, re-streamed once per 6-layer chunk (deterministic order → chunks see identical tokens).

**Expect:** L20 reproduces byte-for-byte-ish the existing `coact_l20.npz` (same corpus, same seed/order) — **check this first**, it validates the whole rebuild. Alive counts (firing rate ∈ (3e-4, 0.99)) should be a few thousand per layer, rising then falling across depth. Runtime ~4–6 h for 26 layers.

**Watch:** the HF auth dance in that script is load-bearing — gemma-2-2b is loaded **cache-only** (`HF_MODEL_LOCAL_ONLY=1`) while the Pile + gemma-scope SAEs go over the wire **anonymously** (the cached OAuth token is expired and 401s even public repos). Don't set a global `HF_HUB_OFFLINE`, that kills `datasets`.

---

## Phase 2 — Degree metrics + pooled metric table (cluster, CPU)

`soft_clustering_all.py` emits only `layer, feature, soft_clustering`. Generalize it to emit the degree metrics from the same φ matrix in one pass.

**NEW SCRIPT: `graph_metrics_all.py`** — same skeleton as `soft_clustering_all.py` (reuse `betweenness_stability.phi_matrix` and `edge_definition.soft_clustering` **verbatim** so numbers stay comparable to the L20 work), adding per alive node `i`, with `W = clip(φ, 0, None)`:

| Column | Definition | Meaning |
|---|---|---|
| `soft_clustering` | Zhang–Horvath, top-`K_SOFT`=200 neighbours | H1 metric (unchanged) |
| `strength` | `s_i = Σ_j W_ij` | WGCNA soft connectivity — **H2 metric** |
| `eff_degree` | `exp(H_i)`, `H_i = −Σ_j p_ij log p_ij`, `p_ij = W_ij / s_i` | how many neighbours the mass is *really* spread over |
| `top_k_mass` | `Σ_{j∈top20} W_ij / s_i` | concentration sanity check |
| `firing_rate` | `p_i` | the confound to regress/inspect against |

```bash
# [cluster]
python graph_metrics_all.py \
    --coact_dir results/coact_2b_pile --model_size 2b --layers all \
    --corr phi --alive_lo 3e-4 --k_soft 200 \
    --out figures/2b_pile_edgedef/graph_metrics_all_layers.tsv
```

**Produces:** one pooled TSV, one row per (layer, alive feature), keyed for the `"<layer>_<feature>"` join used by `reproduce_fig4a.py --soft_all`.

**Expect:** `soft_clustering` column reproduces the existing `soft_clustering_all_layers.tsv` exactly (regression test on the refactor). `strength` will be strongly right-skewed and **strongly correlated with `firing_rate`** — that correlation is the thing z-scoring and the null are there to handle; note ρ(strength, firing_rate) per layer in the log. Expect clear per-layer level shifts in both metrics (the layer confound, visible as separated per-layer distributions).

Then pull just the small files back:

```bash
# [local]
SKIP_NPZ=1 bash cluster_download_arad.sh    # figures/ + TSVs, skips the 24 GB
```

---

## Phase 2b — Degree on SPARSIFIED graphs (cluster, CPU) ← **CURRENT**

The raw-φ null is a measurement problem, not a result. Cut edges first so degree has dynamic range, then re-test. All the machinery already exists in `edge_definition.py` (percolation curve, ε-selector, kNN edges, `local_metrics`) — it had only ever been run on L20.

**Graph definitions:**

- **ε-selected global φ\*** — per layer, the sparsest threshold whose giant component still covers ≥ (1−ε) of alive nodes. This is the principled cross-layer comparison: density matched by *connectivity*, not by a raw φ value. Existing L20 receipts: ε=0.05 → φ\*=0.09, 216k edges, mean degree **27**; ε=0.5 → φ\*=0.18, mean degree **6**. Versus ~2000 raw.
- **per-node kNN (k=10, 50)** — degree-homogenizing by construction, so it's a **control**: if a "degree" effect appears here too, the effect isn't about degree.

**Metrics per node per definition:** `degree`, `weighted_degree`, `clustering`, `clustering_w` (Barrat).

### PRE-REGISTRATION — read before interpreting

4 metrics × 6 definitions × 2 directions ≈ 48 comparisons. Something *will* clear p<0.05 by chance. The primary test is fixed in advance, and is also written into `degree_sparse_all.py`'s docstring and output JSON:

> **PRIMARY: `degree` @ ε=0.05, direction LOW, z-scored within layer, late-layer slice (2b L16–25).**

Everything else is exploratory and gets reported as such.

```bash
# [local]
bash cluster_upload_arad.sh

# [cluster] TIME ONE LAYER FIRST — percolation is ~27 cuts x 16k^2 per layer
cd $REMOTE_DIR/arad
LAYERS=20 TAG=l20 sbatch --time=01:00:00 slurm_degree_sparse.sh

# then, if per-layer time x 26 fits the 8h budget:
MODEL_SIZE=2b sbatch slurm_degree_sparse.sh
```

**Produces:** `figures/2b_pile_edgedef/degree_sparse_all_layers.tsv` (one row per alive feature, one column per metric×definition) and `..._all_layers.json` — the per-layer ε→φ\* map with edge counts, GCC and mean degree.

**Check the JSON receipt before touching the TSV.** The job prints it as a table. Expect mean degree in the **5–50** range across layers and ε values, and φ\* varying by layer (that variation is exactly why the ε-selector rather than a fixed φ). **If mean degree comes back in the hundreds or thousands, the sparsification didn't bite** and the phi grid needs to extend higher than 0.30 — no point running Phase 4 until it does.

**Expect:** genuinely uncertain. Sparsification gives degree real variance and decouples it from firing rate, so H2 gets a fair test for the first time. But the raw-φ null was flat with no tail structure, and sparsification reweights rather than creates signal — a second null is at least as likely. Either outcome is publishable as a bound on the coactivation-steering link.

**Then re-run Phase 4** with `--metrics figures/2b_pile_edgedef/degree_sparse_all_layers.tsv --metric_col degree_e0.05 --direction low`.

---

## Phase 3 — 9b replication, 42 layers (cluster, GPU array) ← **CURRENT**

Independent higher-power replication of the 2b null: n=4072 vs 2371, late layers L24–41, where Arad's Fig 5 says the steering effect is strongest.

9b is `d_model` 3584 with the same 16k-wide SAEs, so the φ matrices are the same 16384² size — the cost is the model forward pass and 42× the disk. One layer per task, not one `--layers all` process: at 9b that would hold a ~37 GB float32 model across 7 chunk passes, and one failed layer would cost a full rerun.

**`slurm_coact_9b_array.sh` runs all three stages inside each task**, so the ~39 GB of npz never moves:

1. `build_coact.py` → `results/coact_9b_pile/coact_l$L.npz` (GPU)
2. `graph_metrics_all.py` → raw-φ metrics, per-layer TSV (CPU)
3. `degree_sparse_all.py` → sparsified-graph metrics, per-layer TSV + receipt (CPU)

```bash
# [local]
bash cluster_upload_arad.sh

# [cluster]
bash warm_cache_9b.sh                        # login node, once, if cache lapsed
sbatch --array=41 slurm_coact_9b_array.sh    # SMOKE: one late layer, end to end
# check the receipt, then:
sbatch slurm_coact_9b_array.sh               # all 42
python merge_graph_metrics.py --model_size 9b

# [local]
SKIP_NPZ=1 bash cluster_download_arad.sh
```

**Disk:** 42 × ~0.92 GB ≈ **39 GB** — check quota before submitting. `KEEP_NPZ=0` deletes each npz after its metrics are computed (~1 GB peak) at the cost of a full rebuild for any re-analysis.

**φ grid raised to 0.45 for 9b** (`PHI_HI`, default in the script). On 2b, layers 0–2 pinned φ\* at the 0.30 ceiling with mean degree ~271 and all four ε collapsing to one value. The extra headroom should let the early layers resolve; **check the receipt to confirm they no longer sit at the ceiling.**

**Expect:** ~20–60 min per task (one 500k-token pass, single layer). Alive counts ~15–16k/layer as on 2b. Failure modes: (a) the pile stream must be online while the gated 9b model is cache-only — the three-way HF split is in the script preamble; (b) if a task OOMs on the dense 16384² accumulate, build φ in row-blocks per `hard_clustering.py`.

`merge_graph_metrics.py` reports missing layers with a ready-to-paste resubmit line rather than silently pooling a short table.

**Then Phase 4** on `figures/9b_pile_edgedef/*_all_layers.tsv` with `--gen_success data_fresh/gemma2_9b_gen_success_all_gt20_le3.json`, late slice `--layers 24-41`. Same pre-registered primary test: `degree_e0.05`, LOW, z-scored within layer.

**Prediction, stated in advance:** given the 2b null across 6 graph definitions, the 9b replication should also come back null — |ρ| < 0.07 with output score at ρ ≈ +0.4–0.5 on the same population. A *positive* 9b result after a 2b null would need a model-specific mechanism, not a post-hoc story.

---

## Phase 4 — Test the metrics as steerability selectors (local, CPU, fast)

**NEW SCRIPT: `selector_curve.py`** — generalize `reproduce_fig4a.pooled_fig4a()` (don't fork it; import the null machinery) to take an arbitrary metric column with:

- `--metric_col {soft_clustering,strength,eff_degree}`
- `--direction {high,low}` — keep `metric >= tau` or `metric <= tau`. **H2 needs `low`.**
- `--zscore_within_layer` — standardize the metric per layer before pooling thresholds.
- `--layers <spec>` — for the late-layer slice.
- Same output as Fig 4: magenta kept-set mean gen-success vs green size-matched random null (±1σ, 500 draws), dotted grey = unfiltered mean.

### 4.1 Calibration panel — reproduce the known-good selector through the new code path

```bash
# [local]
python selector_curve.py --model 2b \
    --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
    --output_scores data/gemma2_2b_output_scores.json \
    --metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
    --metric_col output_score --direction high --n_thresh 50 --n_rand 500 \
    --out figures/2b_coact_selectors/calib_output_score_2b.png
```

**Expect:** the reproduced Fig 4a curve — 0.01 threshold filters ~64% of features, mean gen-success rises from ≈0.565 toward ~1.1–1.5 in the tail, tight flat null. **If this doesn't reproduce, the new script is wrong, not the hypothesis.** Gate everything below on it.

### 4.2 H1 — soft clustering, raw vs z-scored

```bash
# [local]
for Z in "" "--zscore_within_layer"; do
python selector_curve.py --model 2b \
    --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
    --metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
    --metric_col soft_clustering --direction high $Z \
    --n_thresh 50 --n_rand 500 \
    --out "figures/2b_coact_selectors/h1_softclust_2b${Z:+_z}.png"
done
```

**Expect:** raw/pooled reproduces the known **anti-selection** (kept-set curve at or below the null). Z-scored is the real test — if the anti-selection was a layer confound, the z-scored curve should move to flat-or-positive. A z-scored curve that stays negative is a genuine negative result for H1 and should be recorded as such.

### 4.3 H2 — degree/strength, both directions

```bash
# [local]
for COL in strength eff_degree; do
for DIR in low high; do
python selector_curve.py --model 2b \
    --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
    --metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
    --metric_col $COL --direction $DIR --zscore_within_layer \
    --n_thresh 50 --n_rand 500 \
    --out figures/2b_coact_selectors/h2_${COL}_${DIR}_2b.png
done; done
```

**Expect:** running **both** directions is the honest version of the test — one of them will rise by construction if the metric carries signal, and the pair tells you sign vs. magnitude. **H2 passes iff `--direction low` rises above the null and `high` does not.** Effect should be smaller than output score's; treat "rises above the ±1σ band across a contiguous threshold range" as the bar, not a single lucky point.

### 4.4 Late-layer slice

```bash
# [local] Arad Fig 5: the steering effect concentrates late — 2b 16–25, 9b 24–41
python selector_curve.py --model 2b --layers 16-25 \
    --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
    --metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
    --metric_col strength --direction low --n_thresh 50 --n_rand 500 \
    --out figures/2b_coact_selectors/h2_strength_low_2b_L16-25.png
```

**Expect:** if the degree effect is real it should be *stronger* here than all-layers, matching where Arad's steering effect lives. n drops to ~1000, so the null band widens — read significance off the band, not the gap.

### 4.5 Repeat 4.2–4.4 for 9b

Same commands with `--model 9b`, `--gen_success data_fresh/gemma2_9b_gen_success_all_gt20_le3.json`, `--metrics figures/9b_pile_edgedef/graph_metrics_all_layers.tsv`, `--layers 24-41`.

**Expect:** 9b is the stronger test — n=4072 vs 2498, and the paper's effect is cleaner there. A hypothesis that holds on 2b but not 9b (or vice versa) is a result worth its own figure, not something to average away.

---

## Phase 5 — Deliverable + verification

### 5.1 Summary figure

```bash
# [local] NEW: fig_selectors_grid.py
python fig_selectors_grid.py \
    --panels output_score soft_clustering strength \
    --models 2b 9b --zscored --out figures/coact_selectors_grid.png
```

**Produces:** 2×3 grid — rows = model, columns = selector — each panel kept-set vs random null, output score as the calibrated leftmost reference.

### 5.2 Verification checklist

Run these before believing any of it:

1. **L20 φ regression** — rebuilt `coact_l20.npz` matches the 2026-07-06 file (alive count, `n_tokens`, a few φ entries).
2. **Refactor regression** — `graph_metrics_all.py`'s `soft_clustering` column == the old `soft_clustering_all_layers.tsv`.
3. **Filter check** — 2b `_le3` mean = 0.565 (published ~0.57); 9b `_le3` mean = 0.489 (published ~0.49).
4. **Calibration check** — 4.1 reproduces Fig 4a through the new code path.
5. **Null sanity** — the random-null curve must be *flat* in every panel. A sloping null means the size-matching or the join is broken.
6. **Join coverage** — log how many of the 2600/4200 Fig-4 features survive the alive-mask join. A large loss (features below `alive_lo`) biases the population and must be reported.
7. **Confound audit** — per-layer ρ(metric, firing_rate) and ρ(metric, output_score). If degree is just a proxy for firing rate or output score, say so; the interesting claim is *incremental* signal.

### 5.3 Log the session

```bash
# [local]  /compress  → vault projects/gsae/session-logs/
```

---

## Scripts to write (all new, in `gsae/arad/`)

| Script | Phase | Job |
|---|---|---|
| ~~`apply_overcap_filter.py`~~ | 0.2 | ✅ done — drop gen-success > cap, report mean |
| ~~`graph_metrics_all.py`~~ | 2 | ✅ done — pooled TSV: soft_clustering + strength + eff_degree + firing_rate |
| ~~`slurm_graph_metrics.sh`~~ | 2 | ✅ done — CPU job + automated soft_clustering regression test |
| ~~`degree_sparse_all.py`~~ | 2b | ✅ done — ε-selected + kNN graphs, degree/clustering per node |
| ~~`slurm_degree_sparse.sh`~~ | 2b | ✅ done — 8h job + dynamic-range receipt table |
| ~~`slurm_coact_9b_array.sh`~~ | 3 | ✅ done — 42-task array, all three stages per task |
| ~~`merge_graph_metrics.py`~~ | 3 | ✅ done — per-layer TSVs → pooled, reports missing layers |
| `selector_curve.py` | 4 | arbitrary metric column, direction, z-scoring, layer slice |
| `fig_selectors_grid.py` | 5.1 | 2×3 deliverable figure |

## Resource summary

| | 2b | 9b |
|---|---|---|
| Layers × features | 26 × 100 = 2600 | 42 × 100 = 4200 |
| Coact npz | ~24 GB | ~39 GB (cluster only) |
| GPU time | ~4–6 h, 1 job | ~30–60 min × 42 array tasks |
| Metrics (CPU) | minutes/layer | minutes/layer |
| Selector tests | seconds, local | seconds, local |
