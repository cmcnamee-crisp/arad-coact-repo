"""fig4_selector_grid.py — Arad Fig 4a framing, extended to our coactivation
metrics: threshold on the x-axis, mean Gen. Success@20 of the kept set on the y,
pooled random null (Cam 2026-07-26).

Faithful to the published figure, deliberately:
  * x = RAW selector threshold, log, 1e-10 .. 1   (Arad's x_floor is 1e-10)
  * y = mean generation success@20 of the kept features
  * green = POOLED random subset of the same size (Arad's null)
  * NO z-scoring — raw values, pooled across layers, exactly as published
  * top row keeps ABOVE the threshold (Arad's direction), bottom row BELOW

Panel (0,0) is therefore a straight reproduction of Fig 4a; every other panel is
the same operation with a coactivation-graph metric swapped in as the selector,
so the comparison is head-on.

*** KNOWN CONFOUND — the pooled null does not control layer composition. ***
Selectors that concentrate in late layers inherit those layers' high gen-success
for free, because the pooled null resamples the whole population regardless of
layer. Late layers really do steer better (Arad Fig 5), so this inflates ANY
depth-correlated selector — including output score itself, which is part of why
Fig 4a's rise is so large. The layer-stratified-null version of this comparison
(the confound-controlled test) is selector_curves.py --null stratified; there,
output score still separates at ±8σ while every graph metric stays inside ±2.7σ.
Read this figure as "reproduces the published analysis", not as "the causal
test".

To put metrics with incomparable units on one 1e-10..1 axis, every selector
EXCEPT output score is min-max scaled to [0,1] over the joined population
(output score is already a [0,1] score and is left untouched, so panel (0,0)
stays a literal reproduction).

NOTE ON DISCRETENESS: binary degree is an INTEGER, so after min-max its values
are exactly k/max(degree) — a discrete ladder, not a continuum. For 2b
degree_e0.05 max=2256, so the smallest nonzero rung is 1/2256 = 4.4e-4 and
NOTHING lies between 1e-10 and 4.4e-4 except the features with degree exactly 0.
The flat left region of a degree panel is that zero-degree set alone, not a
selection effect. A rank-matching transform was tried to spread the metrics over
the full axis, but it required breaking the heavy ties of an integer metric
arbitrarily (argsort assigns tied features distinct x positions, so a threshold
slices a tie group at random). Min-max keeps ties as ties, which is the honest
representation even though it wastes axis.

Usage:
    python fig4_selector_grid.py \
        --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
        --output_scores data_fresh/gemma2_2b_output_scores.json \
        --raw_metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
        --sparse_metrics figures/2b_pile_edgedef/degree_sparse_all_layers.tsv \
        --out figures/2b_coact_selectors/fig4_selector_grid_2b.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# (column, source, short label, hypothesis direction)
PANELS = [
    ("output_score", "os", "Output score\n(Arad Fig 4a)", None),
    ("soft_clustering", "raw", "Soft clustering\n(raw φ, H1)", "high"),
    ("strength", "raw", "Strength Σφ\n(raw φ, H2)", "low"),
    ("degree_e0.05", "sparse", "Degree @ ε=0.05\n(sparsified) ★PRIMARY", "low"),
    ("clustering_e0.05", "sparse", "Clustering @ ε=0.05\n(sparsified, H1)", "high"),
]
THRESH = np.geomspace(1e-10, 1.0, 70)
MIN_KEEP = 5
NOISY_KEEP = 30          # shade where the kept set is smaller than this


def load_tsv(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(int(r["layer"]), int(r["feature"]))] = r
    return out


def _null_moments(y, groups, counts):
    """Exact mean and sd of the mean of a stratified without-replacement draw.

    groups: {label -> index array of that stratum's members}
    counts: {label -> how many to draw from that stratum}

    Sampling c from a population of N without replacement gives the sample mean
    variance s²/c · (N−c)/(N−1) (finite-population correction). Strata are
    independent, so
        M    = Σ c_L µ_L / k
        Var  = (1/k²) Σ c_L s²_L (N_L − c_L)/(N_L − 1)
    Computed in closed form rather than simulated: exact, instant, and free of
    Monte-Carlo wobble in the band (which matters here, because the whole
    question is whether a curve sits inside the band).

    With one stratum containing everything, this reduces to the pooled null.
    """
    k = sum(counts.values())
    num_mean = 0.0
    var = 0.0
    for L, c in counts.items():
        if c <= 0:
            continue
        vals = y[groups[L]]
        N = len(vals)
        num_mean += c * vals.mean()
        if N > 1:
            s2 = vals.var()                      # population variance, ddof=0
            var += c * s2 * (N - c) / (N - 1)
    return num_mean / k, np.sqrt(var) / k


def curve(sel, y, lay, direction, null="stratified"):
    """Mean y of the kept set vs the random null, as a function of threshold.

    null="pooled"      — Arad's null: draw k features from the whole population.
        Blind to layer composition, so a selector that merely drifts toward late
        (high-gen-success) layers beats it for free.
    null="stratified"  — draw the SAME NUMBER PER LAYER as the kept set, so
        layer composition cancels and only within-layer selection can move the
        curve off the band.
    """
    if null == "pooled":
        groups = {0: np.arange(len(y))}
        lab = np.zeros(len(y), dtype=int)
    else:
        lab = lay
        groups = {L: np.where(lay == L)[0] for L in np.unique(lay)}

    km, nm, ns, kn, ml, kse = [], [], [], [], [], []
    for t in THRESH:
        keep = sel >= t if direction == "high" else sel <= t
        k = int(keep.sum())
        kn.append(k)
        if k < MIN_KEEP:
            km.append(np.nan); nm.append(np.nan); ns.append(np.nan)
            ml.append(np.nan); kse.append(np.nan)
            continue
        km.append(y[keep].mean())
        # SE of the kept-set mean itself. The null had a band from the start but
        # the estimate did not, which made small kept sets look far more precise
        # than they are: at k=9 the SE is ~0.3 gen-success units.
        kse.append(y[keep].std(ddof=1) / np.sqrt(k) if k > 1 else np.nan)
        ml.append(lay[keep].mean())
        counts = {L: int((lab[keep] == L).sum()) for L in np.unique(lab[keep])}
        m, s = _null_moments(y, groups, counts)
        nm.append(m); ns.append(s)
    return (np.array(km), np.array(nm), np.array(ns), np.array(kn),
            np.array(ml), np.array(kse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_success", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--raw_metrics", required=True)
    ap.add_argument("--sparse_metrics", required=True)
    ap.add_argument("--layers", default="all", help='"all" or "16-25"')
    ap.add_argument("--null", choices=["stratified", "pooled"],
                    default="stratified",
                    help="stratified = layer-matched baseline (same number of "
                         "features drawn PER LAYER as the kept set); pooled = "
                         "Arad's published null, blind to layer composition")
    ap.add_argument("--model", default="gemma-2-2b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = load_tsv(args.raw_metrics)
    spa = load_tsv(args.sparse_metrics)
    gs = json.load(open(args.gen_success))
    os_ = json.load(open(args.output_scores))

    keep_layers = None
    if args.layers != "all":
        lo, hi = args.layers.split("-")
        keep_layers = set(range(int(lo), int(hi) + 1))

    lay, y, cols = [], [], {c: [] for c, *_ in PANELS}
    for k, v in gs.items():
        L, f = map(int, k.split("_"))
        if keep_layers is not None and L not in keep_layers:
            continue
        if (L, f) not in raw or (L, f) not in spa or k not in os_:
            continue
        lay.append(L); y.append(v)
        for c, src, *_ in PANELS:
            cols[c].append(os_[k] if src == "os"
                           else float((raw if src == "raw" else spa)[(L, f)][c]))
    lay = np.array(lay); y = np.array(y)
    n_join = len(y)
    print(f"[join] n={n_join}, layers {lay.min()}–{lay.max()}, "
          f"unfiltered mean gen-success={y.mean():.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, len(PANELS), figsize=(3.9 * len(PANELS), 7.6),
                             sharex=True, sharey=True)

    for j, (c, src, label, hyp) in enumerate(PANELS):
        x = np.array(cols[c], dtype=float)
        if src == "os":
            sel = x                                   # already a [0,1] score
            unit = "raw output score"
        else:
            lo_, hi_ = np.nanmin(x), np.nanmax(x)
            sel = (x - lo_) / (hi_ - lo_) if hi_ > lo_ else np.zeros_like(x)
            unit = f"min-max scaled ({lo_:.3g}…{hi_:.3g})"

        for i, direction in enumerate(["high", "low"]):
            ax = axes[i, j]
            km, nm, ns, kn, ml, kse = curve(sel, y, lay, direction,
                                           null=args.null)

            noisy = kn < NOISY_KEEP
            if noisy.any():
                ax.axvspan(THRESH[noisy].min(), THRESH[noisy].max(),
                           color="grey", alpha=.10, lw=0,
                           label=f"<{NOISY_KEEP} kept" if (i == 0 and j == 0) else None)
            ax.fill_between(THRESH, nm - ns, nm + ns, color="tab:green",
                            alpha=.28, lw=0,
                            label=f"{args.null} null ±1σ" if (i == 0 and j == 0) else None)
            ax.plot(THRESH, nm, color="tab:green", lw=1)
            ax.fill_between(THRESH, km - kse, km + kse, color="magenta",
                            alpha=.22, lw=0,
                            label="kept set ±1 SE" if (i == 0 and j == 0) else None)
            ax.plot(THRESH, km, "-", color="magenta", lw=1.8,
                    label="kept set" if (i == 0 and j == 0) else None)
            ax.axhline(y.mean(), ls=":", color="grey", lw=1,
                       label="no filter" if (i == 0 and j == 0) else None)
            ax.axvline(0.01, ls="--", color="k", lw=.8, alpha=.45,
                       label="τ=0.01 (Arad)" if (i == 0 and j == 0) else None)

            ax.set_xscale("log")
            ax.set_xlim(1e-10, 1)
            if i == 0:
                ax.set_title(label, fontsize=10)
            else:
                ax.set_xlabel(f"threshold τ\n{unit}", fontsize=8)
            if j == 0:
                ax.set_ylabel(("keep ABOVE τ (Arad's direction)\n"
                               if i == 0 else "keep BELOW τ\n")
                              + "mean Gen. Success@20", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.15)
            if hyp == direction:
                ax.text(.03, .05, "← predicted direction",
                        transform=ax.transAxes, fontsize=7.5, alpha=.8)

            # readable receipt at Arad's τ=0.01 + the largest deviation anywhere
            it = int(np.argmin(np.abs(THRESH - 0.01)))
            gap = (km - nm) / np.where(ns > 0, ns, np.nan)
            ok_gap = np.isfinite(gap) & (kn >= NOISY_KEEP)
            best = (int(np.nanargmax(np.abs(np.where(ok_gap, gap, np.nan))))
                    if ok_gap.any() else None)
            txt = ""
            if kn[it] >= MIN_KEEP:
                txt += (f"τ=0.01: {kn[it]} kept "
                        f"({100*(1-kn[it]/n_join):.0f}% filtered)\n"
                        f"y={km[it]:.2f} vs null {nm[it]:.2f} "
                        f"({gap[it]:+.1f}σ)\n")
            if best is not None:
                txt += (f"max dev: {gap[best]:+.1f}σ @ τ={THRESH[best]:.1e} "
                        f"({kn[best]} kept)")
            if txt:
                ax.text(.97, .95, txt, transform=ax.transAxes, fontsize=7,
                        ha="right", va="top", alpha=.9)
            # layer composition of the kept set, so the confound stays visible
            ax2 = ax.twinx()
            ax2.plot(THRESH, ml, color="navy", lw=.9, alpha=.55, zorder=0)
            ax2.axhline(lay.mean(), color="navy", ls=":", lw=.7, alpha=.4)
            ax2.set_ylim(0, lay.max() + 1)
            ax2.tick_params(labelsize=6, colors="navy", length=2)
            if j == len(PANELS) - 1:
                ax2.set_ylabel("mean layer of kept set", fontsize=7,
                               color="navy")
            else:
                ax2.set_yticklabels([])

    axes[0, 0].legend(fontsize=7, loc="upper left", framealpha=.92)
    scope = "all layers" if keep_layers is None else f"layers {args.layers}"
    fig.suptitle(
        f"Arad Fig 4a framing applied to every selector — {args.model}, {scope}, "
        f"n={n_join}   raw values, min-max scaled, "
        f"{'LAYER-MATCHED' if args.null == 'stratified' else 'POOLED (as published)'} null\n"
        + ("baseline draws the same number of features PER LAYER as the kept set, "
           "so depth composition cannot inflate a selector   "
           "(navy line = mean layer of kept set)"
           if args.null == "stratified" else
           "CONFOUND: pooled null is blind to layer composition, so any "
           "depth-correlated selector is inflated"), fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
