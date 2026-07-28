"""fig3_metrics_by_layer.py — Arad Fig 3 framing: how each score varies with
DEPTH (Cam 2026-07-27).

Arad Fig 3 plots mean input and output score against layer index, showing that
output score rises with depth while input score falls. That depth structure is
the confound behind every pooled statistic in this project, so it is worth
seeing our graph metrics on the same axes.

Panel 1 is the reference: raw mean OUTPUT score vs layer, y in [0,1] (output
score is already a [0,1] score). Input score is deliberately excluded — the
comparison of interest is our four graph metrics against the selector that
actually works.

Panels 2+ show each graph metric's depth profile in RAW UNITS, each on its own
y-axis. Graph metrics have no common scale (2b degree spans 0-2256, 9b 0-3250;
strength 6-887; the clustering metrics are already bounded in [0,1]), so a shared
axis is impossible without a transform — and every transform costs something:

  - min-max would compress everything near zero (degree's median 17 of max 2256)
  - pooled PERCENTILE RANK, used in an earlier version of this figure, is centred
    at 0.5 BY CONSTRUCTION. If all layers had identical distributions every point
    would read exactly 0.5, so "flat at 0.5" was the transform's null rather than
    a measurement, and absolute level was invisible entirely.

Raw units with per-panel axes are therefore used instead: panels are no longer
directly comparable to each other, but each one states what the metric actually
is at each depth. This matters — 2b median degree goes 1 -> 2 -> 26 over layers
0-4, and 9b layers 16-20 show a genuine density drop (median degree 12-14,
strength ~27, against 43-52 elsewhere) that the percentile view flattened away.

Line = per-layer MEDIAN (robust to the long right tail of degree/strength);
band = 25-75th percentile across features in that layer.

Each panel reports rho(layer, metric) over features — the depth trend as one
number. A metric with |rho| large is strongly depth-confounded, which is why the
selector analyses z-score within layer or use a layer-matched null.

Bands are the 25-75th percentile range across features within each layer, so
per-layer spread is visible rather than hidden by the mean.

Usage:
    python fig3_metrics_by_layer.py --model 2b \
        --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
        --output_scores data_fresh/gemma2_2b_output_scores.json \
        --input_scores saes-are-good-for-steering/data/input_scores/gemma2_2b_input_scores.json \
        --raw_metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
        --sparse_metrics figures/2b_pile_edgedef/degree_sparse_all_layers.tsv \
        --out figures/2b_coact_selectors/fig3_metrics_by_layer_2b.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

# (column, source, label)
METRIC_PANELS = [
    ("soft_clustering", "raw", "Soft clustering (raw φ)"),
    ("strength", "raw", "Strength Σφ (raw φ)"),
    ("degree_e0.05", "sparse", "Degree @ ε=0.05"),
    ("clustering_e0.05", "sparse", "Clustering @ ε=0.05"),
]
N_LAYERS = {"2b": 26, "9b": 42}


def load_tsv(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(int(r["layer"]), int(r["feature"]))] = r
    return out


def by_layer(vals, lay, layers, stat="mean"):
    """Per-layer central value and 25/75th percentiles."""
    mid = np.full(len(layers), np.nan)
    q1 = np.full(len(layers), np.nan)
    q3 = np.full(len(layers), np.nan)
    for i, L in enumerate(layers):
        m = lay == L
        if m.sum() >= 5:
            v = vals[m]
            mid[i] = np.nanmedian(v) if stat == "median" else np.nanmean(v)
            q1[i], q3[i] = np.nanpercentile(v, [25, 75])
    return mid, q1, q3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["2b", "9b"], required=True)
    ap.add_argument("--gen_success", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--input_scores", required=True)
    ap.add_argument("--raw_metrics", required=True)
    ap.add_argument("--sparse_metrics", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = load_tsv(args.raw_metrics)
    spa = load_tsv(args.sparse_metrics)
    gs = json.load(open(args.gen_success))
    os_ = json.load(open(args.output_scores))
    in_ = json.load(open(args.input_scores))

    lay, ygs, xo, xi, cols = [], [], [], [], {c: [] for c, *_ in METRIC_PANELS}
    for k, v in gs.items():
        L, f = map(int, k.split("_"))
        if (L, f) not in raw or (L, f) not in spa or k not in os_:
            continue
        lay.append(L); ygs.append(v); xo.append(os_[k])
        xi.append(in_.get(k, np.nan))
        for c, src, *_ in METRIC_PANELS:
            if src == "in":
                cols[c].append(in_.get(k, np.nan))
            else:
                cols[c].append(float((raw if src == "raw" else spa)[(L, f)][c]))
    lay = np.array(lay); ygs = np.array(ygs)
    xo = np.array(xo); xi = np.array(xi, dtype=float)
    layers = np.arange(N_LAYERS[args.model])
    print(f"[join] n={len(lay)}; input score available for "
          f"{int(np.isfinite(xi).sum())}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = 5
    nrow = int(np.ceil((len(METRIC_PANELS) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.5 * nrow),
                             sharex=True)
    axes = axes.ravel()

    # ── panel 1: literal Fig 3 — raw mean input & output score vs layer
    ax = axes[0]
    m, q1, q3 = by_layer(xo, lay, layers)
    ax.fill_between(layers, q1, q3, color="tab:red", alpha=.18, lw=0)
    ax.plot(layers, m, "o-", color="tab:red", ms=3, lw=1.7, label="output score")
    ax.set_title("Arad Fig 3 framing\nRAW mean OUTPUT score", fontsize=10)
    ax.set_ylabel("mean score (raw, [0,1])", fontsize=9)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.15)
    ax.tick_params(labelsize=8)

    stats = []
    for i, (c, src, label) in enumerate(METRIC_PANELS, start=1):
        ax = axes[i]
        v = np.array(cols[c], dtype=float)
        ok = np.isfinite(v)
        rho = spearmanr(lay[ok], v[ok]).statistic
        stats.append((label, rho))

        m, q1, q3 = by_layer(v, lay, layers, stat="median")

        ax.fill_between(layers, q1, q3, color="tab:purple", alpha=.18, lw=0)
        ax.plot(layers, m, "o-", color="tab:purple", ms=3, lw=1.8,
                label="this metric")
        # per-panel y range from the plotted median/IQR, not the raw outliers
        top = np.nanmax(q3) * 1.08
        ax.set_ylim(0 if np.nanmin(q1) >= 0 else np.nanmin(q1) * 1.08, top)
        ax.set_title(f"{label}\nρ(layer, metric) = {rho:+.3f}", fontsize=9.5)
        ax.set_ylabel(f"{label.split(' (')[0]}\n(raw: median, IQR band)",
                      fontsize=8.5)
        ax.grid(alpha=.15)
        ax.tick_params(labelsize=8)

    for j in range(len(METRIC_PANELS) + 1, len(axes)):
        axes[j].axis("off")
    for ax in axes[-ncol:]:
        ax.set_xlabel("layer", fontsize=9)

    fig.suptitle(
        f"Depth profile of every candidate metric — gemma-2-{args.model}, "
        f"n={len(lay)}   (Arad Fig 3 framing)\n"
        "panel 1 = mean output score (raw, [0,1]); other panels = RAW metric "
        "median per layer, each on its OWN y-axis (no common scale exists) — "
        "band = 25–75th pct across features in that layer",
        fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print(f"wrote {args.out}\n")
    print(f"{'metric':30s} {'rho(layer, metric)':>19s}")
    for lbl, rho in stats:
        print(f"{lbl:30s} {rho:>+19.3f}")
    print(f"{'output score':30s} {spearmanr(lay, xo).statistic:>+19.3f}")
    print(f"{'gen-success (outcome)':30s} {spearmanr(lay, ygs).statistic:>+19.3f}")


if __name__ == "__main__":
    main()
