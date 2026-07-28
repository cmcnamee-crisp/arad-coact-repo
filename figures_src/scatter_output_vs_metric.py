"""scatter_output_vs_metric.py — Arad Fig 6 framing, with coactivation-graph
metrics in place of the input score (Cam 2026-07-26).

Arad Fig 6 scatters input score against output score and observes that "most
features lie near the axes, indicating that most features are either input or
output features — though a few are both". Panel 1 here reproduces that (2b input
scores are released, data/input_scores/gemma2_2b_input_scores.json) with the axes
arranged as the caller asked: x = OUTPUT score throughout. The remaining panels
run the identical scatter with a graph metric on y, so "is this metric telling us
something output score isn't?" is answered by eye.

Two rows, same data:
    top    — LINEAR-LINEAR, faithful to Fig 6's framing (this is what makes the
              near-the-axes / L-shape structure visible, because output score
              piles up near 0)
    bottom — LOG-LOG, which resolves the decades that the linear panel crushes
              into the bottom-left corner. Zeros cannot be drawn on a log axis,
              so both coordinates are floored at the smallest positive value of
              that variable and the count of floored points is annotated — those
              points sit ON the axis edge and must not be read as data spread.

Points are coloured BY LAYER, because layer is the confound running through this
whole analysis: a metric that looks correlated with output score pooled may just
be co-varying with depth. Each panel therefore reports both
    rho_pooled  — Spearman over all features
    rho_within  — median per-layer Spearman (confound-controlled), plus how many
                  of the 26 layers individually exceed |rho| > 0.2
A metric that carries real information beyond depth needs rho_within, not just
rho_pooled.

y-axes are clipped at the 99.5th percentile for display (strength and degree have
long right tails — degree_e0.05 reaches 2256 while its median is 17); the
correlations are computed on unclipped values.

Usage:
    python scatter_output_vs_metric.py \
        --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
        --output_scores data_fresh/gemma2_2b_output_scores.json \
        --input_scores saes-are-good-for-steering/data/input_scores/gemma2_2b_input_scores.json \
        --raw_metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
        --sparse_metrics figures/2b_pile_edgedef/degree_sparse_all_layers.tsv \
        --out figures/2b_coact_selectors/fig6_output_vs_metrics_2b.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

# (column, source, label)
PANELS = [
    ("input_score", "in", "Input score\n(Arad Fig 6)"),
    ("soft_clustering", "raw", "Soft clustering\n(raw φ, H1)"),
    ("strength", "raw", "Strength Σφ\n(raw φ, H2)"),
    ("eff_degree", "raw", "Effective degree\n(raw φ, H2)"),
    ("degree_e0.05", "sparse", "Degree @ ε=0.05\n(sparsified) ★PRIMARY"),
    ("clustering_e0.05", "sparse", "Clustering @ ε=0.05\n(sparsified, H1)"),
]
X_FLOOR = 1e-10


def load_tsv(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(int(r["layer"]), int(r["feature"]))] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_success", required=True,
                    help="defines the feature population (over-cap filtered)")
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--input_scores", required=True)
    ap.add_argument("--raw_metrics", required=True)
    ap.add_argument("--sparse_metrics", required=True)
    ap.add_argument("--layers", default="all", help='"all" or "16-25"')
    ap.add_argument("--model", default="gemma-2-2b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = load_tsv(args.raw_metrics)
    spa = load_tsv(args.sparse_metrics)
    gs = json.load(open(args.gen_success))
    os_ = json.load(open(args.output_scores))
    in_ = json.load(open(args.input_scores))

    keep_layers = None
    if args.layers != "all":
        lo, hi = args.layers.split("-")
        keep_layers = set(range(int(lo), int(hi) + 1))

    lay, xo, cols = [], [], {c: [] for c, *_ in PANELS}
    n_no_input = 0
    for k in gs:
        L, f = map(int, k.split("_"))
        if keep_layers is not None and L not in keep_layers:
            continue
        if (L, f) not in raw or (L, f) not in spa or k not in os_:
            continue
        if k not in in_:
            n_no_input += 1
            continue
        lay.append(L); xo.append(os_[k])
        for c, src, *_ in PANELS:
            if src == "in":
                cols[c].append(in_[k])
            else:
                cols[c].append(float((raw if src == "raw" else spa)[(L, f)][c]))
    lay = np.array(lay); xo = np.array(xo)
    n = len(xo)
    print(f"[join] n={n} (dropped {n_no_input} lacking a released input score), "
          f"layers {lay.min()}–{lay.max()}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(PANELS), figsize=(3.5 * len(PANELS), 7.4))
    stats = []
    for j, (c, src, label) in enumerate(PANELS):
        yv = np.array(cols[c], dtype=float)
        rho_p = spearmanr(xo, yv).statistic
        per = []
        for L in np.unique(lay):
            m = lay == L
            if m.sum() >= 20 and np.nanstd(yv[m]) > 0 and np.nanstd(xo[m]) > 0:
                per.append(spearmanr(xo[m], yv[m]).statistic)
        per = np.array(per)
        rho_w = float(np.median(per)) if len(per) else np.nan
        n_big = int((np.abs(per) > 0.2).sum())
        stats.append((label.replace("\n", " "), rho_p, rho_w, n_big, len(per)))

        hi = np.nanpercentile(yv, 99.5)
        lo = np.nanmin(yv)
        pad = 0.04 * (hi - lo if hi > lo else 1)

        # log-log floors: smallest positive value of each variable
        xpos = xo[xo > 0]
        ypos = yv[np.isfinite(yv) & (yv > 0)]
        xf = xpos.min() if len(xpos) else 1e-10
        yf = ypos.min() if len(ypos) else 1e-10
        n_floored = int((xo <= 0).sum() + (np.isfinite(yv) & (yv <= 0)).sum())

        for i, logscale in enumerate([False, True]):
            ax = axes[i, j]
            if logscale:
                x = np.clip(xo, xf, None)
                yp = np.clip(yv, yf, None)
            else:
                x, yp = xo, yv
            sc = ax.scatter(x, yp, c=lay, cmap="viridis", s=7, alpha=.55,
                            lw=0, vmin=lay.min(), vmax=lay.max())
            if logscale:
                ax.set_xscale("log"); ax.set_yscale("log")
                ax.set_xlim(xf * 0.6, 1.6)
                ax.set_ylim(yf * 0.6, np.nanmax(yv) * 1.6)
                if n_floored:
                    ax.text(.03, .03,
                            f"{n_floored} zero-valued pts\nfloored onto the axes",
                            transform=ax.transAxes, fontsize=6.5, alpha=.75)
            else:
                ax.set_xlim(-0.03, 1.03)
                ax.set_ylim(lo - pad, hi + pad)
            ax.axvline(0.1, ls="--", lw=.7, color="k", alpha=.35)
            if i == 0:
                ax.set_title(label, fontsize=10)
                ax.text(.97, .96,
                        f"ρ pooled = {rho_p:+.3f}\n"
                        f"ρ within-layer (med) = {rho_w:+.3f}\n"
                        f"{n_big}/{len(per)} layers |ρ|>0.2",
                        transform=ax.transAxes, fontsize=7.2, ha="right",
                        va="top",
                        bbox=dict(fc="white", ec="none", alpha=.8, pad=1.5))
            ax.set_xlabel("output score" + (" (log)" if logscale else ""),
                          fontsize=8.5)
            if j == 0:
                ax.set_ylabel(("LINEAR-LINEAR (Fig 6 framing)\n" if i == 0
                               else "LOG-LOG\n") + "metric value", fontsize=9)
            ax.tick_params(labelsize=7.5)
            ax.grid(alpha=.13)

    cb = fig.colorbar(sc, ax=axes, fraction=.012, pad=.008)
    cb.set_label("layer", fontsize=8); cb.ax.tick_params(labelsize=7)

    scope = "all layers" if keep_layers is None else f"layers {args.layers}"
    fig.suptitle(
        f"Arad Fig 6 framing: output score vs each candidate metric — "
        f"{args.model}, {scope}, n={n}\n"
        "coloured by layer, because a pooled correlation can be pure depth "
        "co-variation; ρ within-layer is the controlled number. "
        "TOP = linear-linear (y clipped at p99.5 for display); "
        "BOTTOM = log-log (zeros floored onto the axes)", fontsize=10.5)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print(f"wrote {args.out}\n")
    print(f"{'metric':34s} {'rho_pooled':>11s} {'rho_within':>11s} "
          f"{'layers |rho|>0.2':>17s}")
    for lbl, rp, rw, nb, npl in stats:
        print(f"{lbl:34s} {rp:>+11.3f} {rw:>+11.3f} {f'{nb}/{npl}':>17s}")


if __name__ == "__main__":
    main()
