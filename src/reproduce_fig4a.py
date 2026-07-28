"""reproduce_fig4a.py — Arad et al. (2505.20063) Fig 4a reproduction (left panel)
plus the H1 soft-clustering analog (right panel), gemma-2-2b layer 20.
(Cam 2026-07-10)

One figure, two panels, both with a LOG x-axis and y = mean Gen. Success@20 of
the kept set:

  LEFT  — selector = OUTPUT SCORE (Arad Fig 4a). Filter OUT features with output
          score BELOW the threshold (keep output >= tau). Validates that our
          output scores reproduce Arad's rising curve.
  RIGHT — selector = soft-clustering (Zhang-Horvath threshold-free coactivation
          embeddedness, H1). Keep features with soft-clustering >= tau.

Magenta = kept set; green = random equal-size subset null (mean +/- std over many
draws); dotted grey = all-feature mean (no filter).

Why log x: output scores span ~1e-6..1 and soft-clustering ~0.008..0.37, so a
linear axis crushes the mass to the left edge. The earlier linear/quantile-capped
version never reached the high-threshold regime where Arad shows the strongest
gains.

Usage:
  python reproduce_fig4a.py \
    --output_scores data/gemma2_2b_output_scores.json \
    --gen_success data/gemma2_2b_gen_success.json \
    --local figures/2b_pile_edgedef/local_metrics_nodes.tsv \
    --layer 20 --n_rand 500 \
    --out figures/2b_pile_h1/reproduce_fig4a.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_scores(path, prefix):
    return {int(k[len(prefix):]): v for k, v in json.load(open(path)).items()
            if k.startswith(prefix)}


def load_scores_pooled(path):
    """All "<layer>_<feat>" scores, keyed by the full string (layers pooled)."""
    return {k: v for k, v in json.load(open(path)).items()
            if "_" in k and not k.startswith("_")}


def pooled_fig4a(args):
    """The faithful all-layers Fig 4a. Panel 1 (always): pool every feature
    across all 26 layers, x = output-score threshold (keep >= tau), y = mean
    Gen. Success@20 of the kept set, green = equal-size random null; x extends to
    args.x_floor (default 1e-10, as in Arad's original). Panel 2 (if --local is
    given): the same selector plot using the coactivation-graph CLUSTERING
    COEFFICIENT (soft, threshold-free Zhang-Horvath) instead of output score.
    The coactivation graph is L20-only, so panel 2 is an L20 analysis shown
    alongside the all-layers output-score panel."""
    o = load_scores_pooled(args.output_scores)
    g = load_scores_pooled(args.gen_success)
    keys = sorted(set(o) & set(g))
    O = np.array([o[k] for k in keys])
    G = np.array([g[k] for k in keys])
    layers = sorted({int(k.split("_")[0]) for k in keys})
    print(f"[pooled Fig 4a] n={len(keys)} features across layers {layers}")

    rng = np.random.default_rng(0)
    # extend the threshold axis down to x_floor (1e-10 like Arad's figure) rather
    # than clamping at 1e-6; ~27% of output scores are < 1e-6 and were hidden.
    lo = max(O[O > 0].min(), args.x_floor)
    taus = np.geomspace(lo, O.max(), args.n_thresh)
    xs, ysel, yrnd, ysd, ns = curve(O, G, taus, args.n_rand, rng,
                                    args.min_keep, keep_high=True)

    keep01 = O >= 0.01
    print(f"[pooled] unfiltered mean gs={G.mean():.3f}")
    print(f"[pooled] threshold 0.01 -> filtered {(1-keep01.mean())*100:.0f}% of "
          f"features, kept mean gs={G[keep01].mean():.3f}   "
          f"(Arad Fig 4a anchor ~60% filtered)")

    # ---- optional panel 2: clustering coefficient (soft, coactivation graph) --
    # --soft_all  → POOLED across all 26 layers (apples-to-apples with panel 1).
    # --local     → L20-only fallback (single-layer soft-clustering TSV).
    clus_panel = None
    clus_scope = None
    if args.soft_all:
        # pooled TSV: layer  feature  soft_clustering  -> key "<layer>_<feat>"
        soft = {}
        for r in csv.DictReader(open(args.soft_all), delimiter="\t"):
            soft[f"{int(r['layer'])}_{int(r['feature'])}"] = float(r["soft_clustering"])
        gp = load_scores_pooled(args.gen_success)
        cf = sorted(set(soft) & set(gp))
        C = np.array([soft[k] for k in cf]); gsC = np.array([gp[k] for k in cf])
        clay = sorted({int(k.split("_")[0]) for k in cf})
        clus_scope = f"all layers pooled, n={len(cf)}, {len(clay)} layers"
        print(f"[clustering] POOLED n={len(cf)} across layers {clay}, "
              f"unfiltered mean gs={gsC.mean():.3f}")
    elif args.local:
        soft = {int(r["feature"]): float(r["soft_clustering"])
                for r in csv.DictReader(open(args.local), delimiter="\t")}
        gpath = args.gen_success_graph or args.gen_success
        gl20 = load_scores(gpath, "20_")   # {feat: gs} for layer 20
        cf = sorted(set(soft) & set(gl20))
        C = np.array([soft[f] for f in cf]); gsC = np.array([gl20[f] for f in cf])
        clus_scope = f"L20 only, n={len(cf)}"
        print(f"[clustering] L20 n={len(cf)} (soft-clustering ∩ L20 gen-success), "
              f"unfiltered mean gs={gsC.mean():.3f}")
    if clus_scope:
        ctaus = np.geomspace(max(C[C > 0].min(), 1e-6), C.max(), args.n_thresh)
        cxs, cysel, cyrnd, cysd, cns = curve(C, gsC, ctaus, args.n_rand, rng,
                                             args.min_keep, keep_high=True)
        clus_panel = (cxs, cysel, cyrnd, cysd, gsC.mean(), clus_scope)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    npan = 2 if clus_panel else 1
    fig, axes = plt.subplots(1, npan, figsize=(6.0 * npan, 4.8))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    ax.plot(xs, ysel, "o-", color="magenta", ms=4, lw=1.8, label="kept set")
    ax.plot(xs, yrnd, "-", color="green", lw=1.8, label="random equal-size")
    ax.fill_between(xs, yrnd - ysd, yrnd + ysd, color="green", alpha=.2)
    ax.axhline(G.mean(), ls=":", color="gray", lw=1, label="all-feature mean")
    ax.axvline(0.01, ls="--", color="k", lw=.8, alpha=.5)
    ax.set_xscale("log")
    ax.set_xlim(args.x_floor, O.max() * 1.5)
    ax.set_xlabel("Output Score Threshold (min kept)")
    ax.set_ylabel("Mean Gen. Success @ 20")
    ax.set_title(f"Output score — all layers pooled  "
                 f"(n={len(keys)}, {len(layers)} layers)", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")

    if clus_panel:
        cxs, cysel, cyrnd, cysd, cmean, scope = clus_panel
        ax2 = axes[1]
        ax2.plot(cxs, cysel, "o-", color="magenta", ms=4, lw=1.8, label="kept set")
        ax2.plot(cxs, cyrnd, "-", color="green", lw=1.8, label="random equal-size")
        ax2.fill_between(cxs, cyrnd - cysd, cyrnd + cysd, color="green", alpha=.2)
        ax2.axhline(cmean, ls=":", color="gray", lw=1, label="all-feature mean")
        ax2.set_xscale("log")
        ax2.set_xlabel("Clustering Coefficient Threshold (min kept)")
        ax2.set_ylabel("Mean Gen. Success @ 20")
        ax2.set_title(f"Clustering coefficient (soft) — {scope}", fontsize=10)
        ax2.legend(fontsize=9, loc="upper left")

    fig.suptitle(args.title, y=1.02, fontsize=12)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print("wrote", args.out)


def curve(sel, gs, taus, n_rand, rng, min_keep, keep_high=True):
    """Kept-set mean gen-success + random-null mean/std.
    keep_high=True : keep sel >= tau (tau = MIN selector value kept).
    keep_high=False: keep sel <= tau (tau = MAX selector value kept)."""
    N = len(gs)
    xs, y_sel, y_rnd, y_sd, ns = [], [], [], [], []
    for t in taus:
        keep = sel >= t if keep_high else sel <= t
        k = int(keep.sum())
        if k < min_keep or k == N:
            continue
        xs.append(float(t)); ns.append(k)
        y_sel.append(float(gs[keep].mean()))
        draws = [gs[rng.choice(N, k, replace=False)].mean() for _ in range(n_rand)]
        y_rnd.append(float(np.mean(draws))); y_sd.append(float(np.std(draws)))
    return (np.array(xs), np.array(y_sel), np.array(y_rnd),
            np.array(y_sd), np.array(ns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--gen_success", required=True)
    ap.add_argument("--all_layers", action="store_true",
                    help="pool features across ALL layers and plot the single "
                         "output-score Fig 4a panel (the faithful all-layers "
                         "figure). Ignores the graph/H1 panels, which are L20-only.")
    ap.add_argument("--local",
                    help="local_metrics_nodes.tsv with a soft_clustering column. "
                         "In --all_layers mode, supplying it adds the clustering-"
                         "coefficient panel (L20 coact graph) beside output score.")
    ap.add_argument("--soft_all",
                    help="--all_layers panel 2: POOLED soft-clustering TSV "
                         "(columns: layer, feature, soft_clustering) from "
                         "soft_clustering_all.py. Joins to --gen_success across "
                         "all layers — apples-to-apples with the output-score panel.")
    ap.add_argument("--gen_success_graph",
                    help="--all_layers panel 2 (L20 --local fallback only): "
                         "gen-success source for the L20 clustering panel "
                         "(default: reuse --gen_success).")
    ap.add_argument("--x_floor", type=float, default=1e-10,
                    help="left x-axis limit / threshold floor for the output-score "
                         "panel (default 1e-10, as in Arad's original figure)")
    ap.add_argument("--hard",
                    help="hard-clustering TSV (threshold, feature, clustering)")
    ap.add_argument("--btw",
                    help="betweenness TSV (threshold, feature, betweenness)")
    ap.add_argument("--btw_threshold", type=float, default=0.05)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--n_rand", type=int, default=500)
    ap.add_argument("--n_thresh", type=int, default=40)
    ap.add_argument("--min_keep", type=int, default=5)
    ap.add_argument("--out", default="figures/2b_pile_h1/reproduce_fig4a.png")
    ap.add_argument("--title", default="Arad Fig 4a reproduction — gemma-2-2b",
                    help="figure suptitle (e.g. 'Arad Fig 4b reproduction — "
                         "gemma-2-9b' for the 9b all-layers run)")
    args = ap.parse_args()

    if args.all_layers:
        pooled_fig4a(args)
        return
    if not args.local:
        ap.error("--local is required unless --all_layers is set")

    o = load_scores(args.output_scores, f"{args.layer}_")
    g = load_scores(args.gen_success, f"{args.layer}_")
    loc = {int(r["feature"]): float(r["soft_clustering"])
           for r in csv.DictReader(open(args.local), delimiter="\t")}

    rng = np.random.default_rng(0)

    def geolog(vals):
        v = np.asarray(vals)
        lo = max(v[v > 0].min(), 1e-6)
        return np.geomspace(lo, v.max(), args.n_thresh)

    # Panel 1: output score. keep >= tau (tau = min kept).
    of = sorted(set(o) & set(g))
    O = np.array([o[f] for f in of]); gsO = np.array([g[f] for f in of])
    # Panel 2: soft-clustering. keep >= tau (tau = min kept).
    sf = sorted(set(loc) & set(g))
    S = np.array([loc[f] for f in sf]); gsS = np.array([g[f] for f in sf])

    panels = [
        ("Output Score Threshold (min kept)", O, gsO, geolog(O), True,
         f"Arad Fig 4a reproduction  (output score, n={len(of)})"),
        ("Soft-Clustering Threshold (min kept)", S, gsS, geolog(S), True,
         f"H1: coactivation embeddedness  (soft-clustering, n={len(sf)})"),
    ]

    # Panel 3: hard (binary) clustering on the SAME φ>0.05 graph as betweenness.
    # keep >= tau (tau = min kept); high = embedded. Compare to soft-clustering.
    if args.hard:
        hc = {int(r["feature"]): float(r["clustering"])
              for r in csv.DictReader(open(args.hard), delimiter="\t")}
        hf = sorted(set(hc) & set(g))
        H = np.array([hc[f] for f in hf]); gsH = np.array([g[f] for f in hf])
        panels.append(
            ("Hard-Clustering Threshold (min kept)", H, gsH, geolog(H), True,
             f"H1: hard clustering  (φ>0.05 graph, n={len(hf)})"))

    # Panel 4: betweenness. keep <= tau (tau = MAX betweenness in the kept set) —
    # the bridge/embedded selector; low betweenness = more embedded.
    if args.btw:
        bt = {int(r["feature"]): float(r["betweenness"])
              for r in csv.DictReader(open(args.btw), delimiter="\t")
              if abs(float(r["threshold"]) - args.btw_threshold) < 1e-9}
        bf = sorted(set(bt) & set(g))
        B = np.array([bt[f] for f in bf]); gsB = np.array([g[f] for f in bf])
        panels.append(
            ("Betweenness Threshold (max kept)", B, gsB, geolog(B), False,
             f"H1: bridge test  (betweenness, τ={args.btw_threshold}, n={len(bf)})"))

    # Report Arad's anchor numbers for the output-score panel.
    keep01 = O >= 0.01
    print(f"[output score] n={len(of)}  unfiltered mean gs={gsO.mean():.3f}")
    print(f"[output score] threshold 0.01 -> filtered {(1-keep01.mean())*100:.0f}% "
          f"of features, kept mean gs={gsO[keep01].mean():.3f}")
    print(f"[soft-clustering] n={len(sf)}  unfiltered mean gs={gsS.mean():.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(5.75 * len(panels), 4.6),
                             sharey=False)
    if len(panels) == 1:
        axes = [axes]
    for ax, (xlabel, sel, gs, taus, keep_high, title) in zip(axes, panels):
        xs, ysel, yrnd, ysd, ns = curve(sel, gs, taus, args.n_rand, rng,
                                        args.min_keep, keep_high)
        ax.plot(xs, ysel, "o-", color="magenta", ms=4, lw=1.6, label="kept set")
        ax.plot(xs, yrnd, "-", color="green", lw=1.6, label="random equal-size")
        ax.fill_between(xs, yrnd - ysd, yrnd + ysd, color="green", alpha=.2)
        ax.axhline(gs.mean(), ls=":", color="gray", lw=1, label="all-feature mean")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean Gen. Success @ 20")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"gemma-2-2b L{args.layer}: steering-feature selectors "
                 f"(filter out below threshold)", y=1.02, fontsize=12)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
