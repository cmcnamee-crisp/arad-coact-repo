"""selector_curves.py — Arad-Fig-4-style selector comparison: does filtering by
each coactivation-graph metric raise mean generation-success above a
budget-matched random null?  (Cam 2026-07-26)

Arad Fig 4 asks: threshold on OUTPUT SCORE, keep the features above it, and does
mean Gen. Success@20 of the kept set rise above a random subset of the same size?
This script asks the same question of our graph metrics, all on one axis.

Why x = FRACTION KEPT rather than the raw threshold
---------------------------------------------------
Arad's x-axis is the raw output-score threshold (log). That is unusable for a
side-by-side across selectors: output score spans ~1e-6..1, soft clustering
~0.008..0.37, degree 0..300, and after z-scoring within layer the units differ
again. Fraction-kept is the common currency — it is exactly the "selection
budget" the null is matched on, so:
  * every panel shares one x-axis,
  * the random null is FLAT by construction (a flat green band is the visual
    null hypothesis, and any sag/slope in it means the code is broken),
  * both filter directions are directly comparable.
The Arad-style raw-threshold reproduction of the output-score panel already
exists (figures/9b_fig4b/fig4_2b_9b_sidebyside_dropGT3.png); this figure is the
selector COMPARISON, not the reproduction.

Both directions are always plotted
----------------------------------
Row 1 keeps the HIGH tail (metric >= tau), row 2 the LOW tail (metric <= tau).
Plotting only the hypothesis-favoured direction would find a rise whether or not
one exists, so both ship together. H1 predicts a rise for high soft-clustering;
H2 predicts a rise for LOW degree (bottom row, degree panels).

Selectors are z-scored WITHIN LAYER before pooling (the pre-registered protocol
— the metrics have strong per-layer level shifts). Output score is shown both
z-scored (solid) and raw (dashed): its signal is largely BETWEEN layers, so
z-scoring costs it a lot, which is itself worth seeing.

Usage:
    python selector_curves.py \
        --gen_success data_fresh/gemma2_2b_gen_success_all_le3.json \
        --output_scores data_fresh/gemma2_2b_output_scores.json \
        --raw_metrics figures/2b_pile_edgedef/graph_metrics_all_layers.tsv \
        --sparse_metrics figures/2b_pile_edgedef/degree_sparse_all_layers.tsv \
        --out figures/2b_coact_selectors/selector_curves_2b.png
    # late-layer slice
    python selector_curves.py ... --layers 16-25 \
        --out figures/2b_coact_selectors/selector_curves_2b_L16-25.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# (column, source, label, hypothesis note)
PANELS = [
    ("output_score", "os", "Output score\n(Arad's selector)", "positive control"),
    ("soft_clustering", "raw", "Soft clustering\n(raw φ, H1)", "H1: high steers better"),
    ("strength", "raw", "Strength Σφ\n(raw φ, H2)", "H2: low steers better"),
    ("degree_e0.05", "sparse", "Degree @ ε=0.05\n(sparsified) ★PRIMARY", "H2: low steers better"),
    ("clustering_e0.05", "sparse", "Clustering @ ε=0.05\n(sparsified, H1)", "H1: high steers better"),
]
FRACS = np.geomspace(1.0, 0.02, 28)


def load_tsv(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = (int(r["layer"]), int(r["feature"]))
            out[key] = r
    return out


def zscore_within_layer(x, lay):
    z = np.full(len(x), np.nan)
    for L in np.unique(lay):
        m = lay == L
        v = x[m]
        s = np.nanstd(v)
        z[m] = (v - np.nanmean(v)) / s if s > 0 else 0.0
    return z


def curve(sel, y, lay, direction, n_rand, rng, null="stratified"):
    """Mean y of the kept set vs the budget-matched random null, per fraction.

    null="pooled"      — draw k features from the whole population. WRONG for
        z-scored selectors: z-scoring removes each layer's MEAN but not its
        SPREAD, so extreme z is structurally reachable only in high-spread
        layers (here, late ones), and late layers have high gen-success. A
        selector that merely concentrates in late layers then beats this null
        for free. This is exactly what produced the spurious 0.99 on the
        keep-LOW output-score panel.
    null="stratified"  — draw the SAME NUMBER OF FEATURES PER LAYER as the
        selected set. Layer composition cancels, so the comparison isolates
        within-layer selection, which is the actual hypothesis.

    Also returns the selected set's mean layer index, so composition drift is
    visible rather than inferred.
    """
    ok = ~np.isnan(sel)
    s, yy, ll = sel[ok], y[ok], lay[ok]
    n = len(yy)
    by_layer = {L: np.where(ll == L)[0] for L in np.unique(ll)}

    kept_mean, null_mean, null_sd, mean_layer = [], [], [], []
    for fr in FRACS:
        k = max(int(round(fr * n)), 1)
        if k < 5:
            kept_mean.append(np.nan); null_mean.append(np.nan)
            null_sd.append(np.nan); mean_layer.append(np.nan)
            continue
        order = np.argsort(-s if direction == "high" else s)
        idx = order[:k]
        kept_mean.append(yy[idx].mean())
        mean_layer.append(ll[idx].mean())

        if null == "pooled":
            draws = np.array([yy[rng.choice(n, k, replace=False)].mean()
                              for _ in range(n_rand)])
        else:
            counts = {L: int((ll[idx] == L).sum()) for L in np.unique(ll[idx])}
            draws = np.empty(n_rand)
            for d in range(n_rand):
                picks = [rng.choice(by_layer[L], c, replace=False)
                         for L, c in counts.items() if c > 0]
                draws[d] = yy[np.concatenate(picks)].mean()
        null_mean.append(draws.mean()); null_sd.append(draws.std())

    return (np.array(kept_mean), np.array(null_mean), np.array(null_sd),
            np.array(mean_layer), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_success", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--raw_metrics", required=True)
    ap.add_argument("--sparse_metrics", required=True)
    ap.add_argument("--layers", default="all",
                    help='"all" or "16-25"')
    ap.add_argument("--n_rand", type=int, default=1000)
    ap.add_argument("--null", choices=["stratified", "pooled"],
                    default="stratified",
                    help="stratified = same per-layer counts as the selection "
                         "(correct for z-scored selectors); pooled = draw from "
                         "the whole population (kept only to demonstrate the "
                         "artifact it produces)")
    ap.add_argument("--model", default="gemma-2-2b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = load_tsv(args.raw_metrics)
    spa = load_tsv(args.sparse_metrics)
    gs = json.load(open(args.gen_success))
    os_ = json.load(open(args.output_scores))

    if args.layers == "all":
        keep_layers = None
    else:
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
            if src == "os":
                cols[c].append(os_[k])
            elif src == "raw":
                cols[c].append(float(raw[(L, f)][c]))
            else:
                cols[c].append(float(spa[(L, f)][c]))
    lay = np.array(lay); y = np.array(y)
    n_join = len(y)
    print(f"[join] n={n_join}, layers={lay.min()}–{lay.max()}, "
          f"unfiltered mean gen-success={y.mean():.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    nrow = 3
    fig, axes = plt.subplots(nrow, len(PANELS),
                             figsize=(4.0 * len(PANELS), 9.6),
                             sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1.5]})
    for j in range(len(PANELS)):
        axes[0, j].sharey(axes[0, 0])
        axes[1, j].sharey(axes[0, 0])
        axes[2, j].sharey(axes[2, 0])

    for j, (c, src, label, hyp) in enumerate(PANELS):
        x = np.array(cols[c], dtype=float)
        z = zscore_within_layer(x, lay)
        for i, direction in enumerate(["high", "low"]):
            ax = axes[i, j]
            km, nm, ns, ml, n = curve(z, y, lay, direction, args.n_rand, rng,
                                      null=args.null)
            ax.fill_between(FRACS, nm - ns, nm + ns, color="tab:green",
                            alpha=.25, lw=0, label=f"{args.null} null ±1σ")
            ax.plot(FRACS, nm, color="tab:green", lw=1)
            ax.plot(FRACS, km, "o-", color="magenta", ms=3, lw=1.6,
                    label="selected set")
            if src == "os":     # raw (un-z-scored) reference: between-layer signal
                kmr, *_ = curve(x, y, lay, direction, 200, rng, null=args.null)
                ax.plot(FRACS, kmr, "--", color="darkmagenta", lw=1.2,
                        label="selected (raw, not z-scored)")
            ax.axhline(y.mean(), ls=":", color="grey", lw=1,
                       label="no filter" if (i == 0 and j == 0) else None)
            ax.set_xscale("log")
            ax.invert_xaxis()
            if i == 0:
                ax.set_title(label, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"keep {direction.upper()} tail\n"
                              "mean Gen. Success@20", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.15)
            if ((direction == "high" and "high" in hyp)
                    or (direction == "low" and "low" in hyp)):
                ax.text(.03, .05, "← predicted direction",
                        transform=ax.transAxes, fontsize=7.5, alpha=.75)

            # row 3: layer composition of the selected set — the confound, drawn
            axes[2, j].plot(FRACS, ml, lw=1.4,
                            label=f"keep {direction}",
                            color="magenta" if direction == "high" else "navy")

        axes[2, j].axhline(lay.mean(), ls=":", color="grey", lw=1)
        axes[2, j].set_xlabel("fraction of features kept", fontsize=9)
        axes[2, j].tick_params(labelsize=8)
        axes[2, j].grid(alpha=.15)
        if j == 0:
            axes[2, j].set_ylabel("mean layer of\nselected set", fontsize=9)
            axes[2, j].legend(fontsize=7, loc="best")

    axes[0, 0].legend(fontsize=7, loc="upper left", framealpha=.9)
    scope = "all layers" if keep_layers is None else f"layers {args.layers}"
    null_note = ("null draws the same number of features PER LAYER as the "
                 "selection, so layer composition cancels"
                 if args.null == "stratified" else
                 "POOLED null — does NOT control layer composition; see row 3")
    fig.suptitle(
        f"Coactivation-graph metrics as steering selectors — {args.model}, "
        f"{scope}, n={n_join}\n"
        f"selectors z-scored within layer; {null_note}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
