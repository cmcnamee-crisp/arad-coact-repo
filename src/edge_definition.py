"""edge_definition.py — how sensitive are LOCAL graph metrics to the choice
that defines the coactivation graph's edges?  (Cam 2026-07-08)

Three edge definitions, all needing one knob, examined side by side:

  (A) global-φ            edge iff φ_ij > φ*            knob: φ*
  (B) global-α            edge iff φ_ij > (1−α)-quantile knob: α
  (C) per-node kNN        each node keeps its top-k φ neighbors (symmetrized)
                          knob: k  — local & degree-homogenizing

ε-selector (the proposal): pick the SPARSEST global threshold (largest φ* /
smallest α) whose giant component still covers ≥ (1−ε) of alive nodes. Sweep
ε and ask whether the local metrics degrade GRACEFULLY — i.e. do per-node
values keep the same rank order as ε (hence the threshold) moves? If a
metric's ranking is ε-stable over a broad band, that metric + the ε-selector
is a defensible, choice-robust definition of the coactivation graph.

Local metrics (need only a node's neighborhood):
    degree, weighted_degree (Σφ over kept edges),
    clustering (binary local CC),
    clustering_w (Barrat weighted local CC — uses φ weights),
    soft_clustering (THRESHOLD-FREE: weighted CC over the full φ row, no
                     edge cut at all — the k→∞ / ε→1 limit; computed on a
                     top-K_SOFT neighbor cap only for tractability).

Percolation curve (GCC fraction vs threshold) is saved so the ε→threshold
map is inspectable.

Everything here is O(n·k) or O(m) — fast at ~16k nodes.

Usage:
    python edge_definition.py --npz results/coact_2b_pile/coact_l20.npz \
        --features_file saes-are-good-for-steering/data/features/gemma_2b_features.json \
        --layer 20 --outdir figures/2b_pile_edgedef
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from betweenness_stability import phi_matrix, ALIVE_LO

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

EPS_GRID = np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])
K_GRID = np.array([5, 10, 20, 50, 100])
K_SOFT = 200          # neighbor cap for the threshold-free soft metric
FINE_PHI = np.round(np.arange(0.02, 0.9, 0.01), 3)


# ── connectivity via union-find (no dense graph object) ───────────────────────
def gcc_fraction(src, dst, n) -> float:
    parent = np.arange(n)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in zip(src.tolist(), dst.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    _, counts = np.unique(roots, return_counts=True)
    return counts.max() / n, len(counts)


def edges_at_phi(phi, cut):
    src, dst = np.nonzero(np.triu(phi > cut, 1))
    return src, dst


def percolation_curve(phi, grid):
    n = phi.shape[0]
    out = []
    for c in grid:
        src, dst = edges_at_phi(phi, c)
        if len(src) == 0:
            out.append((float(c), 0.0, n, 0))
            continue
        gcc, ncomp = gcc_fraction(src, dst, n)
        out.append((float(c), gcc, ncomp, len(src)))
    return out


def select_threshold_for_eps(curve, eps):
    """Sparsest (largest φ*) threshold with GCC ≥ 1−eps."""
    ok = [(c, gcc, ncomp, m) for (c, gcc, ncomp, m) in curve if gcc >= 1 - eps]
    if not ok:
        return None
    return max(ok, key=lambda r: r[0])          # largest φ*


# ── local metrics ─────────────────────────────────────────────────────────────
def local_metrics(phi, src, dst, n):
    import igraph as ig
    w = phi[src, dst].astype(float)
    G = ig.Graph(n=n, edges=list(zip(src.tolist(), dst.tolist())))
    G.es["weight"] = w.tolist()
    deg = np.array(G.degree(), dtype=float)
    wdeg = np.zeros(n); np.add.at(wdeg, src, w); np.add.at(wdeg, dst, w)
    clus = np.array(G.transitivity_local_undirected(mode="zero"))
    clus_w = np.array(G.transitivity_local_undirected(mode="zero",
                                                       weights="weight"))
    return {"degree": deg, "weighted_degree": wdeg,
            "clustering": clus, "clustering_w": clus_w}


def knn_edges(phi, k):
    """Top-k neighbors per node by φ, symmetrized (union)."""
    n = phi.shape[0]
    idx = np.argpartition(-phi, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    m = phi[rows, cols] > 0                       # drop zero-φ padding
    rows, cols = rows[m], cols[m]
    a, b = np.minimum(rows, cols), np.maximum(rows, cols)
    e = np.unique(np.stack([a, b], 1), axis=0)
    return e[:, 0], e[:, 1]


def soft_clustering(phi, kcap=K_SOFT):
    """Threshold-free Zhang–Horvath weighted clustering on the top-kcap φ
    neighborhood per node. C_i = Σ_jk w_ij w_jk w_ki / (Σ_{j≠k} w_ij w_ik).
    Restricted to top-kcap neighbors for tractability (kcap→n = exact)."""
    n = phi.shape[0]
    W = np.clip(phi, 0, None)
    idx = np.argpartition(-W, kcap, axis=1)[:, :kcap]
    C = np.zeros(n)
    for i in range(n):
        nb = idx[i]
        wi = W[i, nb]
        sub = W[np.ix_(nb, nb)]
        num = wi @ sub @ wi
        den = wi.sum() ** 2 - (wi ** 2).sum()
        C[i] = num / den if den > 0 else 0.0
    return C


# ── driver ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--features_file")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--outdir", default="figures/edgedef")
    ap.add_argument("--corr", choices=["phi", "pearson"], default="phi")
    ap.add_argument("--alive_lo", type=float, default=ALIVE_LO)
    ap.add_argument("--k_soft", type=int, default=K_SOFT)
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    npz = np.load(args.npz, allow_pickle=True)
    phi, p, alive = phi_matrix(npz, corr=args.corr, alive_lo=args.alive_lo)
    n = phi.shape[0]
    log.info("alive: %d", n)

    tracked_pos = []
    if args.features_file:
        with open(args.features_file) as f:
            feats = [int(v) for v in json.load(f)[str(args.layer)]]
        pos = {g: i for i, g in enumerate(alive)}
        tracked_pos = [pos[g] for g in feats if g in pos]

    # 1) percolation curve + ε→threshold map
    log.info("percolation curve…")
    curve = percolation_curve(phi, FINE_PHI)
    eps_sel = {}
    for eps in EPS_GRID:
        sel = select_threshold_for_eps(curve, eps)
        eps_sel[float(eps)] = sel
        if sel:
            log.info("ε=%.2f → φ*=%.3f (GCC=%.3f, comps=%d, edges=%d)",
                     eps, sel[0], sel[1], sel[2], sel[3])

    # 2) local metrics at each ε-selected φ*  → graceful-degradation test
    from scipy.stats import spearmanr
    metric_by_eps = {}
    for eps, sel in eps_sel.items():
        if not sel:
            continue
        src, dst = edges_at_phi(phi, sel[0])
        metric_by_eps[eps] = local_metrics(phi, src, dst, n)

    # 3) per-node kNN definitions
    metric_by_k = {}
    for k in K_GRID:
        src, dst = knn_edges(phi, int(k))
        metric_by_k[int(k)] = local_metrics(phi, src, dst, n)

    # 4) threshold-free soft clustering
    log.info("soft (threshold-free) clustering, kcap=%d…", args.k_soft)
    soft = soft_clustering(phi, args.k_soft)

    # ── graceful-degradation summary: Spearman of each metric vs the
    #    densest-ε reference, as ε tightens ─────────────────────────────
    epss = sorted(metric_by_eps)
    ref_eps = max(epss)                        # loosest = densest graph
    degr = {m: [] for m in ["degree", "weighted_degree",
                             "clustering", "clustering_w"]}
    for eps in epss:
        for m in degr:
            rho = spearmanr(metric_by_eps[eps][m],
                            metric_by_eps[ref_eps][m]).statistic
            degr[m].append(rho)

    # cross-definition agreement: soft clustering vs kNN vs ε-selected
    agree = {}
    if epss:
        mid = epss[len(epss) // 2]
        for label, cw in [("clustering_w@ε", metric_by_eps[mid]["clustering_w"]),
                          *[(f"clustering_w@k{k}", metric_by_k[k]["clustering_w"])
                            for k in metric_by_k]]:
            agree[label] = float(spearmanr(cw, soft).statistic)

    # ── figures ────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    cs = [c for c, *_ in curve]; gccs = [g for _, g, *_ in curve]
    ncomps = [nc for _, _, nc, _ in curve]
    ax[0].plot(cs, gccs, "-"); ax[0].set_xlabel("φ*"); ax[0].set_ylabel("GCC frac")
    for eps, sel in eps_sel.items():
        if sel:
            ax[0].axvline(sel[0], ls=":", alpha=.4)
            ax[0].annotate(f"ε={eps:g}", (sel[0], 1 - eps), fontsize=6)
    ax[0].set_title("percolation + ε-selected φ*")
    ax[1].plot(cs, ncomps); ax[1].set_yscale("log")
    ax[1].set_xlabel("φ*"); ax[1].set_title("# components")
    for m, ys in degr.items():
        ax[2].plot(epss, ys, "o-", label=m)
    ax[2].set_xlabel("ε"); ax[2].set_ylim(0, 1.02)
    ax[2].set_title(f"local-metric rank vs ε={ref_eps:g} ref"); ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(args.outdir) / "edge_definition.png", dpi=180)
    log.info("wrote edge_definition.png")

    json.dump({"eps_selected": {str(k): v for k, v in eps_sel.items()},
               "graceful_degradation": {m: list(map(float, v))
                                        for m, v in degr.items()},
               "eps_grid": list(map(float, epss)),
               "soft_vs_defs": agree},
              open(Path(args.outdir) / "edge_definition.json", "w"), indent=1)

    # node-level TSV for the H1 join later
    with open(Path(args.outdir) / "local_metrics_nodes.tsv", "w") as f:
        cols = ["degree", "weighted_degree", "clustering", "clustering_w"]
        f.write("feature\t" + "\t".join(cols) + "\tsoft_clustering\n")
        mid = epss[len(epss) // 2] if epss else None
        M = metric_by_eps[mid]
        for j, g in enumerate(alive):
            f.write(f"{g}\t" + "\t".join(f"{M[c][j]:.6g}" for c in cols)
                    + f"\t{soft[j]:.6g}\n")
    log.info("done")


if __name__ == "__main__":
    main()
