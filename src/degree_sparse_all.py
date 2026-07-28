"""degree_sparse_all.py — degree/clustering on SPARSIFIED coactivation graphs,
every layer (Cam 2026-07-25).

Why this exists
---------------
graph_metrics_all.py computed degree on the RAW φ matrix (no edge cut) and found
nothing: pooled n=2371, ρ(strength, gen-success) = -0.03, ρ(eff_degree, ·) =
-0.03, flat deciles. But the raw φ graph is nearly complete — median effective
degree ≈ 2000 of ~15.8k alive features, and ρ(strength, firing_rate) = 0.33–0.75.
So `strength` was summing thousands of tiny positive φ and mostly measuring
"weakly correlated with everything" ≈ firing rate. That is a MEASUREMENT
failure, not evidence against H2: on the raw graph, "degree" does not mean
"number of features I actually coactivate with".

This script cuts edges first, so degree has dynamic range. On L20 the existing
ε-selector output shows the difference: φ*=0.09 (ε=0.05) → 216k edges over 15.8k
nodes ≈ mean degree 27; φ*=0.18 (ε=0.5) ≈ mean degree 6. Versus ~2000 raw.

Graph definitions (all from edge_definition.py, reused VERBATIM)
---------------------------------------------------------------
  ε-selected global φ*  — per layer, the SPARSEST threshold whose giant
        component still covers ≥ (1−ε) of alive nodes. This is the principled
        cross-layer comparison: density is matched by CONNECTIVITY rather than
        by a raw φ value, which is what the layer confound demands.
  per-node kNN          — top-k φ neighbours, symmetrized. Degree-homogenizing
        by construction (degree ≈ k), so it is a control: if a "degree" effect
        shows up here too, the effect is not about degree.

Metrics per node, per definition: degree, weighted_degree (Σφ over kept edges),
clustering (binary local CC), clustering_w (Barrat weighted local CC).

PRE-REGISTRATION (read before interpreting)
-------------------------------------------
This emits 4 metrics × ~6 graph definitions. Testing all of them against
gen-success in both directions is ~48 comparisons and WILL produce something
that looks significant at p<0.05 by chance. The primary test is declared here,
in advance:

    PRIMARY:  degree @ ε=0.05, direction LOW, z-scored within layer,
              late-layer slice (2b L16-25 / 9b L24-41).

Everything else is exploratory and must be reported as such.

Outputs
-------
  <out>.tsv   pooled, one row per (layer, alive feature), one column per
              (metric, definition) — keyed "<layer>_<feature>" for the join
  <out>.json  per-layer ε→φ* map, edge counts, GCC, mean degree (the
              dynamic-range receipt; inspect this before trusting the TSV)

Usage (cluster, from gsae/arad/):
    # ONE layer first, to time it
    python degree_sparse_all.py --coact_dir results/coact_2b_pile \
        --model_size 2b --layers 20 --out figures/2b_pile_edgedef/degree_sparse_l20

    # all layers
    python degree_sparse_all.py --coact_dir results/coact_2b_pile \
        --model_size 2b --layers all \
        --out figures/2b_pile_edgedef/degree_sparse_all_layers
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from betweenness_stability import phi_matrix, ALIVE_LO
from edge_definition import (edges_at_phi, gcc_fraction, knn_edges,
                             local_metrics, select_threshold_for_eps)

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

N_LAYERS = {"2b": 26, "9b": 42}
METRICS = ["degree", "weighted_degree", "clustering", "clustering_w"]

# Grid brackets the L20 ε-selections (0.07–0.18) without descending into the
# multi-million-edge regime where the union-find loop crawls. edge_definition's
# FINE_PHI starts at 0.02, which is fine for one layer but not for 26.
DEFAULT_PHI_GRID = np.round(np.arange(0.04, 0.31, 0.01), 3)
DEFAULT_EPS = [0.5, 0.1, 0.05, 0.01]
DEFAULT_K = [10, 50]


def percolation_curve_guarded(phi, grid, max_edges: int):
    """Percolation curve, but cuts yielding > max_edges are recorded as GCC=1.0
    without running union-find.

    Safe for the ε-selector: it takes the LARGEST φ* meeting GCC ≥ 1−ε, and a
    skipped cut is denser (smaller φ*, more connected) than any cut we actually
    evaluate — so marking it 1.0 can never displace a legitimate selection. It
    only avoids paying for a Python-loop union-find over millions of edges.
    """
    n = phi.shape[0]
    out = []
    for c in grid:
        src, dst = edges_at_phi(phi, float(c))
        m = len(src)
        if m == 0:
            out.append((float(c), 0.0, n, 0))
            continue
        if m > max_edges:
            out.append((float(c), 1.0, 1, m))
            continue
        gcc, ncomp = gcc_fraction(src, dst, n)
        out.append((float(c), gcc, ncomp, m))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coact_dir", default="results/coact_2b_pile")
    ap.add_argument("--model_size", choices=["2b", "9b"], default="2b")
    ap.add_argument("--layers", default="all", help='"all", "20", or "6,12,20"')
    ap.add_argument("--corr", choices=["phi", "pearson"], default="phi")
    ap.add_argument("--alive_lo", type=float, default=ALIVE_LO)
    ap.add_argument("--eps", default=",".join(str(e) for e in DEFAULT_EPS),
                    help="comma-separated ε values for the global-φ selector")
    ap.add_argument("--knn", default=",".join(str(k) for k in DEFAULT_K),
                    help="comma-separated k for the kNN control graphs "
                         "(empty string to skip)")
    ap.add_argument("--phi_grid_lo", type=float, default=0.04)
    ap.add_argument("--phi_grid_hi", type=float, default=0.30)
    ap.add_argument("--phi_grid_step", type=float, default=0.01)
    ap.add_argument("--max_edges_perc", type=int, default=2_000_000,
                    help="skip union-find above this edge count (see docstring)")
    ap.add_argument("--out", default="figures/2b_pile_edgedef/degree_sparse_all_layers",
                    help="path PREFIX; writes <out>.tsv and <out>.json")
    args = ap.parse_args()

    layers = (list(range(N_LAYERS[args.model_size])) if args.layers == "all"
              else sorted({int(x) for x in args.layers.split(",")}))
    eps_list = [float(e) for e in args.eps.split(",") if e.strip()]
    k_list = [int(k) for k in args.knn.split(",") if k.strip()]
    grid = np.round(np.arange(args.phi_grid_lo,
                              args.phi_grid_hi + 1e-9,
                              args.phi_grid_step), 4)

    out_tsv = Path(f"{args.out}.tsv")
    out_json = Path(f"{args.out}.json")
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    coact_dir = Path(args.coact_dir)

    defs = [f"e{e:g}" for e in eps_list] + [f"k{k}" for k in k_list]
    columns = ["layer", "feature", "firing_rate"] + [
        f"{m}_{d}" for d in defs for m in METRICS]

    rows = []
    receipts = {}
    for L in layers:
        npz_path = coact_dir / f"coact_l{L}.npz"
        if not npz_path.exists():
            log.warning("SKIP L%d — %s not found", L, npz_path)
            continue
        npz = np.load(npz_path, allow_pickle=True)
        phi, p, alive = phi_matrix(npz, corr=args.corr, alive_lo=args.alive_lo)
        n = phi.shape[0]
        log.info("L%2d: alive=%d — percolation over %d cuts…", L, n, len(grid))

        curve = percolation_curve_guarded(phi, grid, args.max_edges_perc)
        per_def = {}
        rec = {"alive": int(n), "eps": {}, "knn": {}}

        for e in eps_list:
            sel = select_threshold_for_eps(curve, e)
            if sel is None:
                log.warning("L%2d ε=%g: no cut reaches GCC ≥ %.2f — column "
                            "will be NaN", L, e, 1 - e)
                per_def[f"e{e:g}"] = {m: np.full(n, np.nan) for m in METRICS}
                rec["eps"][str(e)] = None
                continue
            phi_star, gcc, ncomp, m_edges = sel
            src, dst = edges_at_phi(phi, phi_star)
            per_def[f"e{e:g}"] = local_metrics(phi, src, dst, n)
            mean_deg = float(per_def[f"e{e:g}"]["degree"].mean())
            rec["eps"][str(e)] = {"phi_star": phi_star, "gcc": gcc,
                                  "n_comp": int(ncomp), "edges": int(m_edges),
                                  "mean_degree": mean_deg}
            log.info("L%2d ε=%-4g φ*=%.3f  GCC=%.3f  edges=%d  "
                     "mean_deg=%.1f  med_deg=%.0f", L, e, phi_star, gcc,
                     m_edges, mean_deg,
                     float(np.median(per_def[f"e{e:g}"]["degree"])))

        for k in k_list:
            src, dst = knn_edges(phi, k)
            per_def[f"k{k}"] = local_metrics(phi, src, dst, n)
            rec["knn"][str(k)] = {
                "edges": int(len(src)),
                "mean_degree": float(per_def[f"k{k}"]["degree"].mean())}
            log.info("L%2d k=%-3d edges=%d mean_deg=%.1f", L, k, len(src),
                     rec["knn"][str(k)]["mean_degree"])

        fr = p[alive]
        for i, feat in enumerate(alive.tolist()):
            row = [L, int(feat), fr[i]]
            for d in defs:
                for m in METRICS:
                    row.append(per_def[d][m][i])
            rows.append(row)

        receipts[str(L)] = rec
        del npz, phi, per_def
        log.info("L%2d: done", L)

    with open(out_tsv, "w") as f:
        f.write("\t".join(columns) + "\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]}\t" +
                    "\t".join(f"{v:.6g}" for v in r[2:]) + "\n")
    with open(out_json, "w") as f:
        json.dump({"receipts": receipts,
                   "definitions": defs,
                   "metrics": METRICS,
                   "primary_test": "degree_e0.05, direction=low, "
                                   "z-scored within layer, late layers"},
                  f, indent=1)
    log.info("wrote %s (%d rows, %d layers) and %s",
             out_tsv, len(rows), len(receipts), out_json)


if __name__ == "__main__":
    main()
