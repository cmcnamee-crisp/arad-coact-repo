"""soft_clustering_all.py — threshold-free soft-clustering (Zhang–Horvath
weighted clustering coefficient) for EVERY layer's coactivation graph, so the
clustering-coefficient selector can be pooled across all 26 layers and compared
apples-to-apples with the all-layers output-score panel of Fig 4a.

For each layer L it loads results/coact_2b_pile/coact_l{L}.npz, rebuilds the φ
graph exactly as the L20 analysis did (phi_matrix + alive_lo, PRIMARY = binary
φ), and computes the SAME threshold-free soft_clustering used in
edge_definition.py (no edge cut; top-K_SOFT neighbour cap for tractability).

Output: one pooled TSV, one row per (layer, alive feature):
    layer   feature   soft_clustering
keyed for the join in reproduce_fig4a.py --all_layers panel 2.

This reuses edge_definition.soft_clustering and betweenness_stability.phi_matrix
verbatim, so the all-layers numbers are computed identically to the L20 ones —
the whole point is a like-for-like metric.

Usage (cluster, from gsae/arad/):
    python soft_clustering_all.py \
        --coact_dir results/coact_2b_pile --model_size 2b --layers all \
        --out figures/2b_pile_edgedef/soft_clustering_all_layers.tsv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from betweenness_stability import phi_matrix, ALIVE_LO
from edge_definition import soft_clustering, K_SOFT

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

N_LAYERS = {"2b": 26, "9b": 42}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coact_dir", default="results/coact_2b_pile")
    ap.add_argument("--model_size", choices=["2b", "9b"], default="2b")
    ap.add_argument("--layers", default="all",
                    help='"all", "20", or "6,12,20"')
    ap.add_argument("--corr", choices=["phi", "pearson"], default="phi")
    ap.add_argument("--alive_lo", type=float, default=ALIVE_LO)
    ap.add_argument("--k_soft", type=int, default=K_SOFT)
    ap.add_argument("--out",
                    default="figures/2b_pile_edgedef/soft_clustering_all_layers.tsv")
    args = ap.parse_args()

    if args.layers == "all":
        layers = list(range(N_LAYERS[args.model_size]))
    else:
        layers = sorted({int(x) for x in args.layers.split(",")})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    coact_dir = Path(args.coact_dir)

    rows = []
    for L in layers:
        npz_path = coact_dir / f"coact_l{L}.npz"
        if not npz_path.exists():
            log.warning("SKIP L%d — %s not found", L, npz_path)
            continue
        npz = np.load(npz_path, allow_pickle=True)
        phi, _p, alive = phi_matrix(npz, corr=args.corr, alive_lo=args.alive_lo)
        log.info("L%2d: alive=%d, computing soft-clustering (kcap=%d)…",
                 L, phi.shape[0], args.k_soft)
        soft = soft_clustering(phi, args.k_soft)
        for feat, sc in zip(alive.tolist(), soft.tolist()):
            rows.append((L, int(feat), sc))
        del npz, phi
        log.info("L%2d: done (%d features)", L, len(alive))

    with open(args.out, "w") as f:
        f.write("layer\tfeature\tsoft_clustering\n")
        for L, feat, sc in rows:
            f.write(f"{L}\t{feat}\t{sc:.6g}\n")
    log.info("wrote %s: %d rows across %d layers",
             args.out, len(rows), len({r[0] for r in rows}))


if __name__ == "__main__":
    main()
