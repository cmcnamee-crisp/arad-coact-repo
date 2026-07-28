"""graph_metrics_all.py — per-feature coactivation-graph metrics for EVERY
layer, in one pass over the φ matrix (Cam 2026-07-25).

Supersedes soft_clustering_all.py: same inputs, same φ construction, same
soft-clustering call — plus the DEGREE metrics needed for H2 ("more INDEPENDENT
SAE features steer better"). Emitting them from one φ build avoids paying the
16384² materialization twice, and guarantees clustering and degree are computed
on an identical graph.

Reuses betweenness_stability.phi_matrix and edge_definition.soft_clustering
VERBATIM, so the soft_clustering column must reproduce
soft_clustering_all_layers.tsv exactly — that equality is the regression test on
this refactor.

Metrics per alive feature i, on W = clip(φ, 0, None) (negative coactivation is
not "connection"; same convention as soft_clustering):

    soft_clustering  Zhang–Horvath threshold-free weighted clustering, top-k_soft
                     neighbour cap (H1 metric, unchanged)
    strength         s_i = Σ_j W_ij           — WGCNA soft connectivity (H2 metric)
    eff_degree       exp(H_i), H_i = -Σ_j p_ij log p_ij, p_ij = W_ij / s_i
                     — how many neighbours the coactivation mass really spreads
                     over (a hub with one strong partner has low eff_degree even
                     at high strength)
    top20_mass       Σ_{j∈top20} W_ij / s_i   — concentration sanity check
    firing_rate      p_i = firing_counts / n_tokens — THE confound; degree and
                     firing rate are mechanically linked, so it ships in the
                     table and gets audited, not hidden

Memory: phi_matrix returns a dense float32 (alive × alive) ≈ 1.0 GB at ~16k
alive. Degree metrics are computed in ROW BLOCKS (--row_block) so we never
allocate a second full-size array.

Usage (cluster, from gsae/arad/):
    # all layers, everything (2b)
    python graph_metrics_all.py --coact_dir results/coact_2b_pile \
        --model_size 2b --layers all \
        --out figures/2b_pile_edgedef/graph_metrics_all_layers.tsv

    # ONE layer, for the 9b SLURM array (per-layer file, merged afterwards)
    python graph_metrics_all.py --coact_dir results/coact_9b_pile \
        --model_size 9b --layers "$SLURM_ARRAY_TASK_ID" \
        --out figures/9b_pile_edgedef/metrics_by_layer/L$SLURM_ARRAY_TASK_ID.tsv

    # degree only (seconds/layer — soft-clustering is the expensive part)
    python graph_metrics_all.py --layers all --skip_soft \
        --out figures/2b_pile_edgedef/degree_all_layers.tsv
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
COLUMNS = ["layer", "feature", "soft_clustering", "strength", "eff_degree",
           "top20_mass", "firing_rate"]


def degree_metrics(phi: np.ndarray, row_block: int = 2048, top_k: int = 20):
    """strength, eff_degree, top-k mass fraction from φ, in row blocks.

    Diagonal of φ is already zeroed by phi_matrix, so no self-loop correction.
    """
    n = phi.shape[0]
    strength = np.zeros(n, dtype=np.float64)
    eff_degree = np.zeros(n, dtype=np.float64)
    topk_mass = np.zeros(n, dtype=np.float64)

    for lo in range(0, n, row_block):
        hi = min(lo + row_block, n)
        W = np.clip(phi[lo:hi], 0, None).astype(np.float64)   # block only

        s = W.sum(axis=1)
        strength[lo:hi] = s

        # Shannon entropy of the normalized weight profile -> effective degree.
        # Rows with s == 0 (fully isolated) get eff_degree 0, mass fraction 0.
        safe = s > 0
        P = np.zeros_like(W)
        P[safe] = W[safe] / s[safe, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            logP = np.where(P > 0, np.log(P), 0.0)
        H = -(P * logP).sum(axis=1)
        eff_degree[lo:hi] = np.where(safe, np.exp(H), 0.0)

        k = min(top_k, W.shape[1] - 1)
        part = np.partition(W, -k, axis=1)[:, -k:]
        topk_mass[lo:hi] = np.where(safe, part.sum(axis=1) / np.where(safe, s, 1.0), 0.0)

        del W, P, logP

    return strength, eff_degree, topk_mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coact_dir", default="results/coact_2b_pile")
    ap.add_argument("--model_size", choices=["2b", "9b"], default="2b")
    ap.add_argument("--layers", default="all",
                    help='"all", "20", or "6,12,20"')
    ap.add_argument("--corr", choices=["phi", "pearson"], default="phi")
    ap.add_argument("--alive_lo", type=float, default=ALIVE_LO)
    ap.add_argument("--k_soft", type=int, default=K_SOFT)
    ap.add_argument("--row_block", type=int, default=2048,
                    help="rows per block for the degree metrics (memory knob)")
    ap.add_argument("--skip_soft", action="store_true",
                    help="skip the expensive soft-clustering loop; emits NaN in "
                         "that column (degree-only fast path)")
    ap.add_argument("--out",
                    default="figures/2b_pile_edgedef/graph_metrics_all_layers.tsv")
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
        phi, p, alive = phi_matrix(npz, corr=args.corr, alive_lo=args.alive_lo)
        n = phi.shape[0]

        log.info("L%2d: alive=%d — degree metrics (row_block=%d)…",
                 L, n, args.row_block)
        strength, eff_degree, topk_mass = degree_metrics(
            phi, row_block=args.row_block)

        if args.skip_soft:
            soft = np.full(n, np.nan)
        else:
            log.info("L%2d: soft-clustering (kcap=%d)…", L, args.k_soft)
            soft = soft_clustering(phi, args.k_soft)

        fr = p[alive]
        # confound audit, logged per layer (see runbook Phase 5.2 #7)
        log.info("L%2d: strength med=%.3f  eff_deg med=%.1f  "
                 "rho(strength,firing)=%.3f  rho(eff_deg,firing)=%.3f",
                 L, float(np.median(strength)), float(np.median(eff_degree)),
                 float(np.corrcoef(strength, fr)[0, 1]),
                 float(np.corrcoef(eff_degree, fr)[0, 1]))

        for i, feat in enumerate(alive.tolist()):
            rows.append((L, int(feat), soft[i], strength[i], eff_degree[i],
                         topk_mass[i], fr[i]))
        del npz, phi
        log.info("L%2d: done (%d features)", L, n)

    with open(args.out, "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for L, feat, sc, st, ed, tm, fr in rows:
            f.write(f"{L}\t{feat}\t{sc:.6g}\t{st:.6g}\t{ed:.6g}\t"
                    f"{tm:.6g}\t{fr:.6g}\n")
    log.info("wrote %s: %d rows across %d layers",
             args.out, len(rows), len({r[0] for r in rows}))


if __name__ == "__main__":
    main()
