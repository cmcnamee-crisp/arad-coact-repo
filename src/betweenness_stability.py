"""betweenness_stability.py — how stable is betweenness centrality w.r.t. the
edge-inclusion threshold on the SAE coactivation graph?

Motivation (Cam, 2026-07-06): high betweenness is typically robust to graph
perturbations, but our hypothesis is about LOW betweenness — so instability
in the low tail would be a real problem. Two sweeps:

    Figure A: x = φ threshold (0 → 1), y = betweenness centrality
    Figure B: x = α-quantile edge cutoff, y = betweenness centrality

Each figure: spaghetti lines for the tracked (Arad layer-20) features,
median/IQR band over all alive features, plus a rank-stability panel —
Spearman ρ of the betweenness vector between consecutive thresholds and
Jaccard overlap of the bottom-q "low-betweenness" set vs the reference
threshold. Absolute betweenness necessarily drifts as edges are removed;
rank stability of the low tail is the quantity our score depends on.

CPU-only; runs on the .npz from build_coact_layer20.py.

Usage:
    python betweenness_stability.py --npz results/coact_l20_np.npz \
        --features_file saes-are-good-for-steering/data/features/gemma_2b_features.json \
        --layer 20 --outdir figures/
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

# Alive threshold. The toy-pipeline value (0.01) is WRONG for GemmaScope:
# median layer-20 firing rate is ~2.5e-3 (avg L0 71/16384 ≈ 4e-3), so p>0.01
# keeps only ~1.5k features and <15% of Arad's steering features (measured
# 2026-07-07 on 500k pile tokens). 3e-4 covers 99% of the Arad-100 with a
# ≥150 co-fire count floor at 500k tokens.
ALIVE_LO = 3e-4
PHI_GRID = np.array([0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                     0.6, 0.7, 0.8, 0.9])
ALPHA_GRID = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
BTW_SAMPLES = 2048       # k for approximate betweenness (None = exact)
LOW_Q = 0.25             # "low-betweenness set" = bottom quartile


def phi_matrix(npz, corr: str = "phi",
               alive_lo: float = ALIVE_LO) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (corr_matrix, p, alive_idx) from raw counts.

    corr="phi"      — binary φ-coefficient (PRIMARY)
    corr="pearson"  — Pearson of continuous activations, from cross_sum
    """
    n = float(npz["n_tokens"])
    p = npz["firing_counts"] / n
    alive = np.where((p > alive_lo) & (p < 0.99))[0]
    if corr == "phi":
        pij = npz["coact_counts"][np.ix_(alive, alive)] / n
        pa = p[alive]
        denom = np.sqrt(pa * (1 - pa))
        m = (pij - np.outer(pa, pa)) / np.outer(denom, denom)
    elif corr == "pearson":
        if "cross_sum" not in npz:
            raise KeyError("npz lacks cross_sum — re-extract with the "
                           "2026-07-06+ build_coact.py")
        mu = (npz["act_sum"] / n)[alive]
        var = (npz["act_sq_sum"] / n)[alive] - mu ** 2
        exy = npz["cross_sum"][np.ix_(alive, alive)] / n
        m = (exy - np.outer(mu, mu)) / np.sqrt(np.outer(var, var))
    else:
        raise ValueError(corr)
    np.fill_diagonal(m, 0.0)
    return m.astype(np.float32), p, alive


def betweenness(adj: np.ndarray, k: int | None) -> np.ndarray:
    """Exact betweenness via igraph (C-backed, minutes at ~16k nodes) when
    available; falls back to networkx k-sample approximation (slow, pure
    python — fine ≲2k nodes)."""
    n = adj.shape[0]
    try:
        import igraph as ig
        src, dst = np.nonzero(np.triu(adj, 1))
        G = ig.Graph(n=n, edges=list(zip(src.tolist(), dst.tolist())))
        b = np.array(G.betweenness())
        norm = (n - 1) * (n - 2) / 2          # match networkx normalization
        return b / norm if norm > 0 else b
    except ImportError:
        import networkx as nx
        G = nx.from_numpy_array(adj)
        kk = None if (k is None or k >= n) else k
        b = nx.betweenness_centrality(G, k=kk, seed=0)
        return np.array([b[i] for i in range(n)])


def sweep(phi: np.ndarray, thresholds, mode: str, k: int | None):
    """mode='phi': edge iff φ>t. mode='alpha': edge iff φ > (1-α)-quantile."""
    out = {}
    offdiag = phi[np.triu_indices_from(phi, 1)]
    for t in thresholds:
        cut = t if mode == "phi" else np.quantile(offdiag, 1 - t)
        adj = (phi > cut).astype(np.uint8)
        n_edges = int(adj.sum()) // 2
        if n_edges == 0:
            log.warning("%s=%.3g: empty graph, skipping", mode, t)
            continue
        b = betweenness(adj, k)
        out[float(t)] = {"btw": b, "n_edges": n_edges, "cut_phi": float(cut)}
        log.info("%s=%.3g | edges=%d | btw>0: %.1f%%",
                 mode, t, n_edges, 100 * (b > 0).mean())
    return out


def rank_stability(sweep_out: dict, low_q: float):
    """Consecutive-threshold Spearman ρ + low-set Jaccard vs the DENSEST
    graph (most edges = best-estimated reference; previously 'first
    threshold', which for the α sweep was the sparsest — an artifact)."""
    from scipy.stats import spearmanr
    ts = sorted(sweep_out)
    rows = []
    t_ref = max(ts, key=lambda t: sweep_out[t]["n_edges"])
    ref_b = sweep_out[t_ref]["btw"]
    ref_low = set(np.where(ref_b <= np.quantile(ref_b, low_q))[0])
    for i, t in enumerate(ts):
        b = sweep_out[t]["btw"]
        rho_prev = (spearmanr(b, sweep_out[ts[i - 1]]["btw"]).statistic
                    if i else 1.0)
        low = set(np.where(b <= np.quantile(b, low_q))[0])
        jac = len(low & ref_low) / max(len(low | ref_low), 1)
        rows.append((t, rho_prev, jac, sweep_out[t]["n_edges"]))
    return rows


def make_figure(sweep_out, stability_rows, tracked_pos, mode, outpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = sorted(sweep_out)
    B = np.stack([sweep_out[t]["btw"] for t in ts])        # (T, n_alive)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    med = np.median(B, 1)
    q1, q3 = np.quantile(B, 0.25, 1), np.quantile(B, 0.75, 1)
    ax.fill_between(ts, q1, q3, alpha=0.25, label="alive IQR")
    ax.plot(ts, med, lw=2, label="alive median")
    for j in tracked_pos:
        ax.plot(ts, B[:, j], lw=0.6, alpha=0.5, color="crimson")
    ax.plot([], [], color="crimson", lw=0.6, label="Arad L20 features")
    ax.set_xlabel("φ threshold" if mode == "phi" else "α (edge quantile)")
    ax.set_ylabel("betweenness centrality")
    ax.set_yscale("symlog", linthresh=1e-5)
    if mode == "alpha":
        ax.set_xscale("log")
    ax.legend(fontsize=8)

    ax = axes[1]
    t_, rho, jac, _ = zip(*stability_rows)
    ax.plot(t_, rho, "o-", label="Spearman ρ vs prev threshold")
    ax.plot(t_, jac, "s-", label=f"bottom-{int(100*LOW_Q)}% set Jaccard vs ref")
    ax.set_xlabel(axes[0].get_xlabel())
    ax.set_ylim(0, 1.02)
    if mode == "alpha":
        ax.set_xscale("log")
    ax.legend(fontsize=8)
    ax.set_title("rank stability")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    log.info("wrote %s", outpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--features_file")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--btw_samples", type=int, default=BTW_SAMPLES,
                    help="k for approximate betweenness; 0 = exact")
    ap.add_argument("--corr", choices=["phi", "pearson"], default="phi",
                    help="binary φ (primary) or continuous Pearson")
    ap.add_argument("--alive_lo", type=float, default=ALIVE_LO,
                    help="min firing rate to include a feature "
                         f"(default {ALIVE_LO:g}; see header note)")
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    k = args.btw_samples or None

    npz = np.load(args.npz, allow_pickle=True)
    phi, p, alive = phi_matrix(npz, corr=args.corr, alive_lo=args.alive_lo)
    log.info("alive features: %d / %d", len(alive), len(p))

    tracked_pos = []
    if args.features_file:
        with open(args.features_file) as f:
            feats = [int(v) for v in json.load(f)[str(args.layer)]]
        pos = {g: i for i, g in enumerate(alive)}
        tracked_pos = [pos[g] for g in feats if g in pos]
        log.info("tracked Arad features alive: %d / %d", len(tracked_pos), len(feats))

    for mode, grid in (("phi", PHI_GRID), ("alpha", ALPHA_GRID)):
        out = sweep(phi, grid, mode, k)
        rows = rank_stability(out, LOW_Q)
        make_figure(out, rows, tracked_pos, mode,
                    str(Path(args.outdir) / f"btw_stability_{mode}.png"))
        # long-form TSV for downstream joins
        with open(Path(args.outdir) / f"btw_stability_{mode}.tsv", "w") as f:
            f.write("threshold\tfeature\tbetweenness\n")
            for t in sorted(out):
                for j, g in enumerate(alive):
                    f.write(f"{t}\t{g}\t{out[t]['btw'][j]:.6g}\n")


if __name__ == "__main__":
    main()
