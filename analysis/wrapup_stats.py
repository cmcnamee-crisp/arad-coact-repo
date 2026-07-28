"""wrapup_stats.py — every numerical claim in the README, computed from the
shipped data (Cam 2026-07-27).

Run this to regenerate the results table rather than trusting the prose. All
seven analyses print to stdout; --json writes a machine-readable dump.

  1. POPULATION ACCOUNTING   where the 2600/4200 Arad features go
  2. DEPTH PROFILE           rho(layer, metric) — the confound, quantified
  3. WITHIN vs POOLED        rho(metric, gen-success) pooled and within-layer
  4. FIRING-RATE ROBUSTNESS  is the null just measurement attenuation?
  5. THRESHOLD ROBUSTNESS    does the degree ranking survive changing phi*?
  6. EXTREME-DEGREE TEST     layer-matched permutation test on the top-k hubs
  7. DEPTH x DEGREE GRID     is it depth, degree, or both?

Usage:
    python analysis/wrapup_stats.py --model 2b
    python analysis/wrapup_stats.py --model 9b --json results/9b/stats.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

CFG = {
    "2b": dict(n_layers=26, late=16,
               gs="data/2b/gemma2_2b_gen_success_all_le3.json",
               gs_unfiltered=None,
               os="data/2b/gemma2_2b_output_scores.json",
               ins="data/2b/gemma2_2b_input_scores.json",
               raw="data/2b/graph_metrics_population.tsv",
               sparse="data/2b/degree_sparse_population.tsv",
               n_arad=2600),
    "9b": dict(n_layers=42, late=24,
               gs="data/9b/gemma2_9b_gen_success_all_gt20_le3.json",
               gs_unfiltered=None,
               os="data/9b/gemma2_9b_output_scores.json",
               ins="data/9b/gemma2_9b_input_scores.json",
               raw="data/9b/graph_metrics_population.tsv",
               sparse="data/9b/degree_sparse_population.tsv",
               n_arad=4200),
}
METRICS = [("soft_clustering", "raw"), ("strength", "raw"),
           ("eff_degree", "raw"), ("degree_e0.05", "sparse"),
           ("weighted_degree_e0.05", "sparse"),
           ("clustering_e0.05", "sparse")]
EPS_DEFS = ["e0.5", "e0.1", "e0.05", "e0.01", "k10", "k50"]


def load_tsv(p):
    out = {}
    with open(p) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(int(r["layer"]), int(r["feature"]))] = r
    return out


def within_layer_rho(x, y, lay, min_n=15):
    rs = []
    for L in np.unique(lay):
        m = lay == L
        if m.sum() >= min_n and np.nanstd(x[m]) > 0 and np.nanstd(y[m]) > 0:
            rs.append(spearmanr(x[m], y[m], nan_policy="omit").statistic)
    return np.array(rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["2b", "9b"], required=True)
    ap.add_argument("--n_perm", type=int, default=20000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    c = CFG[args.model]
    rng = np.random.default_rng(0)
    out = {"model": args.model}

    raw, spa = load_tsv(c["raw"]), load_tsv(c["sparse"])
    gs = json.load(open(c["gs"]))
    os_ = json.load(open(c["os"]))
    in_ = json.load(open(c["ins"]))

    lay, y, cols, fr = [], [], {m: [] for m, _ in METRICS}, []
    xo, xi = [], []
    for k, v in gs.items():
        L, f = map(int, k.split("_"))
        if (L, f) not in raw or (L, f) not in spa or k not in os_:
            continue
        lay.append(L); y.append(v); xo.append(os_[k]); xi.append(in_.get(k, np.nan))
        fr.append(float(raw[(L, f)]["firing_rate"]))
        for m, src in METRICS:
            cols[m].append(float((raw if src == "raw" else spa)[(L, f)][m]))
    lay = np.array(lay); y = np.array(y); fr = np.array(fr)
    xo = np.array(xo); xi = np.array(xi, dtype=float)
    M = {m: np.array(v, dtype=float) for m, v in cols.items()}
    late = lay >= c["late"]

    print(f"\n{'='*74}\n  gemma-2-{args.model}\n{'='*74}")

    # ── 1. population accounting
    print(f"\n[1] POPULATION")
    print(f"  Arad feature files            : {c['n_arad']}")
    print(f"  after over-cap filter (gs<=3) : {len(gs)}")
    print(f"  joined w/ coactivation graph  : {len(y)}   <- all analyses use this")
    print(f"  late layers (L>={c['late']})           : {int(late.sum())}")
    out["n_population"] = len(y); out["n_late"] = int(late.sum())

    # ── 2. depth profile
    print(f"\n[2] DEPTH PROFILE  rho(layer, .)")
    dep = {"output_score": spearmanr(lay, xo).statistic,
           "gen_success": spearmanr(lay, y).statistic}
    ok = np.isfinite(xi)
    dep["input_score"] = spearmanr(lay[ok], xi[ok]).statistic
    for m, _ in METRICS:
        dep[m] = spearmanr(lay, M[m]).statistic
    for k_, v_ in dep.items():
        print(f"  {k_:26s} {v_:+.3f}")
    out["depth_rho"] = dep

    # ── 3. within vs pooled association with gen-success
    print(f"\n[3] rho(metric, gen-success)   pooled | within-layer median | late within")
    assoc = {}
    for m, _ in METRICS + [("output_score", None)]:
        v = xo if m == "output_score" else M[m]
        w = within_layer_rho(v, y, lay)
        wl = within_layer_rho(v[late], y[late], lay[late])
        assoc[m] = dict(pooled=float(spearmanr(v, y).statistic),
                        within=float(np.median(w)),
                        within_late=float(np.median(wl)) if len(wl) else float("nan"))
        print(f"  {m:26s} {assoc[m]['pooled']:+.3f} | {assoc[m]['within']:+.3f} "
              f"| {assoc[m]['within_late']:+.3f}")
    out["assoc"] = assoc

    # ── 4. firing-rate robustness (is the null measurement attenuation?)
    print(f"\n[4] FIRING-RATE QUARTILE  (median within-layer rho vs gen-success)")
    q = np.quantile(fr, [.25, .5, .75])
    bins = [("Q1 rarest", fr <= q[0]), ("Q2", (fr > q[0]) & (fr <= q[1])),
            ("Q3", (fr > q[1]) & (fr <= q[2])), ("Q4 most active", fr > q[2])]
    print("  " + " " * 24 + "".join(f"{b[0]:>16s}" for b in bins))
    fq = {}
    for m, _ in METRICS:
        cells, row = [], {}
        for nm, mask in bins:
            w = within_layer_rho(M[m][mask], y[mask], lay[mask])
            val = float(np.median(w)) if len(w) else float("nan")
            row[nm] = val; cells.append(f"{val:+.3f}")
        fq[m] = row
        print(f"  {m:24s}" + "".join(f"{v:>16s}" for v in cells))
    print("  (no monotone recovery as measurement quality improves => not attenuation)")
    out["firing_quartile"] = fq

    # ── 5. threshold robustness of the degree ranking
    print(f"\n[5] THRESHOLD ROBUSTNESS  median within-layer rho between graph definitions")
    have = [d for d in EPS_DEFS if f"degree_{d}" in next(iter(spa.values()))]
    D = {d: np.array([float(spa[(L, f)][f"degree_{d}"])
                      for L, f in zip(lay, [int(k.split('_')[1]) for k in gs
                                            if (int(k.split('_')[0]),
                                                int(k.split('_')[1])) in spa
                                            and (int(k.split('_')[0]),
                                                 int(k.split('_')[1])) in raw
                                            and k in os_])])
         for d in have} if False else None
    # simpler: rebuild aligned arrays
    keys = [(L, int(k.split("_")[1])) for L, k in zip(lay, [k for k in gs
            if (int(k.split('_')[0]), int(k.split('_')[1])) in raw
            and (int(k.split('_')[0]), int(k.split('_')[1])) in spa
            and k in os_])]
    D = {d: np.array([float(spa[k][f"degree_{d}"]) for k in keys]) for d in have}
    print("        " + "".join(f"{d:>9s}" for d in have))
    thr = {}
    for a in have:
        cells, row = [], {}
        for b in have:
            if a == b:
                cells.append("     1.00"); row[b] = 1.0; continue
            w = within_layer_rho(D[a], D[b], lay)
            row[b] = float(np.median(w)); cells.append(f"{row[b]:>9.2f}")
        thr[a] = row
        print(f"  {a:>6s}" + "".join(cells))
    out["threshold_robustness"] = thr

    # ── 6. extreme-degree layer-matched permutation test
    print(f"\n[6] EXTREME DEGREE  layer-matched permutation test, late layers "
          f"(n_perm={args.n_perm})")
    d = M["degree_e0.05"]
    idx = np.where(late)[0]
    byl = {L: np.where(lay == L)[0] for L in np.unique(lay)}
    ext = {}
    for k in [5, 9, 10, 20, 50]:
        if k > len(idx):
            continue
        sel = idx[np.argsort(-d[idx])][:k]
        obs = y[sel].mean(); cnt = Counter(lay[sel])
        draws = np.array([y[np.concatenate(
            [rng.choice(byl[L], cc, replace=False) for L, cc in cnt.items()])].mean()
            for _ in range(args.n_perm)])
        z = (obs - draws.mean()) / draws.std()
        p = ((draws >= obs).sum() + 1) / (len(draws) + 1)
        ext[k] = dict(obs=float(obs), null=float(draws.mean()),
                      sd=float(draws.std()), z=float(z), p=float(p))
        print(f"    top-{k:<3d} obs={obs:.3f}  layer-matched null={draws.mean():.3f}"
              f"+/-{draws.std():.3f}  z={z:+.2f}  one-sided p={p:.3f}")
    out["extreme_degree"] = ext

    # ── 6b. where the global degree extremes actually live
    p99 = np.percentile(d, 99)
    hi = d >= p99
    print(f"\n  Global degree p99={p99:.0f}, max={d.max():.0f}. "
          f"{int(hi.sum())} features at/above p99, by layer:")
    print(f"    {dict(sorted(Counter(lay[hi]).items()))}")
    print(f"    their mean gen-success={y[hi].mean():.3f} vs population {y.mean():.3f}")
    out["p99_layers"] = {int(k): int(v) for k, v in Counter(lay[hi]).items()}

    # ── 7. depth x degree grid
    print(f"\n[7] DEPTH x DEGREE  mean gen-success")
    dq = np.quantile(d, [.25, .5, .75]); dbin = np.digitize(d, dq)
    nl = c["n_layers"]
    bands = [(0, nl // 3 - 1), (nl // 3, 2 * nl // 3 - 1),
             (2 * nl // 3, nl - 2), (nl - 1, nl - 1)]
    print(f"    {'band':>12} {'n':>5} " + "".join(f"{f'degQ{i+1}':>12}" for i in range(4)))
    grid = {}
    for lo, hi_ in bands:
        m = (lay >= lo) & (lay <= hi_)
        cells, row = [], {}
        for qi in range(4):
            kk = m & (dbin == qi)
            row[f"Q{qi+1}"] = float(y[kk].mean()) if kk.sum() >= 5 else None
            cells.append(f"{y[kk].mean():.2f} ({kk.sum()})" if kk.sum() >= 5 else "     -")
        grid[f"L{lo}-{hi_}"] = row
        print(f"    L{lo:>3}-{hi_:<7} {m.sum():>5} " + "".join(f"{c_:>12}" for c_ in cells))
    out["depth_degree_grid"] = grid

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
