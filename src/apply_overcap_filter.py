"""apply_overcap_filter.py — drop features whose generation-success exceeds
Arad's coherence cap (Cam 2026-07-25).

Arad et al. (2505.20063) keep only steering factors whose mean generation
success is <= 3 (coherence). At a feature's OWN released optimal factor, ~3% of
features still exceed 3 — and Arad's published Fig 4 excludes them, i.e. the cap
acts as a FEATURE filter, not merely a factor screen. Removing them collapses
the ~1.22x multiplicative y-offset we saw in both recreations to ~1.00 and
reproduces the published baselines (9b 0.489 vs ~0.49; 2b 0.565 vs ~0.57).

The 9b filtered file (data_fresh/gemma2_9b_gen_success_all_gt20_le3.json) was
produced ad-hoc on 2026-07-24; this script is the reusable version so the 2b
y-axis is built the SAME way (apples-to-apples across models).

Input/output are the pooled gen-success JSONs keyed "<layer>_<feature>".

Usage:
    python apply_overcap_filter.py \
        --in  data/gemma2_2b_gen_success_all.json \
        --out data_fresh/gemma2_2b_gen_success_all_le3.json --cap 3

Expected for 2b: 2600 -> 2498 kept (102 over cap), mean 0.7113 -> ~0.565.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True,
                    help='pooled gen-success JSON, keys "<layer>_<feature>"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=float, default=3.0,
                    help="drop features with gen-success STRICTLY above this "
                         "(Arad's coherence cap = 3)")
    ap.add_argument("--per_layer", action="store_true",
                    help="also print the per-layer over-cap breakdown (the "
                         "over-cap features concentrate in LATE layers)")
    args = ap.parse_args()

    src = json.load(open(args.inp))
    kept = {k: v for k, v in src.items() if v <= args.cap}
    dropped = {k: v for k, v in src.items() if v > args.cap}

    print(f"[in ] {args.inp}: n={len(src)}, mean={mean(list(src.values())):.4f}")
    print(f"[cap] > {args.cap:g}: dropped {len(dropped)} "
          f"({100 * len(dropped) / len(src):.1f}%), "
          f"max dropped = {max(dropped.values()) if dropped else float('nan'):.2f}")
    print(f"[out] n={len(kept)}, mean={mean(list(kept.values())):.4f}")

    if args.per_layer:
        by_layer = defaultdict(int)
        tot = defaultdict(int)
        for k, v in src.items():
            L = int(k.split("_", 1)[0])
            tot[L] += 1
            if v > args.cap:
                by_layer[L] += 1
        print("[per-layer over-cap]")
        for L in sorted(tot):
            if by_layer[L]:
                print(f"  L{L:<3d} {by_layer[L]:3d}/{tot[L]:<4d}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(kept, f)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
