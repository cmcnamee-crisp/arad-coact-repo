"""subset_metrics_to_population.py — cut the full metric tables down to the
Arad Fig-4 feature population, for distribution (Cam 2026-07-27).

The metric tables produced on the cluster carry one row per ALIVE SAE feature —
~15.5k per layer, 404k rows for gemma-2-2b and 679k for gemma-2-9b. Gzipped that
is ~91 MB across four files, too heavy to ship in a repo.

Every figure script, however, iterates over the GEN-SUCCESS keys and looks each
(layer, feature) up in the metric table. None of them iterates the table itself.
So restricting the tables to exactly the joined population — 2371 rows for 2b,
4022 for 9b — produces BYTE-IDENTICAL figures at ~0.4% of the size.

That equality is asserted, not assumed: verify_release_data.py re-renders every
figure from the subset tables and compares hashes against the full-table
versions.

The full tables remain regenerable from the coactivation .npz matrices via
graph_metrics_all.py and degree_sparse_all.py (see README "Full pipeline").

Usage:
    python src/subset_metrics_to_population.py \
        --gen_success data/2b/gemma2_2b_gen_success_all_le3.json \
        --in_tsv  <full>/graph_metrics_all_layers.tsv \
        --out_tsv data/2b/graph_metrics_population.tsv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_success", required=True,
                    help="defines the population (over-cap-filtered gen-success)")
    ap.add_argument("--in_tsv", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    keep = set()
    for k in json.load(open(args.gen_success)):
        L, f = k.split("_")
        keep.add((L, f))

    Path(args.out_tsv).parent.mkdir(parents=True, exist_ok=True)
    n_in = n_out = 0
    with open(args.in_tsv) as fin, open(args.out_tsv, "w") as fout:
        header = fin.readline()
        fout.write(header)
        for line in fin:
            n_in += 1
            a, b, _ = line.split("\t", 2)
            if (a, b) in keep:
                fout.write(line)
                n_out += 1
    print(f"{args.in_tsv}: {n_in} rows -> {n_out} kept "
          f"({100 * n_out / max(n_in, 1):.2f}%)  -> {args.out_tsv}")
    missing = len(keep) - n_out
    if missing > 0:
        print(f"  note: {missing} population features absent from this table "
              f"(below alive_lo in the coactivation graph — expected)")


if __name__ == "__main__":
    main()
