"""verify_release_data.py — prove the shipped subset reproduces the full tables.

The metric tables in data/ are restricted to the Arad Fig-4 feature population
(2371 of 404,046 rows for 2b; 4022 of 678,857 for 9b). The claim in the README is
that this changes nothing, because every figure script iterates the GEN-SUCCESS
keys and looks each (layer, feature) up in the table — it never iterates the
table. This script tests that claim two ways instead of asserting it:

  A. VALUE CHECK   — every (layer, feature) row in the subset is byte-identical
                     to the corresponding row in the full table, and no
                     population feature present in the full table is missing
                     from the subset.
  B. FIGURE CHECK  — re-render each figure from BOTH tables and compare SHA-256
                     of the PNGs. Requires the full tables, so it is skipped
                     with a clear message when they are not present.

Usage:
    python verify_release_data.py --model 2b \
        --full_raw    /path/to/graph_metrics_all_layers.tsv \
        --full_sparse /path/to/degree_sparse_all_layers.tsv
    python verify_release_data.py --model 2b        # value check only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CFG = {
    "2b": dict(gs="data/2b/gemma2_2b_gen_success_all_le3.json",
               os="data/2b/gemma2_2b_output_scores.json",
               ins="data/2b/gemma2_2b_input_scores.json",
               raw="data/2b/graph_metrics_population.tsv",
               sparse="data/2b/degree_sparse_population.tsv"),
    "9b": dict(gs="data/9b/gemma2_9b_gen_success_all_gt20_le3.json",
               os="data/9b/gemma2_9b_output_scores.json",
               ins="data/9b/gemma2_9b_input_scores.json",
               raw="data/9b/graph_metrics_population.tsv",
               sparse="data/9b/degree_sparse_population.tsv"),
}


def rows_by_key(path):
    out = {}
    with open(path) as f:
        header = f.readline()
        for line in f:
            a, b, _ = line.split("\t", 2)
            out[(a, b)] = line
    return header, out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["2b", "9b"], required=True)
    ap.add_argument("--full_raw")
    ap.add_argument("--full_sparse")
    args = ap.parse_args()
    c = CFG[args.model]
    ok = True

    pop = set()
    for k in json.load(open(c["gs"])):
        a, b = k.split("_")
        pop.add((a, b))

    print(f"=== A. VALUE CHECK  (gemma-2-{args.model}, population={len(pop)})")
    for label, sub, full in [("graph_metrics", c["raw"], args.full_raw),
                             ("degree_sparse", c["sparse"], args.full_sparse)]:
        h_sub, r_sub = rows_by_key(sub)
        extra = set(r_sub) - pop
        print(f"  {label}: {len(r_sub)} rows, "
              f"{len(extra)} outside the population "
              f"{'OK' if not extra else '*** UNEXPECTED ***'}")
        if extra:
            ok = False
        if not full:
            print(f"    (no --full_{label.split('_')[0]} given; "
                  f"skipping row-identity check)")
            continue
        h_full, r_full = rows_by_key(full)
        if h_sub != h_full:
            print("    *** HEADER MISMATCH ***"); ok = False
        mism = [k for k, v in r_sub.items() if r_full.get(k) != v]
        missing = [k for k in (pop & set(r_full)) if k not in r_sub]
        print(f"    rows differing from full table : {len(mism)} "
              f"{'OK' if not mism else '*** FAIL ***'}")
        print(f"    population rows dropped        : {len(missing)} "
              f"{'OK' if not missing else '*** FAIL ***'}")
        if mism or missing:
            ok = False

    if not (args.full_raw and args.full_sparse):
        print("\n=== B. FIGURE CHECK — skipped (needs --full_raw and --full_sparse)")
        sys.exit(0 if ok else 1)

    print(f"\n=== B. FIGURE CHECK  (re-render from both tables, compare SHA-256)")
    figs = [
        ("fig3", ["figures_src/fig3_metrics_by_layer.py", "--model", args.model,
                  "--input_scores", c["ins"]]),
        ("fig4_stratified", ["figures_src/fig4_selector_grid.py",
                             "--model", f"gemma-2-{args.model}",
                             "--null", "stratified"]),
        ("fig6", ["figures_src/scatter_output_vs_metric.py",
                  "--model", f"gemma-2-{args.model}", "--input_scores", c["ins"]]),
    ]
    with tempfile.TemporaryDirectory() as td:
        for name, cmd in figs:
            hashes = []
            for tag, rawp, sparsep in [("sub", c["raw"], c["sparse"]),
                                       ("full", args.full_raw, args.full_sparse)]:
                out = f"{td}/{name}_{tag}.png"
                full_cmd = ["python3", *cmd,
                            "--gen_success", c["gs"], "--output_scores", c["os"],
                            "--raw_metrics", rawp, "--sparse_metrics", sparsep,
                            "--out", out]
                r = subprocess.run(full_cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"  {name} [{tag}]: RUN FAILED\n{r.stderr[-400:]}")
                    ok = False; hashes.append(None); continue
                hashes.append(sha(out))
            if None not in hashes:
                same = hashes[0] == hashes[1]
                print(f"  {name:18s} {'IDENTICAL' if same else '*** DIFFERS ***'}"
                      f"  {hashes[0][:16]}")
                if not same:
                    ok = False

    print(f"\n{'ALL CHECKS PASSED' if ok else '*** FAILURES ABOVE ***'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
