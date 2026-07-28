"""merge_graph_metrics.py — concatenate the per-layer metric TSVs written by the
9b array into the pooled tables the selector tests expect (Cam 2026-07-26).

The 2b runs produced pooled TSVs directly (one process, --layers all). The 9b
run is a 42-task array, so each layer writes its own file and they get merged
here — same pattern as merge_gen_success_9b.py.

Merges BOTH metric families:
    figures/9b_pile_edgedef/metrics_by_layer/L{0..41}.tsv
        -> figures/9b_pile_edgedef/graph_metrics_all_layers.tsv
    figures/9b_pile_edgedef/degree_sparse_by_layer/L{0..41}.tsv (+ .json)
        -> figures/9b_pile_edgedef/degree_sparse_all_layers.tsv (+ .json)

Reports which layers are missing rather than silently producing a short table —
a partial pool would quietly bias every downstream statistic.

Usage (from gsae/arad/):
    python merge_graph_metrics.py --model_size 9b
    python merge_graph_metrics.py --model_size 9b --which sparse
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

N_LAYERS = {"2b": 26, "9b": 42}


def merge_tsv(in_dir: Path, out_path: Path, n_layers: int) -> list[int]:
    """Concatenate L*.tsv, verifying every file shares one header."""
    header = None
    rows = []
    missing = []
    seen_layers = set()
    for L in range(n_layers):
        p = in_dir / f"L{L}.tsv"
        if not p.exists():
            missing.append(L)
            continue
        with open(p) as f:
            lines = f.read().splitlines()
        if not lines:
            missing.append(L)
            continue
        h, body = lines[0], lines[1:]
        if header is None:
            header = h
        elif h != header:
            raise ValueError(
                f"{p} header differs from {in_dir}/L{min(seen_layers)}.tsv — "
                "the per-layer runs used different flags; re-run consistently")
        rows.extend(body)
        seen_layers.add(L)
        for line in body[:1]:
            got = int(line.split("\t", 1)[0])
            if got != L:
                raise ValueError(f"{p} contains layer {got}, expected {L}")

    if header is None:
        raise SystemExit(f"no per-layer TSVs found in {in_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(header + "\n")
        f.write("\n".join(rows) + "\n")
    log.info("wrote %s: %d rows across %d layers", out_path, len(rows),
             len(seen_layers))
    return missing


def merge_json(in_dir: Path, out_path: Path, n_layers: int):
    """Merge the degree_sparse per-layer receipts into one."""
    merged = {"receipts": {}, "definitions": None, "metrics": None,
              "primary_test": None}
    for L in range(n_layers):
        p = in_dir / f"L{L}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        merged["receipts"].update(d.get("receipts", {}))
        for k in ("definitions", "metrics", "primary_test"):
            if merged[k] is None:
                merged[k] = d.get(k)
    if merged["receipts"]:
        with open(out_path, "w") as f:
            json.dump(merged, f, indent=1)
        log.info("wrote %s: %d layer receipts", out_path,
                 len(merged["receipts"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_size", choices=["2b", "9b"], default="9b")
    ap.add_argument("--base", default=None,
                    help="figures dir (default figures/<model_size>_pile_edgedef)")
    ap.add_argument("--which", choices=["both", "raw", "sparse"], default="both")
    args = ap.parse_args()

    n = N_LAYERS[args.model_size]
    base = Path(args.base or f"figures/{args.model_size}_pile_edgedef")
    all_missing = {}

    if args.which in ("both", "raw"):
        all_missing["raw"] = merge_tsv(
            base / "metrics_by_layer",
            base / "graph_metrics_all_layers.tsv", n)

    if args.which in ("both", "sparse"):
        all_missing["sparse"] = merge_tsv(
            base / "degree_sparse_by_layer",
            base / "degree_sparse_all_layers.tsv", n)
        merge_json(base / "degree_sparse_by_layer",
                   base / "degree_sparse_all_layers.json", n)

    bad = False
    for what, missing in all_missing.items():
        if missing:
            bad = True
            log.warning("%s: MISSING layers %s — resubmit with "
                        "`sbatch --array=%s slurm_coact_9b_array.sh`",
                        what, missing, ",".join(str(m) for m in missing))
    if not bad:
        log.info("all %d layers present in every merged table", n)


if __name__ == "__main__":
    main()
