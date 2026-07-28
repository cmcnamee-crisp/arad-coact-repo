#!/usr/bin/env python3
"""merge_gen_success_9b.py — combine the per-layer Generation Success@20 files
produced by slurm_gen_success_9b_array.sh into one gemma-2-9b gen-success cache,
in the same {"<layer>_<feature>": success} format used elsewhere. This is the
y-axis for Fig 4b (x-axis = Arad's RELEASED gemma2_9b_output_scores.json).

Reads : arad/data_fresh/gen_success_by_layer/L{0..41}.json
Writes: arad/data_fresh/gemma2_9b_gen_success_all.json   (4200 keys expected)

Run from arad/ after the array finishes:  python merge_gen_success_9b.py
"""
import argparse
import json
import os
import sys

ARAD_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(ARAD_DIR, "saes-are-good-for-steering", "data",
                        "features", "gemma_9b_features.json")
N_LAYERS = 42

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="",
                help="variant tag, e.g. K20_float32 / K10_float32 / K20_bfloat16. "
                     "Reads data_fresh/gen_success_by_layer[_<tag>]/ and writes "
                     "data_fresh/gemma2_9b_gen_success_all[_<tag>].json. Empty = "
                     "the original untagged run.")
_args = ap.parse_args()
_suf = f"_{_args.tag}" if _args.tag else ""
BY_LAYER = os.path.join(ARAD_DIR, "data_fresh", f"gen_success_by_layer{_suf}")
OUT      = os.path.join(ARAD_DIR, "data_fresh", f"gemma2_9b_gen_success_all{_suf}.json")


def main():
    merged, missing, present = {}, [], []
    for layer in range(N_LAYERS):
        path = os.path.join(BY_LAYER, f"L{layer}.json")
        if not os.path.exists(path):
            missing.append(layer)
            continue
        present.append(layer)
        with open(path) as f:
            d = json.load(f)
        dup = merged.keys() & d.keys()
        if dup:
            print(f"[warn] layer {layer}: {len(dup)} keys already present (overwriting)")
        merged.update(d)

    if missing:
        print(f"[warn] missing per-layer files for layers: {missing}")
        print("       rerun those tasks: "
              f"sbatch --array={','.join(map(str, missing))} slurm_gen_success_9b_array.sh")

    expected = None
    if os.path.exists(FEATURES):
        feats = json.load(open(FEATURES))
        expected = sum(len(v) for v in feats.values())

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(merged, f)

    print(f"[merge] layers present: {len(present)}/{N_LAYERS}")
    print(f"[merge] wrote {len(merged)} gen-success values -> {OUT}")
    if merged:
        vals = list(merged.values())
        print(f"[merge] mean gen-success = {sum(vals)/len(vals):.3f}  "
              f"max = {max(vals):.3f}")
    if expected is not None:
        status = "OK" if len(merged) == expected and not missing else "INCOMPLETE"
        print(f"[merge] expected {expected} (100/layer x 42) -> {status}")
        if status != "OK":
            sys.exit(1)


if __name__ == "__main__":
    main()
