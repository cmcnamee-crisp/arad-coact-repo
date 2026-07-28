#!/bin/bash
#SBATCH --job-name=graph_metrics
#SBATCH --partition=seas_gpu
#SBATCH --account=ba_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/graph_metrics_%j.out

# Phase 2 of the coact-degree runbook: per-feature graph metrics (soft
# clustering + strength + effective degree) for every layer, from the coact npz
# matrices already on disk.
#
# NOTE: this stage is pure numpy on the .npz files — NO GPU, NO model, NO HF
# access needed. The GPU request above is only because seas_gpu is the partition
# we know works with this account; if you have a CPU partition, run:
#     PARTITION=<cpu_partition> sbatch --partition=$PARTITION --gres=gpu:0 slurm_graph_metrics.sh
# and stop burning an H200 on a matrix reduction.
#
# Submit from gsae/arad/:
#     MODEL_SIZE=2b sbatch slurm_graph_metrics.sh
# Then download just the TSV (skip the ~24 GB of npz):
#     SKIP_NPZ=1 bash cluster_download_arad.sh

set -euo pipefail
set +u
if module load python 2>/dev/null && command -v mamba >/dev/null 2>&1; then
    mamba activate /n/ba_lab/Everyone/cmcnamee/conda/envs/sparse_bottlenecks
else
    for c in /n/sw/Miniforge3-26.1.0-0 /n/sw/Mambaforge-23.11.0-0 \
             "$HOME/miniconda3" "$HOME/mambaforge"; do
        if [ -f "$c/etc/profile.d/conda.sh" ]; then
            source "$c/etc/profile.d/conda.sh"; break
        fi
    done
    conda activate /n/ba_lab/Everyone/cmcnamee/conda/envs/sparse_bottlenecks
fi
set -u
echo "[env] host=$(hostname) python=$(which python) conda=${CONDA_PREFIX:-none}"

MODEL_SIZE="${MODEL_SIZE:-2b}"                       # 2b | 9b
COACT_DIR="${COACT_DIR:-results/coact_${MODEL_SIZE}_pile}"
OUTDIR="${OUTDIR:-figures/${MODEL_SIZE}_pile_edgedef}"
LAYERS="${LAYERS:-all}"
EXTRA="${EXTRA:-}"                                    # e.g. EXTRA=--skip_soft

mkdir -p "$OUTDIR" slurm_logs

# fail fast if Phase 1 didn't actually land every layer
python - <<PYEOF
import sys
from pathlib import Path
n = {"2b": 26, "9b": 42}["$MODEL_SIZE"]
d = Path("$COACT_DIR")
missing = [L for L in range(n) if not (d / f"coact_l{L}.npz").exists()]
print(f"[preflight] {n - len(missing)}/{n} coact npz present in {d}")
if missing:
    print(f"[preflight] MISSING layers: {missing}", file=sys.stderr)
    sys.exit(1)
PYEOF

echo "── graph metrics: soft clustering + strength + effective degree"
python graph_metrics_all.py \
    --coact_dir "$COACT_DIR" --model_size "$MODEL_SIZE" --layers "$LAYERS" \
    --corr phi --alive_lo 3e-4 --k_soft 200 --row_block 2048 $EXTRA \
    --out "$OUTDIR/graph_metrics_all_layers.tsv"

# regression test: the soft_clustering column must reproduce the standalone
# soft_clustering_all.py output computed on the same graphs (2026-07-20 for 2b).
OLD="$OUTDIR/soft_clustering_all_layers.tsv"
if [ -f "$OLD" ] && [[ "$EXTRA" != *skip_soft* ]]; then
python - <<PYEOF
import csv
old = {}
for r in csv.DictReader(open("$OLD"), delimiter="\t"):
    old[(r["layer"], r["feature"])] = float(r["soft_clustering"])
new, diffs, miss = {}, [], 0
for r in csv.DictReader(open("$OUTDIR/graph_metrics_all_layers.tsv"), delimiter="\t"):
    k = (r["layer"], r["feature"])
    if k in old:
        diffs.append(abs(float(r["soft_clustering"]) - old[k]))
    else:
        miss += 1
n = len(diffs)
print(f"[regression] matched {n} rows (old={len(old)}, new-only={miss})")
if n:
    print(f"[regression] max |delta soft_clustering| = {max(diffs):.3g}")
    print("[regression] PASS" if max(diffs) < 1e-5 else "[regression] *** FAIL ***")
PYEOF
else
    echo "[regression] skipped (no $OLD, or --skip_soft)"
fi

echo "Done -> $OUTDIR/graph_metrics_all_layers.tsv"
