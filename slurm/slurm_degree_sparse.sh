#!/bin/bash
#SBATCH --job-name=degree_sparse
#SBATCH --partition=seas_gpu
#SBATCH --account=ba_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/degree_sparse_%j.out

# Phase 2b: degree/clustering on SPARSIFIED coactivation graphs, all layers.
# Follow-up to the raw-φ null (graph_metrics_all.py found |ρ| < 0.07 at n=2371,
# but median effective degree was ~2000 of ~15.8k — the raw graph is nearly
# complete, so "degree" wasn't measuring independence).
#
# Pure numpy/igraph on the .npz — NO GPU, NO model, NO HF access. The GPU request
# is only because seas_gpu is the partition known to work with this account:
#     sbatch --partition=<cpu_partition> --gres=gpu:0 slurm_degree_sparse.sh
#
# Time it on ONE layer before committing to 26:
#     LAYERS=20 TIMEOUT_NOTE=1 sbatch --time=01:00:00 slurm_degree_sparse.sh
#
# Submit from gsae/arad/:
#     MODEL_SIZE=2b sbatch slurm_degree_sparse.sh
# Download the TSV + receipts afterwards:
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

# local_metrics() needs igraph for the local clustering coefficients
pip show python-igraph >/dev/null 2>&1 || pip install python-igraph

MODEL_SIZE="${MODEL_SIZE:-2b}"                       # 2b | 9b
COACT_DIR="${COACT_DIR:-results/coact_${MODEL_SIZE}_pile}"
OUTDIR="${OUTDIR:-figures/${MODEL_SIZE}_pile_edgedef}"
LAYERS="${LAYERS:-all}"
EPS="${EPS:-0.5,0.1,0.05,0.01}"
KNN="${KNN:-10,50}"
TAG="${TAG:-all_layers}"

mkdir -p "$OUTDIR" slurm_logs

python - <<PYEOF
import sys
from pathlib import Path
n = {"2b": 26, "9b": 42}["$MODEL_SIZE"]
d = Path("$COACT_DIR")
missing = [L for L in range(n) if not (d / f"coact_l{L}.npz").exists()]
print(f"[preflight] {n - len(missing)}/{n} coact npz present in {d}")
if "$LAYERS" == "all" and missing:
    print(f"[preflight] MISSING layers: {missing}", file=sys.stderr)
    sys.exit(1)
PYEOF

echo "── sparsified-graph degree + clustering (ε=$EPS, kNN=$KNN)"
python degree_sparse_all.py \
    --coact_dir "$COACT_DIR" --model_size "$MODEL_SIZE" --layers "$LAYERS" \
    --corr phi --alive_lo 3e-4 --eps "$EPS" --knn "$KNN" \
    --out "$OUTDIR/degree_sparse_${TAG}"

echo "── dynamic-range receipt (the thing to check before trusting the TSV)"
python - <<PYEOF
import json
r = json.load(open("$OUTDIR/degree_sparse_${TAG}.json"))["receipts"]
print(f"{'layer':>5} {'alive':>6} | " + " | ".join(
    f"e={e}: phi*  deg" for e in ["0.5", "0.1", "0.05", "0.01"]))
for L, rec in sorted(r.items(), key=lambda kv: int(kv[0])):
    cells = []
    for e in ["0.5", "0.1", "0.05", "0.01"]:
        s = rec["eps"].get(e)
        cells.append("      none" if not s else
                     f"{s['phi_star']:.3f} {s['mean_degree']:6.1f}")
    print(f"{L:>5} {rec['alive']:>6} | " + " | ".join(cells))
PYEOF

echo "Done -> $OUTDIR/degree_sparse_${TAG}.tsv"
