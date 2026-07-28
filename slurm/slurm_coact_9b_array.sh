#!/bin/bash
#SBATCH --job-name=coact_9b
#SBATCH --partition=seas_gpu
#SBATCH --account=ba_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --array=0-41
#SBATCH --output=slurm_logs/coact_9b_%A_%a.out
#
# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — gemma-2-9b coactivation graphs + BOTH metric families, ONE LAYER
# PER TASK. Independent higher-power replication of the 2b null (n=4072 vs
# 2371; late layers L24-41).
#
# WHY AN ARRAY (vs the 2b single-process --layers all job):
#   The 2b job re-streamed the corpus once per 6-layer chunk holding a 2.6B
#   model. At 9b that means holding a 9B model (float32, ~37 GB) across 7 chunk
#   passes. One layer per task instead: each loads gemma-2-9b once + exactly ONE
#   gemma-scope-9b SAE, streams the corpus once, writes its own npz. Lock-free,
#   and a single failed layer is a single 3h resubmit rather than a whole rerun.
#
# ALL THREE STAGES RUN IN THE TASK, so the ~39 GB of npz never has to move:
#   1. build_coact.py       -> results/coact_9b_pile/coact_l$L.npz     (GPU)
#   2. graph_metrics_all.py -> raw-phi metrics, per-layer TSV          (CPU)
#   3. degree_sparse_all.py -> sparsified-graph metrics, per-layer TSV (CPU)
#   Merge the small TSVs afterwards with merge_graph_metrics.py.
#
# DISK: 42 x ~0.92 GB = ~39 GB in results/coact_9b_pile/. Check quota first.
#   Set KEEP_NPZ=0 to delete each npz after its metrics are computed (keeps
#   ~1 GB peak, but any re-analysis needs a full rebuild — default is keep).
#
# HF ACCESS — the same three-way split that the 2b job needed:
#   1. gemma-2-9b is GATED but pre-cached by warm_cache_9b.sh -> load it
#      cache-only via HF_MODEL_LOCAL_ONLY=1 (build_coact passes local_files_only).
#   2. the Pile (monology/pile-uncopyrighted) and the gemma-scope SAEs are PUBLIC
#      and must reach the hub -> do NOT set a global HF_HUB_OFFLINE, that also
#      forces `datasets` offline ("OfflineModeIsEnabled").
#   3. the cached token is an EXPIRED OAuth token sent on EVERY request, so even
#      public repos 401 -> force ANONYMOUS access by clearing the token vars and
#      pointing HF_TOKEN_PATH at a nonexistent file.
#
# RUN (from gsae/arad/):
#   bash cluster_upload_arad.sh
#   bash warm_cache_9b.sh                 # login node, once, if cache lapsed
#   sbatch --array=41 slurm_coact_9b_array.sh    # SMOKE: one late layer first
#   sbatch slurm_coact_9b_array.sh               # then all 42
#   python merge_graph_metrics.py --model_size 9b
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

ARAD_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ARAD_DIR"
L="${SLURM_ARRAY_TASK_ID}"

N_TOKENS="${N_TOKENS:-500000}"
KEEP_NPZ="${KEEP_NPZ:-1}"
EPS="${EPS:-0.5,0.1,0.05,0.01}"
KNN="${KNN:-10,50}"
# 2b layers 0-2 pinned phi* at the 0.30 grid ceiling (mean degree ~271 vs ~27
# elsewhere, all four eps collapsing to one phi*). Give 9b more headroom.
PHI_HI="${PHI_HI:-0.45}"

OUT_NPZ="results/coact_9b_pile"
OUT_MET="figures/9b_pile_edgedef/metrics_by_layer"
OUT_SPA="figures/9b_pile_edgedef/degree_sparse_by_layer"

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
echo "[env] host=$(hostname) layer=$L python=$(which python)"

python - <<'PYEOF' || { echo "[preflight] GPU unusable"; nvidia-smi || true; exit 75; }
import torch
assert torch.cuda.is_available(), "no CUDA"
x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item()
torch.cuda.synchronize(); print("[preflight] GPU OK")
PYEOF

pip show sae_lens >/dev/null 2>&1 || pip install sae-lens
pip show python-igraph >/dev/null 2>&1 || pip install python-igraph

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
export HF_TOKEN_PATH="$(mktemp -u)"
export HF_MODEL_LOCAL_ONLY=1
python - <<'PYEOF'
import os, glob
hub = os.path.join(os.environ["HF_HOME"], "hub")
assert glob.glob(os.path.join(hub, "models--google--gemma-2-9b")), \
    "gemma-2-9b not cached — run warm_cache_9b.sh on a login node first."
print("[hf] cached gemma-2-9b found; anonymous hub for pile + SAEs")
PYEOF

mkdir -p "$OUT_NPZ" "$OUT_MET" "$OUT_SPA" slurm_logs

NPZ="$OUT_NPZ/coact_l$L.npz"
if [ -f "$NPZ" ]; then
    echo "── L$L: npz exists, skipping stage 1 (delete to force rebuild)"
else
    echo "── L$L stage 1/3: coactivation extraction ($N_TOKENS pile tokens)"
    python build_coact.py --model_size 9b --layers "$L" --mode pile \
        --n_tokens "$N_TOKENS" --out_dir "$OUT_NPZ"
fi

echo "── L$L stage 2/3: raw-phi metrics (soft clustering + strength + eff degree)"
python graph_metrics_all.py \
    --coact_dir "$OUT_NPZ" --model_size 9b --layers "$L" \
    --corr phi --alive_lo 3e-4 --k_soft 200 --row_block 2048 \
    --out "$OUT_MET/L$L.tsv"

echo "── L$L stage 3/3: sparsified-graph metrics (eps-selected + kNN control)"
python degree_sparse_all.py \
    --coact_dir "$OUT_NPZ" --model_size 9b --layers "$L" \
    --corr phi --alive_lo 3e-4 --eps "$EPS" --knn "$KNN" \
    --phi_grid_lo 0.04 --phi_grid_hi "$PHI_HI" \
    --out "$OUT_SPA/L$L"

if [ "$KEEP_NPZ" != "1" ]; then
    echo "── L$L: KEEP_NPZ=0, removing $NPZ"
    rm -f "$NPZ"
fi

echo "L$L done"
