#!/bin/bash
#SBATCH --job-name=coact_soft_all_2b
#SBATCH --partition=seas_gpu
#SBATCH --account=ba_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/coact_soft_all_2b_%j.out

# ALL-LAYERS coactivation graphs + threshold-free soft-clustering, so panel 2 of
# the Fig 4a figure (clustering coefficient) can be pooled across all 26 layers
# and compared apples-to-apples with the all-layers output-score panel.
#
#   Stage 1 (GPU): build_coact.py --layers all  -> results/coact_2b_pile/coact_l{0..25}.npz
#                  (streams 500k pile tokens; re-streamed once per 6-layer chunk)
#   Stage 2 (CPU): soft_clustering_all.py       -> figures/2b_pile_edgedef/soft_clustering_all_layers.tsv
#
# HF env: the Pile corpus (monology/pile-uncopyrighted) is PUBLIC and must stream
# online, so we do NOT set HF_HUB_OFFLINE. The gated gemma-2-2b model is already
# cached (output-score run), so TRANSFORMERS_OFFLINE=1 loads it from cache and
# avoids the gated-repo API call that 401'd when the OAuth token expired. The
# gemma-scope SAEs are public and resolve from cache/hub either way.
#
# Submit from gsae/arad/:  sbatch slurm_coact_soft_all.sh
# Download just the small TSV afterwards (skip the ~23 GB of npz):
#   SKIP_NPZ=1 bash cluster_download_arad.sh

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

python - <<'PYEOF' || { echo "[preflight] GPU unusable — resubmit / --exclude / non-preempt partition"; nvidia-smi || true; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; exit 75; }
import torch
assert torch.cuda.is_available(), "no CUDA"
x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item()
torch.cuda.synchronize(); print("[preflight] GPU OK")
PYEOF

pip show sae_lens >/dev/null 2>&1 || pip install sae-lens

# HF access strategy (three interacting facts):
#  1. gemma-2-2b is GATED but already cached → load it cache-only (no hub call)
#     via HF_MODEL_LOCAL_ONLY=1 (build_coact passes local_files_only).
#  2. the Pile dataset + gemma-scope SAEs are PUBLIC and must reach the hub, so
#     do NOT set a global TRANSFORMERS_OFFLINE/HF_HUB_OFFLINE (that also forces
#     `datasets` offline → "OfflineModeIsEnabled").
#  3. the cached `hf auth login` token is an EXPIRED OAuth token; huggingface_hub
#     sends it on EVERY request, so even the public repos 401. Fix: force
#     ANONYMOUS hub access by clearing the token env vars and pointing the token
#     path at a nonexistent file, so get_token() returns None. Public repos then
#     resolve anonymously; the gated model never hits the hub anyway.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
export HF_TOKEN_PATH="$(mktemp -u)"   # nonexistent → no token → anonymous hub
export HF_MODEL_LOCAL_ONLY=1
echo "[hf] model cache-only; ANONYMOUS hub for pile + SAEs (bad cached token ignored)"
python - <<'PYEOF'
import os, glob
hub = os.path.join(os.environ["HF_HOME"], "hub")
assert glob.glob(os.path.join(hub, "models--google--gemma-2-2b")), \
    "gemma-2-2b not cached — run the output-score job first, or re-auth (hf auth login) and set HF_MODEL_LOCAL_ONLY=0."
print("[hf] cached gemma-2-2b found")
PYEOF

mkdir -p slurm_logs results/coact_2b_pile figures/2b_pile_edgedef

echo "── Stage 1: coactivation extraction, all 26 layers"
python build_coact.py --model_size 2b --layers all --mode pile \
    --n_tokens 500000 --layer_chunk 6 --out_dir results/coact_2b_pile

echo "── Stage 2: threshold-free soft-clustering, all layers"
python soft_clustering_all.py \
    --coact_dir results/coact_2b_pile --model_size 2b --layers all \
    --out figures/2b_pile_edgedef/soft_clustering_all_layers.tsv

echo "Done -> figures/2b_pile_edgedef/soft_clustering_all_layers.tsv"
