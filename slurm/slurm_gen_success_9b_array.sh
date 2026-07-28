#!/bin/bash
#SBATCH --job-name=gensucc_9b
#SBATCH --partition=seas_gpu
#SBATCH --account=ba_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --array=0-41
#SBATCH --output=slurm_logs/gensucc_9b_%A_%a.out
#
# ─────────────────────────────────────────────────────────────────────────────
# Fig 4b (gemma-2-9b) — Generation Success@20 (the y-axis), ONE LAYER PER TASK.
#
# WHY AN ARRAY (vs the 2b single-process --all_layers job):
#   The y-axis needs, per feature, the top-20 logit-lens tokens of its SAE
#   decoder column — which means loading that layer's gemma-scope-9b SAE. Doing
#   all 42 layers in one process serially loads 42 SAEs and holds the 9b model
#   the whole time. Splitting to a 42-task array distributes the 42 SAE loads
#   across nodes: each task loads gemma-2-9b once + exactly ONE SAE (its layer),
#   scores that layer's 100 features against Arad's RELEASED generations using
#   his RELEASED best steering factor, and writes its own file. Lock-free.
#
# WHAT'S RELEASED FOR 9b (unlike 2b):
#   x-axis (output scores) is ALREADY released
#     -> saes-are-good-for-steering/data/output_scores/gemma2_9b_output_scores.json
#   so NOTHING is recomputed for x. This job only produces the y-axis.
#   y-axis inputs (all released): best steering factors + generated_texts/gemma_9b.
#   No factor re-selection, no perplexity judge — faithful, sidesteps the
#   37%-exact-factor issue. No generation happens (texts are pre-sampled).
#
# HF CACHE (weights are NOT cached on the cluster):
#   Run warm_cache_9b.sh ONCE on a login node first (online, needs a valid gated
#   token) to pull gemma-2-9b + all 42 SAEs into $HF_HOME. Then this array runs
#   OFFLINE from that cache (default) — avoids 42 concurrent 18 GB downloads.
#   Escape hatch: ONLINE=1 HF_TOKEN=hf_xxx sbatch ...  (each task hits the hub).
#
# RUN (from gsae/arad/):
#   UPLOAD_GENS=1 bash cluster_upload_arad.sh   # push code + 9b generated_texts
#   bash warm_cache_9b.sh                        # login node, once (online)
#   sbatch slurm_gen_success_9b_array.sh         # the compute workload
#   # then, on the Mac:
#   bash cluster_download_arad.sh
#   python merge_gen_success_9b.py               # -> data_fresh/gemma2_9b_gen_success_all.json
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

ARAD_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ARAD_DIR"

ENV_PREFIX="${ENV_PREFIX:-/n/ba_lab/Everyone/cmcnamee/conda/envs/arad_fresh}"
LAYER="${SLURM_ARRAY_TASK_ID}"
REPO="$ARAD_DIR/saes-are-good-for-steering"
WORK="$ARAD_DIR/data_fresh"

# ── sweepable knobs (diagnosing the ~0.1 y-axis offset vs Arad's Fig 4) ───────
#   K         top-k logit-lens token set for gen-success@k  (paper: 20)
#   LL_DTYPE  dtype for the logit-lens model/unembed matmul  (ours: float32;
#             Arad loads with no torch_dtype -> float32 in their era, so bf16 is
#             a rule-out test)
#   TAG       output-dir suffix so variant runs don't collide. Default tag encodes
#             the knobs, e.g. K10_float32.
K="${K:-20}"
LL_DTYPE="${LL_DTYPE:-float32}"
MAXTOK="${MAXTOK:-}"                       # cap counted generated tokens (paper: 20); empty = full text
MAXTOK_ARGS=(); MAXTOK_TAG="full"
if [ -n "$MAXTOK" ]; then MAXTOK_ARGS=(--max_gen_tokens "$MAXTOK"); MAXTOK_TAG="gt${MAXTOK}"; fi
TAG="${TAG:-K${K}_${LL_DTYPE}_${MAXTOK_TAG}}"
SUBDIR="gen_success_by_layer_${TAG}"
OUT="$WORK/$SUBDIR/L${LAYER}.json"
echo "[cfg] K=$K LL_DTYPE=$LL_DTYPE MAXTOK=${MAXTOK:-full} TAG=$TAG -> $SUBDIR/"

# ── env ──────────────────────────────────────────────────────────────────────
set +u
if module load python 2>/dev/null && command -v mamba >/dev/null 2>&1; then
    mamba activate "$ENV_PREFIX"
else
    for c in /n/sw/Miniforge3-26.1.0-0 /n/sw/Mambaforge-23.11.0-0 \
             "$HOME/miniconda3" "$HOME/mambaforge"; do
        if [ -f "$c/etc/profile.d/conda.sh" ]; then source "$c/etc/profile.d/conda.sh"; break; fi
    done
    conda activate "$ENV_PREFIX"
fi
set -u
echo "[env] host=$(hostname) layer=$LAYER python=$(which python) conda=${CONDA_PREFIX:-none}"

# ── preconditions ─────────────────────────────────────────────────────────────
[ -d "$ENV_PREFIX" ]            || { echo "[fatal] env $ENV_PREFIX missing — run: bash setup_arad_fresh.sh"; exit 1; }
[ -f "$ARAD_DIR/gen_success.py" ] || { echo "[fatal] gen_success.py missing in $ARAD_DIR"; exit 1; }
[ -f "$REPO/data/steering_factors/gemma2_9b_best_steering_factors.json" ] \
    || { echo "[fatal] released 9b best factors missing under $REPO — re-run cluster_upload_arad.sh"; exit 1; }
ls "$REPO"/data/generated_texts/gemma_9b/*cache_*.json >/dev/null 2>&1 \
    || { echo "[fatal] 9b generated_texts missing — run: UPLOAD_GENS=1 bash cluster_upload_arad.sh"; exit 1; }

# ── GPU preflight ─────────────────────────────────────────────────────────────
python - <<'PYEOF' || { echo "[preflight] GPU unusable — resubmit / --exclude / non-preempt partition"; nvidia-smi || true; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; exit 75; }
import torch
assert torch.cuda.is_available(), "no CUDA"
x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item()
torch.cuda.synchronize(); print("[preflight] GPU OK")
PYEOF

# ── HF access: OFFLINE from the warmed cache by default ───────────────────────
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [ "${ONLINE:-0}" = "1" ]; then
    echo "[hf] ONLINE mode — using provided token (must have gemma-2-9b access)"
    python - <<'PYEOF'
from huggingface_hub import get_token
import os
assert get_token() or os.environ.get("HF_TOKEN"), \
    "ONLINE=1 but no HF token. Pass HF_TOKEN=hf_... with gemma-2-9b access."
print("[hf] token present")
PYEOF
else
    echo "[hf] OFFLINE mode — model + SAE from cache; hub disabled; stale token neutralized"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN 2>/dev/null || true
    export HF_TOKEN_PATH="$(mktemp -u)"
    python - <<'PYEOF'
from huggingface_hub import try_to_load_from_cache
hit = try_to_load_from_cache("google/gemma-2-9b", "config.json")
if not isinstance(hit, str):
    raise SystemExit("[hf] gemma-2-9b not in cache — run warm_cache_9b.sh on a "
                     "login node first, or rerun with: ONLINE=1 HF_TOKEN=hf_... sbatch ...")
print(f"[hf] cache OK: {hit}")
PYEOF
fi

mkdir -p "$WORK/$SUBDIR" "$ARAD_DIR/slurm_logs"

# ── score this ONE layer (released best factors; logit lens on its SAE only) ──
echo "[run] gen_success.py --model_type gemma2_9b --layer $LAYER --k $K --logit_lens_dtype $LL_DTYPE ${MAXTOK_ARGS[*]} --factor_mode released"
python gen_success.py \
    --model_type gemma2_9b \
    --layer "$LAYER" \
    --k "$K" \
    --logit_lens_dtype "$LL_DTYPE" \
    "${MAXTOK_ARGS[@]}" \
    --repo "$REPO" \
    --factor_mode released \
    --out "$OUT"

echo "[done] layer $LAYER (K=$K, $LL_DTYPE, maxtok=${MAXTOK:-full}) -> $OUT"
