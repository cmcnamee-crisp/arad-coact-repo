#!/bin/bash
# warm_cache_9b.sh — ONE-TIME online download of everything the 9b gen-success
# array needs, so the 42 array tasks can then run FULLY OFFLINE from cache.
#
# WHY: gemma-2-9b (~18 GB) + 42 gemma-scope-9b SAEs are NOT cached on the
# cluster. If the 42-task array downloaded them online, all 42 tasks would race
# to pull the SAME 18 GB model at once (wasteful; hammers the gated-repo license
# check). Instead we warm the shared HF cache ONCE here, then the array is
# offline. Downloading is not a "workload", so this runs on a LOGIN NODE.
#
# PREREQ — a VALID HuggingFace token with gemma-2 access (see below).
#
# RUN (login node, from gsae/arad/):
#     bash warm_cache_9b.sh
# or with an explicit token:
#     HF_TOKEN=hf_xxx bash warm_cache_9b.sh
set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:-/n/ba_lab/Everyone/cmcnamee/conda/envs/arad_fresh}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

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
echo "[env] host=$(hostname) python=$(which python) conda=${CONDA_PREFIX:-none}"

# ── token check ───────────────────────────────────────────────────────────────
# The cached OAuth token from `hf auth login` (device/OAuth flow) has EXPIRED and
# HF now rejects it ("OAuth token signature verification failed"). Re-init with a
# CLASSIC Personal Access Token instead:
#   1. https://huggingface.co/settings/tokens -> "New token" -> type "Read"
#      (a classic hf_... PAT; do NOT use the OAuth login flow).
#   2. Accept the license on https://huggingface.co/google/gemma-2-9b (gated).
#   3. On a login node:  hf auth login --token hf_xxx   (or: export HF_TOKEN=hf_xxx)
#      (older CLI: `huggingface-cli login --token hf_xxx`).
python - <<'PYEOF'
import os
from huggingface_hub import HfApi, get_token
tok = os.environ.get("HF_TOKEN") or get_token()
assert tok, ("No HF token. Create a CLASSIC hf_... PAT (Read) at "
             "https://huggingface.co/settings/tokens, accept the gemma-2-9b "
             "license, then: hf auth login --token hf_xxx  (or export HF_TOKEN).")
HfApi().model_info("google/gemma-2-9b", token=tok)   # raises if no gated access
print("[hf] token OK — gemma-2-9b accessible")
PYEOF

# ── download model + tokenizer + all 42 gemma-scope-9b SAEs into cache ────────
python - <<'PYEOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE

name = "google/gemma-2-9b"
print(f"[dl] {name} tokenizer + weights ...")
AutoTokenizer.from_pretrained(name)
AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)  # to cache; no GPU
print("[dl] model cached")

for L in range(42):                                   # gemma-2-9b has 42 layers
    print(f"[dl] gemma-scope-9b SAE layer {L} ...", flush=True)
    SAE.from_pretrained(release="gemma-scope-9b-pt-res-canonical",
                        sae_id=f"layer_{L}/width_16k/canonical")
print("[dl] all 42 SAEs cached")
PYEOF

echo "[done] cache warmed at $HF_HOME/hub — the array can now run OFFLINE."
echo "       Next:  sbatch slurm_gen_success_9b_array.sh"
