"""build_coact.py — SAE coactivation statistics for Gemma-2 (2B or 9B),
GemmaScope 16k canonical residual SAEs (the exact SAEs Arad et al. use via
sae_lens) — one or many layers in a single job.

Replaces build_coact_layer20.py (2026-07-06): adds --model_size, multi-layer
extraction with memory-bounded layer chunking.

Corpus modes
------------
--mode pile                (primary)
    monology/pile-uncopyrighted stream, --n_tokens tokens. This is the
    distribution Neuronpedia mined its exemplar records from (and the corpus
    of Ma & Pfrommer 2025), i.e. the same distribution behind the activations
    Arad's input scores are computed on.

--mode neuronpedia_union   (exact-sentence variant)
    Union of sentences in downloaded Neuronpedia records (--neuronpedia_dir).
    Literally the sentences behind their input scores, but exemplar-biased:
    φ is conditioned on "some feature is near max". Use as comparison.

Memory
------
Per layer, GPU-resident: co-fire matrix (16384² f32 = 1.07 GB) + continuous
cross-product Σ zᵢzⱼ (another 1.07 GB) ≈ 2.15 GB. --layer_chunk L layers per
pass (default 6 → ~13 GB + model + SAEs). With --layers all, the corpus is
re-streamed once per chunk (deterministic order in both modes, so chunks see
identical tokens).

Output: one .npz PER LAYER:
    firing_counts (16384,) f64 | coact_counts (16384,16384) f32
    cross_sum (16384,16384) f32   [Σ zᵢzⱼ, continuous — Pearson offline]
    act_sum, act_sq_sum (16384,) f64 | n_tokens | meta
Binary φ is the PRIMARY correlation (per Cam 2026-07-06); continuous Pearson
is recorded for comparison and derives offline from cross_sum/act_sum/act_sq.

Usage (cluster):
    python build_coact.py --model_size 2b --layers 20 --mode pile \
        --n_tokens 500000 --out_dir results/coact_2b_pile
    python build_coact.py --model_size 2b --layers all --mode pile \
        --n_tokens 500000 --out_dir results/coact_2b_pile
    python build_coact.py --model_size 2b --layers 20 --mode neuronpedia_union \
        --neuronpedia_dir data/neuronpedia_2b_l20 --out_dir results/coact_2b_np
    python build_coact.py --smoke
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

N_FEATURES = 16_384
MAX_SEQ_LEN = 128
LOG_EVERY = 5_000
N_LAYERS = {"2b": 26, "9b": 42}

logging.basicConfig(format="[%(asctime)s %(levelname)s] %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


# ── corpora (deterministic order in both modes) ───────────────────────────────
def iter_neuronpedia_sentences(np_dir: str):
    seen = set()
    files = sorted(Path(np_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no Neuronpedia records in {np_dir}; "
                                "run download_neuronpedia.py first")
    for p in files:
        with open(p) as f:
            d = json.load(f)
        for act in d.get("activations", []):
            toks = act.get("tokens") or []
            text = "".join(t.replace("▁", " ").replace("_", " ")
                           for t in toks).strip()
            if len(text) > 10 and text not in seen:
                seen.add(text)
                yield text


def iter_pile_sentences():
    from datasets import load_dataset
    ds = load_dataset("monology/pile-uncopyrighted", split="train",
                      streaming=True)
    for row in ds:
        yield row["text"]


# ── accumulator ───────────────────────────────────────────────────────────────
class CoactAccumulator:
    def __init__(self, device: str):
        self.coact = torch.zeros((N_FEATURES, N_FEATURES),
                                 dtype=torch.float32, device=device)
        self.cross = torch.zeros((N_FEATURES, N_FEATURES),
                                 dtype=torch.float32, device=device)
        self.fire = torch.zeros(N_FEATURES, dtype=torch.float64, device=device)
        self.act_sum = torch.zeros(N_FEATURES, dtype=torch.float64, device=device)
        self.act_sq = torch.zeros(N_FEATURES, dtype=torch.float64, device=device)
        self.n_tokens = 0

    def update(self, z: torch.Tensor):
        zb = (z > 0).float()
        self.coact += zb.T @ zb
        self.cross += z.T @ z
        self.fire += zb.sum(0).double()
        self.act_sum += z.sum(0).double()
        self.act_sq += (z * z).sum(0).double()
        self.n_tokens += z.shape[0]

    def save(self, path: str, meta: dict):
        np.savez_compressed(
            path,
            coact_counts=self.coact.cpu().numpy(),
            cross_sum=self.cross.cpu().numpy(),
            firing_counts=self.fire.cpu().numpy(),
            act_sum=self.act_sum.cpu().numpy(),
            act_sq_sum=self.act_sq.cpu().numpy(),
            n_tokens=self.n_tokens,
            meta=json.dumps(meta),
        )
        log.info("saved %s (n_tokens=%d)", path, self.n_tokens)


# ── extraction ────────────────────────────────────────────────────────────────
def extract_chunk(model, tok, saes: dict[int, "object"], args,
                  device: str) -> dict[int, CoactAccumulator]:
    layers = sorted(saes)
    resid: dict[int, torch.Tensor] = {}
    handles = []
    for l in layers:
        def mk(l):
            def hook(_m, _i, out):
                resid[l] = out[0] if isinstance(out, tuple) else out
            return hook
        handles.append(model.model.layers[l].register_forward_hook(mk(l)))

    accs = {l: CoactAccumulator(device) for l in layers}
    sent_iter = (iter_neuronpedia_sentences(args.neuronpedia_dir)
                 if args.mode == "neuronpedia_union" else iter_pile_sentences())

    t0, last, n_tok = time.time(), 0, 0
    for text in sent_iter:
        ids = tok(text, return_tensors="pt", truncation=True,
                  max_length=MAX_SEQ_LEN).input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            model(ids)
            for l in layers:
                h = resid[l][0, 1:]                       # drop BOS
                z = saes[l].encode(h.float())
                accs[l].update(z)
        n_tok = accs[layers[0]].n_tokens
        if n_tok - last >= LOG_EVERY:
            log.info("layers %s | %d tokens | %.0f tok/s",
                     layers, n_tok, n_tok / (time.time() - t0))
            last = n_tok
        if args.mode == "pile" and n_tok >= args.n_tokens:
            break

    for h in handles:
        h.remove()
    return accs


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("no GPU visible; pass --allow_cpu to force")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sae_lens import SAE

    model_id = f"google/gemma-2-{args.model_size}"
    sae_release = f"gemma-scope-{args.model_size}-pt-res-canonical"

    if args.layers == "all":
        layers = list(range(N_LAYERS[args.model_size]))
    else:
        layers = sorted({int(x) for x in args.layers.split(",")})

    # Load the (gated) model/tokenizer from the local cache when
    # HF_MODEL_LOCAL_ONLY=1, WITHOUT a global offline flag — a global
    # TRANSFORMERS_OFFLINE/HF_HUB_OFFLINE would also force `datasets` offline and
    # break the public Pile stream (OfflineModeIsEnabled). This scopes the
    # cache-only behaviour to the transformers calls; datasets + sae_lens stay
    # able to reach the hub.
    local_only = os.environ.get("HF_MODEL_LOCAL_ONLY") == "1"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
        local_files_only=local_only).to(device).eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for c0 in range(0, len(layers), args.layer_chunk):
        chunk = layers[c0:c0 + args.layer_chunk]
        log.info("=== chunk %s ===", chunk)
        saes = {}
        for l in chunk:
            saes[l] = SAE.from_pretrained(
                release=sae_release,
                sae_id=f"layer_{l}/width_16k/canonical")[0].to(device)
        accs = extract_chunk(model, tok, saes, args, device)
        for l in chunk:
            accs[l].save(str(out_dir / f"coact_l{l}.npz"), {
                "model": model_id, "sae_release": sae_release,
                "sae_id": f"layer_{l}/width_16k/canonical", "layer": l,
                "mode": args.mode, "max_seq_len": MAX_SEQ_LEN,
            })
        del saes, accs
        torch.cuda.empty_cache()


def run_smoke(args):
    rng = np.random.default_rng(0)
    acc = CoactAccumulator("cpu")
    for _ in range(5):
        z = torch.tensor(
            (rng.random((50, N_FEATURES)) *
             (rng.random((50, N_FEATURES)) < 0.005)), dtype=torch.float32)
        acc.update(z)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    acc.save(str(out / "smoke.npz"), {"mode": "smoke"})
    d = np.load(out / "smoke.npz", allow_pickle=True)
    assert d["coact_counts"].shape == (N_FEATURES, N_FEATURES)
    assert d["n_tokens"] == 250
    log.info("smoke OK: mean p=%.5f (expect ~0.005)",
             (d["firing_counts"] / d["n_tokens"]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_size", choices=["2b", "9b"], default="2b")
    ap.add_argument("--layers", default="20", help='"20", "6,12,20", or "all"')
    ap.add_argument("--layer_chunk", type=int, default=6,
                    help="layers accumulated per corpus pass (GPU-mem bound: "
                         "~2.2 GB/layer for co-fire + continuous cross-product)")
    ap.add_argument("--mode", choices=["pile", "neuronpedia_union"],
                    default="pile")
    ap.add_argument("--neuronpedia_dir", default="data/neuronpedia_2b_l20")
    ap.add_argument("--n_tokens", type=int, default=500_000)
    ap.add_argument("--out_dir", default="results/coact")
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_smoke(args) if args.smoke else run(args)


if __name__ == "__main__":
    main()
