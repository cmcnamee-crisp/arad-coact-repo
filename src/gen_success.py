"""gen_success.py — compute Arad et al.'s Generation Success@k per feature
from the RELEASED generated texts (the direct steering outcome, vs the
output-score proxy). Runs on the cluster (needs the gated model's unembedding
for the logit lens; no generation — the texts are already sampled).

Gen Success@k(feature) = mean over the feature's 50 steered generations of
  |{ tokens in generation that appear in ℓk }|
where ℓk = top-k logit-lens tokens of the feature's decoder column
  ℓ(f) = Unembed( LayerNorm( W_dec[:, f] ) ), top-k.

Factor selection (--factor_mode):
  released  — use each feature's RELEASED best steering factor (Arad's
              GenSuccess/Perplexity-optimal). Only ~100 L20 features have one.
  argmax    — pick, per feature, the tested factor that MAXIMISES gen-success@k
              (a loose upper-envelope proxy: no coherence penalty, biased to
              strong factors). Covers all ~595 L20 features.
  optimal   — Arad's actual rule (§4.1): discard factors with mean gen-success
              > gs_cap (default 3), then pick the factor MAXIMISING
              gen-success@k / perplexity. Perplexity = coherence of the whole
              generated text under an unsteered Gemma-2-9B (paper §2), supplied
              via --perplexity (see perplexity.py). Their 0-1 normalisation of
              both metrics is a global rescale, so it does not affect the
              per-feature argmax and is omitted. Covers all ~595 L20 features.

In argmax mode, if a --features_file is given, only those features are scored;
otherwise every feature present in the generation caches for --layer is scored.
Where released best factors exist, the script reports how well the argmax proxy
agrees with them (Spearman ρ + chosen-factor match rate) as a validation.

Output: data/gemma2_2b_gen_success.json  ({ "20_<feat>": success@k, ... })
  argmax mode also writes <out stem>_factors.json ({ "20_<feat>": factor }).

Usage (cluster, from gsae/arad/):
  # original 100 (released factors):
  python gen_success.py --model_type gemma2_2b --layer 20 --k 20 \
      --repo saes-are-good-for-steering --out data/gemma2_2b_gen_success.json
  # n-boost 595 (argmax proxy):
  python gen_success.py --model_type gemma2_2b --layer 20 --k 20 \
      --repo saes-are-good-for-steering --factor_mode argmax \
      --features_file data/features_l20_full.json \
      --out data/gemma2_2b_gen_success_full.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import torch


def factor_to_filename(repo, model_dir, factor):
    """Map a steering factor (e.g. 2.0, 0.4, 10.0) to its cache filename."""
    # files look like gemma2_generations_cache_2_0.json  (2.0),
    # _0_4 (0.4), _10_0 (10.0), _1_6 (1.6)
    whole = int(factor)
    frac = int(round((factor - whole) * 10))
    stem = f"_{whole}_{frac}.json"
    hits = glob.glob(os.path.join(repo, "data/generated_texts", model_dir,
                                  f"*{stem}"))
    return hits[0] if hits else None


def all_factor_files(repo, model_dir):
    """Every released generation cache for a model, as {factor: path}."""
    out = {}
    for fn in glob.glob(os.path.join(repo, "data/generated_texts", model_dir,
                                     "*cache_*.json")):
        m = re.search(r"cache_(\d+)_(\d+)\.json$", os.path.basename(fn))
        if m:
            out[float(f"{m.group(1)}.{m.group(2)}")] = fn
    return dict(sorted(out.items()))


# The 50 fixed prompt prefixes (must match steer.py / plot.py exactly). Arad's
# get_generation_success strips the prefix and counts logit-lens tokens ONLY in
# the generated continuation — the prefix is not part of the steered output.
PREFIXES = [
    "Findings show that", "I once heard that", "Then the man said:", "I believe that",
    "The news mentioned", "She saw a", "It is observed that", "Studies indicate that",
    "According to reports,", "Research suggests that", "It has been noted that", "I remember when",
    "It all started when", "The legend goes that", "If I recall correctly,", "People often say that",
    "Once upon a time,", "It’s no surprise that", "Have you ever noticed that", "I couldn't believe when",
    "The first thing I heard was", "Let me tell you a story about", "Someone once told me that",
    "It might sound strange, but", "They always warned me that", "Nobody expected that", "Funny thing is,",
    "I never thought I'd say this, but", "What surprised me most was", "The other day, I overheard that",
    "Back in the day,", "You won’t believe what happened when", "A friend of mine once said,",
    "I just found out that", "It's been a long time since", "In my experience,",
    "The craziest part was when", "If you think about it,", "I was shocked to learn that",
    "For some reason,", "I can’t help but wonder if", "It makes sense that",
    "At first, I didn't believe that", "That reminds me of the time when", "It all comes down to",
    "One time, I saw that", "I was just thinking about how", "Imagine a world where",
    "They never expected that", "I always knew that",
]


def success_at_k(texts, lk, tok, max_gen_tokens=None):
    """Mean over generations of #logit-lens (top-k) tokens appearing in the
    GENERATED CONTINUATION. Matches Arad's get_generation_success: strip the
    fixed prefix, then tokenize (dropping the leading <bos>).

    max_gen_tokens: if set, count only the first N generated tokens of the
    continuation. The paper generates "up to 20 tokens", but the released caches
    can be longer; since gen-success counts matched tokens with multiplicity over
    the FULL text, a longer text inflates the count ~linearly. Passing 20 caps
    the counted span to the paper's budget (test for the ~1.22x offset)."""
    succ = []
    for text in texts:
        prefix = ""
        for p in PREFIXES:
            if text.startswith(p):
                prefix = p
                break
        continuation = text[len(prefix):]
        ids = tok(continuation)["input_ids"][1:]  # drop <bos>
        if max_gen_tokens is not None:
            ids = ids[:max_gen_tokens]
        succ.append(sum(1 for t in ids if t in lk))
    return float(np.mean(succ)) if succ else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", default="gemma2_2b")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--repo", default="saes-are-good-for-steering")
    ap.add_argument("--factor_mode", choices=["released", "argmax", "optimal"],
                    default="released")
    ap.add_argument("--features_file",
                    help="argmax/optimal mode: restrict to these features "
                         "(JSON {layer: [feat,...]}); default = all in caches")
    ap.add_argument("--perplexity",
                    help="optimal mode: perplexity cache "
                         "{factor_str: {layer_feat: {mean_perplexity}}} "
                         "from perplexity.py")
    ap.add_argument("--gs_cap", type=float, default=3.0,
                    help="optimal mode: discard factors with mean gen-success "
                         "above this (Arad's coherence cap)")
    ap.add_argument("--all_layers", action="store_true",
                    help="released mode only: score EVERY layer present in the "
                         "best-factors file (the full Fig 4a population) in one "
                         "process, reusing the loaded model. Output keys span "
                         "all layers as '<layer>_<feat>'.")
    ap.add_argument("--out", default="data/gemma2_2b_gen_success.json")
    ap.add_argument("--max_gen_tokens", type=int, default=None,
                    help="count logit-lens matches only over the first N generated "
                         "tokens of each continuation (paper: 'up to 20 tokens'). "
                         "Default None = full released text. Set 20 to test whether "
                         "the released caches being longer than 20 tokens explains "
                         "the ~1.22x y-axis inflation vs Arad's Fig 4.")
    ap.add_argument("--logit_lens_dtype", default="float32",
                    choices=["float32", "bfloat16", "float16", "auto"],
                    help="dtype for the logit-lens model (unembed + final norm) "
                         "and W_dec matmul. Arad loads the model via HF pipeline "
                         "(default dtype); we default to float32. Use bfloat16 to "
                         "match a config-default gemma-2 load and test whether the "
                         "top-k token set (hence the y-axis offset) is precision-"
                         "driven.")
    args = ap.parse_args()

    model_name = {"gemma2_2b": "google/gemma-2-2b",
                  "gemma2_9b": "google/gemma-2-9b"}[args.model_type]
    model_dir = {"gemma2_2b": "gemma_2b", "gemma2_9b": "gemma_9b"}[args.model_type]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sae_lens import SAE

    ll_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                "float16": torch.float16, "auto": "auto"}[args.logit_lens_dtype]
    print(f"[logit-lens] k={args.k}  model/unembed dtype={args.logit_lens_dtype}")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=ll_dtype).to(device).eval()
    ln, unembed = model.model.norm, model.lm_head
    ll_param_dtype = next(unembed.parameters()).dtype     # actual loaded dtype

    def topk_for_layer(layer):
        """Top-k logit-lens token indices per feature for one SAE layer."""
        sae = SAE.from_pretrained(
            release=f"gemma-scope-{args.model_type.split('_')[1]}-pt-res-canonical",
            sae_id=f"layer_{layer}/width_16k/canonical")[0].to(device)
        with torch.no_grad():
            # cast W_dec to the model/unembed dtype so the matmul (and therefore
            # the top-k token set) is computed at the requested precision.
            W = sae.W_dec.to(device=device, dtype=ll_param_dtype)
            logits = unembed(ln(W))                        # (n_feat, vocab)
            out = torch.topk(logits, args.k, dim=-1).indices.cpu().numpy()
        del sae
        if device == "cuda":
            torch.cuda.empty_cache()
        return out

    best_path = os.path.join(
        args.repo,
        f"data/steering_factors/{args.model_type}_best_steering_factors.json")
    best = json.load(open(best_path))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scores = {}

    # ---- ALL-LAYERS released path: the full Fig 4a population -----------------
    # Reuse Arad's OWN released best steering factors for every layer, so the
    # y-axis needs no factor re-selection (sidesteps the 37%-exact-factor issue).
    # Generation caches are keyed "<layer>_<feat>" and already span all layers;
    # we just loop, swapping the SAE's logit-lens per layer. One shared gen-cache
    # across layers (each factor file holds every layer's generations).
    if args.all_layers:
        if args.factor_mode != "released":
            raise SystemExit("--all_layers is only supported with "
                             "--factor_mode released (uses Arad's own factors).")
        layers = sorted({int(k.split("_")[0]) for k in best})
        print(f"[all_layers] scoring layers {layers} "
              f"({len(best)} features) with released best factors")
        gen_cache = {}
        def load_gens(factor):
            if factor not in gen_cache:
                fn = factor_to_filename(args.repo, model_dir, factor)
                gen_cache[factor] = json.load(open(fn)) if fn else {}
            return gen_cache[factor]
        for layer in layers:
            topk = topk_for_layer(layer)
            lkeys = [k for k in best if int(k.split("_")[0]) == layer]
            n_before = len(scores)
            for key in lkeys:
                feat = int(key.split("_")[1])
                gens = load_gens(best[key])
                if key not in gens:
                    continue
                scores[key] = success_at_k(gens[key], set(topk[feat].tolist()), tok,
                                           args.max_gen_tokens)
            print(f"  L{layer:>2}: scored {len(scores)-n_before}/{len(lkeys)}")
            json.dump(scores, open(args.out, "w"), indent=1)  # checkpoint
        v = np.array(list(scores.values()))
        print(f"wrote {args.out}: n={len(scores)}  mean={v.mean():.3f}  "
              f"max={v.max():.3f}")
        return

    if args.factor_mode == "released":
        topk = topk_for_layer(args.layer)
        layer_keys = [k for k in best if k.startswith(f"{args.layer}_")]
        gen_cache = {}
        def load_gens(factor):
            if factor not in gen_cache:
                fn = factor_to_filename(args.repo, model_dir, factor)
                gen_cache[factor] = json.load(open(fn)) if fn else {}
            return gen_cache[factor]
        for key in layer_keys:
            feat = int(key.split("_")[1])
            gens = load_gens(best[key])
            if key not in gens:
                continue
            scores[key] = success_at_k(gens[key], set(topk[feat].tolist()), tok,
                                       args.max_gen_tokens)
        json.dump(scores, open(args.out, "w"), indent=1)

    else:  # argmax / optimal: choose a factor per feature over all tested factors
        topk = topk_for_layer(args.layer)
        factor_files = all_factor_files(args.repo, model_dir)
        print(f"[{args.factor_mode}] tested factors: {sorted(factor_files)}")
        # restrict to requested features, else every feature in the caches
        want = None
        if args.features_file:
            fb = json.load(open(args.features_file))
            want = {f"{args.layer}_{int(x)}" for x in fb[str(args.layer)]}
        # load all factor caches once (they are keyed by "<layer>_<feat>")
        caches = {fac: json.load(open(p)) for fac, p in factor_files.items()}
        keys = set()
        for c in caches.values():
            keys |= {k for k in c if k.startswith(f"{args.layer}_")}
        if want is not None:
            keys &= want

        ppl_cache = None
        if args.factor_mode == "optimal":
            if not args.perplexity:
                raise SystemExit("optimal mode needs --perplexity <cache.json> "
                                 "(run perplexity.py first)")
            raw = json.load(open(args.perplexity))
            meta = raw.get("_meta")
            if meta:
                print(f"[optimal] perplexity provenance: model={meta.get('ppl_model')} "
                      f"scope={meta.get('ppl_scope')}")
            # normalise factor keys ("2_0" -> 2.0); skip metadata / non-factor keys
            ppl_cache = {}
            for fk, d in raw.items():
                if fk.startswith("_"):
                    continue
                ppl_cache[float(fk.replace("_", "."))] = d

        key_list = sorted(keys, key=lambda k: int(k.split("_")[1]))

        # PASS 1: gen-success at every tested factor, for every feature.
        gs_all = {}
        for key in key_list:
            feat = int(key.split("_")[1])
            lk = set(topk[feat].tolist())
            gs_by_fac = {fac: success_at_k(c[key], lk, tok, args.max_gen_tokens)
                         for fac, c in caches.items() if key in c}
            if gs_by_fac:
                gs_all[key] = gs_by_fac

        # Dump the FULL gen-success-per-factor matrix so the factor-selection rule
        # (perplexity scope, GS cap, objective) can be re-run LOCALLY with no GPU
        # — the model is only needed here for the logit-lens tokens. Enables fast
        # iteration via select_factors.py.
        gs_matrix_out = args.out.replace(".json", "_gsmatrix.json")
        json.dump({k: {str(f): v for f, v in d.items()} for k, d in gs_all.items()},
                  open(gs_matrix_out, "w"))
        print(f"wrote GS-per-factor matrix -> {gs_matrix_out}")

        def ppl_of(fac, key):
            pd = ppl_cache.get(fac, {}).get(key) if ppl_cache else None
            return pd["mean_perplexity"] if isinstance(pd, dict) else pd

        # Arad's 0-1 normalisation: divide GenSuccess and Perplexity each by the
        # max across ALL data samples (a global constant). Kept for a faithful
        # objective value; being global it does not change the per-feature
        # argmax, but we implement it exactly as specified rather than drop it.
        max_gs = max((g for d in gs_all.values() for g in d.values()),
                     default=1.0) or 1.0
        max_ppl = 1.0
        if args.factor_mode == "optimal":
            ppls = [ppl_of(f, k) for k, d in gs_all.items() for f in d]
            ppls = [p for p in ppls if p and p > 0]
            max_ppl = max(ppls) if ppls else 1.0

        # PASS 2: select the factor per feature.
        chosen = {}
        for key, gs_by_fac in gs_all.items():
            if args.factor_mode == "argmax":
                best_fac = max(gs_by_fac, key=gs_by_fac.get)
            else:  # optimal (Arad §4.1): GenSuccess>cap dropped, then
                   # argmax (GenSuccess/max_gs) / (Perplexity/max_ppl)
                allowed = [f for f, g in gs_by_fac.items() if g <= args.gs_cap]
                pool = allowed or list(gs_by_fac)  # all over-steered -> keep all
                def objective(f):
                    ppl = ppl_of(f, key)
                    if ppl is None or ppl <= 0:
                        return -1.0
                    return (gs_by_fac[f] / max_gs) / (ppl / max_ppl)
                best_fac = max(pool, key=objective)
            scores[key] = gs_by_fac[best_fac]
            chosen[key] = best_fac
        json.dump(scores, open(args.out, "w"), indent=1)
        fac_out = args.out.replace(".json", "_factors.json")
        json.dump(chosen, open(fac_out, "w"), indent=1)
        print(f"wrote chosen factors -> {fac_out}")

        # validation: agree with released best-factor gen-success on the overlap
        rel_keys = [k for k in best if k.startswith(f"{args.layer}_")
                    and k in scores]
        if rel_keys:
            rel_gs = {}
            gen_cache = {}
            for key in rel_keys:
                fac = best[key]
                if fac not in gen_cache:
                    fn = factor_to_filename(args.repo, model_dir, fac)
                    gen_cache[fac] = json.load(open(fn)) if fn else {}
                if key in gen_cache[fac]:
                    feat = int(key.split("_")[1])
                    rel_gs[key] = success_at_k(gen_cache[fac][key],
                                               set(topk[feat].tolist()), tok,
                                               args.max_gen_tokens)
            common = sorted(set(rel_gs) & set(scores))
            if common:
                a = np.array([scores[k] for k in common])
                b = np.array([rel_gs[k] for k in common])
                # exact + within-one-step factor agreement on the released ladder
                ladder = sorted(factor_files)
                pos = {f: i for i, f in enumerate(ladder)}
                exact = np.mean([abs(chosen[k] - best[k]) < 1e-9 for k in common])
                within1 = np.mean([
                    best[k] in pos and chosen[k] in pos
                    and abs(pos[chosen[k]] - pos[best[k]]) <= 1 for k in common])
                ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
                rho = np.corrcoef(ra, rb)[0, 1]
                # signed factor-step bias (positive = we pick a STRONGER factor)
                bias = np.mean([pos[chosen[k]] - pos[best[k]] for k in common
                                if best[k] in pos and chosen[k] in pos])
                print(f"[validation] {args.factor_mode} vs released best factor "
                      f"on n={len(common)}:")
                print(f"    exact factor match   = {exact*100:.0f}%")
                print(f"    within-one-step match= {within1*100:.0f}%")
                print(f"    signed step bias     = {bias:+.2f} "
                      f"(+ = we pick a stronger factor than Arad)")
                print(f"    gen-success Spearman ρ= {rho:.3f}  "
                      f"(mean {a.mean():.3f} vs released {b.mean():.3f})")
                verdict = ("TIGHT — consistent with faithful reproduction"
                           if exact >= 0.8 else
                           "PARTIAL — mechanism right but selection differs "
                           "systematically; investigate perplexity/GS definition")
                print(f"    -> {verdict}.")

    v = np.array(list(scores.values()))
    print(f"wrote {args.out}: n={len(scores)}  mean={v.mean():.3f}  "
          f"max={v.max():.3f}")


if __name__ == "__main__":
    main()
