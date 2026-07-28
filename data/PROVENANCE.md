# Data provenance

The MIT LICENSE at the repo root covers **code written for this project**. Files
in `data/` have mixed provenance — check before reusing.

## Redistributed from Arad et al.

Copied unmodified from https://github.com/yoavgur/saes-are-good-for-steering
(arXiv:2505.20063). Copyright and licensing remain with the original authors;
**verify their repository's license before redistributing these further.**

| file | origin |
|---|---|
| `2b/gemma2_2b_input_scores.json` | `data/input_scores/` |
| `9b/gemma2_9b_input_scores.json` | `data/input_scores/` |
| `9b/gemma2_9b_output_scores.json` | `data/output_scores/` |

## Computed here

| file | how |
|---|---|
| `2b/gemma2_2b_output_scores.json` | recomputed with Arad's **unmodified** `src/output_score.py` — 2b output scores were not released. 26-task SLURM array, merged. |
| `2b/gemma2_2b_gen_success_all_le3.json` | gen-success@20 at Arad's released best steering factors, over-cap filter applied (`src/apply_overcap_filter.py --cap 3`) |
| `9b/gemma2_9b_gen_success_all_gt20_le3.json` | as above, 42-task array, ≤20 generated tokens |
| `*/graph_metrics_population.tsv` | `src/graph_metrics_all.py` on the Pile coactivation φ matrices, subset to the Fig-4 population |
| `*/degree_sparse_population.tsv` | `src/degree_sparse_all.py`, same subsetting |
| `*/degree_sparse_receipts.json` | per-layer ε→φ* map, GCC, edge counts, mean degree |

Corpus for all coactivation graphs: 500k tokens of `monology/pile-uncopyrighted`.
