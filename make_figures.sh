#!/usr/bin/env bash
# Regenerate every figure from the shipped population-subset data. No GPU.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/2b results/9b

for M in 2b 9b; do
  if [ "$M" = "2b" ]; then
    GS=data/2b/gemma2_2b_gen_success_all_le3.json
    OS=data/2b/gemma2_2b_output_scores.json
    LATE=16-25
  else
    GS=data/9b/gemma2_9b_gen_success_all_gt20_le3.json
    OS=data/9b/gemma2_9b_output_scores.json
    LATE=24-41
  fi
  IN=data/$M/gemma2_${M}_input_scores.json
  RM=data/$M/graph_metrics_population.tsv
  SM=data/$M/degree_sparse_population.tsv
  O=results/$M

  echo "── $M: Fig 3 (depth profile)"
  python3 figures_src/fig3_metrics_by_layer.py --model $M \
      --gen_success $GS --output_scores $OS --input_scores $IN \
      --raw_metrics $RM --sparse_metrics $SM \
      --out $O/fig3_metrics_by_layer_$M.png

  echo "── $M: Fig 4 grids (2 nulls x 2 layer scopes)"
  for CFG in "pooled all" "stratified all" "pooled $LATE" "stratified $LATE"; do
    set -- $CFG; N=$1; LYR=$2
    if [ "$LYR" = "all" ]; then SUF=""; ARG=""; else SUF="_L${LYR}"; ARG="--layers $LYR"; fi
    python3 figures_src/fig4_selector_grid.py \
        --gen_success $GS --output_scores $OS --raw_metrics $RM --sparse_metrics $SM \
        --model gemma-2-$M --null $N $ARG \
        --out $O/fig4_grid_${M}${SUF}_${N}.png
  done

  echo "── $M: Fig 6 (output score vs metrics)"
  python3 figures_src/scatter_output_vs_metric.py \
      --gen_success $GS --output_scores $OS --input_scores $IN \
      --raw_metrics $RM --sparse_metrics $SM --model gemma-2-$M \
      --out $O/fig6_output_vs_metrics_$M.png

  echo "── $M: selector curves (x = fraction kept, layer-matched null)"
  python3 figures_src/selector_curves.py \
      --gen_success $GS --output_scores $OS \
      --raw_metrics $RM --sparse_metrics $SM \
      --n_rand 400 --null stratified --model gemma-2-$M \
      --out $O/selector_curves_$M.png
done
echo "done -> results/"
