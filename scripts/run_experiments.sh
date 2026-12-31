#!/bin/bash
# Reproduce SimRec on ReChorus: baselines + SimRec on two datasets.
# Usage: bash run_experiments.sh [max_epoch]
cd "$(dirname "$0")/src"
EPOCH=${1:-15}
COMMON="--num_workers 0 --gpu '' --early_stop 8 --batch_size 1024 --lr 1e-3 --l2 1e-6"

DATASETS=("Grocery_and_Gourmet_Food:../data/" "ML_1MTOPK:../data/MovieLens_1M/")

for ds in "${DATASETS[@]}"; do
  name="${ds%%:*}"; path="${ds##*:}"
  echo "==================== Dataset: $name ===================="

  # Baselines
  python3 main.py --model_name BPRMF    --emb_size 64 --epoch $EPOCH $COMMON --path $path --dataset $name
  python3 main.py --model_name LightGCN --emb_size 64 --gnn_layer 2 --epoch $EPOCH $COMMON --path $path --dataset $name
  python3 main.py --model_name DirectAU --emb_size 64 --gamma 0.3 --epoch $EPOCH $COMMON --path $path --dataset $name

  # SimRec (reproduced)
  python3 main.py --model_name SimRec --emb_size 32 --gnn_layer 2 --teacher_epoch 20 --epoch $EPOCH $COMMON \
    --cdreg 1e-2 --softreg 1.0 --screg 1.0 --tempsoft 0.03 --tempcd 0.1 --tempsc 1.0 \
    --path $path --dataset $name
done
