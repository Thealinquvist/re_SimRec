#!/bin/bash
cd "$(dirname "$0")/src"
COMMON="--emb_size 32 --gnn_layer 2 --teacher_epoch 20 --epoch 15 --num_workers 0 --gpu '' --early_stop 8 --batch_size 1024 --lr 1e-3 --l2 1e-6 --path ../data/ --dataset Grocery_and_Gourmet_Food"

echo "### ABLATION full"
python3 main.py --model_name SimRec $COMMON --cdreg 1e-2 --softreg 1.0 --screg 1.0

echo "### ABLATION no-soft (remove prediction distillation)"
python3 main.py --model_name SimRec $COMMON --cdreg 1e-2 --softreg 0.0 --screg 1.0

echo "### ABLATION no-emb (remove embedding distillation)"
python3 main.py --model_name SimRec $COMMON --cdreg 0.0 --softreg 1.0 --screg 1.0

echo "### ABLATION no-selfc (remove self contrastive)"
python3 main.py --model_name SimRec $COMMON --cdreg 1e-2 --softreg 1.0 --screg 0.0
