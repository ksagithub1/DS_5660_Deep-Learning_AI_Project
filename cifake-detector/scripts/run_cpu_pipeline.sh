#!/usr/bin/env bash
# Full CPU-only experiment pipeline used for the published results (2 vCPUs, bf16 autocast).
# On a GPU, use the proposal setting instead: --size 224 --epochs 5 (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs weights results
PY=python3

# 1) Baseline CNN, paper replication (native 32x32, from scratch)
$PY scripts/train.py --arch baseline --epochs 15 --lr 1e-3 --wd 1e-4 --bs 128 --val-every 350 --patience 8 \
    --out weights/baseline.pt 2>&1 | tee logs/train_baseline.log
$PY scripts/evaluate.py --arch baseline --weights weights/baseline.pt --name baseline 2>&1 | tee logs/eval_baseline.log

# 2) ResNet-50 full fine-tune, bilinear 32->112 (half the proposal's 224 for CPU budget)
$PY scripts/train.py --arch resnet50 --mode upsample --size 112 --epochs 2 --lr 1e-4 --wd 0.05 --bs 64 --amp \
    --val-every 250 --patience 100 --out weights/resnet50_ft112.pt 2>&1 | tee logs/train_resnet50_ft112.log
$PY scripts/evaluate.py --arch resnet50 --mode upsample --size 112 --amp --weights weights/resnet50_ft112.pt \
    --name resnet50_ft112 2>&1 | tee logs/eval_resnet50_ft112.log

# 3) Ablation: frozen backbone (linear probe), same input pipeline
$PY scripts/train.py --arch resnet50 --mode upsample --size 112 --freeze backbone --epochs 1 --lr 2e-3 --wd 1e-4 \
    --bs 128 --amp --val-every 150 --patience 100 --out weights/resnet50_probe112.pt 2>&1 | tee logs/train_resnet50_probe112.log
$PY scripts/evaluate.py --arch resnet50 --mode upsample --size 112 --amp --weights weights/resnet50_probe112.pt \
    --name resnet50_probe112 --robust-n 2000 2>&1 | tee logs/eval_resnet50_probe112.log

# 4) Ablation: CIFAR-style stem on native 32x32 (3x3 s1 conv, no max-pool), same 1/4-epoch budget
$PY scripts/train.py --arch resnet50 --mode cifar_stem --size 32 --epochs 1 --subset 0.25 --lr 1e-4 --wd 0.05 --bs 64 \
    --amp --val-every 100 --patience 100 --out weights/resnet50_cifarstem.pt 2>&1 | tee logs/train_resnet50_cifarstem.log
$PY scripts/evaluate.py --arch resnet50 --mode cifar_stem --size 32 --amp --weights weights/resnet50_cifarstem.pt \
    --name resnet50_cifarstem --robust-n 2000 2>&1 | tee logs/eval_resnet50_cifarstem.log

# 5) Shortcut probes + spectra
$PY scripts/analysis_extras.py 2>&1 | tee logs/analysis_extras.log
echo PIPELINE_DONE
