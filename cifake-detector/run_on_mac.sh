#!/usr/bin/env bash
# Train + evaluate the proposal setting (ResNet-50, bilinear 32->224, full fine-tune) on an
# Apple Silicon Mac (MPS GPU), then collect the small files to upload back to Claude.
#
#   bash run_on_mac.sh ~/Downloads/archive.zip
#
# Optional:  EPOCHS=3 BS=32 bash run_on_mac.sh ~/Downloads/archive.zip
set -euo pipefail
ZIP="${1:?usage: bash run_on_mac.sh /path/to/cifake/archive.zip}"
EPOCHS="${EPOCHS:-2}"
BS="${BS:-64}"
cd "$(dirname "$0")"
mkdir -p weights data results logs upload_me

if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch torchvision numpy pillow scikit-learn
python -c "import torch; print('torch', torch.__version__, '| MPS available:', torch.backends.mps.is_available())"

if [ ! -f weights/resnet50_a1.pth ]; then
  echo "Downloading ImageNet ResNet-50 weights (102 MB)..."
  curl -L --fail -o weights/resnet50_a1.pth \
    https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth
fi
if [ ! -f data/cifake.npz ]; then
  echo "Reading the CIFAKE zip (about 2 min)..."
  python scripts/prepare_data.py --kaggle-zip "$ZIP" --timm-pth weights/resnet50_a1.pth
elif [ ! -f weights/resnet50_imagenet_tv.pt ]; then
  python scripts/prepare_data.py --skip-data --timm-pth weights/resnet50_a1.pth
fi

echo "Training ResNet-50 at 224 px for $EPOCHS epochs (progress prints every 20 steps)..."
python scripts/train.py --arch resnet50 --mode upsample --size 224 --epochs "$EPOCHS" --bs "$BS" \
  --lr 1e-4 --wd 0.05 --val-every 200 --patience 100 --device auto \
  --out weights/resnet50_ft224.pt 2>&1 | tee logs/train_resnet50_ft224.log

echo "Evaluating on the 20K test set + corruptions..."
python scripts/evaluate.py --arch resnet50 --mode upsample --size 224 --device auto \
  --weights weights/resnet50_ft224.pt --name resnet50_ft224 2>&1 | tee logs/eval_resnet50_ft224.log

T=$(python -c "import json; print(json.load(open('results/eval_resnet50_ft224.json'))['temperature'])")
python scripts/export_web.py --weights weights/resnet50_ft224.pt --arch resnet50 --size 224 \
  --name resnet50 --temperature "$T" --out upload_me
cp results/eval_resnet50_ft224.json results/probs_resnet50_ft224.npy weights/resnet50_ft224_log.json \
   logs/train_resnet50_ft224.log logs/eval_resnet50_ft224.log upload_me/
echo
echo "Done. Upload every file in: $(pwd)/upload_me  (each is under 20 MB)"
ls -lh upload_me
