# AI-Generated Image Detector (CIFAKE)

DS 5660 final project: Kevin Amanna, Rahul Patel, Benardicta Allotey.

This is an explainable pipeline that tells real photos (CIFAR-10) from Stable Diffusion v1.4 images (CIFAKE).
It compares a from-scratch baseline CNN with a fine-tuned ImageNet ResNet-50, calibrates the confidence scores, explains each prediction with Grad-CAM, and tests robustness to corruptions and adversarial noise.

## What is here

```
detector/            models.py (BaselineCNN, ResNet50Detector, Grad-CAM), data.py (loading, augmentation, corruptions)
scripts/
  prepare_data.py    ingest the CIFAKE zip and run the format/metadata audit; convert ImageNet weights
  train.py           train the baseline or fine-tune ResNet-50 (upsample or CIFAR-stem, freeze options, bf16)
  evaluate.py        acc / P / R / F1 / ROC-AUC, confusion matrix, per-class, ECE + temperature scaling, robustness
  analysis_extras.py shortcut probes (logistic regression on global stats) and real-vs-fake frequency spectra
  export_web.py      BN-folded float16 weights for the browser, with fp16 accuracy check and PyTorch reference outputs
  build_web.py       assemble the single-page site (web/dist)
  run_cpu_pipeline.sh  the exact sequence used for the published numbers
app/                 Gradio app for Hugging Face Spaces (app.py, requirements.txt)
web/                 in-browser detector: engine.js (TensorFlow.js port + autodiff Grad-CAM), src/, dist/
results/             eval_*.json, probs_*.npy, audit.json
weights/             trained checkpoints and training logs
```

## Reproduce

```bash
pip install torch torchvision scikit-learn pillow numpy safetensors
python scripts/prepare_data.py --kaggle-zip archive.zip --timm-pth resnet50_a1_0-14fe96d1.pth
bash scripts/run_cpu_pipeline.sh                       # CPU-only setting used here (about 2.5 h on 2 vCPUs)

# Proposal setting on a GPU (224 px, full fine-tune)
python scripts/train.py --arch resnet50 --size 224 --epochs 5 --lr 1e-4 --amp --out weights/resnet50_224.pt
python scripts/evaluate.py --arch resnet50 --size 224 --weights weights/resnet50_224.pt --name resnet50_224
```

ImageNet weights: the timm checkpoint `resnet50_a1_0-14fe96d1.pth` (from the pytorch-image-models GitHub releases) is the
checkpoint `microsoft/resnet-50` on the Hugging Face Hub was converted from. `prepare_data.py --resnet-dir` also accepts a
local `microsoft/resnet-50` snapshot directly.

## Website

`web/dist/index.html` plus `web/dist/models/*` is a static site, so any static host works (GitHub Pages, Netlify, an HF static Space).
Everything runs client-side in TensorFlow.js (WebGL, falling back to CPU):

- **Analyze**: upload, drag-drop or paste an image, or pick a benchmark sample. You get a calibrated verdict from both models, Grad-CAM (layer3, true autodiff), occlusion, SmoothGrad, the frequency spectrum, and a live trace of the network's feature maps.
- **Stress test**: JPEG, blur, noise, rescale and crop sliders with live predictions, a per-image sweep, and test-set robustness curves.
- **Attack**: targeted PGD within an L∞ budget, to see how many intensity levels it takes to flip the verdict.
- **Test set**: browse a stratified sample of held-out predictions, filtered by label, class, or errors.
- **Results**: model comparison, ROC curves, confusion matrices, reliability diagrams, per-class accuracy, training curves, spectra, and the shortcut audit.

## Gradio / Hugging Face Space

Copy `app/`, `detector/`, `weights/deploy_config.json`, `weights/resnet50_ft112_fp16.pt` and `weights/baseline.pt` into a Space
(SDK: gradio) with `app.py` at the root. `WEIGHTS_DIR` can point elsewhere.

## Limitations

The model knows only Stable Diffusion v1.4 at 32×32. Shrinking large photos to 32×32 destroys most of their evidence, and newer generators leave different traces.
Every verdict is a statistical estimate, not proof.
