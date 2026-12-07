# CLAUDE.md

DS 5660 final project: a CIFAKE detector that tells real CIFAR-10 photos from Stable Diffusion v1.4 images. It compares a from-scratch baseline CNN with a fine-tuned ImageNet ResNet-50, adds temperature-scaled calibration and Grad-CAM, and tests robustness to corruptions and adversarial noise. `cifake-detector/README.md` gives the full project description.

## Layout

```
dist/                     Prebuilt static website (index.html + models/*.wasm|json fp16 weight shards)
Project_Proposal_*.pptx   Proposal deck
cifake-detector/          All code. Run every python command from THIS directory.
  detector/               Library: models.py (BaselineCNN, ResNet50Detector, gradcam), data.py, device.py
  scripts/                prepare_data, train, evaluate, analysis_extras, export_web, build_web, make_deploy
  app/                    Gradio demo (app.py, requirements.txt, examples/)
  web/                    Browser engine source (engine.js, src/); build output goes to web/dist
  weights/                Trained checkpoints, training logs, deploy_config.json
  results/                eval_*.json, probs_*.npy, audit.json (the published numbers)
  logs/                   Logs from the published run
```

## What is NOT in the repo (gitignored)

- `cifake-detector/data/cifake.npz` (353MB, over GitHub's file limit). **Training, evaluation, analysis, export_web, build_web and make_deploy all need it.** The Gradio app and the prebuilt website do not.
- `cifake-detector/.venv/`. Create your own.

Regenerating the dataset needs the Kaggle zip (`birdy654/cifake-real-and-ai-generated-synthetic-images`, usually `archive.zip`):
```bash
python scripts/prepare_data.py --kaggle-zip /path/to/archive.zip --timm-pth weights/resnet50_a1.pth
```
Without `--kaggle-zip` it falls back to the Hugging Face mirror `dragonintelligence/CIFAKE-image-dataset`. If `data/cifake.npz` exists and you only need the converted ImageNet weights, use `--skip-data`. `weights/resnet50_a1.pth` and `weights/resnet50_imagenet_tv.pt` are already committed.

## Setup

```bash
cd cifake-detector
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy pillow scikit-learn safetensors   # training / eval
pip install gradio                                                     # demo app only
```
Python 3.12 was used. `--device auto` picks CUDA, then MPS (Apple Silicon), then CPU.

## Run things

**Website (no dataset or Python deps needed).** It loads weights with `fetch`, so it has to be served over HTTP; opening the file directly will not work:
```bash
cd dist && python3 -m http.server 8000   # then open http://localhost:8000
```

**Gradio demo (no dataset needed).** It reads `weights/deploy_config.json` (ResNet-50 ft112 fp16, linear probe, baseline):
```bash
cd cifake-detector && python app/app.py
```
Set `WEIGHTS_DIR` to load weights from another location.

**Evaluate an existing checkpoint (needs data).** Writes `results/eval_<name>.json` and `probs_<name>.npy`:
```bash
python scripts/evaluate.py --arch baseline --weights weights/baseline.pt --name baseline
python scripts/evaluate.py --arch resnet50 --mode upsample --size 112 --weights weights/resnet50_ft112_fp16.pt --name resnet50_ft112
```
Add `--skip-robust` to skip the corruption sweeps, which are slow, or `--robust-n 2000` to shrink them.

**Train (needs data):**
```bash
python scripts/train.py --arch baseline --epochs 15 --lr 1e-3 --wd 1e-4 --bs 128 --out weights/baseline.pt
python scripts/train.py --arch resnet50 --mode upsample --size 224 --epochs 5 --lr 1e-4 --amp --out weights/resnet50_ft224.pt
```
Useful flags: `--freeze backbone` (linear probe), `--mode cifar_stem --size 32`, `--subset 0.25`, `--max-minutes N`, `--device cpu|cuda|mps`.

**Full reproduction (needs data):**
- `bash scripts/run_cpu_pipeline.sh` runs the exact sequence behind the published results (baseline, ResNet-50 ft112, linear probe, CIFAR-stem ablation, shortcut probes). It takes about 2.5 hours on 2 vCPUs.
- `bash run_on_mac.sh /path/to/archive.zip` runs the 224px proposal setting on an Apple Silicon GPU. It creates `.venv`, trains, evaluates, and exports to `upload_me/`. Use `EPOCHS=` and `BS=` to override defaults.

**Rebuild the website after retraining (needs data):**
```bash
T=$(python -c "import json; print(json.load(open('results/eval_resnet50_ft112.json'))['temperature'])")
python scripts/export_web.py --weights weights/resnet50_ft112_fp16.pt --arch resnet50 --size 112 --name resnet50 --temperature "$T"
python scripts/export_web.py --weights weights/baseline.pt --arch baseline --name baseline   # add --temperature similarly
python scripts/build_web.py        # writes cifake-detector/web/dist; copy to the top-level dist/ to publish
python scripts/make_deploy.py      # refreshes weights/deploy_config.json + app/examples for Gradio
```
`build_web.py` uses `resnet50_ft224` automatically when `results/eval_resnet50_ft224.json` exists. Otherwise it uses `resnet50_ft112`.

## Live site

`dist/` is deployed to https://ksagithub1.github.io/DS_5660_Deep-Learning_AI_Project/ by `.github/workflows/pages.yml` on every push to `main` that touches `dist/`. To update the live site, rebuild, copy into `dist/`, and push.

## Conventions and gotchas

- Labels: 0 = REAL, 1 = FAKE (AI-generated). The positive class for metrics is FAKE.
- Images are 32×32. ResNet "upsample" mode bilinearly upsamples to `--size` (112 or 224). Uploaded images are centre-cropped and box-downscaled to 32×32 (`detector.data.preprocess_upload`).
- The validation set is a 10% stratified (label × class) holdout from train (`stratified_split`, seed 0). Temperature is fitted on it.
- Published test accuracies (`weights/deploy_config.json`): ResNet-50 ft112 0.9623, baseline 0.9475, linear probe 0.9048.
- The large weight files (90–98MB) are committed as plain git files, not LFS. Keep new files under 100MB or GitHub will reject the push.
