# AI-Generated Image Detector (CIFAKE)

DS 5660 Deep Learning final project by Kevin Amanna, Rahul Patel and Benardicta Allotey.

The detector tells real photos (CIFAR-10) from images made by Stable Diffusion v1.4 (the CIFAKE dataset). We compare a small CNN trained from scratch with a fine-tuned ImageNet ResNet-50. Beyond accuracy, the project also:

- **calibrates** confidence scores with temperature scaling,
- **explains** each prediction with Grad-CAM heatmaps,
- **audits shortcuts**, checking whether simple color statistics alone could separate real from fake,
- **tests robustness** to JPEG compression, blur, noise, rescaling, cropping and adversarial (PGD) attacks.

## Results

All numbers are on the 20,000-image CIFAKE test set (10K real, 10K AI-generated). "AI-generated" counts as the positive class.

| Model | Input | Accuracy | F1 | ROC-AUC | ECE (after calibration) | Params |
|---|---|---|---|---|---|---|
| **ResNet-50, fine-tuned** | 32→112 px | **96.2%** | **0.963** | **0.994** | 0.0035 | 23.5M |
| Baseline CNN (paper replication) | 32 px | 94.7% | 0.948 | 0.988 | 0.0056 | 84K |
| ResNet-50, linear probe (frozen) | 32→112 px | 90.5% | 0.907 | 0.969 | 0.0050 | 23.5M |
| ResNet-50, CIFAR stem (¼ epoch) | 32 px | 82.3% | 0.822 | 0.902 | 0.0084 | 23.5M |

Training ran on CPU only, so the ResNet-50 was fine-tuned at 112 px instead of the proposal's 224 px. Full metrics, per-class breakdowns and robustness curves are in [cifake-detector/results/](cifake-detector/results/).

## Try it

**Live demo: https://ksagithub1.github.io/DS_5660_Deep-Learning_AI_Project/**

**Website (recommended).** Everything runs in the browser with TensorFlow.js. You can upload an image, see Grad-CAM, stress-test it with corruptions, attack it with PGD, and browse the results. No Python is needed:

```bash
git clone https://github.com/ksagithub1/DS_5660_Deep-Learning_AI_Project.git
cd DS_5660_Deep-Learning_AI_Project/dist
python3 -m http.server 8000
# open http://localhost:8000
```

Serve it over HTTP as shown. Opening `index.html` directly won't load the models.

**Gradio app:**

```bash
cd cifake-detector
pip install -r app/requirements.txt
python app/app.py
```

## Reproducing the experiments

Training and evaluation need the CIFAKE dataset. It isn't included in this repo because the file is too large for GitHub. Download it from [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images), then:

```bash
cd cifake-detector
pip install torch torchvision numpy pillow scikit-learn safetensors
python scripts/prepare_data.py --kaggle-zip /path/to/archive.zip --timm-pth weights/resnet50_a1.pth
bash scripts/run_cpu_pipeline.sh     # the exact runs behind the table above (~2.5 h on 2 CPUs)
```

On an Apple Silicon Mac, `bash run_on_mac.sh /path/to/archive.zip` trains the full 224 px setting on the GPU.

See [cifake-detector/README.md](cifake-detector/README.md) for details on each script. See [CLAUDE.md](CLAUDE.md) for a complete command reference, which Claude Code also reads automatically.

## Repository layout

```
dist/              Prebuilt website (open via a local server)
cifake-detector/
  detector/        Models, data loading, Grad-CAM
  scripts/         Data prep, training, evaluation, analysis, web export
  app/             Gradio demo
  web/             Browser inference engine source
  weights/         Trained checkpoints and training logs
  results/         Evaluation outputs
Project_Proposal_AI_Image_Detector.pptx
```

## Limitations

The models only know Stable Diffusion v1.4 at 32×32 resolution. Shrinking a large photo to 32×32 throws away most of the evidence, and newer image generators leave different traces. Every verdict is a statistical estimate, not proof.
