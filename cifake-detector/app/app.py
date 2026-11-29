"""Gradio demo for Hugging Face Spaces: AI-Generated Image Detector (CIFAKE).

Upload any image -> centre-crop + box-downscale to 32x32 (matches training) ->
fine-tuned ResNet-50 -> P(real), P(AI-generated) with temperature-scaled
confidence + Grad-CAM heatmap (layer3) overlaid on the input.

Deploy: copy this folder plus `detector/` and `weights/` into a Space
(SDK: gradio), keep requirements.txt next to app.py.
"""
from __future__ import annotations

import json
import os
import sys

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from detector.data import jpeg, preprocess_upload  # noqa: E402
from detector.models import CLASS_NAMES, build_model, gradcam  # noqa: E402

WEIGHTS = os.environ.get("WEIGHTS_DIR") or next(p for p in (os.path.join(HERE, "weights"), os.path.join(HERE, "..", "weights"))
                                                  if os.path.exists(os.path.join(p, "deploy_config.json")))
CFG = json.load(open(os.path.join(WEIGHTS, "deploy_config.json")))
torch.set_num_threads(max(1, os.cpu_count() or 1))

MODELS = {}
for key, spec in CFG["models"].items():
    m = build_model(spec["arch"], **spec.get("kwargs", {}))
    m.load_state_dict(torch.load(os.path.join(WEIGHTS, spec["file"]), map_location="cpu"))
    m.eval()
    MODELS[key] = (m, spec)

INFERNO = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66],
                    [245, 125, 21], [250, 193, 39], [252, 255, 164]], dtype=np.float32)


def colormap(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1) * (len(INFERNO) - 1)
    i = np.floor(v).astype(int).clip(0, len(INFERNO) - 2)
    f = (v - i)[..., None]
    return (INFERNO[i] * (1 - f) + INFERNO[i + 1] * f).astype(np.uint8)


def overlay(img32: np.ndarray, cam: np.ndarray, size: int = 256, alpha: float = 0.55) -> Image.Image:
    base = np.asarray(Image.fromarray(img32).resize((size, size), Image.NEAREST)).astype(np.float32)
    c = torch.from_numpy(cam)[None, None].float()
    c = F.interpolate(c, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = colormap(c).astype(np.float32)
    a = alpha * np.clip(c, 0, 1)[..., None] ** 0.7
    return Image.fromarray((base * (1 - a) + heat * a).astype(np.uint8))


def predict(image, model_key, explain_for, match_jpeg=True):
    if image is None:
        return None, None, None, ""
    model, spec = MODELS[model_key]
    img32 = preprocess_upload(Image.fromarray(image) if isinstance(image, np.ndarray) else image)
    if match_jpeg:  # every CIFAKE training file is a q75 JPEG; match that on uploads
        img32 = jpeg(img32, 75)
    x = torch.from_numpy(img32).permute(2, 0, 1)[None].float() / 255
    target = None if explain_for == "Predicted class" else (1 if explain_for == "AI-generated" else 0)
    with torch.no_grad():
        logits = model(x)
    T = spec.get("temperature", 1.0)
    probs = (logits / T).softmax(1)[0].numpy()
    _, cam, t = gradcam(model, x, target)
    label = {CLASS_NAMES[i]: float(probs[i]) for i in range(2)}
    pred = int(probs.argmax())
    note = (f"**{CLASS_NAMES[pred]}** with {probs[pred]*100:.1f}% confidence "
            f"(temperature-scaled, T={T:.2f}). Heatmap explains: *{CLASS_NAMES[int(t[0])]}*.\n\n"
            "This is a statistical estimate from a model trained only on 32x32 CIFAKE images "
            "(CIFAR-10 photos vs Stable Diffusion v1.4). It can be wrong, especially on other "
            "generators, large photos, screenshots or heavily compressed images. Do not use it as "
            "the sole basis for any decision.")
    return label, overlay(img32, cam[0].numpy()), Image.fromarray(img32).resize((256, 256), Image.NEAREST), note


examples_dir = os.path.join(HERE, "examples")
examples = [[os.path.join(examples_dir, f)] for f in sorted(os.listdir(examples_dir))] if os.path.isdir(examples_dir) else None

with gr.Blocks(title="AI-Generated Image Detector") as demo:
    gr.Markdown("# AI-Generated Image Detector\nFine-tuned ResNet-50 on CIFAKE, with Grad-CAM explanations. "
                "DS 5660 final project — Kevin Amanna, Rahul Patel, Benardicta Allotey.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(label="Drop image here or click to upload", type="numpy")
            model_key = gr.Dropdown(list(MODELS), value=CFG.get("default", list(MODELS)[0]), label="Model")
            explain = gr.Radio(["Predicted class", "AI-generated", "Real"], value="Predicted class",
                               label="Grad-CAM explains")
            match = gr.Checkbox(value=True, label="Re-encode as JPEG q75 like the training files")
            btn = gr.Button("Submit", variant="primary")
            if examples:
                gr.Examples(examples, inputs=[inp])
        with gr.Column():
            out_label = gr.Label(num_top_classes=2, label="Prediction")
            out_cam = gr.Image(label="Grad-CAM heatmap (layer3)")
            out_in = gr.Image(label="What the model sees (32x32)")
            out_note = gr.Markdown()
    btn.click(predict, [inp, model_key, explain, match], [out_label, out_cam, out_in, out_note])

if __name__ == "__main__":
    demo.launch()
