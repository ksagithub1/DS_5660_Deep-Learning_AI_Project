"""Write weights/deploy_config.json + example images for the Gradio app."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from detector.data import CIFAR_CLASSES, load_cifake  # noqa: E402


def main():
    res = os.path.join(ROOT, "results")
    models = {}
    for name, key, kw in [("resnet50_ft224", "ResNet-50 (fine-tuned, 224 px)", {"mode": "upsample", "size": 224}),
                          ("resnet50_ft112", "ResNet-50 (fine-tuned, 112 px)", {"mode": "upsample", "size": 112}),
                          ("resnet50_probe112", "ResNet-50 (linear probe, 112 px)", {"mode": "upsample", "size": 112}),
                          ("baseline", "Baseline CNN", {})]:
        e = os.path.join(res, f"eval_{name}.json")
        # full-precision checkpoint, or the fp16 copy kept for deployment
        f = next((c for c in (f"{name}.pt", f"{name}_fp16.pt") if os.path.exists(os.path.join(ROOT, "weights", c))), None)
        if os.path.exists(e) and f:
            ev = json.load(open(e))
            models[key] = {"arch": "baseline" if name == "baseline" else "resnet50", "kwargs": kw,
                           "file": f, "temperature": ev["temperature"],
                           "test_accuracy": ev["test"]["accuracy"]}
    cfg = {"default": next(iter(models)), "models": models}
    json.dump(cfg, open(os.path.join(ROOT, "weights", "deploy_config.json"), "w"), indent=1)
    d = load_cifake()
    ex = os.path.join(ROOT, "app", "examples")
    os.makedirs(ex, exist_ok=True)
    rng = np.random.default_rng(3)
    for lab, tag in ((0, "real"), (1, "ai")):
        for k in rng.choice(10, 4, replace=False):
            i = rng.choice(np.flatnonzero((d["y_test"] == lab) & (d["c_test"] == k)))
            Image.fromarray(d["x_test"][i]).save(os.path.join(ex, f"{tag}_{CIFAR_CLASSES[k]}_{i}.png"))
    print(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
