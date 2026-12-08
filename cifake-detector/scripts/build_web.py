"""Assemble the single-page website: inline data + engine + app into web/dist/index.html
and copy the float16 weight shards next to it."""
from __future__ import annotations

import base64
import datetime
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from detector.data import CIFAR_CLASSES, load_cifake  # noqa: E402

BASE = "baseline"
_R = os.path.join(ROOT, "results")
MAIN = "resnet50_ft224" if os.path.exists(os.path.join(_R, "eval_resnet50_ft224.json")) else "resnet50_ft112"
MAIN_SIZE = 224 if MAIN.endswith("224") else 112
ORDER = ["baseline", "resnet50_probe112", "resnet50_cifarstem", "resnet50_ft112", "resnet50_ft224"]
LABELS = {
    "baseline": {"name": "Baseline CNN (paper replication)", "short": "Baseline CNN", "input": "native 32×32"},
    "resnet50_probe112": {"name": "ResNet-50 linear probe (frozen)", "short": "Linear probe", "input": "bilinear 32→112"},
    "resnet50_cifarstem": {"name": "ResNet-50 CIFAR stem (¼-epoch budget)", "short": "CIFAR stem", "input": "native 32×32, 3×3 stem"},
    "resnet50_ft112": {"name": "ResNet-50 fine-tuned, 112 px" + ("" if MAIN_SIZE == 224 else " (proposed)"),
                       "short": "ResNet-50 112" if MAIN_SIZE == 224 else "ResNet-50 FT", "input": "bilinear 32→112"},
    "resnet50_ft224": {"name": "ResNet-50 fine-tuned, 224 px (proposed)", "short": "ResNet-50 224", "input": "bilinear 32→224"},
}
COLORS = {"baseline": "var(--muted)", "resnet50_probe112": "var(--accent)", "resnet50_cifarstem": "var(--good)",
          "resnet50_ft112": "var(--fg)" if MAIN_SIZE == 112 else "var(--real)", "resnet50_ft224": "var(--fg)"}


def r4(o):
    if isinstance(o, float):
        return round(o, 5)
    if isinstance(o, list):
        return [r4(v) for v in o]
    if isinstance(o, dict):
        return {k: r4(v) for k, v in o.items()}
    return o


def calibrated(p, T):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-z / T))


def main():
    res = os.path.join(ROOT, "results")
    evals = {k: json.load(open(os.path.join(res, f"eval_{k}.json"))) for k in ORDER
             if os.path.exists(os.path.join(res, f"eval_{k}.json"))}
    order = [k for k in ORDER if k in evals]
    logs = {}
    for k in order:
        p = os.path.join(ROOT, "weights", f"{k}_log.json")
        if os.path.exists(p):
            L = json.load(open(p))
            logs[k] = {"val": [{"epoch": v["epoch"], "acc": v["acc"], "loss": v["loss"], "min": v["t"] / 60} for v in L["val"]],
                       "minutes": L.get("final_val", {}).get("minutes", 0), "final_val": L.get("final_val", {}),
                       "args": {a: L["args"][a] for a in ("epochs", "lr", "bs", "size", "mode", "freeze", "subset", "wd", "amp") if a in L["args"]}}
    audit = json.load(open(os.path.join(res, "audit.json")))
    spectra = audit.pop("spectra", None)
    if spectra:
        spectra["note"] = (f"Averaged over the full test set. Mean high-frequency log-magnitude (outer ring) differs by "
                           f"{spectra['hf_logdiff']:+.3f} (AI − real). Diffusion-model images carry systematically "
                           f"different spectral energy, a cue a CNN can exploit and that JPEG/blur partly erase.")
    audit["shortcut_note"] = ("Logistic regression on hand-crafted global statistics, trained on 30K train images. "
                              "Anything well above 50% is a cue a network could use instead of generative artefacts.")

    d = load_cifake()
    y, c = d["y_test"], d["c_test"]
    pr = calibrated(np.load(os.path.join(res, f"probs_{MAIN}.npy")), evals[MAIN]["temperature"])
    pb = calibrated(np.load(os.path.join(res, f"probs_{BASE}.npy")), evals[BASE]["temperature"])
    rng = np.random.default_rng(42)
    idx = []
    for lab in (0, 1):
        for k in range(10):
            pool = np.flatnonzero((y == lab) & (c == k))
            idx += rng.choice(pool, 12, replace=False).tolist()
    wr = np.flatnonzero((pr >= .5) != y)
    wb = np.flatnonzero((pb >= .5) != y)
    idx += rng.choice(wr, min(24, len(wr)), replace=False).tolist()
    idx += rng.choice(wb, min(24, len(wb)), replace=False).tolist()
    idx = list(dict.fromkeys(idx))
    feat_pool = [j for j, i in enumerate(idx) if y[i] == 1 and pr[i] > .97 and pb[i] > .8 and c[i] in (7, 8, 0)]
    samples = {"b64": base64.b64encode(d["x_test"][idx].tobytes()).decode(), "idx": [int(i) for i in idx],
               "y": y[idx].tolist(), "c": c[idx].tolist(),
               "p": {"resnet": pr[idx].round(4).tolist(), "baseline": pb[idx].round(4).tolist()},
               "featured": feat_pool[0] if feat_pool else 0}

    M, B = evals[MAIN], evals[BASE]
    method = build_method(M, B, evals, logs, audit)
    data = {
        "build": f"built {datetime.date.today().isoformat()} · weights float16 · TensorFlow.js 4.22",
        "jpeg_q": 75,
        "samples": samples,
        "evals": {k: r4(v) for k, v in evals.items()},
        "eval_order": order, "eval_labels": LABELS, "model_colors": COLORS,
        "main_eval": MAIN, "baseline_eval": BASE,
        "logs": r4(logs), "audit": r4(audit), "spectra": r4(spectra) if spectra else None,
        "web_models": {"resnet": {"file": "resnet50", "short": "ResNet-50", "long": f"Fine-tuned ResNet-50 · bilinear 32→{MAIN_SIZE}"},
                       "baseline": {"file": "baseline", "short": "Baseline CNN", "long": "Baseline CNN · native 32×32"},
                       "probe": {"file": "probe", "short": "Linear probe", "long": "ResNet-50 linear probe (frozen backbone) · bilinear 32→112"}},
        "method": method,
    }
    src = os.path.join(ROOT, "web", "src")
    html = open(os.path.join(src, "index.html")).read()
    js = lambda p: open(p).read().replace("</script", "<\\/script")  # noqa: E731
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__DATA__*/", payload).replace("/*__ENGINE__*/", js(os.path.join(ROOT, "web", "engine.js")))
    html = html.replace("/*__APP__*/", js(os.path.join(src, "app.js")))
    dist = os.path.join(ROOT, "web", "dist")
    os.makedirs(os.path.join(dist, "models"), exist_ok=True)
    open(os.path.join(dist, "index.html"), "w").write(html)
    for f in os.listdir(os.path.join(ROOT, "web", "models")):
        if f.startswith(("resnet50.", "baseline.", "probe.")) and not f.endswith(".ref.json"):
            shutil.copy(os.path.join(ROOT, "web", "models", f), os.path.join(dist, "models", f))
    print(f"index.html {len(html)/1e6:.2f} MB, {len(idx)} samples")


SEVERE = {"jpeg": lambda v: f"JPEG q{v}", "blur": lambda v: f"blur σ = {v} px", "noise": lambda v: f"noise σ = {v}",
          "rescale": lambda v: f"downscale to {v}×", "crop": lambda v: f"centre crop to {int(v * 100)}%"}


def ablation_notes(evals):
    out = []
    ft = evals.get(MAIN)
    if "resnet50_probe112" in evals and ft:
        pr = evals["resnet50_probe112"]["test"]["accuracy"]
        out.append(f"<p>The frozen-backbone linear probe reaches {pct(pr)}, against {pct(ft['test']['accuracy'])} with full fine-tuning. "
                   "Generic ImageNet object features carry only part of the signal; the backbone has to adapt to low-level generator artefacts.</p>")
    if "resnet50_cifarstem" in evals:
        cs = evals["resnet50_cifarstem"]["test"]["accuracy"]
        out.append(f"<p>The CIFAR-style stem (native 32×32, new 3×3 stride-1 stem, no max-pool) reaches {pct(cs)} after a quarter epoch. "
                   "It keeps full resolution but throws away the pretrained 7×7 stem and costs about 1.7× more compute per image than 112 px upsampling.</p>")
    if not out:
        out.append("<p>Linear-probe and CIFAR-stem ablations are still training and will appear here when they finish.</p>")
    return "".join(out)


def pct(v, d=2):
    return f"{v*100:.{d}f}%"


def build_method(M, B, evals, logs, audit):
    lm = logs.get(MAIN, {})
    mins = sum(L.get("minutes", 0) for L in logs.values())
    flow = [
        ["Input", "CIFAKE or upload", "Centre crop, area-average to 32×32, JPEG q75 (matches every training file)"],
        ["Preprocess", f"Upsample 32→{MAIN_SIZE}", "Bilinear, ImageNet normalisation; flips, crops, JPEG and blur augmentation"],
        ["Backbone", "ResNet-50 v1.5", "ImageNet-1k pretrained (the microsoft/resnet-50 weights), fine-tuned end to end"],
        ["Head", "2-class softmax", f"P(real), P(AI) with temperature scaling, T = {M['temperature']:.2f}"],
        ["Output", "Label + evidence", "Grad-CAM on layer3, occlusion, SmoothGrad, spectrum: all live in the browser"],
    ]
    probes = audit.get("shortcut_probe", [])
    best_probe = max(probes, key=lambda p: p["acc"]) if probes else None
    rob = M.get("robustness", {})
    jp = {r["level"]: r["accuracy"] for r in rob.get("jpeg", {}).get("rows", [])}
    bl = {r["level"]: r["accuracy"] for r in rob.get("blur", {}).get("rows", [])}
    cards = [
        {"title": "Headline result", "html":
            f"<p>The fine-tuned ResNet-50 reaches <b>{pct(M['test']['accuracy'])}</b> accuracy on the 20,000-image test set "
            f"(F1 {M['test']['f1']:.4f}, ROC-AUC {M['test']['roc_auc']:.4f}), against <b>92.98%</b> reported for the CNN in the CIFAKE paper "
            f"and <b>{pct(B['test']['accuracy'])}</b> for our own replication of it. Temperature scaling cuts expected calibration error "
            f"from {pct(M['calibration_raw']['ece'])} to {pct(M['calibration_ts']['ece'])}, so the confidence shown in the app is meaningful.</p>"},
        {"title": "Dataset", "html":
            "<p>CIFAKE (Bird &amp; Lotfi, IEEE Access 2024): 60,000 real CIFAR-10 photos and 60,000 Stable Diffusion v1.4 images "
            "mirroring the same 10 classes. Train 100K (50/50), test 20K (10K/10K). We hold out a stratified 10% of train "
            "(label × class) for early stopping and for fitting the temperature; the test set is touched only for final metrics.</p>"},
        {"title": "Training setup", "html":
            f"<ul><li>AdamW, lr 1e-4, weight decay 0.05, cosine schedule with 3% warm-up, batch 64, cross-entropy</li>"
            f"<li>bf16 autocast (CPU mixed precision), channels-last</li>"
            f"<li>Balanced augmentation for both classes: flips, ±2 px reflect-padded crops, JPEG q50–95 (p = 0.3), Gaussian blur σ 0.2–1.0 (p = 0.15)</li>"
            f"<li>Best checkpoint selected on validation loss; {lm.get('args', {}).get('epochs', 2)} epochs</li>"
            f"<li>Total CPU compute for every model on this page: about {mins:.0f} min on 2 vCPUs</li></ul>"},
        {"title": "Ablations", "html":
            "<ul>" + "".join(
                f"<li><b>{LABELS[k]['name']}</b>: {pct(evals[k]['test']['accuracy'])} accuracy, AUC {evals[k]['test']['roc_auc']:.4f}</li>"
                for k in ORDER if k in evals) +
            "</ul>" + ablation_notes(evals)},
        {"title": "Explainability", "html":
            f"<p>Grad-CAM is computed on <b>layer3</b>, giving a {MAIN_SIZE // 16}×{MAIN_SIZE // 16} map at {MAIN_SIZE} px input, finer than layer4's {MAIN_SIZE // 32}×{MAIN_SIZE // 32}. "
            "In the browser the network is rebuilt from BatchNorm-folded weights in TensorFlow.js and Grad-CAM uses true autodiff "
            "(<code>tf.grad</code>), verified against PyTorch to within float16 rounding. Occlusion (8×8 patches, stride 4) and SmoothGrad "
            "give two model-agnostic checks on the same decision.</p>"},
        {"title": "Shortcut audit", "html":
            "<p>Every file in both classes is a 32×32 RGB JPEG at quality 75 with no EXIF, so there is no container or metadata shortcut. "
            "Colour statistics do differ: AI images are darker, more saturated and bluer. "
            + (f"A logistic regression on 65 simple global features (colour moments, colour histograms, edge energy) already reaches "
               f"<b>{pct(best_probe['acc'], 1)}</b>. That is the bar a deep model has to clear by learning more than colour and sharpness.</p>"
               if best_probe else "</p>")},
        {"title": "Robustness", "html":
            f"<p>Recompression is the mildest corruption: accuracy is {pct(jp.get(75, 0), 1)} at JPEG q75 and {pct(jp.get(30, 0), 1)} at q30, "
            "helped by JPEG augmentation during training. At their strongest settings the damage ranks: "
            + ", ".join(f"{SEVERE[c](rob[c]['rows'][-1]['level'])} {pct(rob[c]['rows'][-1]['accuracy'], 1)}"
                        for c in sorted([c for c in rob if c not in ("n", "clean")], key=lambda c: rob[c]["rows"][-1]["accuracy"]))
            + ". Blur and noise wipe out the high-frequency texture the detector relies on (see the spectra on the Results page), and cropping "
            "then re-enlarging resamples every pixel. The Attack tab shows the model is not adversarially robust: a few intensity levels per pixel flip most decisions.</p>"},
        {"title": "Deviations from the proposal", "html":
            ("<ul><li><b>Compute.</b> The 224 px model was trained on an Apple Silicon laptop GPU (MPS); the baseline, ablations and "
             "a 112 px variant were trained CPU-only on 2 vCPUs with bf16, which is why the ablations use 112 px.</li>"
             if MAIN_SIZE == 224 else
             "<ul><li><b>Input size 112 instead of 224.</b> This build ran on a 2-core CPU with no GPU. At 224 px one epoch takes about "
             "2.5 h; at 112 px it takes about 31 min. The code supports 224 unchanged (<code>--size 224</code>).</li>") +
            "<li><b>Weights.</b> ImageNet weights are timm's <code>resnet50.a1_in1k</code>, the checkpoint <code>microsoft/resnet-50</code> was converted from "
            "(identical v1.5 architecture, 25.6M parameters).</li>"
            "<li><b>Deployment.</b> Besides the Gradio app for Hugging Face Spaces (in the repo), the detector runs fully client-side here, so no server is needed.</li>"
            "<li><b>Not yet done:</b> cross-generator SDXL test set and the ViT-B/16 / EfficientNet-B0 stretch goals.</li></ul>"},
        {"title": "Reproduce", "html":
            "<pre style='white-space:pre-wrap;font:12px/1.5 var(--f-mono);margin:0'>python scripts/prepare_data.py --kaggle-zip archive.zip\n"
            "bash scripts/run_cpu_pipeline.sh          # CPU, ~2.5 h\n"
            "python scripts/train.py --arch resnet50 --size 224 \\\n  --epochs 5 --amp --out weights/r50_224.pt   # GPU, proposal setting\n"
            "python scripts/export_web.py ...; python scripts/build_web.py\n"
            "cd app && python app.py                   # Gradio demo</pre>"},
        {"title": "Limitations", "html":
            "<p>The model only knows Stable Diffusion v1.4 at 32×32. Large modern photos lose almost all their detail when shrunk to 32×32, "
            "and newer generators (SDXL, Midjourney, DALL·E 3, Flux) leave different traces. Treat every verdict as a statistical estimate, "
            "never as proof.</p>"},
    ]
    return {"flow": flow, "cards": cards}


if __name__ == "__main__":
    main()
