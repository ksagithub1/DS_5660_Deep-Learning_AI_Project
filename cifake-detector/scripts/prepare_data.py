"""Download / ingest CIFAKE and the ImageNet ResNet-50 weights, then run the
pre-training shortcut audit.

Sources (any one works):
  --kaggle-zip path/to/archive.zip   (Kaggle: birdy654/cifake-real-and-ai-generated-synthetic-images)
  --hf-dataset <repo>                (a Hugging Face mirror with parquet shards)

Outputs:
  data/cifake.npz                    uint8 arrays + labels (0 = REAL, 1 = FAKE) + CIFAR class ids
  results/audit.json                 file-format / JPEG / colour-statistics audit
  weights/resnet50_imagenet_tv.pt    microsoft/resnet-50 converted to torchvision key names
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAME_RE = re.compile(r"^(\d+)(?: \((\d+)\))?\.(jpe?g|png)$", re.I)


def class_from_name(fname: str) -> int:
    """Kaggle CIFAKE files are named 'N.jpg' (class 0) or 'N (k).jpg' (class k-1)."""
    m = NAME_RE.match(os.path.basename(fname))
    if not m:
        return -1
    return int(m.group(2)) - 1 if m.group(2) else 0


def jpeg_quality(im: Image.Image) -> int | None:
    """Estimate libjpeg quality from the luminance quantisation table."""
    q = getattr(im, "quantization", None)
    if not q:
        return None
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
    t = np.array(sorted(q[0]) if False else q[0], float)
    best, bq = 1e9, None
    for quality in range(1, 101):
        s = 5000 / quality if quality < 50 else 200 - 2 * quality
        tab = np.clip(np.floor((std * s + 50) / 100), 1, 255)
        err = np.abs(np.sort(tab) - np.sort(t)).sum()
        if err < best:
            best, bq = err, quality
    return bq


def ingest_zip(path):
    xs = {"train": [], "test": []}
    ys = {"train": [], "test": []}
    cs = {"train": [], "test": []}
    audit = {"formats": Counter(), "modes": Counter(), "sizes": Counter(), "quality": {}, "bytes": {}, "exif": Counter()}
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        for i, n in enumerate(sorted(names)):
            parts = n.replace("\\", "/").lower().split("/")
            split = "train" if "train" in parts else "test" if "test" in parts else None
            lab = 0 if "real" in parts else 1 if "fake" in parts else None
            if split is None or lab is None:
                continue
            raw = z.read(n)
            im = Image.open(io.BytesIO(raw))
            key = f"{split}/{'REAL' if lab == 0 else 'FAKE'}"
            audit["formats"][f"{key}:{im.format}"] += 1
            audit["modes"][f"{key}:{im.mode}"] += 1
            audit["sizes"][f"{key}:{im.size}"] += 1
            audit["exif"][f"{key}:{'exif' if im.info.get('exif') else 'none'}"] += 1
            audit["quality"].setdefault(key, Counter())[str(jpeg_quality(im))] += 1
            audit["bytes"].setdefault(key, []).append(len(raw))
            xs[split].append(np.asarray(im.convert("RGB").resize((32, 32)) if im.size != (32, 32) else im.convert("RGB")))
            ys[split].append(lab)
            cs[split].append(class_from_name(n))
            if i % 20000 == 0:
                print(i, n, flush=True)
    return xs, ys, cs, audit


def ingest_hf(repo):
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    local = snapshot_download(repo, repo_type="dataset", allow_patterns=["*.parquet", "*.json", "*.md"])
    xs = {"train": [], "test": []}
    ys = {"train": [], "test": []}
    cs = {"train": [], "test": []}
    audit = {"formats": Counter(), "modes": Counter(), "sizes": Counter(), "quality": {}, "bytes": {}, "exif": Counter()}
    files = []
    for dp, _, fs in os.walk(local):
        files += [os.path.join(dp, f) for f in fs if f.endswith(".parquet")]
    label_names = None
    for f in sorted(files):
        split = "train" if "train" in os.path.basename(f) or "/train" in f else "test"
        t = pq.read_table(f)
        meta = t.schema.metadata or {}
        if label_names is None and b"huggingface" in meta:
            info = json.loads(meta[b"huggingface"])
            feat = info.get("info", {}).get("features", {}).get("label", {})
            label_names = feat.get("names")
            print("label names:", label_names, flush=True)
        cols = t.column_names
        imgcol = [c for c in cols if "image" in c.lower()][0]
        labcol = [c for c in cols if "label" in c.lower()][0]
        for rec, lab in zip(t.column(imgcol).to_pylist(), t.column(labcol).to_pylist()):
            raw, path = rec["bytes"], rec.get("path") or ""
            if label_names:
                lab = 1 if "fake" in label_names[lab].lower() else 0
            im = Image.open(io.BytesIO(raw))
            key = f"{split}/{'REAL' if lab == 0 else 'FAKE'}"
            audit["formats"][f"{key}:{im.format}"] += 1
            audit["modes"][f"{key}:{im.mode}"] += 1
            audit["sizes"][f"{key}:{im.size}"] += 1
            audit["exif"][f"{key}:{'exif' if im.info.get('exif') else 'none'}"] += 1
            audit["quality"].setdefault(key, Counter())[str(jpeg_quality(im))] += 1
            audit["bytes"].setdefault(key, []).append(len(raw))
            xs[split].append(np.asarray(im.convert("RGB")))
            ys[split].append(lab)
            cs[split].append(class_from_name(path) if path else -1)
        print(f, len(ys[split]), flush=True)
    return xs, ys, cs, audit


def convert_resnet(src_dir, out):
    """microsoft/resnet-50 (transformers) -> torchvision resnet50 state dict."""
    import torch
    from safetensors.torch import load_file
    p = os.path.join(src_dir, "model.safetensors")
    sd = load_file(p) if os.path.exists(p) else torch.load(os.path.join(src_dir, "pytorch_model.bin"), map_location="cpu")
    out_sd = {}
    for k, v in sd.items():
        k2 = k.replace("resnet.", "", 1)
        if k2.startswith("embedder.embedder.convolution"):
            nk = "conv1.weight"
        elif k2.startswith("embedder.embedder.normalization"):
            nk = "bn1." + k2.split(".")[-1]
        elif k2.startswith("encoder.stages"):
            m = re.match(r"encoder\.stages\.(\d+)\.layers\.(\d+)\.(.*)", k2)
            s, l, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            pre = f"layer{s + 1}.{l}."
            if rest.startswith("shortcut.convolution"):
                nk = pre + "downsample.0.weight"
            elif rest.startswith("shortcut.normalization"):
                nk = pre + "downsample.1." + rest.split(".")[-1]
            else:
                m2 = re.match(r"layer\.(\d)\.(convolution|normalization)\.(.*)", rest)
                i, kind, param = int(m2.group(1)) + 1, m2.group(2), m2.group(3)
                nk = pre + (f"conv{i}.weight" if kind == "convolution" else f"bn{i}.{param}")
        elif k2.startswith("classifier.1"):
            nk = "fc." + k2.split(".")[-1]
        else:
            continue
        out_sd[nk] = v
    import torchvision
    ref = torchvision.models.resnet50(weights=None).state_dict()
    missing = [k for k in ref if k not in out_sd and not k.endswith("num_batches_tracked")]
    assert not missing, missing[:10]
    for k in out_sd:
        assert out_sd[k].shape == ref[k].shape, (k, out_sd[k].shape, ref[k].shape)
    torch.save(out_sd, out)
    print("converted", len(out_sd), "tensors ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle-zip")
    ap.add_argument("--hf-dataset", default="dragonintelligence/CIFAKE-image-dataset")
    ap.add_argument("--resnet-dir", help="local dir with microsoft/resnet-50 files (else downloaded)")
    ap.add_argument("--timm-pth", help="timm resnet50 checkpoint (github release resnet50_a1_0-14fe96d1.pth)")
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)

    if not args.skip_data:
        xs, ys, cs, audit = ingest_zip(args.kaggle_zip) if args.kaggle_zip else ingest_hf(args.hf_dataset)
        arr = {}
        for s in ("train", "test"):
            arr[f"x_{s}"] = np.stack(xs[s]).astype(np.uint8)
            arr[f"y_{s}"] = np.array(ys[s], np.int64)
            arr[f"c_{s}"] = np.array(cs[s], np.int64)
        np.savez(os.path.join(ROOT, "data", "cifake.npz"), **arr)
        # colour statistics per class (shortcut diagnostics)
        stats = {}
        for s in ("train",):
            x, y = arr[f"x_{s}"].astype(np.float64), arr[f"y_{s}"]
            for lab, nm in ((0, "REAL"), (1, "FAKE")):
                xl = x[y == lab]
                stats[nm] = {"mean_rgb": xl.mean((0, 1, 2)).round(2).tolist(),
                             "std_rgb": xl.std((0, 1, 2)).round(2).tolist(),
                             "saturation": float((xl.max(-1) - xl.min(-1)).mean()),
                             "hf_energy": float(np.abs(np.diff(xl, axis=2)).mean())}
        out = {"formats": dict(audit["formats"]), "modes": dict(audit["modes"]), "sizes": dict(audit["sizes"]),
               "exif": dict(audit["exif"]),
               "jpeg_quality": {k: dict(v) for k, v in audit["quality"].items()},
               "file_bytes": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in audit["bytes"].items()},
               "color_stats": stats,
               "counts": {s: {"real": int((arr[f'y_{s}'] == 0).sum()), "fake": int((arr[f'y_{s}'] == 1).sum())}
                          for s in ("train", "test")},
               "class_ids_available": bool((arr["c_test"] >= 0).all())}
        json.dump(out, open(os.path.join(ROOT, "results", "audit.json"), "w"), indent=1)
        print(json.dumps(out, indent=1)[:3000])

    if args.timm_pth:
        # timm resnet50.a1_in1k (the checkpoint microsoft/resnet-50 was converted from)
        import torch
        import torchvision
        sd = torch.load(args.timm_pth, map_location="cpu", weights_only=True)
        m = torchvision.models.resnet50(weights=None)
        m.load_state_dict(sd.get("state_dict", sd), strict=True)
        torch.save(m.state_dict(), os.path.join(ROOT, "weights", "resnet50_imagenet_tv.pt"))
        return
    if os.path.exists(os.path.join(ROOT, "weights", "resnet50_imagenet_tv.pt")) and args.resnet_dir is None:
        print("ImageNet weights already present")
        return
    rd = args.resnet_dir
    if rd is None:
        from huggingface_hub import snapshot_download
        rd = snapshot_download("microsoft/resnet-50", allow_patterns=["*.json", "model.safetensors"])
    convert_resnet(rd, os.path.join(ROOT, "weights", "resnet50_imagenet_tv.pt"))


if __name__ == "__main__":
    main()
