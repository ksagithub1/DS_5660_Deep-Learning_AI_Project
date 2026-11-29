"""Export trained models for in-browser inference with TensorFlow.js.

BatchNorm is folded into the preceding conv, conv weights are stored HWIO
(TF layout), and all tensors are packed into float16 shards (<= 12 MB each)
plus a JSON manifest. The browser rebuilds the exact forward pass with tf.*
ops and uses tf.grad for Grad-CAM, so the explanation is computed with true
autodiff in the page.

Also writes reference outputs for a few test images so the browser port can be
verified against PyTorch (scripts/verify_web.js).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from detector.data import load_cifake, to_tensor  # noqa: E402
from detector.models import build_model, gradcam  # noqa: E402

SHARD = 12 * 1024 * 1024


def fold(conv, bn):
    w = conv.weight.detach().double()
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.double)
    if bn is not None:
        s = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        w = w * s[:, None, None, None]
        b = (b - bn.running_mean.double()) * s + bn.bias.double()
    return w.permute(2, 3, 1, 0).float().contiguous(), b.float()  # OIHW -> HWIO


def resnet_tensors(model):
    n = model.net
    T = {}
    T["conv1.w"], T["conv1.b"] = fold(n.conv1, n.bn1)
    for li in range(1, 5):
        layer = getattr(n, f"layer{li}")
        for bi, blk in enumerate(layer):
            p = f"layer{li}.{bi}"
            for ci in (1, 2, 3):
                T[f"{p}.conv{ci}.w"], T[f"{p}.conv{ci}.b"] = fold(getattr(blk, f"conv{ci}"), getattr(blk, f"bn{ci}"))
            if blk.downsample is not None:
                T[f"{p}.down.w"], T[f"{p}.down.b"] = fold(blk.downsample[0], blk.downsample[1])
    T["fc.w"] = n.fc.weight.detach().t().contiguous()  # (2048, 2)
    T["fc.b"] = n.fc.bias.detach()
    arch = {"type": "resnet50", "mode": model.mode, "size": model.size,
            "blocks": [[len(getattr(n, f"layer{i}")) for i in range(1, 5)]],
            "strides": [1, 2, 2, 2]}
    return T, arch


def baseline_tensors(model):
    T = {}
    T["conv1.w"], T["conv1.b"] = fold(model.conv1, None)
    T["conv2.w"], T["conv2.b"] = fold(model.conv2, None)
    # torch flattens (C,H,W); TF tensors are (H,W,C) -> permute fc1 input dims
    w = model.fc1.weight.detach().view(-1, 32, 6, 6).permute(2, 3, 1, 0).reshape(6 * 6 * 32, -1)
    T["fc1.w"], T["fc1.b"] = w.contiguous(), model.fc1.bias.detach()
    T["fc2.w"], T["fc2.b"] = model.fc2.weight.detach().t().contiguous(), model.fc2.bias.detach()
    return T, {"type": "baseline"}


def write(T, arch, out_dir, name, extra):
    os.makedirs(out_dir, exist_ok=True)
    entries, blobs, offset = [], [], 0
    for k, v in T.items():
        a = v.detach().cpu().numpy().astype(np.float16)
        entries.append({"name": k, "shape": list(a.shape), "offset": offset, "n": int(a.size)})
        blobs.append(a.tobytes())
        offset += a.nbytes
    data = b"".join(blobs)
    shards = []
    for i in range(0, len(data), SHARD):
        fn = f"{name}.w{len(shards)}.wasm"  # raw float16 bytes; .wasm is just a served binary type for static hosts
        with open(os.path.join(out_dir, fn), "wb") as f:
            f.write(data[i:i + SHARD])
        shards.append(fn)
    man = {"name": name, "arch": arch, "dtype": "float16", "bytes": len(data), "shards": shards,
           "tensors": entries, **extra}
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(man, f)
    print(f"{name}: {len(T)} tensors, {len(data)/1e6:.1f} MB in {len(shards)} shard(s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--mode", default="upsample")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--name", required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "web", "models"))
    args = ap.parse_args()
    kw = dict(mode=args.mode, size=args.size) if args.arch == "resnet50" else {}
    model = build_model(args.arch, **kw)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()
    T, arch = resnet_tensors(model) if args.arch == "resnet50" else baseline_tensors(model)

    # fp16 round-trip accuracy check on 4000 test images
    d = load_cifake()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d["y_test"]), min(4000, len(d["y_test"])), replace=False)
    x, y = to_tensor(d["x_test"][idx]), d["y_test"][idx]
    with torch.no_grad():
        p32 = torch.cat([model(x[i:i + 200]) for i in range(0, len(idx), 200)]).softmax(1)[:, 1].numpy()
        m16 = build_model(args.arch, **kw)
        sd = {k: (v.half().float() if v.dtype == torch.float32 else v) for k, v in model.state_dict().items()}
        m16.load_state_dict(sd)
        m16.eval()
        p16 = torch.cat([m16(x[i:i + 200]) for i in range(0, len(idx), 200)]).softmax(1)[:, 1].numpy()
    acc32, acc16 = ((p32 > .5) == y).mean(), ((p16 > .5) == y).mean()
    print(f"fp32 acc {acc32:.4f}  fp16-weights acc {acc16:.4f}  max |dp| {np.abs(p32-p16).max():.4f}")

    # reference outputs for the JS port
    ref_idx = idx[:8]
    xr = to_tensor(d["x_test"][ref_idx])
    probs, cam, _ = gradcam(model, xr, target=None)
    refs = {"images": d["x_test"][ref_idx].tolist(), "labels": d["y_test"][ref_idx].tolist(),
            "probs": probs.numpy().tolist(), "cam": cam.numpy().round(4).tolist()}
    write(T, arch, args.out, args.name, {"temperature": args.temperature,
                                          "fp16_check": {"acc_fp32": acc32, "acc_fp16": acc16}})
    with open(os.path.join(args.out, f"{args.name}.ref.json"), "w") as f:
        json.dump(refs, f)


if __name__ == "__main__":
    main()
