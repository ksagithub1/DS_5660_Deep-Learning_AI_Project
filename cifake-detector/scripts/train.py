"""Train the baseline CNN or fine-tune ResNet-50 on CIFAKE.

Examples
--------
# Baseline CNN (paper replication), native 32x32
python scripts/train.py --arch baseline --epochs 20 --lr 1e-3 --out weights/baseline.pt

# Proposal setting on a GPU: full fine-tune, bilinear 32->224
python scripts/train.py --arch resnet50 --size 224 --epochs 5 --lr 1e-4 --amp --out weights/resnet50_224.pt

# Linear-probe ablation (frozen backbone)
python scripts/train.py --arch resnet50 --size 112 --freeze backbone --lr 1e-3 --out weights/resnet50_probe.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from detector.data import Augment, ArrayDataset, load_cifake, stratified_split, to_tensor  # noqa: E402
from detector.models import build_model  # noqa: E402
from detector.device import autocast, pick_device  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


@torch.no_grad()
def evaluate(model, x, y, bs=256, amp=False, dev=torch.device("cpu")):
    model.eval()
    losses, correct, n = 0.0, 0, 0
    for i in range(0, len(y), bs):
        xb = to_tensor(x[i:i + bs]).to(dev)
        yb = torch.from_numpy(y[i:i + bs]).long().to(dev)
        with autocast(dev, amp):
            logits = model(xb)
        logits = logits.float()
        losses += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return losses / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50", choices=["baseline", "resnet50"])
    ap.add_argument("--mode", default="upsample", choices=["upsample", "cifar_stem"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "weights", "resnet50_imagenet_tv.pt"))
    ap.add_argument("--freeze", default="none", help="none | backbone | layer2 | layer3 ...")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--subset", type=float, default=1.0, help="fraction of the 90K train split to use")
    ap.add_argument("--val-every", type=int, default=200, help="steps between quick-val checks")
    ap.add_argument("--patience", type=int, default=4, help="early stopping (quick-val checks)")
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (CPU) / mixed precision")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    print("device:", dev, flush=True)
    d = load_cifake()
    tr_idx, va_idx = stratified_split(d["y_train"], d["c_train"], 0.1, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    if args.subset < 1:
        tr_idx = rng.choice(tr_idx, int(len(tr_idx) * args.subset), replace=False)
    xtr, ytr = d["x_train"][tr_idx], d["y_train"][tr_idx]
    xva, yva = d["x_train"][va_idx], d["y_train"][va_idx]
    q = rng.choice(len(yva), 2000, replace=False)  # quick-val subset for curves
    print(f"train {len(ytr)}  val {len(yva)}  test {len(d['y_test'])}", flush=True)

    kw = {}
    if args.arch == "resnet50":
        sd = torch.load(args.pretrained, map_location="cpu") if args.pretrained and os.path.exists(args.pretrained) else None
        if sd is None:
            print("WARNING: no ImageNet weights found, training from scratch", flush=True)
        kw = dict(mode=args.mode, size=args.size, pretrained_state=sd)
    model = build_model(args.arch, **kw)
    if args.arch == "resnet50":
        model = model.to(memory_format=torch.channels_last)  # ~1.2x train / 2.3x eval on oneDNN CPUs
        if args.freeze == "backbone":
            model.freeze_backbone()
        elif args.freeze != "none":
            model.freeze_until(args.freeze)
    model = model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params)/1e6:.2f}M", flush=True)

    dl = torch.utils.data.DataLoader(ArrayDataset(xtr, ytr, Augment(seed=args.seed)), batch_size=args.bs,
                                     shuffle=True, num_workers=0, drop_last=True)
    if args.epochs * len(dl) < 1:
        raise SystemExit("not enough data for one step")
    total = int(args.epochs * len(dl))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    log = {"args": vars(args), "steps": [], "val": []}
    best, bad, step, t0 = float("inf"), 0, 0, time.time()
    run_loss, run_acc, done = 0.0, 0.0, False
    while not done:
        for xb, yb in dl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            model.train()
            if args.arch == "resnet50" and args.freeze == "backbone":
                model.eval()  # keep BN statistics frozen for a true linear probe
            with autocast(dev, args.amp):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()
            acc = (logits.argmax(1) == yb).float().mean().item()
            run_acc = 0.98 * run_acc + 0.02 * acc if step > 1 else acc
            if step % 20 == 0:
                el = time.time() - t0
                log["steps"].append({"step": step, "epoch": step / len(dl), "loss": run_loss, "acc": run_acc,
                                     "lr": sched.get_last_lr()[0], "t": el})
                print(f"step {step}/{total} ep {step/len(dl):.2f} loss {run_loss:.4f} acc {run_acc:.4f} "
                      f"{el/60:.1f}min ({step*args.bs/el:.1f} img/s)", flush=True)
            if step % args.val_every == 0 or step >= total:
                vl, va = evaluate(model, xva[q], yva[q], amp=args.amp, dev=dev)
                log["val"].append({"step": step, "epoch": step / len(dl), "loss": vl, "acc": va,
                                   "t": time.time() - t0})
                print(f"  quick-val loss {vl:.4f} acc {va:.4f}", flush=True)
                if vl < best:
                    best, bad = vl, 0
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.out)
                else:
                    bad += 1
                with open(args.out.replace(".pt", "_log.json"), "w") as f:
                    json.dump(log, f)
                if bad >= args.patience:
                    print("early stopping", flush=True)
                    done = True
            if step >= total or (time.time() - t0) / 60 > args.max_minutes:
                done = True
            if done:
                break

    model.load_state_dict(torch.load(args.out, weights_only=True))
    vl, va = evaluate(model, xva, yva, amp=args.amp, dev=dev)
    log["final_val"] = {"loss": vl, "acc": va, "minutes": (time.time() - t0) / 60, "steps": step}
    print(f"FINAL full-val (10% stratified holdout) loss {vl:.4f} acc {va:.4f}", flush=True)
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main()
