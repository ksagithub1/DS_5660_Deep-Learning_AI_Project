"""Full evaluation protocol from the proposal.

For every trained model:
  * accuracy, precision / recall / F1 (positive = AI-generated), ROC-AUC
  * confusion matrix + per-object-class breakdown (10 CIFAR classes)
  * ROC curve, score histograms
  * calibration: ECE / reliability diagram before & after temperature scaling
    (temperature fitted on the 10% stratified validation holdout)
  * robustness: JPEG, blur, rescale, noise, crop at several severities

Writes results/eval_<name>.json and the raw test probabilities.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from detector.data import CORRUPTIONS, CIFAR_CLASSES, load_cifake, stratified_split, to_tensor  # noqa: E402
from detector.models import build_model  # noqa: E402
from detector.device import autocast, pick_device, sync  # noqa: E402

DEV = torch.device("cpu")

ROOT = os.path.join(os.path.dirname(__file__), "..")


@torch.no_grad()
def logits_of(model, x, bs=250, amp=False):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with autocast(DEV, amp):
            out.append(model(to_tensor(x[i:i + bs]).to(DEV)).float().cpu())
    return torch.cat(out)


def fit_temperature(logits: torch.Tensor, y: np.ndarray) -> float:
    t = torch.zeros(1, requires_grad=True)  # log-temperature
    yt = torch.from_numpy(y).long()
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp())


def calibration(probs_fake: np.ndarray, y: np.ndarray, n_bins=15):
    """ECE over the confidence of the predicted class (standard definition)."""
    pred = (probs_fake >= 0.5).astype(int)
    conf = np.where(pred == 1, probs_fake, 1 - probs_fake)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            bins.append({"lo": lo, "hi": hi, "n": 0, "acc": None, "conf": None})
            continue
        acc, cf = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - cf)
        bins.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "acc": float(acc), "conf": float(cf)})
    nll = -np.mean(np.log(np.clip(np.where(y == 1, probs_fake, 1 - probs_fake), 1e-12, 1)))
    brier = np.mean((probs_fake - y) ** 2)
    return {"ece": float(ece), "nll": float(nll), "brier": float(brier), "bins": bins}


def metrics(probs_fake, y, thr=0.5):
    pred = (probs_fake >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probs_fake)) if len(np.unique(y)) > 1 else None,
        "confusion": cm.tolist(),  # rows = true [real, fake], cols = pred
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--mode", default="upsample")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--robust-n", type=int, default=4000, help="balanced test subset size for corruptions")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--skip-robust", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    global DEV
    DEV = pick_device(args.device)
    torch.set_num_threads(os.cpu_count())

    d = load_cifake()
    _, va_idx = stratified_split(d["y_train"], d["c_train"], 0.1, seed=0)
    kw = dict(mode=args.mode, size=args.size) if args.arch == "resnet50" else {}
    model = build_model(args.arch, **kw)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model = model.to(DEV)
    if args.arch == "resnet50":
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    t0 = time.time()

    xte, yte, cte = d["x_test"], d["y_test"], d["c_test"]
    lt = logits_of(model, xte, amp=args.amp)
    sync(DEV)
    secs_per_img = (time.time() - t0) / len(yte)
    lv = logits_of(model, d["x_train"][va_idx], amp=args.amp)
    T = fit_temperature(lv, d["y_train"][va_idx])
    p_raw = lt.softmax(1)[:, 1].numpy()
    p_cal = (lt / T).softmax(1)[:, 1].numpy()

    res = {"name": args.name, "arch": args.arch, "mode": args.mode, "size": args.size,
           "n_test": int(len(yte)), "cpu_ms_per_img": 1000 * secs_per_img, "device": str(DEV),
           "params": int(sum(p.numel() for p in model.parameters())),
           "test": metrics(p_raw, yte), "temperature": T,
           "calibration_raw": calibration(p_raw, yte), "calibration_ts": calibration(p_cal, yte)}

    fpr, tpr, thr = roc_curve(yte, p_raw)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
    res["roc"] = {"fpr": fpr[keep].round(5).tolist(), "tpr": tpr[keep].round(5).tolist()}
    res["hist"] = {
        "edges": np.linspace(0, 1, 41).tolist(),
        "real": np.histogram(p_raw[yte == 0], bins=40, range=(0, 1))[0].tolist(),
        "fake": np.histogram(p_raw[yte == 1], bins=40, range=(0, 1))[0].tolist(),
    }
    per = []
    if (cte >= 0).any():
        for k, cname in enumerate(CIFAR_CLASSES):
            pr = (p_raw >= 0.5).astype(int)
            mr, mf = (cte == k) & (yte == 0), (cte == k) & (yte == 1)
            per.append({"class": cname, "n_real": int(mr.sum()), "n_fake": int(mf.sum()),
                        "acc_real": float((pr[mr] == 0).mean()) if mr.any() else None,
                        "acc_fake": float((pr[mf] == 1).mean()) if mf.any() else None,
                        "acc": float((pr[mr | mf] == yte[mr | mf]).mean()) if (mr | mf).any() else None})
    res["per_class"] = per
    print(json.dumps({k: res[k] for k in ["name", "test", "temperature"]}, indent=1), flush=True)
    print("ECE raw %.4f  ->  TS %.4f" % (res["calibration_raw"]["ece"], res["calibration_ts"]["ece"]), flush=True)

    if not args.skip_robust:
        rng = np.random.default_rng(1)
        idx = np.concatenate([rng.choice(np.flatnonzero(yte == c), args.robust_n // 2, replace=False) for c in (0, 1)])
        xs, ys = xte[idx], yte[idx]
        base = metrics(p_raw[idx], ys)
        rob = {"n": int(len(idx)), "clean": {"accuracy": base["accuracy"], "roc_auc": base["roc_auc"]}}
        for cname, spec in CORRUPTIONS.items():
            rows = []
            for lvl in spec["levels"]:
                nrng = np.random.default_rng(2)
                if cname == "noise":
                    xc = np.stack([spec["fn"](im, lvl, nrng) for im in xs])
                else:
                    xc = np.stack([spec["fn"](im, lvl) for im in xs])
                pc = logits_of(model, xc, amp=args.amp).softmax(1)[:, 1].numpy()
                m = metrics(pc, ys)
                rows.append({"level": lvl, "accuracy": m["accuracy"], "roc_auc": m["roc_auc"],
                             "recall_fake": m["recall"],
                             "tnr_real": m["confusion"][0][0] / max(1, sum(m["confusion"][0])),
                             "mean_p_fake_real": float(pc[ys == 0].mean()),
                             "mean_p_fake_fake": float(pc[ys == 1].mean())})
                print(f"  {cname:8s} {lvl:>6}: acc {m['accuracy']:.4f} auc {m['roc_auc']:.4f}", flush=True)
            rob[cname] = {"label": spec["label"], "rows": rows}
        res["robustness"] = rob

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"eval_{args.name}.json"), "w") as f:
        json.dump(res, f)
    np.save(os.path.join(ROOT, "results", f"probs_{args.name}.npy"), p_raw.astype(np.float32))
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
