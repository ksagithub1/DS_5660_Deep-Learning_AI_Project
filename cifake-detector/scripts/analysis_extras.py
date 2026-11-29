"""Shortcut probes + frequency analysis.

1. Shortcut probes: how well can a *trivial* classifier separate REAL from FAKE
   using only global statistics (colour moments, colour histograms, edge energy)?
   High accuracy here means a deep model could score well by learning these
   cues instead of generative artefacts.
2. Mean log-magnitude spectra of real vs fake test images (fft-shifted),
   and their difference - a classic synthetic-image forensic signal.
Results are merged into results/audit.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from detector.data import load_cifake  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def feats_moments(x):
    x = x.astype(np.float32)
    return np.concatenate([x.mean((1, 2)), x.std((1, 2)), (x.max(-1) - x.min(-1)).mean((1, 2))[:, None]], 1)


def feats_hist(x, bins=16):
    out = []
    for c in range(3):
        h = np.stack([np.histogram(im[..., c], bins=bins, range=(0, 256))[0] for im in x]) / 1024.0
        out.append(h)
    return np.concatenate(out, 1)


def feats_hf(x):
    g = x.astype(np.float32).mean(-1)
    dx, dy = np.abs(np.diff(g, axis=2)), np.abs(np.diff(g, axis=1))
    lap = np.abs(4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:])
    return np.stack([dx.mean((1, 2)), dy.mean((1, 2)), lap.mean((1, 2)), lap.std((1, 2)),
                     np.percentile(lap.reshape(len(x), -1), 90, axis=1)], 1)


def spectra(x):
    g = x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    g = g - g.mean((1, 2), keepdims=True)
    f = np.fft.fftshift(np.abs(np.fft.fft2(g)), axes=(1, 2))
    return np.log1p(f).mean(0)


def main():
    d = load_cifake()
    rng = np.random.default_rng(0)
    tr = rng.choice(len(d["y_train"]), 30000, replace=False)
    xtr, ytr, xte, yte = d["x_train"][tr], d["y_train"][tr], d["x_test"], d["y_test"]
    probes = []
    for name, fn in [("Colour moments (7 numbers)", feats_moments), ("Colour histograms (48 bins)", feats_hist),
                     ("Edge / high-frequency energy (5 numbers)", feats_hf)]:
        ftr, fte = fn(xtr), fn(xte)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(ftr, ytr)
        acc = float((clf.predict(fte) == yte).mean())
        probes.append({"name": name, "acc": acc})
        print(name, acc, flush=True)
    ftr = np.concatenate([feats_moments(xtr), feats_hist(xtr), feats_hf(xtr)], 1)
    fte = np.concatenate([feats_moments(xte), feats_hist(xte), feats_hf(xte)], 1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(ftr, ytr)
    probes.append({"name": "All of the above combined", "acc": float((clf.predict(fte) == yte).mean())})
    xp = xtr.reshape(len(xtr), -1).astype(np.float32) / 255
    clf = LogisticRegression(max_iter=300, C=0.01).fit(xp, ytr)
    probes.append({"name": "Raw pixels, linear (3,072 inputs)",
                   "acc": float((clf.predict(xte.reshape(len(xte), -1).astype(np.float32) / 255) == yte).mean())})
    print(probes, flush=True)

    sr, sf = spectra(xte[yte == 0]), spectra(xte[yte == 1])
    lo, hi = min(sr.min(), sf.min()), max(sr.max(), sf.max())
    diff = sf - sr
    m = np.abs(diff).max()
    hf_mask = np.hypot(*np.meshgrid(np.arange(32) - 16, np.arange(32) - 16)) > 8
    ratio = float((sf[hf_mask].mean() - sr[hf_mask].mean()))
    spec = {"real": ((sr - lo) / (hi - lo)).round(4).ravel().tolist(),
            "fake": ((sf - lo) / (hi - lo)).round(4).ravel().tolist(),
            "diff": (diff / m).round(4).ravel().tolist(),
            "hf_logdiff": ratio}
    path = os.path.join(ROOT, "results", "audit.json")
    audit = json.load(open(path)) if os.path.exists(path) else {}
    audit["shortcut_probe"] = probes
    audit["spectra"] = spec
    json.dump(audit, open(path, "w"), indent=1)
    print("high-frequency log-magnitude difference (fake - real):", ratio)


if __name__ == "__main__":
    main()
