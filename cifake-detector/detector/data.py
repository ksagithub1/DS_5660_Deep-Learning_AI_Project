"""CIFAKE data loading, augmentation and corruption utilities.

Data is cached as uint8 numpy arrays in data/cifake.npz:
    x_train (100000, 32, 32, 3), y_train (100000,)  -- 0 = REAL, 1 = FAKE
    x_test  (20000, 32, 32, 3),  y_test  (20000,)
    c_train / c_test  -- CIFAR-10 object class (0-9) when available, else -1
"""
from __future__ import annotations

import io
import os

import numpy as np
import torch
from PIL import Image, ImageFilter

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "cifake.npz")


def load_cifake(path: str = DATA_PATH):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def stratified_split(y: np.ndarray, c: np.ndarray, frac: float = 0.1, seed: int = 0):
    """Stratified (label x object-class) holdout, as in the proposal (10% val)."""
    rng = np.random.default_rng(seed)
    strata = y * 100 + (c + 1)
    val = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        rng.shuffle(idx)
        val.append(idx[: int(round(len(idx) * frac))])
    val = np.sort(np.concatenate(val))
    mask = np.ones(len(y), bool)
    mask[val] = False
    return np.flatnonzero(mask), val


# ---------------------------------------------------------------- corruptions
def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(buf).convert("RGB"))


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(sigma)))


def rescale(img: np.ndarray, factor: float) -> np.ndarray:
    """Down-scale by `factor` then back up to 32x32 (resolution loss)."""
    if factor >= 1:
        return img
    s = max(4, int(round(32 * factor)))
    small = Image.fromarray(img).resize((s, s), Image.BICUBIC)
    return np.asarray(small.resize((32, 32), Image.BICUBIC))


def noise(img: np.ndarray, std: float, rng=np.random) -> np.ndarray:
    if std <= 0:
        return img
    out = img.astype(np.float32) + rng.normal(0, std, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_resize(img: np.ndarray, keep: float) -> np.ndarray:
    """Centre-crop `keep` fraction of the side and resize back to 32."""
    if keep >= 1:
        return img
    s = max(8, int(round(32 * keep)))
    o = (32 - s) // 2
    return np.asarray(Image.fromarray(img[o:o + s, o:o + s]).resize((32, 32), Image.BICUBIC))


CORRUPTIONS = {
    "jpeg":   {"fn": jpeg,        "levels": [95, 85, 75, 60, 45, 30, 15],      "label": "JPEG quality"},
    "blur":   {"fn": blur,        "levels": [0.3, 0.5, 0.75, 1.0, 1.5, 2.0],   "label": "Gaussian blur sigma (px)"},
    "rescale": {"fn": rescale,    "levels": [0.875, 0.75, 0.625, 0.5, 0.375], "label": "Down/up-scale factor"},
    "noise":  {"fn": noise,       "levels": [2, 4, 8, 12, 16, 24],             "label": "Gaussian noise std (0-255)"},
    "crop":   {"fn": crop_resize, "levels": [0.9, 0.8, 0.7, 0.6, 0.5],         "label": "Centre-crop fraction"},
}


# --------------------------------------------------------------- augmentation
class Augment:
    """Balanced augmentation (identical for both classes): flips, padded random
    crops, JPEG re-compression and Gaussian blur."""

    def __init__(self, p_jpeg=0.3, p_blur=0.15, seed=None):
        self.p_jpeg, self.p_blur = p_jpeg, p_blur
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        r = self.rng
        if r.random() < 0.5:
            img = img[:, ::-1]
        pad = np.pad(img, ((2, 2), (2, 2), (0, 0)), mode="reflect")
        i, j = r.integers(0, 5, 2)
        img = pad[i:i + 32, j:j + 32]
        img = np.ascontiguousarray(img)
        if r.random() < self.p_jpeg:
            img = jpeg(img, int(r.integers(50, 96)))
        if r.random() < self.p_blur:
            img = blur(img, float(r.uniform(0.2, 1.0)))
        return img


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, x, y, augment: Augment | None = None):
        self.x, self.y, self.augment = x, y, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.augment is not None:
            img = self.augment(img)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return t, int(self.y[i])


def to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0


def preprocess_upload(pil: Image.Image) -> np.ndarray:
    """Arbitrary upload -> 32x32 RGB uint8, matching the in-browser pipeline:
    centre square crop, then area-average (box) downscale."""
    pil = pil.convert("RGB")
    w, h = pil.size
    s = min(w, h)
    pil = pil.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(pil.resize((32, 32), Image.BOX))
