"""Model definitions for the CIFAKE AI-generated image detector.

Class convention (used everywhere in this repo):
    index 0 = REAL   (CIFAR-10 photo)
    index 1 = FAKE   (Stable Diffusion v1.4)
Positive class for precision / recall / F1 / ROC-AUC = FAKE (index 1).

All models take a float tensor in [0, 1] of shape (B, 3, 32, 32) and do their own
resizing + normalization internally, so the exact same preprocessing runs in
training, evaluation, the Gradio app and the in-browser ONNX models.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["Real", "AI-generated"]


class BaselineCNN(nn.Module):
    """Replication of the best topology in Bird & Lotfi (2024), CIFAKE paper:
    two 3x3 conv layers with 32 filters (each followed by 2x2 max-pooling),
    one fully connected layer with 64 units, and a 2-way output.
    Trained from scratch on native 32x32 inputs.
    """

    def __init__(self, n_filters: int = 32, n_dense: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, n_filters, 3)          # 32 -> 30
        self.conv2 = nn.Conv2d(n_filters, n_filters, 3)  # 15 -> 13
        self.fc1 = nn.Linear(n_filters * 6 * 6, n_dense)
        self.fc2 = nn.Linear(n_dense, 2)
        self.drop = nn.Dropout(0.3)

    def features(self, x):
        x = x * 2 - 1                                # inputs in [0,1] -> [-1,1]
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 15x15
        a = F.relu(self.conv2(x))                    # 13x13  <- Grad-CAM target
        return a

    def head(self, a):
        x = F.max_pool2d(a, 2).flatten(1)            # 6x6
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)

    def forward(self, x):
        return self.head(self.features(x))


class ResNet50Detector(nn.Module):
    """microsoft/resnet-50 (ResNet v1.5, ImageNet-1k) with a 2-class head.

    mode="upsample": bilinear 32 -> `size` upsampling, standard ImageNet stem
                      (the proposal's main configuration; size=224 in the
                      proposal, smaller sizes used for CPU-only training).
    mode="cifar_stem": native 32x32 input, 3x3 stride-1 stem, no max-pool
                      (the proposal's "CIFAR-style stem" ablation).
    """

    def __init__(self, mode: str = "upsample", size: int = 224, pretrained_state: dict | None = None):
        super().__init__()
        self.mode, self.size = mode, size
        net = torchvision.models.resnet50(weights=None)
        if pretrained_state is not None:
            missing, unexpected = net.load_state_dict(pretrained_state, strict=False)
            assert not unexpected, unexpected
        if mode == "cifar_stem":
            net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
            net.maxpool = nn.Identity()
        net.fc = nn.Linear(2048, 2)
        nn.init.normal_(net.fc.weight, std=0.01)
        nn.init.zeros_(net.fc.bias)
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def preprocess(self, x):
        if self.mode == "upsample" and self.size != x.shape[-1]:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def features(self, x):
        """Returns layer3 activations (Grad-CAM target layer)."""
        n = self.net
        x = self.preprocess(x).contiguous(memory_format=torch.channels_last)
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer1(x)
        x = n.layer2(x)
        return n.layer3(x)

    def head(self, a):
        n = self.net
        x = n.layer4(a)
        x = torch.flatten(n.avgpool(x), 1)
        return n.fc(x)

    def forward(self, x):
        return self.head(self.features(x))

    def freeze_backbone(self):
        for name, p in self.net.named_parameters():
            p.requires_grad = name.startswith("fc.")

    def freeze_until(self, stage: str):
        """Freeze stem and stages before `stage` (e.g. 'layer2')."""
        order = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
        cut = order.index(stage)
        frozen = set(order[:cut])
        for name, p in self.net.named_parameters():
            p.requires_grad = name.split(".")[0] not in frozen


def build_model(arch: str, **kw) -> nn.Module:
    if arch == "baseline":
        return BaselineCNN()
    if arch == "resnet50":
        return ResNet50Detector(**kw)
    raise ValueError(arch)


def gradcam(model: nn.Module, x: torch.Tensor, target: int | None = None):
    """Standard autograd Grad-CAM on the model's `features` output.
    Returns (probs[B,2], cam[B,h,w] in [0,1], target indices)."""
    model.eval()
    a = model.features(x).detach().requires_grad_(True)
    logits = model.head(a)
    probs = logits.softmax(1)
    t = probs.argmax(1) if target is None else torch.full((x.shape[0],), target, dtype=torch.long)
    score = logits.gather(1, t[:, None]).sum()
    (g,) = torch.autograd.grad(score, a)
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1))
    cam = cam / (cam.flatten(1).amax(1).view(-1, 1, 1) + 1e-8)
    return probs.detach(), cam.detach(), t
