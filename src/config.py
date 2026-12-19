"""Shared configuration, CLI validation, and reproducibility utilities."""

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

CLASSES = ("glioma", "meningioma", "pituitary", "notumor")
MODELS = ("efficientnet_b0", "resnet50", "convnext_tiny")
DEVICES = ("auto", "cpu", "cuda", "mps")
DISCLAIMER = (
    "Educational and research demonstration only. Not a medical device or for clinical use. "
    "Do not use model outputs to make medical decisions. Use public, de-identified sample images "
    "only. Do not upload private patient scans or identifiable medical information."
)


@dataclass(frozen=True)
class TrainConfig:
    data: Path
    out: Path
    model: str
    device: str
    epochs: int
    warmup: int
    batch_size: int
    size: int
    workers: int
    lr: float
    weight_decay: float
    label_smoothing: float
    patience: int
    grad_clip: float
    val_fraction: float
    seed: int
    pretrained: bool
    class_weighted: bool
    amp: bool
    deterministic: bool


def train_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--device", choices=DEVICES, default="auto")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    for name in ("pretrained", "amp", "deterministic"):
        p.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--class-weighted", action="store_true")
    c = TrainConfig(**vars(p.parse_args(argv)))
    if not (0 <= c.warmup < c.epochs and c.patience >= 1):
        p.error("require 0 <= warmup < epochs and patience >= 1")
    if c.batch_size < 2 or not (32 <= c.size <= 1024) or c.workers < 0:
        p.error("require batch size >= 2, size in [32, 1024], and workers >= 0")
    if not all(np.isfinite(v) for v in (c.lr, c.weight_decay, c.grad_clip)):
        p.error("learning rate, decay and clipping limit must be finite")
    if c.lr <= 0 or c.weight_decay < 0 or c.grad_clip < 0:
        p.error("require positive lr and nonnegative weight decay and gradient clip")
    if not (0 <= c.label_smoothing < 1 and 0 <= c.val_fraction < 1):
        p.error("label smoothing and validation fraction must be in [0, 1)")
    if c.val_fraction == 0 and not (c.data / "Validation").is_dir():
        p.error("--val-fraction 0 requires a separate Validation/ split")
    if not 0 <= c.seed < 2**32:
        p.error("seed must be an unsigned 32-bit integer")
    return c


def seed_all(seed, deterministic=True):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def get_device(name="auto"):
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    if name == "auto":
        name = "cuda" if cuda else "mps" if mps else "cpu"
    if (name == "cuda" and not cuda) or (name == "mps" and not mps):
        raise ValueError(f"{name} unavailable: use --device cpu or check your PyTorch setup")
    return torch.device(name)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
