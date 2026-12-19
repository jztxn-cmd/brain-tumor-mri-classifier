"""Build torchvision classifiers and load self-describing, tensor-only checkpoints."""

import pickle
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from src.config import CLASSES, MODELS

CHECKPOINT_SCHEMA = 1
PREPROCESS_ID = "rgb-exif-fit-square-imagenet-v1"


def build_model(name, pretrained=False):
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    elif name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    elif name == "convnext_tiny":
        model = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        )
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(CLASSES))
    else:
        raise ValueError(f"Unknown architecture: {name}")
    return model


def head(model, name):
    return model.fc if name == "resnet50" else model.classifier


def cam_layer(model, name):
    return model.layer4[-1] if name == "resnet50" else model.features[-1]


def configure_stage(model, name, frozen):
    model.requires_grad_(not frozen)
    head(model, name).requires_grad_(True)


def checkpoint_payload(model, name, size, epoch, macro_f1, fingerprints):
    return {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": name,
        "classes": list(CLASSES),
        "size": size,
        "preprocess": PREPROCESS_ID,
        "epoch": epoch,
        "val_macro_f1": macro_f1,
        "fingerprints": fingerprints,
        "state_dict": {
            k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()
        },
    }


def save_checkpoint(path, model, name, size, epoch, macro_f1, fingerprints):
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint_payload(model, name, size, epoch, macro_f1, fingerprints), tmp)
    tmp.replace(path)


def load_checkpoint(path, device):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}. Train first or pass --checkpoint.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot safely read checkpoint {path}: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != CHECKPOINT_SCHEMA
        or payload.get("architecture") not in MODELS
        or payload.get("classes") != list(CLASSES)
        or payload.get("preprocess") != PREPROCESS_ID
        or type(payload.get("size")) is not int
        or not 32 <= payload["size"] <= 1024
        or type(payload.get("epoch")) is not int
        or payload["epoch"] < 1
        or not isinstance(payload.get("state_dict"), dict)
        or not isinstance(payload.get("fingerprints"), dict)
    ):
        raise ValueError("Checkpoint metadata is incompatible with this repository")
    model = build_model(payload["architecture"])
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"Checkpoint tensor mismatch: {exc}") from exc
    return model.to(device).eval(), {k: v for k, v in payload.items() if k != "state_dict"}
