"""Return top-k uncalibrated model scores for one local raster image."""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from src.config import CLASSES, DEVICES, DISCLAIMER, get_device
from src.data import open_rgb, transform
from src.gradcam import gradcam, overlay
from src.model import cam_layer, load_checkpoint


def predict_image(model, meta, image, device, top_k=4, with_cam=False):
    if not 1 <= top_k <= len(CLASSES):
        raise ValueError(f"top-k must be between 1 and {len(CLASSES)}")
    x = transform(meta["size"])(image).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = model(x).float().softmax(dim=1)[0].cpu()
    if not torch.isfinite(prob).all():
        raise ValueError("Model produced non-finite scores")
    ranking = sorted(range(len(CLASSES)), key=lambda i: (-float(prob[i]), i))[:top_k]
    result = {
        "predictions": [{"class": CLASSES[i], "probability": float(prob[i])} for i in ranking],
        "scores_calibrated": False,
        "disclaimer": DISCLAIMER,
    }
    cam_image = None
    if with_cam:
        maps, _ = gradcam(model, x, cam_layer(model, meta["architecture"]), ranking[0])
        cam_image = overlay(image, maps[0])
    return result, cam_image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", choices=DEVICES, default="auto")
    p.add_argument("--top-k", type=int, choices=range(1, len(CLASSES) + 1), default=4)
    p.add_argument("--format", choices=("json", "text"), default="json")
    p.add_argument("--gradcam", type=Path, metavar="OUTPUT_PNG")
    a = p.parse_args(argv)
    if a.gradcam and a.gradcam.suffix.lower() != ".png":
        p.error("--gradcam requires a .png output path")
    try:
        device = get_device(a.device)
        model, meta = load_checkpoint(a.checkpoint, device)
        result, cam = predict_image(
            model, meta, open_rgb(a.image), device, a.top_k, bool(a.gradcam)
        )
        if cam is not None:
            a.gradcam.parent.mkdir(parents=True, exist_ok=True)
            cam.save(a.gradcam)
            result["gradcam"] = str(a.gradcam)
        if a.format == "json":
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(DISCLAIMER)
            print("Uncalibrated model scores:")
            for row in result["predictions"]:
                print(f"{row['class']}: {row['probability']:.2%}")
            if cam is not None:
                print(f"Grad-CAM: {a.gradcam}")
    except (
        ValueError,
        OSError,
        RuntimeError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
