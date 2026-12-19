"""Create post-hoc Grad-CAM maps for a scan or an independent batch of scans."""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from src.config import CLASSES, DEVICES, get_device
from src.data import fit_geometry, open_rgb, transform
from src.model import cam_layer, load_checkpoint


def gradcam(model, inputs, layer, class_index=None):
    """Return normalized (N,H,W) heatmaps and selected (N,) class IDs, on CPU."""
    if inputs.ndim != 4 or inputs.shape[0] == 0:
        raise ValueError("Grad-CAM expects a nonempty NCHW batch")
    observed = []
    hook = layer.register_forward_hook(lambda _module, _args, output: observed.append(output))
    try:
        # Gradients are wrt activations only. The caller must not use inference_mode.
        with torch.enable_grad():
            x = inputs.detach().requires_grad_(True)
            logits = model(x)
            labels = (
                logits.argmax(dim=1)
                if class_index is None
                else torch.as_tensor(
                    class_index,
                    device=logits.device,
                    dtype=torch.long,
                ).reshape(-1)
            )
            if labels.numel() == 1:
                labels = labels.expand(len(inputs))
            if labels.numel() != len(inputs) or not bool(
                ((labels >= 0) & (labels < logits.shape[1])).all()
            ):
                raise ValueError("Provide one valid target per image or one target for the batch")
            if len(observed) != 1 or observed[0].ndim != 4:
                raise ValueError("Selected layer must emit a spatial activation tensor once")
            activation = observed[0]
            (gradient,) = torch.autograd.grad(logits.gather(1, labels[:, None]).sum(), activation)
            cam = (
                (gradient.mean(dim=(2, 3), keepdim=True) * activation)
                .sum(dim=1, keepdim=True)
                .relu()
            )
            cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)[
                :, 0
            ]
            scale = cam.amax(dim=(1, 2), keepdim=True)
            return (cam / scale.clamp_min(1e-12)).detach().cpu(), labels.detach().cpu()
    finally:
        hook.remove()


def overlay(image, heatmap, alpha=0.45):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    cam = np.asarray(heatmap, dtype=np.float32)
    if cam.ndim != 2 or cam.shape[0] != cam.shape[1] or not np.isfinite(cam).all():
        raise ValueError("Expected a finite square heatmap")
    w, h, left, top = fit_geometry(image.width, image.height, cam.shape[0])
    unpadded = cam[top : top + h, left : left + w]
    mask = Image.fromarray(np.uint8(np.clip(unpadded, 0, 1) * 255)).resize(
        image.size,
        Image.Resampling.BILINEAR,
    )
    intensity = np.asarray(mask, dtype=np.float32) / 255
    rgb = np.uint8(matplotlib.colormaps["inferno"](intensity)[..., :3] * 255)
    opacity = Image.fromarray(np.uint8(intensity * alpha * 255))
    return Image.composite(Image.fromarray(rgb), image.convert("RGB"), opacity)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=DEVICES, default="auto")
    p.add_argument("--target", choices=CLASSES)
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args(argv)
    if not 1 <= a.batch_size <= 16:
        p.error("--batch-size must be in [1, 16]")
    try:
        device = get_device(a.device)
        model, meta = load_checkpoint(a.checkpoint, device)
        preprocess = transform(meta["size"])
        layer = cam_layer(model, meta["architecture"])
        target = CLASSES.index(a.target) if a.target else None
        a.out.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(a.images), a.batch_size):
            sources = a.images[start : start + a.batch_size]
            images = [open_rgb(path) for path in sources]
            x = torch.stack([preprocess(img) for img in images]).to(device)
            maps, classes = gradcam(model, x, layer, target)
            for i, (src, img, cam, label) in enumerate(
                zip(sources, images, maps, classes, strict=True)
            ):
                dest = a.out / f"{start + i:04d}-{src.stem}-{CLASSES[int(label)]}-gradcam.png"
                overlay(img, cam).save(dest)
                print(dest)
    except (
        ValueError,
        OSError,
        RuntimeError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        print(f"Grad-CAM failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
