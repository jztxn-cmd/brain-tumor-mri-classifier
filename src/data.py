"""Audit image folders, prevent exact pixel overlap, and construct loaders."""

import hashlib
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.config import CLASSES, seed_worker

SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FORMATS = {"PNG", "JPEG", "BMP", "TIFF", "WEBP"}
MAX_PIXELS = 16_000_000


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    digest: str


def open_rgb(source):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(source, formats=sorted(FORMATS)) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("expected one raster image of at most 16 million pixels")
            return ImageOps.exif_transpose(image).convert("RGB")


def pixel_digest(image):
    h = hashlib.sha256(f"{image.width}x{image.height}:RGB:".encode("ascii"))
    h.update(image.tobytes())
    return h.hexdigest()


def read_split(root, name):
    folder = root / name
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError(f"Missing regular dataset directory: {folder}")
    found = {p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if found != set(CLASSES):
        raise ValueError(
            f"{folder}: missing={sorted(set(CLASSES) - found)}, unknown={sorted(found - set(CLASSES))}"
        )
    rows, bad = [], []
    for target, label in enumerate(CLASSES):
        class_dir = folder / label
        if class_dir.is_symlink():
            raise ValueError(f"Symlink directory not accepted: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() not in SUFFIXES or not path.is_file():
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Unsafe dataset path: {path}")
            try:
                digest = pixel_digest(open_rgb(path))
            except (
                OSError,
                ValueError,
                SyntaxError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
            ) as exc:
                bad.append(f"{path.relative_to(root)}: {exc}")
                continue
            rows.append(Sample(path.relative_to(root).as_posix(), target, digest))
    if bad:
        raise ValueError(f"{len(bad)} unreadable image(s) in {name}:\n" + "\n".join(bad[:10]))
    return rows


def class_counts(rows):
    counts = Counter(s.label for s in rows)
    return {name: counts[i] for i, name in enumerate(CLASSES)}


def require_all(rows, name):
    empty = [k for k, v in class_counts(rows).items() if not v]
    if empty:
        raise ValueError(f"{name} has no retained images for: {', '.join(empty)}")


def fingerprint(rows):
    return hashlib.sha256(
        "".join(f"{r.path}\0{r.label}\0{r.digest}\n" for r in rows).encode("utf-8")
    ).hexdigest()


def audit(root, val_fraction, seed):
    root = Path(root)
    raw = {name: read_split(root, name) for name in ("Training", "Testing")}
    if (root / "Validation").exists():
        raw["Validation"] = read_split(root, "Validation")
    groups = defaultdict(list)
    for rows in raw.values():
        for row in rows:
            groups[row.digest].append(row)
    retained = {name: [] for name in raw}
    excluded = []
    priority = {"Testing": 0, "Validation": 1, "Training": 2}
    for rows in groups.values():
        conflict = len({r.label for r in rows}) > 1
        ordered = sorted(rows, key=lambda r: (priority[r.path.split("/")[0]], r.path))
        if not conflict:
            retained[ordered[0].path.split("/")[0]].append(ordered[0])
        for r in ordered if conflict else ordered[1:]:
            excluded.append(
                {
                    "path": r.path,
                    "reason": "conflicting_labels" if conflict else "exact_duplicate",
                    "retained": None if conflict else ordered[0].path,
                }
            )
    for name in raw:
        require_all(retained[name], name)
    train = retained["Training"]
    if "Validation" in retained:
        val = retained["Validation"]
    else:
        if not 0 < val_fraction < 1:
            raise ValueError("Provide Validation/ or a validation fraction in (0, 1)")
        rng = np.random.default_rng(seed)
        tr, val = [], []
        for i in range(len(CLASSES)):
            same = sorted((s for s in train if s.label == i), key=lambda s: s.path)
            if len(same) < 2:
                raise ValueError(f"Need at least two unique Training images for {CLASSES[i]}")
            shuffled = rng.permutation(len(same))
            count = min(len(same) - 1, max(1, round(len(same) * val_fraction)))
            val.extend(same[j] for j in shuffled[:count])
            tr.extend(same[j] for j in shuffled[count:])
        train = tr
    splits = {
        key: sorted(rows, key=lambda r: r.path)
        for key, rows in (("train", train), ("val", val), ("test", retained["Testing"]))
    }
    counts = {name: class_counts(rows) for name, rows in splits.items()}
    ratios = {name: max(c.values()) / min(c.values()) for name, c in counts.items()}
    return splits, {
        "raw_counts": {name: class_counts(rows) for name, rows in raw.items()},
        "retained_counts": counts,
        "max_to_min_class_ratio": ratios,
        "imbalanced_at_ratio_1_5": {name: v >= 1.5 for name, v in ratios.items()},
        "fingerprints": {name: fingerprint(rows) for name, rows in splits.items()},
        "excluded": sorted(excluded, key=lambda q: q["path"]),
        "splits": {name: [asdict(r) for r in rows] for name, rows in splits.items()},
    }


def transform(size, augment=False):
    """Resize preserving aspect ratio, then center pad to the model square."""
    # v2's max_size must exceed a scalar size. Resize the longer edge to size
    # instead via the functional API, leaving all pixels inside the square.
    steps = [v2.ToImage(), v2.Lambda(FitSquare(size))]
    if augment:
        steps += [
            v2.RandomAffine(
                degrees=8,
                translate=(0.04, 0.04),
                scale=(0.95, 1.05),
                interpolation=v2.InterpolationMode.BILINEAR,
            )
        ]
    steps += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
    return v2.Compose(steps)


def fit_geometry(width, height, size):
    factor = size / max(width, height)
    w, h = max(1, round(width * factor)), max(1, round(height * factor))
    return w, h, (size - w) // 2, (size - h) // 2


@dataclass(frozen=True)
class FitSquare:
    """Picklable transform for spawned DataLoader workers."""

    size: int

    def __call__(self, tensor):
        h, w = tensor.shape[-2:]
        w, h, left, top = fit_geometry(w, h, self.size)
        tensor = v2.functional.resize(tensor, [h, w], antialias=True)
        return v2.functional.pad(tensor, [left, top, self.size - w - left, self.size - h - top])


class MRIDataset(Dataset):
    def __init__(self, root, samples, size, augment=False):
        self.root, self.samples, self.preprocess = Path(root), samples, transform(size, augment)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        return self.preprocess(open_rgb(self.root / row.path)), row.label, row.path


def loader(root, rows, size, batch_size, workers, device, seed=42, train=False):
    # BatchNorm in EfficientNet can reject a single-image, 1x1 final batch at small sizes.
    return DataLoader(
        MRIDataset(root, rows, size, train),
        batch_size=batch_size,
        shuffle=train,
        drop_last=train and len(rows) > batch_size and len(rows) % batch_size == 1,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
