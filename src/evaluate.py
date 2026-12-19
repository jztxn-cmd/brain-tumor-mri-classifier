"""Evaluate the frozen checkpoint on its audited holdout, never for model selection."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.config import CLASSES, DEVICES, get_device, write_json
from src.data import audit, loader, open_rgb
from src.model import load_checkpoint


def summarize(targets, probabilities):
    y = np.asarray(targets)
    p = np.asarray(probabilities)
    labels = list(range(len(CLASSES)))
    pred = p.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=labels)
    result = {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": cm.tolist(),
    }
    for avg in ("macro", "weighted"):
        pre, rec, f1, _ = precision_recall_fscore_support(
            y,
            pred,
            labels=labels,
            average=avg,
            zero_division=0,
        )
        result[avg] = {"precision": float(pre), "recall": float(rec), "f1": float(f1)}
    pre, rec, f1, support = precision_recall_fscore_support(
        y,
        pred,
        labels=labels,
        zero_division=0,
    )
    per_class = {}
    for i, name in enumerate(CLASSES):
        binary = y == i
        auc, ap = None, None
        if binary.any() and (~binary).any():
            auc, ap = (
                float(roc_auc_score(binary, p[:, i])),
                float(average_precision_score(binary, p[:, i])),
            )
        per_class[name] = {
            "precision": float(pre[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "false_positives": int(cm[:, i].sum() - cm[i, i]),
            "false_negatives": int(cm[i].sum() - cm[i, i]),
            "misclassified_as": {k: int(cm[i, j]) for j, k in enumerate(CLASSES) if i != j},
            "roc_auc_ovr": auc,
            "average_precision_ovr": ap,
        }
    for metric in ("roc_auc_ovr", "average_precision_ovr"):
        values = [entry[metric] for entry in per_class.values()]
        result[f"macro_{metric}"] = (
            float(np.mean(values)) if all(v is not None for v in values) else None
        )
    result["per_class"] = per_class
    return result


def error_grid(root, rows, out):
    chosen = rows[:16]
    fig, axes = plt.subplots(4, 4, figsize=(11, 10), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, item in zip(axes.flat, chosen, strict=False):
        ax.imshow(open_rgb(root / item["path"]))
        ax.set_title(
            f"{item['label']} → {item['prediction']}\np={item['probability']:.2f}", fontsize=9
        )
    fig.suptitle("Highest-confidence errors" if chosen else "No misclassified images")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def evaluate(
    checkpoint,
    root,
    out,
    device,
    batch_size=32,
    workers=0,
    seed=42,
    val_fraction=0.15,
    save_grid=True,
):
    model, meta = load_checkpoint(checkpoint, device)
    splits, report = audit(root, val_fraction, seed)
    if report["fingerprints"]["test"] != meta["fingerprints"].get("test"):
        raise ValueError(
            "Audited test split differs from training's saved fingerprint; check --data"
        )
    paths, y, probabilities = [], [], []
    with torch.inference_mode():
        for x, targets, names in loader(
            root, splits["test"], meta["size"], batch_size, workers, device
        ):
            scores = model(x.to(device)).float().softmax(dim=1).cpu().numpy()
            paths.extend(names)
            y.extend(targets.tolist())
            probabilities.append(scores)
    p = np.concatenate(probabilities)
    m = summarize(y, p)
    m.update(
        test_fingerprint=report["fingerprints"]["test"],
        checkpoint_epoch=meta["epoch"],
        architecture=meta["architecture"],
        classes=CLASSES,
    )
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "test_metrics.json", m)
    predictions = []
    for path, target, row in zip(paths, y, p, strict=True):
        i = int(row.argmax())
        predictions.append(
            {
                "path": path,
                "label": CLASSES[target],
                "prediction": CLASSES[i],
                "probability": float(row[i]),
                **{f"p_{name}": float(row[j]) for j, name in enumerate(CLASSES)},
            }
        )
    wrong = sorted(
        (r for r in predictions if r["label"] != r["prediction"]),
        key=lambda r: (-r["probability"], r["path"]),
    )
    for name, records in (("predictions.csv", predictions), ("errors.csv", wrong)):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(records)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ConfusionMatrixDisplay(np.asarray(m["confusion_matrix"]), display_labels=CLASSES).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=25,
    )
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    if save_grid:
        error_grid(root, wrong, out / "misclassified_grid.png")
    return m


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=DEVICES, default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--no-grid", action="store_true", help="Do not copy image pixels into a report")
    a = p.parse_args(argv)
    if a.batch_size < 1 or a.workers < 0:
        p.error("require positive batch size and nonnegative worker count")
    if not (0 <= a.seed < 2**32 and 0 <= a.val_fraction < 1):
        p.error("require a uint32 seed and a validation fraction in [0, 1)")
    try:
        m = evaluate(
            a.checkpoint,
            a.data,
            a.out,
            get_device(a.device),
            a.batch_size,
            a.workers,
            a.seed,
            a.val_fraction,
            not a.no_grid,
        )
        print(f"Test n={m['n']}, macro-F1={m['macro']['f1']:.4f}; reports: {a.out}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
