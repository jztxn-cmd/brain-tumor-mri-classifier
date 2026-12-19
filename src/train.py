"""Train on audited images; select the checkpoint on validation macro F1 only."""

import csv
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from src.config import CLASSES, get_device, seed_all, train_args, write_json
from src.data import audit, class_counts, loader
from src.model import build_model, configure_stage, head, save_checkpoint


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def runtime_metadata(device):
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_cuda": torch.version.cuda,
        "git_revision": git_revision(),
        "packages": {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata.get("Name")
        },
    }


def run_epoch(
    model, batches, criterion, device, use_amp=False, optimizer=None, scaler=None, grad_clip=0.0
):
    training = optimizer is not None
    loss_sum, loss_weight, y_true, y_pred = 0.0, 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y, _paths in batches:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise ValueError(
                    "Non-finite loss; check inputs or retry with --no-amp and a lower LR"
                )
            if training:
                scaler.scale(loss).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            weight = float(criterion.weight[y].sum()) if criterion.weight is not None else len(y)
            loss_sum += float(loss.detach()) * weight
            loss_weight += weight
            y_true.extend(y.cpu().tolist())
            y_pred.extend(logits.detach().argmax(1).cpu().tolist())
    return {
        "loss": loss_sum / loss_weight,
        "accuracy": float(np.mean(np.asarray(y_true) == y_pred)),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0
            )
        ),
    }


def train(c):
    seed_all(c.seed, c.deterministic)
    device = get_device(c.device)
    use_amp = c.amp and device.type == "cuda"
    splits, report = audit(c.data, c.val_fraction, c.seed)
    if c.out.exists() and (not c.out.is_dir() or any(c.out.iterdir())):
        raise ValueError(f"Output directory is not empty: {c.out}. Use a new --out path.")
    c.out.mkdir(parents=True, exist_ok=True)
    env = runtime_metadata(device)
    write_json(
        c.out / "args.json",
        {
            **asdict(c),
            "classes": CLASSES,
            "effective_amp": use_amp,
            "runtime": env,
        },
    )
    write_json(c.out / "data_audit.json", report)
    print(json.dumps({key: report[key] for key in ("retained_counts", "max_to_min_class_ratio")}))
    train_loader = loader(
        c.data, splits["train"], c.size, c.batch_size, c.workers, device, c.seed, train=True
    )
    val_loader = loader(c.data, splits["val"], c.size, c.batch_size, c.workers, device, c.seed)
    model = build_model(c.model, c.pretrained).to(device)
    weights = None
    if c.class_weighted:
        counts = torch.tensor(list(class_counts(splits["train"]).values()), device=device)
        weights = counts.sum() / (len(CLASSES) * counts.float())
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=c.label_smoothing)
    # Start a separate optimizer/schedule for each phase. Warmup validation is
    # logged but does not compete with fine-tuning checkpoints or consume patience.
    history, best, best_epoch, stale = [], -1.0, 0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for frozen, first, last in ((True, 1, c.warmup), (False, c.warmup + 1, c.epochs)):
        if last < first:
            continue
        configure_stage(model, c.model, frozen)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=c.lr,
            weight_decay=c.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, last - first + 1),
            eta_min=c.lr * 0.01,
        )
        for epoch in range(first, last + 1):
            model.train(not frozen)
            if frozen:
                head(model, c.model).train()
            tr = run_epoch(
                model, train_loader, criterion, device, use_amp, optimizer, scaler, c.grad_clip
            )
            model.eval()
            va = run_epoch(model, val_loader, criterion, device, use_amp)
            row = {
                "epoch": epoch,
                "phase": "warmup" if frozen else "fine_tune",
                "lr": optimizer.param_groups[0]["lr"],
                **{f"train_{k}": v for k, v in tr.items()},
                **{f"val_{k}": v for k, v in va.items()},
            }
            history.append(row)
            write_json(c.out / "history.json", history)
            with (c.out / "history.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            print(json.dumps(row), flush=True)
            scheduler.step()
            if not frozen:
                if va["macro_f1"] > best:
                    best, best_epoch, stale = va["macro_f1"], epoch, 0
                    save_checkpoint(
                        c.out / "best_model.pt",
                        model,
                        c.model,
                        c.size,
                        epoch,
                        best,
                        report["fingerprints"],
                    )
                else:
                    stale += 1
                if stale >= c.patience:
                    break
    write_json(
        c.out / "metrics.json",
        {
            "best_epoch": best_epoch,
            "best_val_macro_f1": best,
            "epochs_completed": len(history),
        },
    )
    return c.out / "best_model.pt"


def main(argv=None):
    try:
        print(f"Saved checkpoint: {train(train_args(argv))}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
