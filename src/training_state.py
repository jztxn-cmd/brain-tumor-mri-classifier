"""Private training snapshots for deterministic CPU runs at epoch boundaries."""

import os
import pickle
import platform
import random
from dataclasses import asdict
from tempfile import NamedTemporaryFile

import numpy as np
import torch

STATE_KIND = "mri-epoch-resume"
STATE_SCHEMA = 1
STATE_NAME = "last_training.pt"


def state_signature(config, env, fingerprints):
    args = asdict(config)
    del args["data"], args["out"]
    return {
        "config": args,
        "fingerprints": fingerprints,
        "runtime": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "git_revision": env["git_revision"],
            "packages": {
                key: env["packages"].get(key)
                for key in ("torch", "torchvision", "numpy", "Pillow", "scikit-learn")
            },
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
            "blas_threads": {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        },
    }


def rng_state(train_loader, val_loader):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        # Lists rather than pickled NumPy objects keep weights_only=True sufficient.
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "train": train_loader.generator.get_state(),
        "val": val_loader.generator.get_state(),
    }


def restore_rng(state, train_loader, val_loader):
    random.setstate(state["python"])
    algorithm, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    train_loader.generator.set_state(state["train"])
    val_loader.generator.set_state(state["val"])


def atomic_save(path, payload):
    # Same-directory replacement makes a killed writer leave the prior complete snapshot.
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
            tmp = path.parent / os.path.basename(f.name)
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        # Flush the rename on POSIX too (Windows does not support opening a directory this way).
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load_training_state(path, signature):
    if not path.is_file():
        raise ValueError(
            f"Missing {path}. Exact resume needs {STATE_NAME} from a resumable run; "
            "best_model.pt and older weight-only checkpoints cannot be resumed exactly."
        )
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot safely read training snapshot {path}: {exc}") from exc
    if (
        not isinstance(state, dict)
        or state.get("kind") != STATE_KIND
        or state.get("schema") != STATE_SCHEMA
        or not {
            "signature",
            "epoch",
            "history",
            "best",
            "best_epoch",
            "stale",
            "best_model",
            "model",
            "optimizer",
            "scheduler",
            "rng",
        }.issubset(state)
    ):
        raise ValueError(
            "Incompatible training snapshot: inference-only weights cannot be resumed."
        )
    saved = state["signature"]
    if not isinstance(saved, dict):
        raise ValueError("Invalid training snapshot signature")
    for field in ("config", "fingerprints", "runtime"):
        if saved.get(field) != signature[field]:
            if field == "config" and isinstance(saved.get(field), dict):
                changed = sorted(
                    key for key, value in signature[field].items() if saved[field].get(key) != value
                )
                raise ValueError(f"Resume training configuration mismatch: {', '.join(changed)}")
            raise ValueError(
                f"Resume {field} mismatch: continue with the original dataset and setup"
            )
    epoch, history = state["epoch"], state["history"]
    config = signature["config"]
    if (
        type(epoch) is not int
        or not 1 <= epoch <= config["epochs"]
        or not isinstance(history, list)
        or len(history) != epoch
        or history[-1].get("epoch") != epoch
        or history[-1].get("phase") != ("warmup" if epoch <= config["warmup"] else "fine_tune")
    ):
        raise ValueError("Training snapshot is not from a complete epoch boundary")
    return state
