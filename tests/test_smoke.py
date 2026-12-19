"""Offline tests with synthetic pixels and locally constructed random weights."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import CLASSES, MODELS
from src.data import audit, open_rgb, transform
from src.evaluate import main as eval_main
from src.evaluate import summarize
from src.gradcam import gradcam, overlay
from src.gradcam import main as cam_main
from src.model import build_model, cam_layer, load_checkpoint
from src.predict import main as predict_main
from src.train import main as train_main


@pytest.fixture(scope="session", autouse=True)
def torch_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture()
def dataset(tmp_path):
    base = tmp_path / "data"
    rng = np.random.default_rng(42)
    for part, count in (("Training", 4), ("Testing", 2)):
        for name in CLASSES:
            d = base / part / name
            d.mkdir(parents=True)
            for i in range(count):
                arr = rng.integers(0, 256, (33, 47), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{i}.png")
    return base


def test_audit_and_preprocessing(dataset):
    duplicate = dataset / "Training/glioma/duplicate.bmp"
    open_rgb(dataset / "Testing/glioma/0.png").save(duplicate)
    splits, report = audit(dataset, 0.25, 7)
    assert report["excluded"] == [
        {
            "path": "Training/glioma/duplicate.bmp",
            "reason": "exact_duplicate",
            "retained": "Testing/glioma/0.png",
        }
    ]
    assert [len(splits[p]) for p in ("train", "val", "test")] == [12, 4, 8]
    assert audit(dataset, 0.25, 7)[1]["fingerprints"] == report["fingerprints"]
    img = open_rgb(dataset / "Testing/glioma/0.png")
    assert img.mode == "RGB"
    assert transform(64)(img).shape == (3, 64, 64)
    (dataset / "Training/glioma/bad.jpg").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="bad.jpg"):
        audit(dataset, 0.25, 7)


def test_conflicting_labels_removed(dataset):
    open_rgb(dataset / "Training/glioma/0.png").save(dataset / "Testing/meningioma/copy.png")
    _, report = audit(dataset, 0.25, 1)
    assert {r["path"] for r in report["excluded"]} == {
        "Training/glioma/0.png",
        "Testing/meningioma/copy.png",
    }
    assert {r["reason"] for r in report["excluded"]} == {"conflicting_labels"}


@pytest.mark.parametrize("name", MODELS)
def test_models_and_cam(name):
    model = build_model(name).eval()
    x = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        assert model(x).shape == (2, 4)
    heatmaps, labels = gradcam(model, x, cam_layer(model, name), [0, 1])
    assert heatmaps.shape == (2, 64, 64)
    assert labels.tolist() == [0, 1]
    assert torch.isfinite(heatmaps).all()
    assert 0 <= heatmaps.min() <= heatmaps.max() <= 1
    assert overlay(Image.new("RGB", (77, 41)), heatmaps[0]).size == (77, 41)
    assert all(p.grad is None for p in model.parameters())


def test_metrics_and_checkpoint_error(tmp_path):
    report = summarize([0, 1, 2, 3], np.eye(4))
    assert report["macro"]["f1"] == 1
    assert report["macro_roc_auc_ovr"] == 1
    assert report["macro_average_precision_ovr"] == 1
    assert summarize([0, 0], np.eye(4)[:2])["macro_roc_auc_ovr"] is None
    with pytest.raises(ValueError, match="Checkpoint not found"):
        load_checkpoint(tmp_path / "missing.pt", torch.device("cpu"))


@pytest.fixture()
def trained(dataset, tmp_path, capsys):
    out = tmp_path / "run"
    assert (
        train_main(
            [
                "--data",
                str(dataset),
                "--out",
                str(out),
                "--epochs",
                "2",
                "--warmup",
                "1",
                "--size",
                "64",
                "--batch-size",
                "4",
                "--device",
                "cpu",
                "--no-pretrained",
                "--class-weighted",
            ]
        )
        == 0
    )
    history = json.loads((out / "history.json").read_text())
    assert [r["phase"] for r in history] == ["warmup", "fine_tune"]
    assert (out / "data_audit.json").is_file()
    assert (out / "args.json").is_file()
    capsys.readouterr()
    return out / "best_model.pt"


def test_pipeline(dataset, tmp_path, capsys, trained):
    evaluation = tmp_path / "evaluation"
    assert (
        eval_main(
            [
                "--data",
                str(dataset),
                "--checkpoint",
                str(trained),
                "--out",
                str(evaluation),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    metrics = json.loads((evaluation / "test_metrics.json").read_text())
    assert metrics["n"] == 8
    for name in ("confusion_matrix.png", "misclassified_grid.png", "predictions.csv", "errors.csv"):
        assert (evaluation / name).stat().st_size > 0
    capsys.readouterr()
    image = dataset / "Testing/glioma/0.png"
    output = tmp_path / "heatmap.png"
    assert (
        predict_main(
            [
                "--checkpoint",
                str(trained),
                "--image",
                str(image),
                "--top-k",
                "4",
                "--device",
                "cpu",
                "--gradcam",
                str(output),
            ]
        )
        == 0
    )
    prediction = json.loads(capsys.readouterr().out)
    assert sum(r["probability"] for r in prediction["predictions"]) == pytest.approx(1.0)
    assert output.is_file()
    batch = tmp_path / "batch"
    assert (
        cam_main(
            [
                "--checkpoint",
                str(trained),
                "--images",
                str(image),
                str(dataset / "Testing/meningioma/0.png"),
                "--device",
                "cpu",
                "--out",
                str(batch),
                "--target",
                "glioma",
            ]
        )
        == 0
    )
    assert len(list(batch.glob("*glioma-gradcam.png"))) == 2

    Image.new("L", (47, 33), color=32).save(dataset / "Testing/glioma/drift.png")
    assert (
        eval_main(
            [
                "--data",
                str(dataset),
                "--checkpoint",
                str(trained),
                "--out",
                str(evaluation),
                "--device",
                "cpu",
            ]
        )
        == 2
    )
    assert "fingerprint" in capsys.readouterr().err


def test_streamlit_demo(trained, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MRI_CHECKPOINT", str(trained))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert "Not a medical device" in at.warning[0].value
    assert not at.get("progress")
    at.button[0].click().run()
    assert "Upload a public image" in at.info[0].value
    at.checkbox[0].check()
    at.checkbox[1].check()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any("not an MRI" in w.value for w in at.warning)
    assert at.subheader[0].value == "Confidence chart (uncalibrated)"
    assert len(at.get("progress")) == 4
    assert any("Grad-CAM shows" in item.value for item in at.caption)


def test_exact_epoch_resume(dataset, tmp_path):
    full, split = tmp_path / "full", tmp_path / "split"
    sha = "last_training.pt"
    base = [
        sys.executable,
        "-m",
        "src.train_resumable",
        "--data",
        str(dataset),
        "--device",
        "cpu",
        "--no-pretrained",
        "--class-weighted",
        "--batch-size",
        "4",
        "--warmup",
        "1",
        "--epochs",
        "4",
        "--size",
        "64",
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }

    def run(out, *args, expected=0):
        proc = subprocess.run(
            [*base, "--out", str(out), *args], env=env, capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == expected, proc.stdout + proc.stderr
        return proc

    run(full)
    run(split, "--stop-after-epoch", "1")
    assert not (split / "best_model.pt").exists()
    run(split, "--resume", "--stop-after-epoch", "2")
    paused = torch.load(split / sha, map_location="cpu", weights_only=True)
    assert paused["epoch"] == 2 and paused["optimizer"]["state"]
    assert paused["history"][-1]["phase"] == "fine_tune"
    msg = run(split, "--resume", "--size", "96", expected=2).stderr
    assert "configuration mismatch: size" in msg
    # Simulate lease loss after promoting the primary snapshot but before writing these files.
    (split / "best_model.pt").unlink()
    (split / "history.json").write_text("partial")
    run(split, "--resume")

    def snapshot(out, name):
        return torch.load(out / name, map_location="cpu", weights_only=True)

    def assert_identical(left, right):
        assert type(left) is type(right)
        if isinstance(left, dict):
            assert left.keys() == right.keys()
            for key, value in left.items():
                assert_identical(value, right[key])
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right)
            for x, y in zip(left, right, strict=True):
                assert_identical(x, y)
        elif isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right

    uninterrupted, resumed = snapshot(full, sha), snapshot(split, sha)
    assert resumed["history"][-1]["epoch"] == 4
    assert_identical(uninterrupted, resumed)
    assert_identical(snapshot(full, "best_model.pt"), snapshot(split, "best_model.pt"))
    for name in ("history.json", "history.csv", "metrics.json"):
        assert (full / name).read_bytes() == (split / name).read_bytes()

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    shutil.copyfile(full / "best_model.pt", legacy / sha)
    msg = run(legacy, "--resume", expected=2).stderr
    assert "inference-only weights cannot be resumed" in msg

    Image.new("L", (47, 33), color=32).save(dataset / "Testing/glioma/drift.png")
    assert "fingerprints mismatch" in run(split, "--resume", expected=2).stderr
