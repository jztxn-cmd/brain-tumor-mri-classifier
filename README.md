# Brain Tumor MRI 4-Class Classifier

A reproducible PyTorch image-classification benchmark and portfolio demo for four dataset labels:
`glioma`, `meningioma`, `pituitary` and `notumor`. Train EfficientNet-B0, ResNet-50, or
ConvNeXt-Tiny with optional ImageNet initialization. Evaluate a fixed holdout, inspect mistakes,
and view a Grad-CAM explanation of a model score.

> **Educational and research demonstration only.** Not a medical device and not for clinical use.
> Do not use it to diagnose or rule out a tumor or to guide care. Do not upload patient images or
> identifiable medical information. The DICOM/NIfTI formats and volumetric studies are not supported.

```mermaid
flowchart LR
    A["Local Kaggle image files"] --> B["Folders, decode, class counts, pixel audit"]
    B --> C["Train / validation manifest"]
    B --> D["Fixed test manifest"]
    C --> E["RGB, aspect-ratio fit, normalization"]
    E --> F["EfficientNet-B0 / ResNet-50 / ConvNeXt-Tiny"]
    F --> G["Best fine-tuned validation macro-F1"]
    D --> H["Frozen test evaluation"]
    G --> H
    G --> I["CLI / Streamlit scores and Grad-CAM"]
```

## Data provenance and licenses

- **Compilation:** Masoud Nickparvar, [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).
  Kaggle [version page](https://www.kaggle.com/dsv/2645886) reports **7,023 images** before this
  repository's audit. The compilation is listed as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Sources credited in the compilation:** Jun Cheng, [Brain Tumor Dataset (figshare)](https://doi.org/10.6084/m9.figshare.1512427);
  Sartaj Bhuvaji, [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri);
  Ahmed Hamada, [Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection).
  Nickparvar documents sourcing the no-tumor class from Br35H and replacing the SARTAJ glioma
  images with figshare images. Review original source terms before redistributing any images.
- **Changes:** This project does not redistribute data. It locally re-splits the training pool
  (unless a Validation folder is provided), removes exact duplicate/conflicting decoded images,
  and changes input representation at runtime. Preserve upstream attribution and document changes
  if sharing licensed derivatives. Do not commit dataset files, raw scans, checkpoints, or run
  outputs with MRI pixels. **The code is MIT; that does not relicense data or upstream weights.**

## Setup

Python 3.11–3.13 is supported by project metadata; CI exercises 3.11 and 3.12. The commands below
use Bash syntax. On Windows PowerShell, activate venv with `.venv\Scripts\Activate.ps1`
and set variables with `$env:NAME = "value"`. Quote the extras specifier as shown.

**venv (Linux CPU example):**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[app,dev,data]'
```

**uv (Linux CPU alternative):**

```bash
uv venv --python 3.12
uv pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[app,dev,data]'
source .venv/bin/activate
```

**Conda (environment alternative):**

```bash
conda create -n brain-mri python=3.12 pip
conda activate brain-mri
python -m pip install -e '.[app,dev,data]'
```

For CUDA or macOS MPS, install the pinned compatible pair from the appropriate
[official PyTorch wheel channel](https://pytorch.org/get-started/previous-versions/#v291) before
the editable install; omit the CPU-only index on macOS. Device selection is CUDA → MPS → CPU.
AMP is CUDA-only. Start with `--device cpu` if a backend lacks a deterministic operation.

### Download to disk (no Git)

Authenticate the Kaggle CLI following the [official instructions](https://github.com/Kaggle/kaggle-cli#authentication)
and keep credentials outside this repository. Then run:

```bash
mkdir -p data/brain-tumor-mri
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset \
  -p data/brain-tumor-mri --unzip
```

```text
data/brain-tumor-mri/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
├── Testing/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Validation/         # optional; if used, same four class folders
```

Provide `--data` with the directory directly containing these split folders. Only supported
raster extensions are read. Unreadable images, invalid class directories and missing retained
classes fail with diagnostics rather than silently changing the dataset.

## Train and evaluate

```bash
PYTHONHASHSEED=42 python -m src.train \
  --data data/brain-tumor-mri --out runs/efficientnet \
  --model efficientnet_b0 --epochs 20 --warmup 2 --seed 42 \
  --class-weighted

python -m src.evaluate --data data/brain-tumor-mri \
  --checkpoint runs/efficientnet/best_model.pt --out runs/efficientnet/test
```

Use `--model resnet50` or `--model convnext_tiny` for other backbones. Use separate output
directories for each run. ImageNet weights download on the first pretrained run; use
`--no-pretrained --warmup 0` for training from scratch or offline. For low-memory devices, reduce
`--batch-size` and, if necessary, `--size`. If an installed backend lacks a deterministic
kernel, try CPU or document using `--no-deterministic`. For custom validation parameters,
pass the same `--seed` and `--val-fraction` to evaluation.

- **Preprocessing:** Decode the raster, apply EXIF orientation, convert to RGB, fit inside a
  square without stretching, pad centrally, then apply ImageNet normalization. Training only:
  modest affine augmentation; no left/right flips. An incomplete final training batch is dropped
  only when it would contain a single image (to avoid BatchNorm issues).
- **Split policy:** The image-level validation split is stratified by class and seeded.
  If provided, `Validation/` is used as-is after audit. Hashes of EXIF-corrected RGB pixels plus shape
  detect identical decoded images, even if stored under different filenames or lossless formats.
  For matching labels retain one copy, preferring Testing, then Validation, then Training. Remove
  all copies when labels conflict. Testing is audited for leakage but never used for fitting or
  selecting a checkpoint. This is not a patient-level split.
- **Optimization:** AdamW, CUDA autocast and gradient scaling, cosine LR per phase, label
  smoothing, optional inverse-frequency class weights computed from training only, and gradient
  clipping. Frozen warmup keeps backbone BatchNorm running statistics fixed. Select and early-stop
  by fine-tuning validation macro F1; ties keep the earlier epoch.
- **Artifacts:** `args.json` records config, device, software versions and Git revision if
  available; `data_audit.json` records raw/retained counts, class ratios, exclusions, split
  manifests and fingerprints. `history.csv` and `history.json` record curves; `metrics.json`
  records the best validation result. `best_model.pt` includes architecture, class order,
  preprocessing contract, split fingerprints and weights, not optimizer state. It is an inference
  checkpoint, not a resumption snapshot.
- **Evaluation outputs:** `test_metrics.json` includes accuracy, macro/weighted precision,
  recall and F1, per-class support/errors, one-vs-rest ROC-AUC and average precision (AP, a
  precision–recall summary; not trapezoidal PR-AUC). Undefined binary curve values are null.
  Also saves `confusion_matrix.png` (rows true, columns predicted), `predictions.csv`,
  `errors.csv` and a grid of up to 16 highest-confidence errors. Use `--no-grid` to avoid
  copying image pixels into an output report. Evaluation refuses a changed audited test fingerprint.

## Inference, explanations, and local UI

Set IMAGE to any single public dataset image. Paths below assume the example training command.

```bash
IMAGE="$(find data/brain-tumor-mri/Testing/glioma -type f -iname '*.jpg' -print -quit)"
python -m src.predict --checkpoint runs/efficientnet/best_model.pt \
  --image "$IMAGE" --top-k 4 --format json --gradcam outputs/prediction.png

python -m src.gradcam --checkpoint runs/efficientnet/best_model.pt \
  --images "$IMAGE" --out outputs/cam --target glioma

MRI_CHECKPOINT=runs/efficientnet/best_model.pt \
  python -m streamlit run app.py --server.address 127.0.0.1
```

Pass several filenames after `--images` for batch Grad-CAM; omit `--target` to explain each
top-scoring class. Overlays map back through the model's padding to the original image size.
Grad-CAM highlights regions associated with a class score, not a detected tumor, anatomy, or
a causal explanation. Scores are **uncalibrated** softmax outputs; low or high scores do not
establish diagnostic certainty. The Streamlit sample is a generated geometric pattern, not an MRI.
The UI uses server-configured checkpoints only; there is no upload field for model weights.
Uploads are processed on the Streamlit server. Prefer localhost; this demo is not designed for
public or clinical deployment.

**Checkpoint trust:** Only load weights you created or obtained from a trusted source. Loading
uses `torch.load(..., weights_only=True, map_location="cpu")` with strict parameter and metadata
validation; it does not fall back to unrestricted pickle. This reduces code-execution exposure,
not the risk of malformed/resource-exhausting files or incorrect model behavior.

## Kaggle benchmark results

Two EfficientNet-B0 runs used ImageNet initialization, CPU training, class-weighted loss, batch size 48 and seed 42. The downloaded Kaggle archive contained 7,200 JPGs, distinct from the 7,023 count in the linked version description. The audit excluded 322 images and retained 4,504 training, 795 validation and 1,579 held-out test images. Both runs used identical splits.

| Run | Image size | Epoch budget | Best validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| Baseline | 128 | 3 | 0.9506 | 88.9% | 0.8873 |
| Higher resolution | 160 | 6 | 0.9734 (epoch 5) | Not recovered | 0.9320 |

The higher-resolution candidate was selected for testing because it exceeded the baseline on validation macro F1. The test macro F1 gain was 0.0447. The completed console log confirmed this result but did not include test accuracy or per-class metrics. The comparison reuses the same image-level test set and is exploratory, not patient-level or clinical validation. ResNet-50 and ConvNeXt-Tiny were smoke-tested but were not benchmarked on this dataset.

### Reproduce both runs

```bash
export PYTHONHASHSEED=42 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
python -m src.train --data data/brain-tumor-mri --out runs/kaggle-128 --model efficientnet_b0 --size 128 --epochs 3 --warmup 1 --batch-size 48 --workers 0 --seed 42 --device cpu --class-weighted
python -m src.train --data data/brain-tumor-mri --out runs/kaggle-160 --model efficientnet_b0 --size 160 --epochs 6 --warmup 1 --patience 3 --batch-size 48 --workers 0 --seed 42 --device cpu --class-weighted
python -m src.evaluate --data data/brain-tumor-mri --checkpoint runs/kaggle-128/best_model.pt --out runs/kaggle-128/test --batch-size 48 --workers 0 --seed 42 --device cpu --no-grid
python -m src.evaluate --data data/brain-tumor-mri --checkpoint runs/kaggle-160/best_model.pt --out runs/kaggle-160/test --batch-size 48 --workers 0 --seed 42 --device cpu --no-grid
```

For a report, record the Kaggle dataset version, split fingerprint, outlier and exclusion policy,
preprocessing, architecture, seeds, dependency snapshot and hardware. Save `python -m pip freeze`
alongside the run. Freeze the analysis plan before looking at test results; pre-register the
metrics and selection rules. Report run-to-run variation over several seeds. When proposing
patient-level conclusions, get validated subject/study IDs, hold out patients and ideally sites,
and use patient-level uncertainty estimates on an independent external cohort.

## Limitations

This is a convenience dataset of rendered 2D slices assembled from multiple sources. Patient or
study IDs may be missing, and adjacent slices, resized or recompressed images, and near duplicates
can cross splits. Exact RGB hashes do not solve those problems. Scanner/protocol, view, contrast,
annotations and source can correlate with labels; especially, no-tumor scans come from a different
source. Scores can reflect acquisition artifacts and may fail on new hospitals, scans, or
populations. Training and validation are image-level, and results are not clinical performance.
Deterministic settings and seeded splits improve repeatability on the same versions and hardware;
bitwise reproducibility across environments is not promised.

## Verification checklist

Run from the repository root after installing `.[app,dev]`:

```bash
python -m ruff check .
python -m ruff format --check .
python -m compileall -q src tests app.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONHASHSEED=0 python -m pytest -q
```

GitHub Actions runs those checks with CPU wheels on Python 3.11 and 3.12 on push/PR.
Tests generate their own dataset, run both training phases and evaluate the saved checkpoint,
check Grad-CAM for all backbones, and exercise the Streamlit demo. No Kaggle credentials or
ImageNet downloads are needed for CI.
