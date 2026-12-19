# Brain Tumor Classification from MRI

A PyTorch project that classifies 2D brain MRI images as **glioma, meningioma, pituitary tumor, or no tumor**. The experiment asks whether larger inputs and a longer fine-tuning schedule improve EfficientNet-B0 on a fixed, audited split.

> **Research and education only.** This project is not a medical device and must not be used for diagnosis. Use public, de-identified sample images only. Do not upload private patient scans or use model outputs to make medical decisions.

## Results

![Test macro F1 increased from 0.8873 to 0.9320 on the same 1,579 images.](assets/benchmark.svg)

| EfficientNet-B0 run | Input | Epochs | Validation macro F1 | Test macro F1 | Test accuracy |
|:---|---:|---:|---:|---:|---:|
| Baseline | 128 × 128 | 3 | 0.9506 | 0.8873 | 88.9% |
| Higher resolution | 160 × 160 | 6 | 0.9734 | **0.9320** | Not verified |
| 160 px warm-start continuation | 160 × 160 | 2 saved + 4 resumed | 0.9772 | 0.9252 | 92.59% |

The higher-resolution run gained **4.47 percentage points in test macro F1** across the same 1,579 test images. Epoch 5 was selected by validation macro F1. The experiment changed both image size and training length, so it does not isolate which change drove the gain. The other supported backbones, ResNet-50 and ConvNeXt-Tiny, were smoke-tested but not benchmarked on this dataset.

### Matched 160 vs 224 px pilot

![Matched 160 vs 224 px comparison: 224 px scored higher on the same test images, with about twice the CPU training time.](assets/resolution-pilot.svg)

Both models trained for **3 epochs** with seed **42**. Validation picked which checkpoint to keep; the separate test set gave each chosen checkpoint one final score. These were the same **1,579 test images** used in the earlier benchmarks.

At 224 px, validation macro F1 rose from **0.9527 to 0.9719** and test macro F1 from **0.8954 to 0.9226**. That is **42 more correct test predictions**, at about **1.9×** the elapsed epoch-stage time on CPU. The 224 px model led this short matched run; the earlier six-epoch 160 px result (**0.9320**) remains the best test macro F1 recorded here, under a different training schedule. See the [full comparison and reproduction steps](docs/resolution-comparison.md).

### From MRI image to model prediction

Each input is one 2D MRI slice with one dataset label, not a full scan or a tumor outline. We resize and pad the image without stretching it. The model scores four classes and reports the highest-scoring label: glioma, meningioma, pituitary tumor, or no tumor.

| Glioma: correct | Glioma: missed | No tumor: correct |
|:---:|:---:|:---:|
| <img src="https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2&amp;fileName=Testing%2Fglioma%2FTe-gl_1.jpg&amp;raw=true" width="180" alt="Held-out MRI slice with a glioma label"> | <img src="https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2&amp;fileName=Testing%2Fglioma%2FTe-gl_102.jpg&amp;raw=true" width="180" alt="Held-out MRI slice labeled glioma that the model missed"> | <img src="https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2&amp;fileName=Testing%2Fnotumor%2FTe-no_100.jpg&amp;raw=true" width="180" alt="Held-out MRI slice with a no-tumor label"> |
| **Dataset:** glioma<br>**Model:** glioma | **Dataset:** glioma<br>**Model:** no tumor | **Dataset:** no tumor<br>**Model:** no tumor |

These are three illustrative test images scored with the fixed **224 px, epoch-3 checkpoint**. They were chosen to show both correct and incorrect predictions, not to estimate performance. Across all **1,579** images, the model scored **92.34% accuracy** and **0.9226 macro F1**. See the [full comparison](docs/resolution-comparison.md) for all four classes and the confusion matrices.

*Image credit: Masoud Nickparvar, [Brain Tumor MRI Dataset, Kaggle v2](https://www.kaggle.com/dsv/14832123), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images are displayed from Kaggle, not stored in this repository. Research examples only; not for diagnosis.*

### Learning curves

![Recorded training and validation accuracy across six epochs for the 160 pixel Kaggle run.](assets/kaggle-learning-curves.svg)

On the actual Kaggle images, validation accuracy rose from **79.9%** after the frozen warmup to **97.4%** at epoch 5. The higher-resolution model improved held-out macro F1 across the four classes by **4.47 percentage points** over the baseline. Epoch 5 was chosen by validation macro F1, not by inspecting the test scores.

Download the [recorded epoch metrics](assets/kaggle-160-epochs.csv) or [browse the source dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) for example scans. Raw images are not stored here.

### Per-class results for the warm-start run

The continuation loaded the 160-pixel model weights from epoch 2, reset AdamW (initial learning rate 0.000271639 with cosine decay), and fine-tuned through epoch 6. All three audited split fingerprints matched. The epoch-5 checkpoint was selected by validation macro F1 and scored **92.59% accuracy**, **0.9252 macro F1**, and **0.9852 macro ROC-AUC** on the same 1,579 held-out images. This is a separate run, not a reconstruction of the original 0.9320 result.

| Class | Precision | Recall | F1 | Test images |
|:---|---:|---:|---:|---:|
| Glioma | 0.9877 | 0.8407 | 0.9083 | 383 |
| Meningioma | 0.9425 | 0.8687 | 0.9041 | 396 |
| Pituitary | 0.9588 | 0.9900 | 0.9742 | 400 |
| No tumor | 0.8421 | 1.0000 | 0.9143 | 400 |

The main error was assigning tumor images to the no-tumor class: 39 glioma and 36 meningioma images. This is one reason the aggregate accuracy should not be read as clinical performance.

## Data and method

The [Kaggle compilation by Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) draws on [Jun Cheng’s figshare dataset](https://doi.org/10.6084/m9.figshare.1512427), [SARTAJ](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri), and [Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection). The [version used for these runs](https://www.kaggle.com/dsv/14832123) is Kaggle version 2 (data version ID `14832123`) and contains 7,200 files with `.jpg` names. The [older version](https://www.kaggle.com/dsv/2645886) reports 7,023 images.

The audit excluded 322 images for exact-pixel duplication or conflicting labels. After auditing, the splits contained 4,504 training, 795 validation, and 1,579 test images. Validation is stratified within the training pool. The from-scratch runs use seed 42, ImageNet initialization, class-weighted loss, AdamW, and one frozen-backbone warmup epoch. Checkpoints are selected using validation macro F1, not the held-out test set.

![Workflow: audit and split images, fit the model on the training split, select a checkpoint on validation, and evaluate on the held-out test split.](assets/workflow.svg)

[Mermaid source](assets/workflow.mmd)

Images are converted to RGB, resized without stretching, padded, and normalized. Affine augmentation is applied only during training. The test fingerprint is checked at evaluation to catch changes to the audited holdout.

## Reproduce the benchmark

The example uses Python 3.12 and CPU wheels on Linux. For Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell; for macOS or CUDA use the [matching PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v291).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[app,dev,data]'
```

Authenticate the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli#authentication), then download the data locally. Each of `Training/` and `Testing/` should contain `glioma/`, `meningioma/`, `pituitary/`, and `notumor/`.

```bash
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/brain-tumor-mri --unzip

export PYTHONHASHSEED=42 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
python -m src.train --data data/brain-tumor-mri --out runs/kaggle-160 \
  --model efficientnet_b0 --size 160 --epochs 6 --warmup 1 --patience 3 \
  --batch-size 48 --workers 0 --seed 42 --device cpu --class-weighted

python -m src.evaluate --data data/brain-tumor-mri \
  --checkpoint runs/kaggle-160/best_model.pt --out runs/kaggle-160/test \
  --batch-size 48 --workers 0 --seed 42 --device cpu --no-grid
```

For the baseline, use `--size 128 --epochs 3 --patience 5` and a different output directory. Both runs save an audit, training history, and a best checkpoint. Evaluation writes aggregate and per-class metrics, a confusion matrix, and prediction/error CSVs. Load only trusted checkpoints; the loader uses `weights_only=True` without a pickle fallback.

### Local demo and tests

```bash
MRI_CHECKPOINT=runs/kaggle-160/best_model.pt python -m streamlit run app.py --server.address 127.0.0.1
python -m ruff check .
python -m ruff format --check .
python -m compileall -q src tests app.py
python -m pytest -q
```

[`src/`](src/) contains training, evaluation, prediction and Grad-CAM. [`tests/`](tests/) exercises the pipeline on synthetic images. [GitHub Actions](../../actions) runs offline CPU checks on Python 3.11 and 3.12. For inference without the demo, run `python -m src.predict --help` or `python -m src.gradcam --help`.

## Limitations and licensing

This is an image-level benchmark, not an external or patient-level evaluation. Exact deduplication cannot rule out overlapping patients, nearby slices, or recompressed images. Acquisition differences and the source of the no-tumor class may also influence scores. Model scores are not calibrated, and Grad-CAM is not tumor localization.

Code is [MIT](LICENSE). The Kaggle compilation is listed as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); review the upstream terms before redistributing any data. This repository does not include scans, credentials, or model weights.
