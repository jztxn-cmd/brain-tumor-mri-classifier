# Brain Tumor Classification from MRI

This PyTorch benchmark classifies single 2D MRI slices into four dataset labels: **glioma, meningioma, pituitary tumor, or no tumor**.

> **Research and education only.** This project is not a medical device and must not be used for diagnosis. Use public, de-identified sample images only. Do not upload private patient scans or use model outputs to make medical decisions.

## Research question

**With the model and training schedule fixed, does increasing the input from 160 × 160 to 224 × 224 improve four-class classification, and what does it cost in CPU time?** The primary metric is macro F1, which gives each class equal weight when balancing precision and recall.

## Results

### Matched input-resolution study

![Matched comparison: 224 px scored higher on the same 1,579 test images and took about 1.9 times the CPU epoch-stage time.](assets/resolution-pilot.svg)

| Input | Validation macro F1 | Test macro F1 | Test accuracy | Correct test images | Approx. CPU epoch-stage time |
|:---|---:|---:|---:|---:|---:|
| 160 × 160 | 0.9527 | 0.8954 | 89.68% | 1,416 / 1,579 | 5:12 |
| 224 × 224 | 0.9719 | **0.9226** | **92.34%** | **1,458 / 1,579** | 9:58 |

At 224 px, test macro F1 improved by **2.72 percentage points**, with **42 more correct predictions**. The larger input took about **1.9×** as long for the CPU epoch stages. These times exclude the dataset audit, checkpoint-upload gaps, and separate inference benchmarking. The [full comparison](docs/resolution-comparison.md) includes the per-class metrics, confusion matrices, and reproduction commands.

### From MRI image to model prediction

Each input is one 2D MRI slice with one dataset label, not a full scan or a tumor outline. We resize and pad the image without stretching it. The model scores four classes and reports the highest-scoring label: glioma, meningioma, pituitary tumor, or no tumor.

| Glioma: correct | Glioma: missed | No tumor: correct |
|:---:|:---:|:---:|
| <img src="https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2&amp;fileName=Testing%2Fglioma%2FTe-gl_1.jpg&amp;raw=true" width="180" alt="Held-out MRI slice with a glioma label"> | <img src="https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2&amp;fileName=Testing%2Fglioma%2FTe-gl_102.jpg&amp;raw=true" width="180" alt="Held-out MRI slice labeled glioma that the model missed"> | <img src="https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2&amp;fileName=Testing%2Fnotumor%2FTe-no_100.jpg&amp;raw=true" width="180" alt="Held-out MRI slice with a no-tumor label"> |
| **Dataset:** glioma<br>**Model:** glioma | **Dataset:** glioma<br>**Model:** no tumor | **Dataset:** no tumor<br>**Model:** no tumor |

These are three illustrative test images scored with the fixed **224 px, epoch-3 checkpoint**. They were chosen to show both correct and incorrect predictions, not to estimate performance. Across all **1,579** images, the model scored **92.34% accuracy** and **0.9226 macro F1**. See the [full comparison](docs/resolution-comparison.md) for all four classes and the confusion matrices.

*Image credit: Masoud Nickparvar, [Brain Tumor MRI Dataset, Kaggle v2](https://www.kaggle.com/dsv/14832123), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images are displayed from Kaggle, not stored in this repository. Research examples only; not for diagnosis.*

### Historical benchmarks: different training schedules

| EfficientNet-B0 run | Input | Epochs | Validation macro F1 | Test macro F1 | Test accuracy |
|:---|---:|---:|---:|---:|---:|
| Original baseline | 128 × 128 | 3 | 0.9506 | 0.8873 | 88.9% |
| Original six-epoch run | 160 × 160 | 6 | 0.9734 | **0.9320** | Not verified |
| Separate warm-start continuation | 160 × 160 | 2 saved + 4 resumed | 0.9772 | 0.9252 | 92.59% |

The original six-epoch 160 px run remains the highest recorded test macro F1. It gained **4.47 percentage points** over the 128 px baseline on the same 1,579 test images, but it changed both resolution and training length. Validation picked epoch 5, where validation accuracy reached **97.4%**, up from **79.9%** after warmup. See the [original benchmark figure](assets/benchmark.svg), [six-epoch learning curves](assets/kaggle-learning-curves.svg), or [recorded epoch metrics](assets/kaggle-160-epochs.csv).

#### Separate warm-start continuation

The continuation loaded the 160-pixel model weights from epoch 2, reset AdamW (initial learning rate 0.000271639 with cosine decay), and fine-tuned through epoch 6. All three audited split fingerprints matched. The epoch-5 checkpoint was selected by validation macro F1 and scored **92.59% accuracy**, **0.9252 macro F1**, and **0.9852 macro ROC-AUC** on the same 1,579 held-out images. This is a separate run, not a reconstruction of the original 0.9320 result.

| Class | Precision | Recall | F1 | Test images |
|:---|---:|---:|---:|---:|
| Glioma | 0.9877 | 0.8407 | 0.9083 | 383 |
| Meningioma | 0.9425 | 0.8687 | 0.9041 | 396 |
| Pituitary | 0.9588 | 0.9900 | 0.9742 | 400 |
| No tumor | 0.8421 | 1.0000 | 0.9143 | 400 |

The main error was assigning tumor images to the no-tumor class: 39 glioma and 36 meningioma images. This is one reason the aggregate accuracy should not be read as clinical performance.

## Dataset provenance

The [Kaggle compilation by Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) draws on [Jun Cheng’s figshare dataset](https://doi.org/10.6084/m9.figshare.1512427), [SARTAJ](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri), and [Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection). The [version used for these runs](https://www.kaggle.com/dsv/14832123) is Kaggle version 2 (data version ID `14832123`) and contains 7,200 files with `.jpg` names. The [older version](https://www.kaggle.com/dsv/2645886) reports 7,023 images.

The audit excluded 322 files under its exact-pixel duplication and conflicting-label rules. The retained split was **4,504 training / 795 validation / 1,579 test images**. Validation was stratified within the training pool. The evaluator checks the saved test fingerprint before scoring; the [experiment report](docs/resolution-comparison.md) records that fingerprint and the original image-size audit.

## Method

1. **Preprocess.** Convert each slice to RGB, fit its longest edge to the target size, pad it to a square without stretching, and normalize it. Apply affine augmentation only during training.
2. **Train.** Keep EfficientNet-B0, ImageNet initialization, class-weighted loss, AdamW, seed **42**, and batch size **32** fixed for the matched study. Train for **3 epochs** on CPU: one warmup with the backbone frozen, then two fine-tuning epochs.
3. **Select, then score.** Select the checkpoint by validation macro F1, not by the test score. Both sizes selected **epoch 3**. Evaluate each selected checkpoint once on the same 1,579 test images.

See the [workflow diagram](assets/workflow.svg) or [Mermaid source](assets/workflow.mmd). ResNet-50 and ConvNeXt-Tiny were smoke-tested but were not benchmarked on this dataset.

## Limitations

This is an **image-level, single-seed** comparison on a test set used in earlier experiments, not independent confirmation. Exact deduplication does not establish a patient-disjoint split: slices may be related, recompressed, or come from the same patient. Acquisition differences and the source of the no-tumor class can affect scores. The project does not establish external or clinical performance. Model scores are not calibrated, and Grad-CAM is not tumor localization.

## Reproduce the benchmark

For the primary comparison, follow the [matched 160/224 px commands](docs/resolution-comparison.md#reproduce). The six-epoch commands below are historical and do not reproduce the matched study.

The example uses Python 3.12 and CPU wheels on Linux. For Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell; for macOS or CUDA use the [matching PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v291).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[app,dev,data]'
```

Authenticate the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli#authentication), then download the pinned version locally. Each of `Training/` and `Testing/` should contain `glioma/`, `meningioma/`, `pituitary/`, and `notumor/`.

```bash
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset/2 -p data/brain-tumor-mri --unzip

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

## References and license

1. Nickparvar, M. [Brain Tumor MRI Dataset, Kaggle version 2](https://www.kaggle.com/dsv/14832123). The exact dataset release used in this benchmark.
2. Cheng, J., et al. (2015). [Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0140381). *PLOS ONE*, 10(10), e0140381. Describes one upstream collection, not the combined Kaggle benchmark.
3. Tan, M., & Le, Q. V. (2019). [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://proceedings.mlr.press/v97/tan19a.html). *ICML*. The model family used here.
4. Loshchilov, I., & Hutter, F. (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *ICLR*. The AdamW optimizer.

Code is [MIT](LICENSE). The Kaggle compilation is listed as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); review the upstream terms before redistributing any data. This repository does not include scans, credentials, or model weights.
