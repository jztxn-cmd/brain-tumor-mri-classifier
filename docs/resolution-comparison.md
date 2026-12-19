# Matched 160 vs 224 px resolution comparison

**Question:** If the model and training plan stay the same, does a larger image help? In this three-epoch pilot, 224 px improved test macro F1 by **2.72 percentage points** and accuracy by **2.66 points**, with **42** more correct predictions.

## Results

| Input | Validation macro F1 | Validation correct | Test macro F1 | Test accuracy | Test correct | Approx. CPU epoch-stage time |
|:---|---:|---:|---:|---:|---:|---:|
| 160 × 160 | 0.9527 | 758/795 | 0.8954 | 89.68% | 1416/1,579 | 5:12 |
| 224 × 224 | 0.9719 | 773/795 | 0.9226 | 92.34% | 1458/1,579 | 9:58 |

Macro F1 gives each class equal weight and balances precision and recall. On the same images, 224 px got **55** right that 160 px missed, and missed **13** that 160 px got right. Both got 1,403 right and both missed 108.

The CPU times sum elapsed time within the three epoch stages, after data auditing and through writing the epoch history. They exclude separate recall checks and gaps between stages. They are approximate, not per-image inference times. The earlier **0.9320** test macro F1 remains the highest recorded result here, but it came from six epochs and is not the matched 160 px control.

## What changed by class

| Class | Test images | 160 recall | 224 recall | 160 F1 | 224 F1 |
|:---|---:|---:|---:|---:|---:|
| Glioma | 383 | 82.77% | 85.64% | 0.8904 | 0.9124 |
| Meningioma | 396 | 76.77% | 83.59% | 0.8503 | 0.8910 |
| Pituitary | 400 | 99.50% | 99.75% | 0.9625 | 0.9791 |
| No tumor | 400 | 99.25% | 100.00% | 0.8783 | 0.9081 |

All four classes improved on recall and F1. The largest recall gain was for meningioma (+6.82 points). Predictions of no tumor for actual glioma fell from 49 to 39, and for actual meningioma from 58 to 42. A trade-off remained: actual glioma predicted as meningioma rose from 11 to 16.

### Confusion matrices

Rows are actual classes, columns are predictions. Order: glioma, meningioma, pituitary, no tumor.

**160 px**

```text
317   11    6   49
 12  304   22   58
  0    2  398    0
  0    2    1  397
```

**224 px**

```text
328   16    0   39
  7  331   16   42
  1    0  399    0
  0    0    0  400
```

## Data and method

Use [Kaggle version 2, data version ID `14832123`](https://www.kaggle.com/dsv/14832123). The exact-pixel audit excluded 322 duplicates from 7,200 named image files, leaving **4,504 train / 795 validation / 1,579 test**. Validation was stratified from training at 15%. Both checkpoints and evaluator matched the saved test fingerprint:

```text
ca95f3a3a1b2318f224e2d8255dca5a05a135aacc764168ab22fdd4325d7dcd2
```

The loader fits the longer edge to the input size and pads to a square without stretching. Of 6,878 audited images, 4,970 were originally 512 × 512. Native shorter edges: 43 below 160 px, 707 between 160 and 223 px, and 6,128 at least 224 px. At 160 px every image was downsampled; at 224 px, 6,733 were downsampled, 3 unchanged, and 142 upsampled. Enlarging a small source cannot recover detail that was never captured.

Both runs used EfficientNet-B0, the same ImageNet weights, seed 42, batch size 32, deterministic CPU training, class-weighted loss and training-only affine augmentation. AdamW used learning rate 0.0003 and weight decay 0.0001; cosine decay restarted for fine-tuning. Training used label smoothing 0.1 and gradient clipping at 1.0. One frozen-backbone warmup was followed by two fine-tuning epochs. Epoch 3 won for both models by validation macro F1; each chosen checkpoint then ran on the test set once.

## Reproduce

Install the CPU setup from the [README](../README.md#reproduce-the-benchmark) and extract the pinned archive so `Training/` and `Testing/` are under the data directory. Use fresh output directories.

```bash
DATA=data/brain-tumor-mri
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
common=(--data "$DATA" --device cpu --batch-size 32 --workers 0 --seed 42 --val-fraction 0.15)

for size in 160 224; do
  python -m src.train "${common[@]}" --out "runs/pilot-$size" \
    --model efficientnet_b0 --size "$size" --epochs 3 --warmup 1 \
    --patience 4 --class-weighted --pretrained --deterministic --no-amp \
    --lr 0.0003 --weight-decay 0.0001 --label-smoothing 0.1 --grad-clip 1
done

# Score only after the validation-selected checkpoints are fixed.
for size in 160 224; do
  python -m src.evaluate "${common[@]}" \
    --checkpoint "runs/pilot-$size/best_model.pt" \
    --out "runs/pilot-$size/test" --no-grid
done
```

For epoch-by-epoch saving when the resume runner is available, use `python -m src.train_resumable` with the same training flags. Pause at an absolute epoch with `--stop-after-epoch 1`. Continue in the same output directory with `--resume` and the same training flags, keeping `--epochs 3`. Use `last_training.pt` to resume and `best_model.pt` only for inference.

## Limits

This is one seed and a reused holdout, not independent confirmation. The audit checks exact image duplicates; it does not identify patients or verify separation of their scans. These results do not establish clinical performance or generalization to other institutions or datasets.
