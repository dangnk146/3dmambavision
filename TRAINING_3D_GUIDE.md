# CrossScanMamba_3D Training Guide

## Key Differences: 2D vs 3D Training

| Feature | 2D (ImageNet) | 3D (ADNI MRI) | Why Different? |
|---------|---------------|---------------|----------------|
| **Input Shape** | `(B, 3, 224, 224)` | `(B, 1, 160, 192, 192)` | 3D volumes with 1 channel |
| **Batch Size** | 160+ | 2-4 | 3D data is ~100x larger in memory |
| **Data Augmentation** | 2D transforms | 3D transforms | Spatial operations in 3D |
| **Model** | `mamba2_vision_T2` | `cross_scan_mamba_3d_small` | 3D-specific architecture |
| **Dataloader** | `ImageFolder` | `AlzheimerDataset3D` | NIfTI file format |
| **Mixup/CutMix** | Enabled | Disabled | Not yet implemented for 3D |
| **Training Time** | ~1-2s/batch | ~5-10s/batch | More computation |

---

## Quick Start

### 1. Prepare Dataset

Organize your ADNI dataset:
```
/path/to/ADNI/
├── train/
│   ├── CN/
│   │   ├── patient001_MRI.nii.gz
│   │   └── ...
│   ├── MCI/
│   └── AD/
├── val/
│   ├── CN/
│   ├── MCI/
│   └── AD/
└── test/
    ├── CN/
    ├── MCI/
    └── AD/
```

### 2. Run Training

**Basic command:**
```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_small \
    --batch-size 2 \
    --epochs 100 \
    --amp \
    --output ./output_3d
```

**Full command (recommended):**
```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_small \
    --num-classes 3 \
    --target-size 160 192 192 \
    --batch-size 2 \
    --opt adamw \
    --lr 1e-4 \
    --min-lr 1e-6 \
    --sched cosine \
    --weight-decay 0.05 \
    --drop-path 0.1 \
    --epochs 100 \
    --warmup-epochs 5 \
    --smoothing 0.1 \
    --grad-clip 1.0 \
    --amp \
    --tag experiment_name \
    --output ./output_3d
```

Or use the shell script:
```bash
chmod +x train_3d.sh
./train_3d.sh
```

---

## Hyperparameters Explained

### Critical Parameters for 3D

| Parameter | Recommended | Why? |
|-----------|-------------|------|
| `--batch-size` | 2-4 | 3D volumes are memory-intensive |
| `--target-size` | `160 192 192` | Balance between detail and memory |
| `--amp` | Always use | Saves ~40% GPU memory |
| `--num-workers` | 4 | I/O can be bottleneck with 3D |
| `--grad-clip` | 1.0 | Stabilizes training |

### Learning Rate Schedule

```
Epoch 0-5:   LR linearly increases (warmup)
Epoch 5-100: Cosine annealing (1e-4 → 1e-6)
```

**Why warmup?** Large initial gradients can destabilize training.

### Label Smoothing

`--smoothing 0.1` means:
- True label: 0.9 probability
- Other classes: 0.05 each

**Why?** Prevents overconfident predictions, improves generalization.

---

## GPU Memory Management

### If you get OOM (Out of Memory):

1. **Reduce batch size:**
   ```bash
   --batch-size 1  # Minimum
   ```

2. **Reduce input size:**
   ```bash
   --target-size 128 160 160  # Smaller volumes
   ```

3. **Use gradient accumulation** (modify script):
   ```python
   # Accumulate gradients over 4 batches = effective batch size of 4
   accumulation_steps = 4
   ```

### Memory Usage Estimate

| Batch Size | Input Size | Memory (FP16) | Memory (FP32) |
|------------|------------|---------------|---------------|
| 1 | 160×192×192 | ~3-4 GB | ~6-8 GB |
| 2 | 160×192×192 | ~6-8 GB | ~12-16 GB |
| 4 | 160×192×192 | ~12-16 GB | ~24-32 GB |

**TIP:** Use `--amp` (mixed precision) to halve memory usage!

---

## Monitoring Training

### TensorBoard

```bash
tensorboard --logdir=./output_3d/your_experiment/logs
```

Then open http://localhost:6006

**Metrics to watch:**
- `Train/Loss` - should decrease smoothly
- `Train/Acc` - should increase
- `Val/Acc` - should increase (this is what matters!)
- `Val/Acc_CN`, `Val/Acc_MCI`, `Val/Acc_AD` - per-class performance

### Expected Progress

| Epoch | Train Acc | Val Acc | Notes |
|-------|-----------|---------|-------|
| 0-10 | 40-50% | 35-45% | Random → Learning |
| 10-30 | 60-75% | 50-65% | Rapid improvement |
| 30-70 | 80-90% | 65-78% | Slower improvement |
| 70-100 | 90-95% | 75-85% | Fine-tuning |

**Warning signs:**
- Val acc plateaus early (< 50%) → Learning rate too high/low
- Train acc >> Val acc → Overfitting (add regularization)
- Loss becomes NaN → Gradient exploding (reduce LR or add grad clip)

---

## Resume Training

If training is interrupted:

```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_small \
    --resume ./output_3d/your_experiment/checkpoint_latest.pth \
    --epochs 150  # Continue to epoch 150
    ... (other args) ...
```

---

## Advanced: Multi-GPU Training

Currently, the script is single-GPU. For multi-GPU:

1. **DataParallel** (simple, less efficient):
```python
# In train_3d.py, after creating model:
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
```

2. **DistributedDataParallel** (recommended):
```bash
torchrun --nproc_per_node=2 train_3d.py \
    --data_dir /path/to/ADNI \
    ... (other args) ...
```

---

## Tips for Best Results

### 1. **Data Quality**
- Ensure consistent preprocessing (skull-stripping, orientation)
- Check for corrupted NIfTI files
- Balance dataset if possible

### 2. **Regularization**
- Start with `--drop-path 0.1`, increase if overfitting
- Use `--smoothing 0.1` for harder datasets
- Try `--weight-decay 0.05` to 0.1

### 3. **Learning Rate**
- `1e-4` is a safe default
- If training is unstable: reduce to `5e-5`
- If converging too slowly: increase to `2e-4`

### 4. **Early Stopping**
Monitor val acc. If no improvement for 15-20 epochs, stop early.

---

## Troubleshooting

### Problem: Training loss doesn't decrease

**Solutions:**
- Check data loading (print a batch, verify labels)
- Reduce learning rate to `1e-5`
- Remove label smoothing initially

### Problem: Val acc much lower than train acc

**Solutions:**
- Increase `--drop-path` to 0.2
- Increase `--weight-decay` to 0.1
- Add more data augmentation

### Problem: NaN loss

**Solutions:**
- Reduce learning rate
- Check for corrupted data
- Use `--grad-clip 0.5` (stricter clipping)

---

## Comparison with Your 2D Command

**Your 2D command:**
```bash
python train.py \
    --data_dir /content/fold1 \
    --model mamba2_vision_T2 \
    --num-classes 8 \
    --input-size 3 224 224 \
    --batch-size 160 \
    --lr 1e-3 \
    --epochs 150 \
    --warmup-epochs 2 \
    --smoothing 0.1 \
    --reprob 0.1 \
    --cutmix 0.0 \
    --mixup 0.0 \
    --amp
```

**Equivalent 3D command:**
```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_small \
    --num-classes 3 \
    --target-size 160 192 192 \  # 3D instead of 2D
    --batch-size 2 \              # Much smaller!
    --lr 1e-4 \                   # Slightly lower
    --epochs 100 \                # Fewer epochs needed
    --warmup-epochs 5 \           # More warmup
    --smoothing 0.1 \
    --grad-clip 1.0 \             # Added for stability
    --amp
```

**Key changes:**
- Batch size: 160 → 2 (75x reduction!)
- Input: `3 224 224` → `160 192 192` (3D volumes)
- LR: 1e-3 → 1e-4 (more conservative)
- Model: Mamba2Vision → CrossScanMamba_3D

---

## Expected Training Time

| GPU | Batch Size | Time/Epoch | Total (100 epochs) |
|-----|------------|------------|--------------------|
| T4 | 1 | ~15 min | ~25 hours |
| T4 | 2 | ~20 min | ~33 hours |
| V100 | 2 | ~8 min | ~13 hours |
| A100 | 4 | ~6 min | ~10 hours |

**TIP:** Use Google Colab Pro or Kaggle for free GPU access!

---

## Results Interpretation

After training, check `output_3d/your_experiment/results.txt`:

```
Best validation accuracy: 78.50%
Final test accuracy: 76.30%
Final test loss: 0.5234
```

**Good results:**
- Val acc > 75%: Excellent
- Val acc 65-75%: Good
- Val acc 50-65%: Needs improvement
- Val acc < 50%: Check data/hyperparameters

**Per-class accuracy:**
```
CN: 85%   ← Easiest to classify
MCI: 68%  ← Hardest (transitional state)
AD: 82%   ← Clear pathology
```

---

## Next Steps After Training

1. **Analyze errors**: Which samples are misclassified?
2. **Ensemble**: Train multiple models with different seeds
3. **Fine-tune**: Adjust hyperparameters based on results
4. **Inference**: Use trained model for predictions

---

🎉 **Ready to train!** Good luck with your experiments!
