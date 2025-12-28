# CrossScanMamba_3D Model Variants

## Parameter Comparison

| Variant | Params | Dim | Depths | Use Case |
|---------|--------|-----|--------|----------|
| **Tiny** | ~4-6M | 32 | [2,2,4,2] | Fast prototyping, limited GPU |
| **Small** | ~12M | 48 | [2,3,8,4] | Balanced, good for most cases |
| **Large** | ~50M | 96 | [3,4,12,6] | Maximum performance, requires 24GB+ GPU |

---

## Detailed Specifications

### Tiny (cross_scan_mamba_3d_tiny)
```python
model = cross_scan_mamba_3d_tiny(
    num_classes=3,
    in_chans=1,
)
```

**Architecture:**
- Base dim: 32
- Input dim: 16
- Depths: [2, 2, 4, 2] (10 blocks total)
- Heads: [1, 2, 4, 8]
- Drop path: 0.1
- **Params**: ~4-6M

**Use when:**
- Limited GPU memory (< 8GB)
- Fast experimentation
- Baseline comparison

---

### Small (cross_scan_mamba_3d_small) - **RECOMMENDED**
```python
model = cross_scan_mamba_3d_small(
    num_classes=3,
    in_chans=1,
)
```

**Architecture:**
- Base dim: 48
- Input dim: 24
- Depths: [2, 3, 8, 4] (17 blocks total)
- Heads: [2, 4, 8, 16]
- Drop path: 0.15
- **Params**: ~12.27M

**Use when:**
- Balanced accuracy/speed tradeoff
- GPU memory 12-16GB
- **This is the default choice**

---

### Large (cross_scan_mamba_3d_large) - **NEW!**
```python
model = cross_scan_mamba_3d_large(
    num_classes=3,
    in_chans=1,
)
```

**Architecture:**
- Base dim: 96 (2× small)
- Input dim: 48 (2× small)
- Depths: [3, 4, 12, 6] (25 blocks total)
- Heads: [3, 6, 12, 24]
- Drop path: 0.2 (higher regularization)
- **Params**: ~49-52M

**Use when:**
- GPU memory 24GB+ (V100, A100)
- Maximum accuracy needed
- Sufficient training data
- Final production model

**Expected improvement over Small**: +2-4% accuracy

---

## Training Recommendations

### Batch Size by Model Size

| Model | T4 (16GB) | V100 (32GB) | A100 (40GB) |
|-------|-----------|-------------|-------------|
| Tiny | 4 | 8 | 16 |
| Small | 2 | 4 | 8 |
| Large | 1 | 2 | 4 |

### Learning Rate

| Model | Initial LR | Min LR | Warmup Epochs |
|-------|------------|--------|---------------|
| Tiny | 1e-4 | 1e-6 | 5 |
| Small | 1e-4 | 1e-6 | 5 |
| Large | 5e-5 | 5e-7 | 10 |

**Note**: Large model needs lower LR and more warmup!

### Training Time (100 epochs)

| Model | T4 | V100 | A100 |
|-------|-----|------|------|
| Tiny | ~20h | ~10h | ~7h |
| Small | ~33h | ~13h | ~10h |
| Large | ~60h | ~25h | ~18h |

---

## When to Use Each Variant

### Use Tiny if:
- ✅ You want quick experiments
- ✅ GPU memory < 12GB
- ✅ You need fast inference
- ❌ Don't use for final model

### Use Small if:
- ✅ Balanced performance/efficiency
- ✅ GPU memory 12-16GB
- ✅ Most practical choice
- ✅ **RECOMMENDED DEFAULT**

### Use Large if:
- ✅ You have 24GB+ GPU
- ✅ You want maximum accuracy
- ✅ You have enough training data (> 500 samples)
- ✅ Training time is not critical
- ❌ Don't use if overfitting on small datasets

---

## Example Training Commands

### Tiny
```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_tiny \
    --batch-size 4 \
    --lr 1e-4 \
    --epochs 100
```

### Small (Recommended)
```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_small \
    --batch-size 2 \
    --lr 1e-4 \
    --epochs 100
```

### Large
```bash
python train_3d.py \
    --data_dir /path/to/ADNI \
    --model cross_scan_mamba_3d_large \
    --batch-size 1 \
    --lr 5e-5 \
    --warmup-epochs 10 \
    --epochs 150 \
    --grad-clip 0.5
```

---

## Performance Expectations

### On ADNI Dataset (3-class)

**Note**: Actual results depend on:
- Dataset size and quality
- Training hyperparameters
- Data augmentation strategy
- Class imbalance

---

## Memory Usage

### GPU Memory (FP16 with AMP)

| Model | Batch=1 | Batch=2 | Batch=4 |
|-------|---------|---------|---------|
| Tiny | ~4GB | ~7GB | ~13GB |
| Small | ~6GB | ~11GB | ~21GB |
| Large | ~12GB | ~23GB | ~45GB |

**Tips:**
- Always use `--amp` flag
- If OOM, reduce batch size to 1
- Use gradient accumulation for effective larger batch

---

## Scaling Guide

Want to create custom size? Adjust these:

```python
custom_model = CrossScanMamba_3D(
    dim=64,              # Base dimension (32, 48, 64, 96, 128)
    in_dim=32,          # Input stem dim (dim/2)
    depths=[2,3,6,3],   # Blocks per level
    num_heads=[2,4,8,16], # Heads per level
    mlp_ratio=4,         # MLP expansion (higher = more params)
    drop_path_rate=0.15  # Stochastic depth
)
```

**Rule of thumb:**
- 2× dim → ~4× params
- +1 block per level → +10-15% params
- mlp_ratio 4→8 → +50% params

---

## Summary

- 🟢 **Start with Small** (12M) - best default choice
- 🔵 **Use Tiny** (5M) for quick experiments
- 🔴 **Upgrade to Large** (50M) if you have resources and need max accuracy

All variants use the same TRUE 3D cross-scanning mechanism! 🧠
