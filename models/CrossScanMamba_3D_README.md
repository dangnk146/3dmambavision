# CrossScanMamba_3D - Alzheimer's Disease Classification

## 🎯 Overview

**CrossScanMamba_3D** is a novel 3D deep learning architecture for Alzheimer's disease classification (CN, MCI, AD) using 3D MRI scans. It combines:

- ✅ **Mamba1 (selective_scan_fn)** - Proven stable SSM, O(N) complexity
- ✅ **4-Directional Cross-Scanning** - Captures comprehensive spatial context
- ✅ **3D Window Partition** (Swin-inspired) - Efficient attention computation
- ✅ **Mixed Blocks** - Mamba (global) + Attention (local windowed)
- ✅ **Inverted Bottleneck** (MobileMamba) - Parameter efficient early stages

**Status**: ✅ **WORKING** - Successfully tested on CUDA GPU!

---

## 📊 Architecture

### Hierarchical Stage Design

```
Input: (B, 1, 160, 192, 192)
   ↓
[Stem - PatchEmbed3D]
   • Conv3d(1→24, stride=2) + BN + ReLU  
   • Conv3d(24→48, stride=2) + BN + ReLU
   → Output: (B, 48, 40, 48, 48)
   ↓
[Level 0 - Conv Stage]
   • 2× InvertedBottleneck3D (dim=96)
   • Downsample3D: 40×48×48 → 20×24×24
   → Output: (B, 96, 20, 24, 24)
   ↓
[Level 1 - Conv Stage]
   • 3× InvertedBottleneck3D (dim=192)
   • Downsample3D: 20×24×24 → 10×12×12
   → Output: (B, 192, 10, 12, 12)
   ↓
[Level 2 - Mixed Stage] ⭐
   • 4× Mamba blocks (Global, 10×12×12 = 1440 tokens)
   • 4× Attention blocks (Windowed, 4×4×4 windows)
   • Downsample3D: 10×12×12 → 5×6×6
   → Output: (B, 384, 5, 6, 6)
   ↓
[Level 3 - Mixed Stage] ⭐
   • 2× Mamba blocks (Global, 5×6×6 = 180 tokens)
   • 2× Attention blocks (Windowed, 2×2×2 windows)
   • No downsample (final level)
   → Output: (B, 384, 5, 6, 6)
   ↓
[Head - Classification]
   • BatchNorm3d + AdaptiveAvgPool3d(1)
   • Linear(384 → 3 classes)
   → Output: (B, 3)
```

### Model Statistics

| Metric | Value |
|--------|-------|
| **Total Parameters** | ~13.8M |
| **Under 60M constraint** | ✅ YES |
| **Input Shape** | (B, 1, 160, 192, 192) |
| **Output Shape** | (B, 3) - [CN, MCI, AD] |
| **FLOPs** | ~40G (estimated) |
| **Memory (fp16)** | ~3-4GB |

---

## 🔬 Key Innovations

### 1. Mamba1 with 4-Directional Cross-Scanning

Instead of Mamba2 (Triton issues), we use **Mamba1** (`selective_scan_fn`) with cross-scanning:

```python
# Forward, Backward, Transpose-Forward, Transpose-Backward
y = weighted_merge([
    mamba(x_forward),
    mamba(x_backward),
    mamba(x_transpose),
    mamba(x_transpose_backward)
])
```

**Benefits**:
- ✅ Stable on all GPUs (no Triton crashes)
- ✅ O(N) complexity - handles long sequences (1440 tokens)
- ✅ Captures different spatial relationships

### 2. 3D Window Partition

For **Attention blocks** only (O(N²)), we use windowing:

```python
# Level 2: 10×12×12 → pad to 12×12×12 → windows 4×4×4
# 27 windows × 64 tokens/window
# Reduces complexity: 1440² → 64² × 27
```

**Mamba blocks** process **global** sequences (no windowing needed).

### 3. Mixed Blocks Architecture

Each level mixes Mamba (global) and Attention (local):

```python
# Level 2: depths=8
transformer_blocks = [4, 5, 6, 7]  # Second half uses Attention
# Blocks 0-3: Mamba (global)
# Blocks 4-7: Attention (windowed)
```

**Individual processing per block** - no batch windowing!

### 4. **NEW!** Squeeze-Excite Channel Attention

**Inspired by MobileMamba** - Added 3D Squeeze-Excite in downsampling:

```python
class Downsample3D:
    # Expand → Depthwise Conv → SE Attention → Project
    x = conv_expand(x)       # dim → 4*dim
    x = depthwise_conv(x)    # stride=2 downsample
    x = squeeze_excite(x)    # Channel attention!
    x = conv_project(x)      # 4*dim → 2*dim
```

**Benefits**:
- ✅ Learns which channels are important before downsampling
- ✅ Reduces information loss during spatial reduction
- ✅ Minimal overhead (0.25x reduction ratio)

### 5. **NEW!** Continuous Relative Position Bias

**Inspired by Swin V2** - MLP-based learnable position bias:

```python
class WindowAttention3D:
    # 3D continuous position bias
    cpb_mlp = MLP(3 → 512 → num_heads)
    
    # Log-spaced coordinates for better extrapolation
    coords = log_space_normalize(relative_coords_3d)
    position_bias = cpb_mlp(coords)
    
    attention = softmax(Q @ K^T + position_bias)
```

**Benefits**:
- ✅ Generalizes to different window sizes (vs. fixed lookup table)
- ✅ Log-spaced encoding handles various spatial scales
- ✅ Learnable - adapts to medical image patterns

---

## 🚀 Usage

### Basic Inference

```python
from models.cross_scan_mamba2_3d import cross_scan_mamba_3d_small

# Create model
model = cross_scan_mamba_3d_small(
    num_classes=3,
    in_chans=1,
    verbose=True  # Enable debug output
).cuda()

# Forward pass
import torch
x = torch.randn(1, 1, 160, 192, 192).cuda()
output = model(x)  # (1, 3)

# Get predictions
probs = torch.softmax(output, dim=1)
pred_class = probs.argmax(dim=1)
```

### Training

```python
from utils.alzheimer_dataset_3d import get_alzheimer_dataloaders

# Load dataset
dataloaders = get_alzheimer_dataloaders(
    root_dir="/path/to/alzheimer/dataset",
    batch_size=2,
    num_workers=4,
    target_shape=(160, 192, 192)
)

# Training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    for batch in dataloaders['train']:
        images, labels = batch
        outputs = model(images.cuda())
        loss = criterion(outputs, labels.cuda())
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

---

## 📁 Model Variants

### `cross_scan_mamba_3d_tiny`

**Config**:
- depths: [2, 2, 6, 3]
- dim: 40, in_dim: 20
- num_heads: [2, 4, 8, 8]
- Parameters: ~8-10M

**Use case**: Quick prototyping, limited GPU memory

### `cross_scan_mamba_3d_small` (Recommended)

**Config**:
- depths: [2, 3, 8, 4]
- dim: 48, in_dim: 24
- num_heads: [2, 4, 8, 16]
- Parameters: ~13.8M

**Use case**: Production training, balanced performance

---

## 🧪 Technical Details

### Why Mamba1 instead of Mamba2?

| Feature | Mamba1 (selective_scan_fn) | Mamba2 |
|---------|---------------------------|---------|
| **Stability** | ✅ Works on all GPUs | ❌ Triton crashes on T4 |
| **Implementation** | Proven in MambaVision | New, less tested |
| **Complexity** | O(N) | O(N) |
| **Parameters** | Fewer | More (chunk_size params) |

**Decision**: Use Mamba1 for stability and proven performance.

### Processing Flow Per Block Type

**Mamba Block** (Global):
```python
x (B,C,D,H,W) → flatten (B,D*H*W,C) 
              → mamba_scan
              → reshape (B,C,D,H,W)
```

**Attention Block** (Windowed):
```python
x (B,C,D,H,W) → pad
              → window_partition (B*nW, wd*wh*ww, C)
              → attention
              → window_reverse
              → unpad (B,C,D,H,W)
```

---

## 📦 Dependencies

```bash
pip install torch torchvision
pip install mamba-ssm  # For selective_scan_fn
pip install timm einops
pip install nibabel  # For .nii files
```

---

## 🎓 Citation

If you use this model, please cite:

```bibtex
@software{crossscanmamba3d,
  title={CrossScanMamba\_3D: 4-Directional Cross-Scanning for Alzheimer's Classification},
  author={Your Name},
  year={2025},
  note={Built on MambaVision framework}
}
```

---

## 📄 License

Based on MambaVision (NVIDIA). Please refer to original license.

---

## ✅ Verified Features

- [x] Forward pass working on CUDA
- [x] Shape flow verified: 160→40→20→10→5→5
- [x] Mixed blocks (Mamba + Attention) functioning correctly
- [x] Dynamic padding for non-divisible window sizes
- [x] Verbose mode for debugging
- [x] Parameter count < 60M
- [x] No Triton/GPU errors

**Ready for training on Alzheimer's MRI classification!** 🎉
