#!/bin/bash

# CrossScanMamba_3D Training Script
# Alzheimer's Disease Classification on ADNI Dataset

python train_3d.py \
    --data_dir /path/to/ADNI/dataset \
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
    --tag alzheimer_3d \
    --output ./output \
    --num-workers 4 \
    --log-interval 10 \
    --eval-interval 1
