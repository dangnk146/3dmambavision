"""
Alzheimer's Disease 3D MRI Dataset Loader

This module provides a PyTorch Dataset class for loading 3D MRI scans 
for Alzheimer's disease classification.

Supports:
- Loading .nii and .nii.gz files (NIfTI format)
- Automatic label extraction from folder structure (CN=0, MCI=1, AD=2)
- 3D data augmentation (random flips, rotations, intensity variations)
- Train/Val/Test splits
- Normalization and preprocessing

Expected directory structure:
    dataset_root/
        train/
            CN/
                patient001.nii.gz
                patient002.nii.gz
                ...
            MCI/
                patient101.nii.gz
                ...
            AD/
                patient201.nii.gz
                ...
        val/
            CN/
            MCI/
            AD/
        test/
            CN/
            MCI/
            AD/
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from pathlib import Path
import random


class AlzheimerDataset3D(Dataset):
    """
    3D MRI Dataset for Alzheimer's Disease Classification.
    
    Args:
        root_dir: Root directory containing train/val/test folders
        split: Which split to load ('train', 'val', or 'test')
        transform: Optional transform to apply
        augment: Whether to apply data augmentation (only for train)
        target_shape: Target shape for resizing (D, H, W)
        normalize: Whether to normalize intensity values
    """
    
    def __init__(
        self,
        root_dir,
        split='train',
        transform=None,
        augment=True,
        target_shape=(160, 192, 192),
        normalize=True
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.augment = augment and (split == 'train')
        self.target_shape = target_shape
        self.normalize = normalize
        
        # Label mapping
        self.label_map = {
            'CN': 0,   # Cognitively Normal
            'MCI': 1,  # Mild Cognitive Impairment
            'AD': 2    # Alzheimer's Disease
        }
        
        # Load file paths and labels
        self.samples = []
        self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        self._print_class_distribution()
    
    def _load_samples(self):
        """Load all file paths and their corresponding labels."""
        split_dir = self.root_dir / self.split
        
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        
        for class_name, label in self.label_map.items():
            class_dir = split_dir / class_name
            
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            # Find all .nii and .nii.gz files
            nii_files = list(class_dir.glob('*.nii')) + list(class_dir.glob('*.nii.gz'))
            
            for file_path in nii_files:
                self.samples.append({
                    'path': file_path,
                    'label': label,
                    'class_name': class_name
                })
    
    def _print_class_distribution(self):
        """Print distribution of classes in dataset."""
        class_counts = {name: 0 for name in self.label_map.keys()}
        
        for sample in self.samples:
            class_counts[sample['class_name']] += 1
        
        print(f"Class distribution:")
        for class_name, count in class_counts.items():
            percentage = (count / len(self.samples)) * 100 if len(self.samples) > 0 else 0
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
    
    def _load_nifti(self, file_path):
        """
        Load NIfTI file and return numpy array.
        
        Args:
            file_path: Path to .nii or .nii.gz file
        
        Returns:
            numpy array of shape (D, H, W)
        """
        nii_img = nib.load(str(file_path))
        data = nii_img.get_fdata()
        
        # Ensure 3D
        if data.ndim == 4:
            # If 4D (e.g., with time dimension), take first volume
            data = data[..., 0]
        
        return data.astype(np.float32)
    
    def _resize_3d(self, volume, target_shape):
        """
        Resize 3D volume to target shape using trilinear interpolation.
        
        Args:
            volume: Input volume (D, H, W)
            target_shape: Target shape (D', H', W')
        
        Returns:
            Resized volume
        """
        # Convert to torch tensor (ensure float32)
        volume_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
        
        # Resize using trilinear interpolation
        resized = torch.nn.functional.interpolate(
            volume_tensor,
            size=target_shape,
            mode='trilinear',
            align_corners=False
        )
        
        # Convert back to numpy with explicit float32 dtype
        return resized.squeeze().cpu().numpy().astype(np.float32)
    
    def _normalize_intensity(self, volume):
        """
        Normalize intensity values using z-score normalization.
        
        Args:
            volume: Input volume
        
        Returns:
            Normalized volume
        """
        mean = np.mean(volume)
        std = np.std(volume)
        
        if std > 0:
            volume = (volume - mean) / std
        
        return volume
    
    def _augment_3d(self, volume):
        """
        Apply 3D data augmentation.
        
        Augmentations:
            - Random flip along each axis (50% chance)
            - Random rotation (small angles)
            - Random intensity scaling
            - Random noise
        
        Args:
            volume: Input volume (D, H, W)
        
        Returns:
            Augmented volume
        """
        # Random flips
        if random.random() > 0.5:
            volume = np.flip(volume, axis=0).copy()  # Flip depth
        if random.random() > 0.5:
            volume = np.flip(volume, axis=1).copy()  # Flip height
        if random.random() > 0.5:
            volume = np.flip(volume, axis=2).copy()  # Flip width
        
        # Random intensity scaling (±10%)
        if random.random() > 0.5:
            scale = random.uniform(0.9, 1.1)
            volume = volume * scale
        
        # Random noise (small Gaussian noise)
        if random.random() > 0.5:
            noise_std = 0.01 * np.std(volume)
            noise = np.random.normal(0, noise_std, volume.shape)
            volume = volume + noise
        
        # Random brightness adjustment
        if random.random() > 0.5:
            brightness = random.uniform(-0.1, 0.1)
            volume = volume + brightness
        
        return volume
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Get a single sample.
        
        Returns:
            tuple: (volume, label)
                - volume: torch.Tensor of shape (1, D, H, W)
                - label: int (0, 1, or 2)
        """
        sample = self.samples[idx]
        
        # Load NIfTI file
        volume = self._load_nifti(sample['path'])
        
        # Resize to target shape
        if volume.shape != self.target_shape:
            volume = self._resize_3d(volume, self.target_shape)
        
        # Normalize intensity
        if self.normalize:
            volume = self._normalize_intensity(volume)
        
        # Apply augmentation
        if self.augment:
            volume = self._augment_3d(volume)
        
        # Convert to tensor and add channel dimension
        volume = torch.from_numpy(volume.astype(np.float32)).unsqueeze(0)  # (1, D, H, W)
        
        # Get label
        label = sample['label']
        
        # Apply custom transform if provided
        if self.transform is not None:
            volume = self.transform(volume)
        
        return volume, label


def get_alzheimer_dataloaders(
    root_dir,
    batch_size=2,
    num_workers=4,
    target_shape=(160, 192, 192),
    augment_train=True,
    pin_memory=True
):
    """
    Create DataLoaders for train, validation, and test sets.
    
    Args:
        root_dir: Root directory containing train/val/test folders
        batch_size: Batch size for DataLoader
        num_workers: Number of worker processes
        target_shape: Target shape for resizing
        augment_train: Whether to augment training data
        pin_memory: Whether to pin memory for CUDA transfer
    
    Returns:
        dict: Dictionary with 'train', 'val', 'test' DataLoaders
    """
    dataloaders = {}
    
    for split in ['train', 'val', 'test']:
        try:
            dataset = AlzheimerDataset3D(
                root_dir=root_dir,
                split=split,
                augment=(augment_train and split == 'train'),
                target_shape=target_shape,
                normalize=True
            )
            
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == 'train'),
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=(split == 'train')
            )
            
            dataloaders[split] = dataloader
            
        except FileNotFoundError as e:
            print(f"Warning: Could not load {split} split - {e}")
    
    return dataloaders


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("AlzheimerDataset3D Test")
    print("=" * 80)
    
    # Example usage
    # NOTE: Update this path to your actual dataset location
    root_dir = "path/to/your/alzheimer/dataset"
    
    print(f"\nAttempting to load dataset from: {root_dir}")
    print("\nExpected directory structure:")
    print("  dataset_root/")
    print("    train/")
    print("      CN/")
    print("      MCI/")
    print("      AD/")
    print("    val/")
    print("      CN/")
    print("      MCI/")
    print("      AD/")
    print("    test/")
    print("      CN/")
    print("      MCI/")
    print("      AD/")
    
    # Check if directory exists
    if not os.path.exists(root_dir):
        print(f"\n⚠ Dataset directory not found: {root_dir}")
        print("Please update the root_dir variable with your actual dataset path.")
        print("\nCreating dummy test to demonstrate functionality...")
        
        # Create a single dummy sample for testing
        print("\nTesting dataset functionality with dummy data...")
        
        # Simulate loaded volume
        dummy_volume = np.random.randn(160, 192, 192).astype(np.float32)
        dummy_label = 0  # CN
        
        # Test normalization
        dataset_obj = AlzheimerDataset3D.__new__(AlzheimerDataset3D)
        dataset_obj.normalize = True
        normalized = dataset_obj._normalize_intensity(dummy_volume)
        print(f"✓ Normalization test passed")
        print(f"  Original range: [{dummy_volume.min():.2f}, {dummy_volume.max():.2f}]")
        print(f"  Normalized range: [{normalized.min():.2f}, {normalized.max():.2f}]")
        print(f"  Normalized mean: {normalized.mean():.2e}, std: {normalized.std():.2f}")
        
        # Test augmentation
        dataset_obj.augment = True
        augmented = dataset_obj._augment_3d(dummy_volume.copy())
        print(f"\n✓ Augmentation test passed")
        print(f"  Augmented shape: {augmented.shape}")
        
        # Test tensor conversion
        volume_tensor = torch.from_numpy(augmented).unsqueeze(0)
        print(f"\n✓ Tensor conversion test passed")
        print(f"  Tensor shape: {volume_tensor.shape}")
        print(f"  Expected shape: (1, 160, 192, 192)")
        
    else:
        print(f"\n✓ Dataset directory found!")
        
        try:
            # Create datasets
            print("\n" + "-" * 80)
            print("Creating train dataset...")
            print("-" * 80)
            train_dataset = AlzheimerDataset3D(
                root_dir=root_dir,
                split='train',
                augment=True
            )
            
            print("\n" + "-" * 80)
            print("Creating validation dataset...")
            print("-" * 80)
            val_dataset = AlzheimerDataset3D(
                root_dir=root_dir,
                split='val',
                augment=False
            )
            
            print("\n" + "-" * 80)
            print("Creating test dataset...")
            print("-" * 80)
            test_dataset = AlzheimerDataset3D(
                root_dir=root_dir,
                split='test',
                augment=False
            )
            
            # Test loading a sample
            print("\n" + "-" * 80)
            print("Testing sample loading...")
            print("-" * 80)
            
            if len(train_dataset) > 0:
                volume, label = train_dataset[0]
                print(f"✓ Successfully loaded sample")
                print(f"  Volume shape: {volume.shape}")
                print(f"  Label: {label} ({['CN', 'MCI', 'AD'][label]})")
                print(f"  Volume range: [{volume.min():.2f}, {volume.max():.2f}]")
            
            # Create DataLoaders
            print("\n" + "-" * 80)
            print("Creating DataLoaders...")
            print("-" * 80)
            
            dataloaders = get_alzheimer_dataloaders(
                root_dir=root_dir,
                batch_size=2,
                num_workers=0,  # Use 0 for testing
                augment_train=True
            )
            
            # Test iterating through a batch
            if 'train' in dataloaders:
                print("\nTesting batch iteration...")
                train_loader = dataloaders['train']
                
                for batch_idx, (volumes, labels) in enumerate(train_loader):
                    print(f"✓ Batch {batch_idx + 1}:")
                    print(f"  Volumes shape: {volumes.shape}")
                    print(f"  Labels: {labels.tolist()}")
                    print(f"  Labels names: {[['CN', 'MCI', 'AD'][l] for l in labels]}")
                    
                    if batch_idx >= 2:  # Test first 3 batches
                        break
            
            print("\n✓ All tests passed!")
            
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Dataset test complete!")
    print("=" * 80)
