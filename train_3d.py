"""
3D MRI Training Script for Alzheimer's Disease Classification
CrossScanMamba_3D model with ADNI dataset
"""

import argparse
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
    print("Warning: TensorBoard not found or version incompatible. Logging will be disabled.")

# Import model and dataset
from models.cross_scan_mamba2_3d import cross_scan_mamba_3d_tiny, cross_scan_mamba_3d_small
from utils.alzheimer_dataset_3d import get_alzheimer_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description='3D MRI Training for Alzheimer Classification')
    
    # Dataset parameters
    parser.add_argument('--data_dir', type=str, required=True, 
                       help='Path to ADNI dataset root directory')
    parser.add_argument('--num-classes', type=int, default=3,
                       help='Number of classes (CN, MCI, AD)')
    parser.add_argument('--target-size', type=int, nargs=3, default=[160, 192, 192],
                       metavar='D H W', help='Target 3D volume size (D H W)')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='cross_scan_mamba_3d_small',
                       choices=['cross_scan_mamba_3d_tiny', 'cross_scan_mamba_3d_small'],
                       help='Model architecture')
    parser.add_argument('--pretrained', action='store_true', default=False,
                       help='Use pretrained model if available')
    parser.add_argument('--resume', type=str, default='',
                       help='Resume from checkpoint')
    
    # Training parameters
    parser.add_argument('--batch-size', type=int, default=2,
                       help='Batch size (reduce if OOM)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Optimizer parameters
    parser.add_argument('--opt', type=str, default='adamw',
                       choices=['adamw', 'adam', 'sgd'],
                       help='Optimizer')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--min-lr', type=float, default=1e-6,
                       help='Minimum learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.05,
                       help='Weight decay')
    parser.add_argument('--momentum', type=float, default=0.9,
                       help='SGD momentum')
    
    # Scheduler parameters
    parser.add_argument('--sched', type=str, default='cosine',
                       choices=['cosine', 'step', 'plateau'],
                       help='Learning rate scheduler')
    parser.add_argument('--warmup-epochs', type=int, default=5,
                       help='Warmup epochs')
    
    # Regularization
    parser.add_argument('--drop-path', type=float, default=0.1,
                       help='Drop path rate')
    parser.add_argument('--smoothing', type=float, default=0.1,
                       help='Label smoothing')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                       help='Gradient clipping norm')
    
    # Mixed precision
    parser.add_argument('--amp', action='store_true', default=False,
                       help='Use automatic mixed precision')
    
    # Logging and output
    parser.add_argument('--output', type=str, default='./output',
                       help='Output directory')
    parser.add_argument('--tag', type=str, default='exp',
                       help='Experiment tag')
    parser.add_argument('--log-interval', type=int, default=10,
                       help='Log every N batches')
    parser.add_argument('--eval-interval', type=int, default=1,
                       help='Evaluate every N epochs')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_model(args):
    """Create model."""
    if args.model == 'cross_scan_mamba_3d_tiny':
        model = cross_scan_mamba_3d_tiny(
            num_classes=args.num_classes,
            in_chans=1,
            drop_path_rate=args.drop_path
        )
    else:  # small
        model = cross_scan_mamba_3d_small(
            num_classes=args.num_classes,
            in_chans=1,
            drop_path_rate=args.drop_path
        )
    
    return model


def create_optimizer(args, model):
    """Create optimizer."""
    if args.opt == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999)
        )
    elif args.opt == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    else:  # sgd
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
    
    return optimizer


def create_scheduler(args, optimizer, num_batches_per_epoch):
    """Create learning rate scheduler."""
    if args.sched == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs - args.warmup_epochs,
            eta_min=args.min_lr
        )
    elif args.sched == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.1
        )
    else:  # plateau
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            min_lr=args.min_lr
        )
    
    # Warmup scheduler
    if args.warmup_epochs > 0:
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=args.warmup_epochs
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, scheduler],
            milestones=[args.warmup_epochs]
        )
    
    return scheduler


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, args, epoch, writer):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    start_time = time.time()
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(args.device)
        labels = labels.to(args.device)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if args.amp:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Logging
        if batch_idx % args.log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            acc = 100. * correct / total
            lr = optimizer.param_groups[0]['lr']
            
            print(f'Epoch: {epoch} [{batch_idx}/{len(dataloader)}] '
                  f'Loss: {avg_loss:.4f} | Acc: {acc:.2f}% | LR: {lr:.6f}')
            
            if writer is not None:
                step = epoch * len(dataloader) + batch_idx
                writer.add_scalar('Train/Loss', avg_loss, step)
                writer.add_scalar('Train/Acc', acc, step)
                writer.add_scalar('Train/LR', lr, step)
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    epoch_time = time.time() - start_time
    
    print(f'Epoch {epoch} Training Summary: '
          f'Loss={epoch_loss:.4f}, Acc={epoch_acc:.2f}%, Time={epoch_time:.1f}s')
    
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, dataloader, criterion, args, epoch, writer):
    """Validate model."""
    model.eval()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    # Per-class accuracy
    class_correct = [0] * args.num_classes
    class_total = [0] * args.num_classes
    
    for images, labels in dataloader:
        images = images.to(args.device)
        labels = labels.to(args.device)
        
        if args.amp:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Per-class accuracy
        for i in range(labels.size(0)):
            label = labels[i].item()
            class_correct[label] += (predicted[i] == labels[i]).item()
            class_total[label] += 1
    
    val_loss = total_loss / len(dataloader)
    val_acc = 100. * correct / total
    
    print(f'\nEpoch {epoch} Validation Summary:')
    print(f'Loss={val_loss:.4f}, Acc={val_acc:.2f}%')
    
    # Per-class accuracy
    class_names = ['CN', 'MCI', 'AD']
    for i in range(args.num_classes):
        if class_total[i] > 0:
            class_acc = 100. * class_correct[i] / class_total[i]
            print(f'{class_names[i]}: {class_acc:.2f}% ({class_correct[i]}/{class_total[i]})')
    
    if writer is not None:
        writer.add_scalar('Val/Loss', val_loss, epoch)
        writer.add_scalar('Val/Acc', val_acc, epoch)
        for i in range(args.num_classes):
            if class_total[i] > 0:
                class_acc = 100. * class_correct[i] / class_total[i]
                writer.add_scalar(f'Val/Acc_{class_names[i]}', class_acc, epoch)
    
    return val_loss, val_acc


def save_checkpoint(model, optimizer, scheduler, epoch, val_acc, args, is_best=False):
    """Save checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'val_acc': val_acc,
        'args': args,
    }
    
    # Save latest
    checkpoint_path = os.path.join(args.output, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    print(f'Saved checkpoint: {checkpoint_path}')
    
    # Save best
    if is_best:
        best_path = os.path.join(args.output, 'checkpoint_best.pth')
        torch.save(checkpoint, best_path)
        print(f'Saved BEST checkpoint: {best_path}')


def main():
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.output = os.path.join(args.output, f'{args.tag}_{timestamp}')
    os.makedirs(args.output, exist_ok=True)
    
    # Save args
    with open(os.path.join(args.output, 'args.txt'), 'w') as f:
        for key, value in vars(args).items():
            f.write(f'{key}: {value}\n')
    
    # Setup device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print('CUDA not available, using CPU')
        args.device = 'cpu'
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # Create dataloaders
    print(f'\nLoading dataset from: {args.data_dir}')
    dataloaders = get_alzheimer_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        target_shape=tuple(args.target_size),
        augment_train=True,
        pin_memory=(args.device == 'cuda')
    )
    
    print(f'Train samples: {len(dataloaders["train"].dataset)}')
    print(f'Val samples: {len(dataloaders["val"].dataset)}')
    print(f'Test samples: {len(dataloaders["test"].dataset)}')
    
    # Create model
    print(f'\nCreating model: {args.model}')
    model = create_model(args)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params / 1e6:.2f}M')
    print(f'Trainable parameters: {trainable_params / 1e6:.2f}M')
    
    # Create optimizer
    optimizer = create_optimizer(args, model)
    print(f'Optimizer: {args.opt}, LR: {args.lr}')
    
    # Create scheduler
    num_batches_per_epoch = len(dataloaders['train'])
    scheduler = create_scheduler(args, optimizer, num_batches_per_epoch)
    print(f'Scheduler: {args.sched}')
    
    # Create loss function with label smoothing
    if args.smoothing > 0:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.smoothing)
    else:
        criterion = nn.CrossEntropyLoss()
    criterion = criterion.to(device)
    
    # Create scaler for mixed precision
    scaler = GradScaler() if args.amp else None
    
    # TensorBoard writer
    if SummaryWriter is not None:
        writer = SummaryWriter(log_dir=os.path.join(args.output, 'logs'))
    else:
        writer = None
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_acc = 0.0
    
    if args.resume and os.path.isfile(args.resume):
        print(f'\nResuming from checkpoint: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('val_acc', 0.0)
        print(f'Resumed from epoch {start_epoch}, best val acc: {best_val_acc:.2f}%')
    
    # Training loop
    print(f'\n{"="*80}')
    print('Starting training...')
    print(f'{"="*80}\n')
    
    for epoch in range(start_epoch, args.epochs):
        print(f'\nEpoch {epoch}/{args.epochs-1}')
        print('-' * 80)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, dataloaders['train'], criterion, optimizer,
            scaler, args, epoch, writer
        )
        
        # Validate
        if (epoch + 1) % args.eval_interval == 0:
            val_loss, val_acc = validate(
                model, dataloaders['val'], criterion,
                args, epoch, writer
            )
            
            # Save checkpoint
            is_best = val_acc > best_val_acc
            if is_best:
                best_val_acc = val_acc
            
            save_checkpoint(model, optimizer, scheduler, epoch, val_acc, args, is_best)
        
        # Step scheduler
        if args.sched == 'plateau' and (epoch + 1) % args.eval_interval == 0:
            scheduler.step(val_acc)
        elif args.sched != 'plateau':
            scheduler.step()
    
    # Final test evaluation
    print(f'\n{"="*80}')
    print('Final Test Evaluation')
    print(f'{"="*80}')
    
    # Load best checkpoint
    best_checkpoint_path = os.path.join(args.output, 'checkpoint_best.pth')
    if os.path.exists(best_checkpoint_path):
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f'Loaded best checkpoint from epoch {checkpoint["epoch"]}')
    
    test_loss, test_acc = validate(
        model, dataloaders['test'], criterion,
        args, epoch=args.epochs, writer=None
    )
    
    print(f'\nFinal Test Results:')
    print(f'Loss: {test_loss:.4f}, Accuracy: {test_acc:.2f}%')
    
    # Save final results
    with open(os.path.join(args.output, 'results.txt'), 'w') as f:
        f.write(f'Best validation accuracy: {best_val_acc:.2f}%\n')
        f.write(f'Final test accuracy: {test_acc:.2f}%\n')
        f.write(f'Final test loss: {test_loss:.4f}\n')
    
    writer.close()
    print(f'\nTraining complete! Results saved to: {args.output}')


if __name__ == '__main__':
    main()
