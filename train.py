"""
Generic training script for road segmentation models.

Usage examples (from project root):

  python train.py --model unet_baseline --epochs 5
  python train.py --model unet_resnet34 --epochs 20 --batch_size 8 --lr 1e-4
  python train.py --model unet_efficientnet_b3 --epochs 30 --no_augment

This script:
  - sets up the data (train/val)
  - builds the selected model
  - trains for N epochs
  - evaluates on validation set each epoch
  - saves the best checkpoint (by F1 score) in checkpoints/.
"""

import argparse
import sys
from pathlib import Path
import random

import numpy as np
import torch

# ----- Make src/ importable -----
project_root = Path(__file__).resolve().parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.append(str(src_path))

# ----- Imports from our codebase -----
from processing.data_processing import create_train_val_dataloaders
from processing.training import DiceBCELoss, train_one_epoch, evaluate
from models import get_model

# Optional: online data augmentation (if you have processing/augmentations.py)
try:
    from processing.augmentations import random_augment_segmentation
except ImportError:
    random_augment_segmentation = None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train road segmentation models")

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "unet_baseline",
            "unet_resnet34",
            "dinknet34",
            "resunet_pp",
            "unet_efficientnet_b3",
        ],
        help="Model architecture to train.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for training.",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for the optimizer.",
    )

    parser.add_argument(
        "--encoder_lr",
        type=float,
        default=None,
        help="Optional learning rate for the encoder (if using a pretrained backbone). "
             "If omitted, set to 1% of --lr.",
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Fraction of training data used for validation (0 < val_ratio < 1).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    parser.add_argument(
        "--no_augment",
        action="store_true",
        help="Disable data augmentation during training.",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

     
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    
    print("Creating DataLoaders...")
    train_loader, val_loader = create_train_val_dataloaders(
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    
    print(f"Building model: {args.model}")
    model = get_model(args.model, in_channels=3, out_channels=1).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    
    loss_fn = DiceBCELoss()
    # By default encoder LR = 1% of decoder LR.
    encoder_params = [p for n, p in model.named_parameters() if 'encoder' in n]
    decoder_params = [p for n, p in model.named_parameters() if 'encoder' not in n]

    decoder_lr = args.lr
    encoder_lr = args.encoder_lr if args.encoder_lr is not None else args.lr * 0.1

    print(f"Optimizer LRs -> encoder: {encoder_lr:.1e}, decoder: {decoder_lr:.1e}")

    optimizer = torch.optim.AdamW(
        [
            {'params': encoder_params, 'lr': encoder_lr},
            {'params': decoder_params, 'lr': decoder_lr},
        ],
        weight_decay=1e-4,
    )

   
    ckpt_dir = project_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"{args.model}_best.pth"

    best_f1 = 0.0

    if args.no_augment or random_augment_segmentation is None:
        augment_fn = None
        if random_augment_segmentation is None:
            print("No online augmentation: processing/augmentations.py not found.")
        else:
            print("Data augmentation explicitly disabled (--no_augment).")
    else:
        augment_fn = random_augment_segmentation
        print("Using online data augmentation during training.")

    print("Start training...")
    for epoch in range(1, args.epochs + 1):
        # Train one epoch 
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            augment_fn=augment_fn,
        )

        # Evaluate on validation set 
        val_stats = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            threshold=0.5,
        )

        val_loss = val_stats["loss"]
        f1 = val_stats["f1"]
        iou = val_stats["iou"]

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"F1: {f1:.4f} | IoU: {iou:.4f}"
        )

        #  Save best checkpoint 
        if f1 > best_f1:
            best_f1 = f1
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_f1": best_f1,
                },
                best_ckpt_path,
            )
            print(f"  ↳ New best F1: {best_f1:.4f} (checkpoint saved to {best_ckpt_path})")

    print("Training finished.")
    print(f"Best F1 on validation: {best_f1:.4f}")
    print(f"Best model saved in: {best_ckpt_path}")


if __name__ == "__main__":
    main()
