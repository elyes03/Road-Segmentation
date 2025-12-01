"""
Processing package for road segmentation.

This package contains:
- data_processing: Dataset and DataLoader creation
- training: loss functions and training/evaluation loops
- augmentations: online data augmentation utilities (optional)
"""

from .data_processing import RoadSegmentationDataset, create_train_val_dataloaders
from .training import DiceBCELoss, train_one_epoch, evaluate

__all__ = [
    "RoadSegmentationDataset",
    "create_train_val_dataloaders",
    "DiceBCELoss",
    "train_one_epoch",
    "evaluate",
]
