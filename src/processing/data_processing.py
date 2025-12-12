from pathlib import Path
from typing import Sequence, Optional, Dict, Any, Tuple

import torch
from torch.utils.data import Dataset, DataLoader, random_split
# from augmentations import random_augment_segmentation2

from helpers.load import (
    get_train_paths,
    get_test_paths,
    load_image,
    load_mask,
)


class RoadSegmentationDataset(Dataset):
    """
    PyTorch Dataset for road segmentation.

    Each item is:
        {
            "image": tensor of shape (3, H, W), float32 in [0, 1]
            "mask":  tensor of shape (1, H, W), float32 in {0, 0.0, 1.0}
            "img_path": Path to the original image file
        }
    """

    def __init__(
        self,
        img_paths: Sequence[Path],
        mask_paths: Optional[Sequence[Path]] = None,
    ) -> None:
        super().__init__()

        self.img_paths = list(img_paths)
        self.mask_paths = list(mask_paths) if mask_paths is not None else None

        if self.mask_paths is not None:
            if len(self.img_paths) != len(self.mask_paths):
                raise ValueError(
                    f"img_paths ({len(self.img_paths)}) and mask_paths "
                    f"({len(self.mask_paths)}) must have the same length"
                )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.img_paths[idx]
        img_np = load_image(img_path)              # (H, W, 3), float32 [0,1]

        # Convert to tensor and change to (C, H, W)
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
        img_tensor = img_tensor.float()            # (3, H, W)

        # ImageNet normalization expected by pretrained backbones
        # mean/std taken from ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=img_tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=img_tensor.dtype).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        sample: Dict[str, Any] = {
            "image": img_tensor,
        }

        if self.mask_paths is not None:
            mask_path = self.mask_paths[idx]
            mask_np = load_mask(mask_path)        # (H, W), uint8 {0,1}
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).float()
            # shape: (1, H, W), float32 {0.0, 1.0}

            sample["mask"] = mask_tensor

        return sample
        

def create_train_val_dataloaders(
    batch_size: int = 4,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for training and validation.

    We:
      - get all training image/mask paths
      - wrap them in a RoadSegmentationDataset
      - split that dataset into train/val subsets (by image, not by patch)
      - build DataLoaders

    Parameters
    ----------
    batch_size : int
        Number of images per batch.
    val_ratio : float
        Fraction of images to put in the validation set.
        For 100 images and val_ratio=0.2 -> 80 train, 20 val.
    seed : int
        Random seed for reproducible splitting.

    Returns
    -------
    train_loader, val_loader : DataLoader, DataLoader
    """
    img_paths, mask_paths = get_train_paths()
    full_dataset = RoadSegmentationDataset(img_paths, mask_paths)

    n_total = len(full_dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_dataset,
        lengths=[n_train, n_val],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,   # augmenter si l'OS le supporte
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader


