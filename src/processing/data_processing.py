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
    
# from typing import Sequence, Optional, Dict, Any, Type
# from pathlib import Path
# import torch
# from torch.utils.data import Dataset

# def get_modified_dataset(base_dataset_cls: Type[Dataset]):
#     """
#     Wrap a dataset class (e.g. RoadSegmentationDataset) and
#     add online augmentations for road segmentation.
#     """

#     class ModifiedDataset(base_dataset_cls):
#         def __init__(
#             self,
#             img_paths: Sequence[Path],
#             mask_paths: Optional[Sequence[Path]] = None,
#             # augmentation params:
#             p_hflip: float = 0.5,
#             p_vflip: float = 0.0,
#             p_rot90: float = 0.5,
#             max_shift: int = 16,
#             p_contrast: float = 0.3,
#             max_contrast_decrease: float = 0.5,
#             p_noise: float = 0.3,
#             noise_std: float = 0.05,
#             p_blur: float = 0.3,
#             **kwargs,
#         ) -> None:
#             super().__init__(img_paths=img_paths, mask_paths=mask_paths, **kwargs)

#             # store aug params
#             self.p_hflip = p_hflip
#             self.p_vflip = p_vflip
#             self.p_rot90 = p_rot90
#             self.max_shift = max_shift
#             self.p_contrast = p_contrast
#             self.max_contrast_decrease = max_contrast_decrease
#             self.p_noise = p_noise
#             self.noise_std = noise_std
#             self.p_blur = p_blur

#         def __getitem__(self, idx: int) -> Dict[str, Any]:
#             sample = super().__getitem__(idx)

#             image = sample["image"]      # (3, H, W)
#             mask = sample.get("mask", None)  # (1, H, W) or None

#             image, mask = random_augment_segmentation2(
#                 image,
#                 mask,
#                 p_hflip=self.p_hflip,
#                 p_vflip=self.p_vflip,
#                 p_rot90=self.p_rot90,
#                 max_shift=self.max_shift,
#                 p_contrast=self.p_contrast,
#                 max_contrast_decrease=self.max_contrast_decrease,
#                 p_noise=self.p_noise,
#                 noise_std=self.noise_std,
#                 p_blur=self.p_blur,
#             )

#             sample["image"] = image
#             if mask is not None:
#                 sample["mask"] = mask

#             return sample

#     return ModifiedDataset

    
    
    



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


