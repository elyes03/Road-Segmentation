from pathlib import Path
from typing import Sequence, Optional, Dict, Any, Tuple, List
import random
from typing import Sequence, Optional, Dict, Any, Tuple, List, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
from PIL import Image

from src.helpers.load import (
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
            "image": tensor of shape (3, H, W), float32 ImageNet-normalized
            "mask":  tensor of shape (1, H, W), float32 in {0.0, 1.0}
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
        img_np = load_image(img_path)  # (H, W, 3), float32 [0,1]

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous().float()  # (3,H,W)

        # ImageNet normalization expected by pretrained backbones
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=img_tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=img_tensor.dtype).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        sample: Dict[str, Any] = {"image": img_tensor}

        if self.mask_paths is not None:
            mask_path = self.mask_paths[idx]
            mask_np = load_mask(mask_path)  # (H, W), uint8 {0,1}
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).float()  # (1,H,W)
            sample["mask"] = mask_tensor

        return sample


def _external_color_mask_to_binary_road(mask_rgb: np.ndarray) -> np.ndarray:
    """
    External mask format:
      - BLUE  = road
      - RED   = buildings 
      - WHITE = background 

    Returns: (H,W) uint8 in {0,1}.
    """
    r = mask_rgb[..., 0].astype(np.int16)
    g = mask_rgb[..., 1].astype(np.int16)
    b = mask_rgb[..., 2].astype(np.int16)

    # Robust "blue" detection
    road = (b >= 150) & (r <= 120) & (g <= 120)
    return road.astype(np.uint8)

class ExternalDataset(Dataset):
    """
      - Multi-Scale Random Resize (keeps aspect ratio)
      - Random Crop to 400x400
      - Mask resized with NEAREST
      - Converts RGB label map to binary road mask (blue -> 1)
    """
    def __init__(
        self,
        root_dir: Union[str, Path],
        crop_size: int = 400,
        max_items: Optional[int] = None,
        scale_max: float = 1.0,
        scale_min_floor: float = 0.15,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.root = Path(root_dir)
        self.crop_size = int(crop_size)
        self.scale_max = float(scale_max)
        self.scale_min_floor = float(scale_min_floor)
        self.rng = random.Random(seed)

        if not self.root.exists():
            raise RuntimeError(f"External data directory not found: {self.root}")

        img_paths = sorted(self.root.glob("*_image.png"))
        pairs: List[Tuple[Path, Path]] = []
        for img_p in img_paths:
            lab_p = img_p.with_name(img_p.name.replace("_image.png", "_labels.png"))
            if lab_p.exists():
                pairs.append((img_p, lab_p))

        if max_items is not None:
            pairs = pairs[: int(max_items)]

        if not pairs:
            raise RuntimeError(
                f"No pairs found in {self.root}. Expected files like: chicago1_image.png / chicago1_labels.png"
            )

        self.pairs = pairs

        # ImageNet normalization constants
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, lab_path = self.pairs[idx]

        img = Image.open(img_path).convert("RGB")
        lab = Image.open(lab_path).convert("RGB")

        w, h = img.size
        cs = self.crop_size

        # Ensure resized image is at least crop_size on both sides
        s_min_needed = max(cs / w, cs / h)
        s_min = max(s_min_needed, self.scale_min_floor)
        s_max = max(s_min, self.scale_max)

        s = self.rng.uniform(s_min, s_max)
        new_w = int(round(w * s))
        new_h = int(round(h * s))

        img = img.resize((new_w, new_h), resample=Image.BILINEAR)
        lab = lab.resize((new_w, new_h), resample=Image.NEAREST)

        # Random crop 400x400
        left = 0 if new_w == cs else self.rng.randint(0, new_w - cs)
        top = 0 if new_h == cs else self.rng.randint(0, new_h - cs)

        img = img.crop((left, top, left + cs, top + cs))
        lab = lab.crop((left, top, left + cs, top + cs))

        # Convert label RGB -> binary road mask 
        lab_np = np.asarray(lab, dtype=np.uint8)                 # (H,W,3)
        road = _external_color_mask_to_binary_road(lab_np)       # (H,W) {0,1}

        # Image to tensor + normalize
        img_np = np.asarray(img, dtype=np.float32) / 255.0       # (H,W,3)
        img_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous().float()
        img_t = (img_t - self.mean) / self.std

        mask_t = torch.from_numpy(road).unsqueeze(0).float()     # (1,H,W) {0,1}

        return {"image": img_t, "mask": mask_t}

def create_train_val_dataloaders(
    batch_size: int = 4,
    val_ratio: float = 0.2,
    seed: int = 42,
    external_data_dir: Optional[str] = None,
    external_max_items: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for training and validation.

    Clean logic:
      - Validation split comes from the original dataset and the external dataset.
      - External dataset is split into train/val using the same val ratio.
      - Train and val loaders use base + external.
    """
    img_paths, mask_paths = get_train_paths()
    full_base = RoadSegmentationDataset(img_paths, mask_paths)

    n_total = len(full_base)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    base_train, base_val = random_split(full_base, lengths=[n_train, n_val], generator=generator)
    train_dataset = base_train
    val_dataset = base_val

    # Add external dataset to both training and validation 
    if external_data_dir is not None and str(external_data_dir).strip() != "":
        external_ds = ExternalDataset(
            root_dir=external_data_dir,
            crop_size=400,
            max_items=external_max_items,
            seed=seed,
        )

        n_ext = len(external_ds)
        n_ext_val = int(n_ext * val_ratio)
        n_ext_train = n_ext - n_ext_val

        # Avoid empty external_val 
        if n_ext_val == 0 and n_ext > 1:
            n_ext_val = 1
            n_ext_train = n_ext - 1

        # Independent split for external dataset
        ext_generator = torch.Generator().manual_seed(seed + 1)
        external_train, external_val = random_split(
            external_ds, lengths=[n_ext_train, n_ext_val], generator=ext_generator
        )

        train_dataset = ConcatDataset([base_train, external_train])
        val_dataset = ConcatDataset([base_val, external_val])

        print(f"[Data] Total train: {len(train_dataset)}")
        print(f"[Data] Total val:   {len(val_dataset)}")
    else:
        print(f"[Data] Base train: {len(train_dataset)}")
        print(f"[Data] Validation: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader