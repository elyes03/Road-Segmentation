# src/helpers/load.py

from pathlib import Path
from typing import List, Tuple
import re

import numpy as np
from PIL import Image


def get_project_root() -> Path:
    """
    Return the root directory of the project.
    This file is in src/helpers/, so we go two levels up.
    """
    return Path(__file__).resolve().parents[2]


def get_data_root() -> Path:
    """
    Return the path to the 'data' directory.
    """
    return get_project_root() / "data"


def get_train_paths() -> Tuple[List[Path], List[Path]]:
    """
    Return sorted lists of train image paths and corresponding mask paths.
    We assume:
        data/training/images/*.png
        data/training/groundtruth/*.png
    """
    data_root = get_data_root()
    train_dir = data_root / "training"
    img_dir = train_dir / "images"
    gt_dir = train_dir / "groundtruth"

    img_paths = sorted(img_dir.glob("*.png"))
    gt_paths = sorted(gt_dir.glob("*.png"))

    if len(img_paths) == 0:
        raise RuntimeError(f"No train images found in {img_dir}")
    if len(gt_paths) == 0:
        raise RuntimeError(f"No groundtruth masks found in {gt_dir}")
    if len(img_paths) != len(gt_paths):
        raise RuntimeError(
            f"Mismatch: {len(img_paths)} images vs {len(gt_paths)} masks"
        )

    return img_paths, gt_paths


def get_test_paths() -> List[Path]:
    """
    Return sorted list of test image paths.

    In the dataset, test images are inside folders:

        data/test_set_images/test_1/test_1.png
        data/test_set_images/test_2/test_2.png
        ...

    We go through each 'test_x' folder and pick the single .png file inside.
    """
    data_root = get_data_root()
    test_root = data_root / "test_set_images"

    if not test_root.exists():
        raise RuntimeError(f"Test root not found: {test_root}")

    all_paths = []
    def _folder_key(p: Path) -> int:
        m = re.search(r"(\d+)", p.name)
        return int(m.group(1)) if m else 0

    for folder in sorted(test_root.glob("test_*"), key=_folder_key):
        pngs = list(folder.glob("*.png"))
        if len(pngs) != 1:
            raise RuntimeError(
                f"Folder {folder} contains {len(pngs)} PNG files (expected 1)"
            )
        all_paths.append(pngs[0])

    if len(all_paths) == 0:
        raise RuntimeError(f"No test images found in {test_root}")

    return all_paths


def load_image(path: Path) -> np.ndarray:
    """
    Load an RGB image and convert it to a NumPy array of shape (H, W, 3)
    with float32 values in [0, 1].

    Parameters
    ----------
    path : Path
        Path to the .png image.

    Returns
    -------
    np.ndarray
        Image array of shape (H, W, 3), dtype float32 in [0, 1].
    """
    img = Image.open(path).convert("RGB")  # ensure 3 channels
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def load_mask(path: Path) -> np.ndarray:
    """
    Load a groundtruth mask and convert it to a binary NumPy array of shape (H, W).

    In the dataset, masks are black/white images:
        - 0   -> background
        - 255 -> road

    We map:
        - 0   -> 0
        - >0  -> 1

    Returns
    -------
    np.ndarray
        Binary mask of shape (H, W), dtype uint8 with values 0 or 1.
    """
    mask = Image.open(path)
    arr = np.asarray(mask, dtype=np.uint8)
    bin_arr = (arr > 0).astype(np.uint8)
    return bin_arr
