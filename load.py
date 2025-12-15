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

    # Accept common image file extensions (png, jpg, jpeg, tif)
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    def _list_images(folder: Path) -> List[Path]:
        if not folder.exists():
            return []
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]
        return sorted(files, key=lambda p: p.name)

    img_paths = _list_images(img_dir)
    gt_paths = _list_images(gt_dir)

    if len(img_paths) == 0:
        raise RuntimeError(f"No train images found in {img_dir} (checked extensions: {', '.join(exts)})")
    if len(gt_paths) == 0:
        raise RuntimeError(f"No groundtruth masks found in {gt_dir} (checked extensions: {', '.join(exts)})")

    # Match images and masks by filename stem (robust to extra/unmatched files)
    img_map = {p.stem: p for p in img_paths}
    gt_map = {p.stem: p for p in gt_paths}

    common_stems = sorted(img_map.keys() & gt_map.keys())

    if len(common_stems) == 0:
        raise RuntimeError(f"No matching image/mask filename stems found in {img_dir} and {gt_dir}")

    matched_imgs = [img_map[s] for s in common_stems]
    matched_gts = [gt_map[s] for s in common_stems]

    # Warn about unmatched files to help the user clean the dataset
    imgs_only = sorted(set(img_map.keys()) - set(gt_map.keys()))
    gts_only = sorted(set(gt_map.keys()) - set(img_map.keys()))
    if imgs_only or gts_only:
        # Print a short summary (not raising) so training can proceed with matched pairs
        print(f"Warning: unmatched files found — images_only={len(imgs_only)}, masks_only={len(gts_only)}")
        if len(imgs_only) > 0:
            print(f"  examples images without mask: {imgs_only[:5]}")
        if len(gts_only) > 0:
            print(f"  examples masks without image: {gts_only[:5]}")

    return matched_imgs, matched_gts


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
