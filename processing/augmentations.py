import torch
from typing import Tuple

def random_augment_segmentation(
    images: torch.Tensor,
    masks: torch.Tensor,
    p_hflip: float = 0.5,
    p_vflip: float = 0.0,
    p_rot90: float = 0.5,
    p_brightness: float = 0.3,
    max_brightness_change: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simple random augmentations for segmentation (online).

    images: (B, 3, H, W) in [0,1]
    masks : (B, 1, H, W) in {0,1}
    """
    # Horizontal flip
    if torch.rand(1).item() < p_hflip:
        images = torch.flip(images, dims=[3])
        masks = torch.flip(masks, dims=[3])

    # Vertical flip
    if torch.rand(1).item() < p_vflip:
        images = torch.flip(images, dims=[2])
        masks = torch.flip(masks, dims=[2])

    # Random rotation by 0, 90, 180, 270 degrees
    if torch.rand(1).item() < p_rot90:
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            images = torch.rot90(images, k=k, dims=(2, 3))
            masks = torch.rot90(masks, k=k, dims=(2, 3))

    # Brightness jitter
    if torch.rand(1).item() < p_brightness:
        delta = (2 * torch.rand(1).item() - 1.0) * max_brightness_change
        factor = 1.0 + delta
        images = images * factor
        images = torch.clamp(images, 0.0, 1.0)

    return images, masks
