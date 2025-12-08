import torch
from typing import Tuple

def random_augment_segmentation(
    images: torch.Tensor,
    masks: torch.Tensor,
    p_hflip: float = 0.5,
    p_vflip: float = 0.0,
    p_rot90: float = 0.3,
    p_brightness: float = 0.3,
    max_brightness_change: float = 0.2,
    p_contrast: float = 0.3,
    max_contrast_decrease: float = 0.2,
    p_noise: float = 0.3,
    noise_std: float = 0.03,
    p_blur: float = 0.2,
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

        # ----- contrast decrease (global, for whole batch) -----
    if torch.rand(1).item() < p_contrast:
        # factor in [1 - max_contrast_decrease, 1]
        factor = 1.0 - max_contrast_decrease * torch.rand(1).item()
        # (B,3,H,W) version of (image - 0.5) * factor + 0.5
        images = (images - 0.5) * factor + 0.5
        images = images.clamp(0.0, 1.0)

    # ----- gaussian noise -----
    if torch.rand(1).item() < p_noise:
        images = images + noise_std * torch.randn_like(images)
        images = images.clamp(0.0, 1.0)

    # ----- gaussian blur -----
    if torch.rand(1).item() < p_blur:
        # TF.gaussian_blur expects (C,H,W), so we apply per image
        B = images.size(0)
        blurred = []
        for b in range(B):
            blurred_img = TF.gaussian_blur(images[b], kernel_size=3, sigma=1.0)
            blurred.append(blurred_img)
        images = torch.stack(blurred, dim=0)

    return images, masks
