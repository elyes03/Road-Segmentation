import torch
from typing import Tuple, Sequence
import torchvision.transforms.functional as TF

def random_augment_segmentation(
    images: torch.Tensor,
    masks: torch.Tensor,
    p_hflip: float = 1,
    p_vflip: float = 1,
    p_rot: float = 1,
    rot_angles: Sequence[int] = tuple(range(0, 360, 45)),
    p_brightness: float = 0.2,
    max_brightness_change: float = 0.2,
    p_contrast: float = 0.2,
    max_contrast_decrease: float = 0.3,
    p_noise: float = 0.4,
    noise_std: float = 0.03,
    p_blur: float = 0.3,
    per_sample: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simple random augmentations for segmentation (online).

    images: (B, 3, H, W) in [0,1]
    masks : (B, 1, H, W) in {0,1}
    """
    # If per_sample==False, fall back to previous batch-level behavior
    if not per_sample:
        # Horizontal flip
        if torch.rand(1).item() < p_hflip:
            images = torch.flip(images, dims=[3])
            masks = torch.flip(masks, dims=[3])

        # Vertical flip
        if torch.rand(1).item() < p_vflip:
            images = torch.flip(images, dims=[2])
            masks = torch.flip(masks, dims=[2])

        # Random rotation by selectable angles (e.g. 0..315 in 45 deg steps)
        if torch.rand(1).item() < p_rot:
            idx = torch.randint(0, len(rot_angles), (1,)).item()
            angle = float(rot_angles[idx])
            B = images.size(0)
            rotated_imgs = []
            rotated_msks = []
            for b in range(B):
                im = TF.rotate(images[b], angle=angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
                mk = TF.rotate(masks[b], angle=angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
                rotated_imgs.append(im)
                rotated_msks.append(mk)
            images = torch.stack(rotated_imgs, dim=0)
            masks = torch.stack(rotated_msks, dim=0)

        # Brightness jitter
        if torch.rand(1).item() < p_brightness:
            delta = (2 * torch.rand(1).item() - 1.0) * max_brightness_change
            factor = 1.0 + delta
            images = images * factor
            images = torch.clamp(images, 0.0, 1.0)

        # contrast decrease (global, for whole batch)
        if torch.rand(1).item() < p_contrast:
            factor = 1.0 - max_contrast_decrease * torch.rand(1).item()
            images = (images - 0.5) * factor + 0.5
            images = images.clamp(0.0, 1.0)

        # gaussian noise
        if torch.rand(1).item() < p_noise:
            images = images + noise_std * torch.randn_like(images)
            images = images.clamp(0.0, 1.0)

        # gaussian blur
        if torch.rand(1).item() < p_blur:
            B = images.size(0)
            blurred = []
            for b in range(B):
                blurred_img = TF.gaussian_blur(images[b], kernel_size=3, sigma=1.0)
                blurred.append(blurred_img)
            images = torch.stack(blurred, dim=0)

        return images, masks

    # Per-sample stochastic augmentations (applied independently per image)
    B = images.size(0)
    out_images = []
    out_masks = []

    for b in range(B):
        img = images[b]
        msk = masks[b]

        # Horizontal flip
        if torch.rand(1).item() < p_hflip:
            img = torch.flip(img, dims=[2])
            msk = torch.flip(msk, dims=[2])

        # Vertical flip
        if torch.rand(1).item() < p_vflip:
            img = torch.flip(img, dims=[1])
            msk = torch.flip(msk, dims=[1])

        # Random rotation by selectable angles (e.g. 0..315 in 45 deg steps)
        if torch.rand(1).item() < p_rot:
            idx = torch.randint(0, len(rot_angles), (1,)).item()
            angle = float(rot_angles[idx])
            img = TF.rotate(img, angle=angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            msk = TF.rotate(msk, angle=angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)

        # Brightness jitter
        if torch.rand(1).item() < p_brightness:
            delta = (2 * torch.rand(1).item() - 1.0) * max_brightness_change
            factor = 1.0 + delta
            img = img * factor
            img = torch.clamp(img, 0.0, 1.0)

        # Contrast decrease
        if torch.rand(1).item() < p_contrast:
            factor = 1.0 - max_contrast_decrease * torch.rand(1).item()
            img = (img - 0.5) * factor + 0.5
            img = img.clamp(0.0, 1.0)

        # Gaussian noise
        if torch.rand(1).item() < p_noise:
            img = img + noise_std * torch.randn_like(img)
            img = img.clamp(0.0, 1.0)

        # Gaussian blur
        if torch.rand(1).item() < p_blur:
            img = TF.gaussian_blur(img, kernel_size=3, sigma=1.0)

        out_images.append(img)
        out_masks.append(msk)

    images = torch.stack(out_images, dim=0)
    masks = torch.stack(out_masks, dim=0)

    return images, masks
