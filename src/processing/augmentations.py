import torch
from typing import Tuple, Sequence
import torchvision.transforms.functional as TF
import random

def random_augment_segmentation(
    images: torch.Tensor,
    masks: torch.Tensor,
    p_hflip: float = 0.5,
    p_vflip: float = 0.5,
    p_rot: float = 1,
    rot_angles: Sequence[int] = tuple(range(0, 360, 90)),
    p_brightness: float = 0.2,
    max_brightness_change: float = 0.3,
    p_contrast: float = 0.3,
    max_contrast_decrease: float = 0.3,
    p_noise: float = 0.2,
    noise_std: float = 0.03,
    p_blur: float = 0.3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simple random augmentations for segmentation (online).

    images: (B, 3, H, W) in [0,1]
    masks : (B, 1, H, W) in {0,1}
    """
    # keep a copy of originals if requested
    originals_images = images.clone()
    originals_masks = masks.clone()

    # Per-sample stochastic augmentations (applied independently per image)
    B = images.size(0)
    out_images = []
    out_masks = []

    for b in range(B):
        img = images[b]
        msk = masks[b]
        for i in range(10):
            imgf=img
            mskf=msk
            # Horizontal flip
            if torch.rand(1).item() < p_hflip:
                imgf = torch.flip(imgf, dims=[2])
                mskf = torch.flip(mskf, dims=[2])

            # Vertical flip
            if torch.rand(1).item() < p_vflip:
                imgf = torch.flip(imgf, dims=[1])
                mskf = torch.flip(mskf, dims=[1])
                

            # Random rotation by selectable angles (e.g. 0..315 in 45 deg steps)
            if torch.rand(1).item() < p_rot:
                angle = random.choice(rot_angles)
                imgf = TF.rotate(imgf, angle=angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
                mskf = TF.rotate(mskf, angle=angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
    
            # Brightness jitter
            if torch.rand(1).item() < p_brightness:
                delta = (2 * torch.rand(1).item() - 1.0) * max_brightness_change
                factor = 1.0 + delta
                imgf = imgf * factor
                imgf = torch.clamp(imgf, 0.0, 1.0)
    
            # Contrast decrease
            if torch.rand(1).item() < p_contrast:
                factor = 1.0 - max_contrast_decrease * torch.rand(1).item()
                imgf=(imgf - 0.5) * factor + 0.5
                imgf=imgf.clamp(0.0, 1.0)
                
            # Gaussian noise
            if torch.rand(1).item() < p_noise:
                imgf=imgf + noise_std * torch.randn_like(imgf)

            # Gaussian blur
            if torch.rand(1).item() < p_blur:
                imgf = TF.gaussian_blur(imgf, kernel_size=3, sigma=1.0)


            out_images.append(imgf)
            out_masks.append(mskf)   


    imagesfinal = torch.stack(out_images, dim=0)
    masksfinal = torch.stack(out_masks, dim=0)
    
    imagesfinal = torch.cat([originals_images,imagesfinal], dim=0)
    masksfinal = torch.cat([originals_masks, masksfinal], dim=0)

    return imagesfinal, masksfinal