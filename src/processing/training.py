from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class DiceBCELoss(nn.Module):
    """
    Combination of BCEWithLogitsLoss + Dice loss.
    - Input: raw logits of shape (B, 1, H, W)
    - Target: masks of shape (B, 1, H, W) with values in {0, 1}
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    @staticmethod
    def dice_coefficient(
        probs: torch.Tensor,
        targets: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """
        Compute Dice coefficient for a batch.
        probs   : (B, 1, H, W) in [0,1]
        targets : (B, 1, H, W) in {0,1}
        """
        # Flatten per sample: (B, 1, H, W) -> (B, H*W)
        probs_flat = probs.contiguous().view(probs.size(0), -1)
        targets_flat = targets.contiguous().view(targets.size(0), -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + eps) / (union + eps)
        return dice.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined BCE + Dice loss.
        """
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        dice = self.dice_coefficient(probs, targets)
        dice_loss = 1.0 - dice

        loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        return loss


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    augment_fn=None
) -> float:
    """
    Train model for ONE epoch on the given dataloader.

    Returns
    -------
    float
        Average training loss over all samples of the epoch.
    """
    model.train()
    running_loss = 0.0
    n_samples = 0

    for batch in dataloader:
        images = batch["image"].to(device)   # (B, 3, H, W)
        masks = batch["mask"].to(device)     # (B, 1, H, W)

        if augment_fn is not None:
            images, masks = augment_fn(images, masks)

        optimizer.zero_grad()
        logits = model(images)               # (B, 1, H, W)

        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        n_samples += batch_size

    avg_loss = running_loss / max(n_samples, 1)
    return avg_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Evaluate model on a validation or test dataloader.

    Returns a dict with:
        - "loss"
        - "precision"
        - "recall"
        - "f1"
        - "iou"  (Intersection over Union)
    """
    # We'll compute patch-level metrics that mimic the submission logic:
    # - For each image, split into patches of size 16
    # - A patch is labeled foreground if mean(patch) > patch_fg_threshold (default 0.25)
    # The `threshold` arg is left for pixel-level binarization if needed, but
    # for patch-F1 we operate on probabilities directly (mean(prob_patch) > patch_fg_threshold).
    model.eval()
    total_loss = 0.0
    n_samples = 0

    # Global TP / FP / FN for patch-level F1
    total_tp = 0
    total_fp = 0
    total_fn = 0

    patch_size = 16
    patch_fg_threshold = 0.25

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)
        loss = loss_fn(logits, masks)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        n_samples += batch_size

        # Convert logits -> probabilities
        probs = torch.sigmoid(logits).cpu().numpy()  # (B,1,H,W) in [0,1]
        masks_np = masks.cpu().numpy()               # (B,1,H,W) in {0, 1}

        # For each image in the batch, iterate patches like mask_to_submission
        B = probs.shape[0]
        for b in range(B):
            prob_img = probs[b, 0]  # (H,W) in [0,1]
            gt_img = masks_np[b, 0]  # (H,W) in {0,1}
            H, W = prob_img.shape
            for j in range(0, W, patch_size):
                for i in range(0, H, patch_size):
                    pred_patch = prob_img[i : i + patch_size, j : j + patch_size]
                    gt_patch = gt_img[i : i + patch_size, j : j + patch_size]

                    # Patch foreground label: mean(patch) > threshold
                    # For predictions: use probability threshold (0.25)
                    # For groundtruth: binary patches {0,1} -> label based on mean > 0.25
                    pred_label = 1 if pred_patch.mean() > patch_fg_threshold else 0
                    gt_label = 1 if gt_patch.mean() > patch_fg_threshold else 0

                    if pred_label == 1 and gt_label == 1:
                        total_tp += 1
                    elif pred_label == 1 and gt_label == 0:
                        total_fp += 1
                    elif pred_label == 0 and gt_label == 1:
                        total_fn += 1

    avg_loss = total_loss / max(n_samples, 1)

    # Avoid division by zero
    eps = 1e-8
    precision = total_tp / (total_tp + total_fp + eps)
    recall = total_tp / (total_tp + total_fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    # IoU = TP / (TP + FP + FN)
    iou = total_tp / (total_tp + total_fp + total_fn + eps)

    return {
        "loss": float(avg_loss),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }
