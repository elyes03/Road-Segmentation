"""
Hyperparameter sweep script (batch size x learning rate).

This script automates short training runs for combinations of `batch_sizes` and
`lrs`, moves each run's best checkpoint to a unique filename, runs the
`tune_threshold.py` script on that checkpoint to compute the best pixel
threshold and patch-F1 on the validation set, and writes a CSV summary of
results.

Usage (dry-run):
  python hyperparam_sweep.py --model unet_efficientnet_b3 --batch_sizes 4 8 --lrs 1e-3 1e-4 --epochs 5

WARNING: This will launch multiple training runs (one per combination). Make
sure you have time and GPU resources. Start with small `--epochs` (e.g. 3-5)
for quick experiments.
"""

import argparse
from pathlib import Path
import argparse
from pathlib import Path
import subprocess
import sys
import shutil
import csv
import numpy as np
import torch

project_root = Path(__file__).resolve().parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.append(str(src_path))


def parse_args():
    p = argparse.ArgumentParser(description='Sweep batch sizes and learning rates and tune threshold')
    p.add_argument('--model', required=True)
    p.add_argument('--batch_sizes', nargs='+', type=int, required=True)
    p.add_argument('--lrs', nargs='+', type=float, required=True)
    p.add_argument('--epochs', type=int, default=5, help='Epochs per run (keep small for quick sweep)')
    p.add_argument('--val_ratio', type=float, default=0.2)
    p.add_argument('--runs_dir', type=str, default='sweep_runs', help='Directory to store run artifacts')
    p.add_argument('--dry_run', action='store_true', help='Only print commands without running')
    p.add_argument('--threshold_min', type=float, default=0.2)
    p.add_argument('--threshold_max', type=float, default=0.8)
    p.add_argument('--threshold_step', type=float, default=0.01)
    p.add_argument('--patch_size', type=int, default=16)
    p.add_argument('--patch_fg_threshold', type=float, default=0.25)
    return p.parse_args()


def run_cmd(cmd, dry_run=False):
    if dry_run:
        return 0
    ret = subprocess.run(cmd, shell=True)
    return ret.returncode


def compute_patch_f1_from_probs(probs_list, masks_list, pixel_threshold, patch_size=16, patch_fg_threshold=0.25):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for prob_img, gt_img in zip(probs_list, masks_list):
        pred_img = (prob_img >= pixel_threshold).astype(np.float32)
        H, W = pred_img.shape
        for j in range(0, W, patch_size):
            for i in range(0, H, patch_size):
                pred_patch = pred_img[i: i + patch_size, j: j + patch_size]
                gt_patch = gt_img[i: i + patch_size, j: j + patch_size]
                pred_label = 1 if pred_patch.mean() > patch_fg_threshold else 0
                gt_label = 1 if gt_patch.mean() > patch_fg_threshold else 0
                if pred_label == 1 and gt_label == 1:
                    total_tp += 1
                elif pred_label == 1 and gt_label == 0:
                    total_fp += 1
                elif pred_label == 0 and gt_label == 1:
                    total_fn += 1

    eps = 1e-8
    precision = total_tp / (total_tp + total_fp + eps)
    recall = total_tp / (total_tp + total_fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    return {"tp": int(total_tp), "fp": int(total_fp), "fn": int(total_fn), "precision": float(precision), "recall": float(recall), "f1": float(f1)}


def main():
    args = parse_args()
    runs_dir = project_root / args.runs_dir
    runs_dir.mkdir(exist_ok=True)

    summary_file = runs_dir / f'summary_{args.model}.csv'
    with open(summary_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['model', 'batch_size', 'lr', 'epochs', 'ckpt', 'best_threshold', 'best_f1', 'precision', 'recall'])

    for bs in args.batch_sizes:
        for lr in args.lrs:
            tag = f'{args.model}_bs{bs}_lr{lr}'.replace('.', 'p')

            
            print(f"Running: model={args.model} batch_size={bs} lr={lr} epochs={args.epochs}")

            train_cmd = f'"{sys.executable}" "{project_root / "train.py"}" --model {args.model} --epochs {args.epochs} --batch_size {bs} --lr {lr} --val_ratio {args.val_ratio}'

            ret = run_cmd(train_cmd, dry_run=args.dry_run)
            if ret != 0:
                continue

            default_ckpt = project_root / 'checkpoints' / f'{args.model}_best.pth'
            if not default_ckpt.exists():
                continue

            run_ckpt = project_root / 'checkpoints' / f'{tag}_best.pth'
            if not args.dry_run:
                shutil.move(str(default_ckpt), str(run_ckpt))

            # Now run threshold tuning inline
            # Load model and checkpoint, run inference on validation set
            from models import get_model
            from processing.data_processing import create_train_val_dataloaders

            model = get_model(args.model, in_channels=3, out_channels=1)
            ckpt = torch.load(str(run_ckpt), map_location='cpu')
            state = ckpt.get('model_state_dict', ckpt)
            model.load_state_dict(state, strict=False)
            model.eval()

            _, val_loader = create_train_val_dataloaders(batch_size=bs, val_ratio=args.val_ratio)

            probs_list = []
            masks_list = []
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image']
                    masks = batch['mask']
                    logits = model(images)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    masks_np = masks.cpu().numpy()
                    for b_idx in range(probs.shape[0]):
                        probs_list.append(probs[b_idx, 0])
                        masks_list.append(masks_np[b_idx, 0])

            thresholds = np.arange(args.threshold_min, args.threshold_max + args.threshold_step / 2, args.threshold_step)
            results = []
            for t in thresholds:
                stats = compute_patch_f1_from_probs(probs_list, masks_list, pixel_threshold=t, patch_size=args.patch_size, patch_fg_threshold=args.patch_fg_threshold)
                results.append((t, stats))

            best_t, best_stats = max(results, key=lambda x: x[1]['f1'])

            # Save per-run best threshold info
            dest = runs_dir / f'best_threshold_{tag}.txt'
            with open(dest, 'w') as f:
                f.write(f'Model: {args.model}\n')
                f.write(f'Batch size: {bs}\n')
                f.write(f'LR: {lr}\n')
                f.write(f'Threshold: {best_t:.4f}\n')
                f.write(f'F1: {best_stats["f1"]:.6f}\n')
                f.write(f'Precision: {best_stats["precision"]:.6f}\n')
                f.write(f'Recall: {best_stats["recall"]:.6f}\n')

            # Append to summary CSV
            with open(summary_file, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([args.model, bs, lr, args.epochs, str(run_ckpt), float(best_t), best_stats['f1'], best_stats['precision'], best_stats['recall']])




if __name__ == '__main__':
    main()
