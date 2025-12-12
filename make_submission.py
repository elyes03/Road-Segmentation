"""Generate predictions on the test set and produce a submission CSV.

Usage (from project root):

  python make_submission.py --model unet_resnet34 \
      --ckpt checkpoints/unet_resnet34_best.pth \
      --output_dir predictions --submission submission.csv

The script:
  - loads the model and checkpoint
  - runs inference on images returned by `src.helpers.load.get_test_paths()`
  - saves binary mask PNGs as `satImage_XXX.png` in `--output_dir`
  - converts the masks to the competition CSV format using `mask_to_submission.masks_to_submission`
"""

import argparse
from pathlib import Path
import sys
import re


import torch
from torchvision import transforms
from PIL import Image
import numpy as np

# Make src importable
project_root = Path(__file__).resolve().parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.append(str(src_path))

from helpers.load import get_test_paths, load_image
from models import get_model

import mask_to_submission


def parse_args():
    p = argparse.ArgumentParser(description="Make submission from model checkpoint")
    p.add_argument("--model", required=True, help="Model name (see train.py)")
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to checkpoint (.pth). If omitted, defaults to checkpoints/{model}_best.pth",
    )
    p.add_argument("--output_dir", type=str, default="predictions", help="Where to save masks")
    p.add_argument("--submission", type=str, default="submission.csv", help="Output submission CSV")
    p.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for foreground")
    p.add_argument("--device", type=str, default=None, help="Device (cpu or cuda). Auto-detected if omitted")
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    ckpt_path = Path(args.ckpt) if args.ckpt is not None else project_root / "checkpoints" / f"{args.model}_best.pth"
    if not ckpt_path.exists():
        raise RuntimeError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)

    # Try to instantiate and load the model. If a size mismatch occurs,
    # try to infer compatible `feature_channels` for UNetBaseline or fall
    # back to loading with strict=False and report missing/unexpected keys.
    print(f"Building model: {args.model}")
    try:
        model = get_model(args.model, in_channels=3, out_channels=1).to(device)
        # Attempt strict load first (will raise on size mismatch)
        model.load_state_dict(state)
        print("Checkpoint loaded (strict=True)")
    except RuntimeError as e:
        print("Strict load failed:", e)
        # Special-case UNetBaseline: try to infer base channel from checkpoint
        if args.model.lower() == "unet_baseline" and "final_conv.weight" in state:
            base_ch = state["final_conv.weight"].shape[1]
            feature_channels = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
            print(f"Inferred feature channels for UNetBaseline: {feature_channels}")
            model = get_model(
                args.model, in_channels=3, out_channels=1, feature_channels=feature_channels
            ).to(device)
            result = model.load_state_dict(state, strict=False)
            # result may be a NamedTuple with missing_keys/unexpected_keys
            try:
                missing = result.missing_keys
                unexpected = result.unexpected_keys
            except Exception:
                missing = getattr(result, "0", None)
                unexpected = getattr(result, "1", None)
            print("Loaded with strict=False. Missing keys:", missing)
            print("Unexpected keys:", unexpected)
        else:
            # Generic fallback: load with strict=False and warn the user.
            print("Falling back to non-strict load (some layers will remain randomly initialized).")
            model = get_model(args.model, in_channels=3, out_channels=1).to(device)
            result = model.load_state_dict(state, strict=False)
            try:
                missing = result.missing_keys
                unexpected = result.unexpected_keys
            except Exception:
                missing = getattr(result, "0", None)
                unexpected = getattr(result, "1", None)
            print("Loaded with strict=False. Missing keys:", missing)
            print("Unexpected keys:", unexpected)

    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_paths = get_test_paths()
    saved_paths = []

    print(f"Found {len(test_paths)} test images. Running inference...")

    for p in test_paths:
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])

        img = load_image(p)  # H,W,3 in [0,1]
        tensor = torch.from_numpy(img).permute(2, 0, 1).float()  # C,H,W
        tensor = norm(tensor)          # <-- same normalization as training
        tensor = tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.sigmoid(logits)
            pred = (probs >= args.threshold).cpu().numpy()[0, 0].astype(np.uint8)

        # Save as uint8 PNG with 0/255 values (matplotlib.imread will normalize to [0,1])
        save_arr = (pred * 255).astype(np.uint8)
        # Preserve original numeric id from filename to avoid ordering mistakes
        m = re.search(r"(\d+)", p.name)
        if m:
            num = int(m.group(1))
        else:
            # fallback to enumerating if no number found
            num = len(saved_paths) + 1
        save_p = out_dir / f"satImage_{num:03d}.png"
        Image.fromarray(save_arr).save(save_p)
        saved_paths.append(str(save_p))
        print(f"Saved prediction: {save_p}")

    # Convert masks to submission CSV
    submission_path = Path(args.submission)
    print(f"Writing submission CSV to: {submission_path}")
    mask_to_submission.masks_to_submission(str(submission_path), *saved_paths)
    print("Done.")


if __name__ == "__main__":
    main()
