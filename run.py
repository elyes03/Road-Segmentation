from __future__ import annotations
import sys
from pathlib import Path
import train
import make_submission


def _call_main(module, argv: list[str]) -> None:
    """
    Call module.main() while temporarily overriding sys.argv
    so that the module's argparse() reads the desired arguments.
    """
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(Path(module.__file__).resolve())] + argv
        module.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    # TRAIN CONFIG 
    model_name = "dinknet34"   
    epochs = 30
    batch_size = 4
    lr = 1e-3

    print(f"Training model={model_name} epochs={epochs} bs={batch_size} lr={lr}")

    train_argv = [
        "--model", model_name,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        # "--val_ratio", str(val_ratio),
        # "--seed", str(seed),
        # "--no_augment" if no_augment else "",
        # "--external_data_dir", external_data_dir,
        # "--external_max_items", str(external_max_items),
    ]
    # clean potential empty args if uncomment flags like "--no_augment"
    train_argv = [a for a in train_argv if a != ""]

    _call_main(train, train_argv)

    # train.py saves the best checkpoint 
    ckpt_path = Path(__file__).resolve().parent / "checkpoints" / f"{model_name}_best.pth"
    print(f"Finished training. Using checkpoint: {ckpt_path}")

    # SUBMISSION CONFIG 
    output_dir = "predictions"
    submission_csv = "submission.csv"
    threshold = 0.5
    device = None 

    submit_argv = [
        "--model", model_name,
        "--ckpt", str(ckpt_path),
        "--output_dir", output_dir,
        "--submission", submission_csv,
        "--threshold", str(threshold),
    ]
    if device is not None:
        submit_argv += ["--device", device]

    print("Generating submission...")
    _call_main(make_submission, submit_argv)

    print("Done.")
   
