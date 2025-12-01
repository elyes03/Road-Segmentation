import os
import sys
from pathlib import Path

# Juste pour vérifier qu'on est bien dans le bon Python
print("RUN_ALL START")
print("Python executable used:", sys.executable)

# Se placer à la racine du projet (là où se trouve train.py)
project_root = Path(__file__).resolve().parent
os.chdir(project_root)

# On force l'utilisation EXACTE du même Python que celui qui exécute run_all.py
py = f'"{sys.executable}"'

# Liste des commandes à exécuter, une après l'autre
commands = [
    f"{py} train.py --model unet_baseline --epochs 30 --batch_size 4 --lr 1e-3",
    f"{py} train.py --model unet_resnet34 --epochs 30 --batch_size 4 --lr 1e-4",
    f"{py} train.py --model dinknet34 --epochs 30 --batch_size 4 --lr 1e-4",
    f"{py} train.py --model resunet_pp --epochs 30 --batch_size 4 --lr 1e-3",
    f"{py} train.py --model unet_efficientnet_b3 --epochs 30 --batch_size 4 --lr 1e-4",
]

for cmd in commands:
    print("\n" + "=" * 80)
    print(f"Running: {cmd}")
    print("=" * 80 + "\n")

    # Lance la commande dans le shell
    ret = os.system(cmd)
    if ret != 0:
        print(f"Command FAILED with exit code {ret}: {cmd}")
        # On arrête tout si un modèle plante
        break

print("\nRUN_ALL FINISHED (or stopped on first error).")
