# Road Segmentation in Satellite Imagery — CS-433 Project 2

This repository implements and compares multiple deep learning architectures for **binary road segmentation** on 400×400 satellite images. It provides a complete pipeline to train a segmentation model on the dataset and generate a **CS-433/AICrowd-ready `submission.csv`**.

The codebase is designed to be **simple to run**, **reproducible**, and **modular**.

## Table of Contents

- [Introduction](#introduction)
- [Key Features](#key-features)
- [Models](#models)
- [Data Preparation](#data-preparation)
  - [Base Dataset](#base-dataset)
  - [External Dataset](#external-dataset)
- [How To Run The Code](#how-to-run-the-code)
  - [Install Dependencies](#install-dependencies)
  - [Training](#training)
  - [End-to-End Run](#end-to-end-run-train--submission)
  - [Hyperparameter Sweep](#hyperparameter-sweep)
- [Directory Structure](#directory-structure)
- [Contributors](#contributors)

## Introduction

Road segmentation from satellite imagery is a core computer vision task with applications in **urban planning**, **mapping**, and **autonomous navigation**. In this project, we focus on learning a pixel-level classifier (road vs background) and producing a submission file compatible with the **patch-based evaluation** used in the CS-433/AICrowd challenge.

## Key Features

- **Multiple architectures** supported through a single training interface (`train.py`).
- **Modular codebase**: models, datasets, augmentations, and training utilities live under `src/`.
- **Optional external data support** to increase robustness to distribution shifts.
- **Automated checkpointing** (best checkpoint) to simplify inference and submission generation.
- **Submission-ready pipeline**: generate `submission.csv` via `make_submission.py` (or via `run.py` end-to-end).

## Models

The training script supports the following model identifiers:

- `unet_baseline`
- `unet_resnet34`
- `dinknet34`
- `resunet_pp`
- `unet_efficientnet_b3`

Select the model using the `--model` argument in `train.py` and `make_submission.py`.

## Data Preparation

### Base Dataset

Download the official CS-433/AICrowd road segmentation dataset and extract it so you obtain the following structure:

```text
data/
  training/
    images/
    groundtruth/
  test_set_images/
    test_1/
    test_2/
    ...
```
### External Dataset

The training pipeline can optionally include an **external dataset** to increase data diversity.
Expected external naming convention:

- `*_image.png`
- `*_labels.png`

Disable external data by passing an empty directory argument:

```bash
python train.py --external_data_dir ""
```
## How To Run The Code

### Install Dependencies

From the repository root:

```bash
pip install -r requirements.txt
```

If you use a virtual environment, activate it before running the commands.

### Training

Train a model with the chosen architecture:

```bash
python train.py --model dinknet34 --epochs 20 --batch_size 8 --lr 1e-3 --external_data_dir data/chicago --external_max_items 200
```
### End-to-End Run

If you use the provided `run.py` driver, it will:
1) train the model, then
2) run inference on the test set and generate `submission.csv`.

```bash
python run.py
```

Outputs:

```text
checkpoints/
  dinknet34_best.pth
submission.csv
```
### Hyperparameter Sweep

We provide a sweep script to explore multiple training configurations:

```bash
python hyperparam_sweep.py
```

Edit the parameter grid directly inside `hyperparam_sweep.py` to match your experiment plan.

## Directory Structure

```text
.
├── train.py
├── make_submission.py
├── run.py                         
├── hyperparam_sweep.py
├── mask_to_submission.py
├── submission_to_mask.py
├── requirements.txt
└── src/
    ├── helpers/
    │   └── load.py               
    ├── models/   
    │   ├── dinknet34.py     
    │   ├── resunet_pp.py
    │   ├── unet_baseline.py 
    │   ├── unet_efficientnet_b3.py     
    │   └── unet_resnet34.py   
    └── processing/
        ├── augmentations.py      
        ├── data_processing.py     
        └── training.py            
```
## Contributors

- Elyes Fares Trabelsi
- Mohamed Aziz Hamza
- Yassine Mamlouk
