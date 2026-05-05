# DMET 1001 - Assignment 2 (Semantic Segmentation)

This project runs the assignment from start to finish with one dataset only: Oxford-IIIT Pet.

## What is implemented

- Model A: Dice loss
- Model B: HD95-inspired differentiable loss (assignment formulation)
- Model C: Custom loss (Tversky)
- Model D: Combined loss from the best two losses among A-C
- Fixed split policy with seed (`70/15/15`, `seed=42`)
- Training until convergence with early stopping and restored best weights
- Required test metrics: Dice, IoU, HD95
- Required plots: training curves + qualitative predictions
- A discussion draft you can edit in your own voice
- Submission assets organized in one place

## Folder structure

- `src/`: model, losses, metrics, dataset loader, config
- `run_assignment.py`: one-command train/evaluate pipeline
- `notebooks/assignment2_full.ipynb`: notebook template that calls the same pipeline
- `report/REPORT_TEMPLATE.md`: report structure covering all required sections
- `outputs/`: generated models, metrics, plots, and discussion after running

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset setup

Oxford-IIIT Pet is the only dataset used in this project.
The current implementation uses `torchvision.datasets.OxfordIIITPet` and downloads automatically on first run.

## Run everything

```bash
python run_assignment.py
```

## Outputs produced

- `outputs/models/*.pt` (trained weights for A/B/C/D)
- `outputs/figures/loss_curves.png`
- `outputs/figures/dice_metric_tf_curves.png`
- `outputs/figures/iou_metric_tf_curves.png`
- `outputs/figures/qualitative_example_*.png` (2-3 examples)
- `outputs/report_assets/metrics_comparison.csv`
- `outputs/report_assets/metrics_comparison.json`
- `outputs/report_assets/discussion.md`

## Team Information

- Name: Kareem Ahmed Hashem
- ID: 52-0892
- Tutorial Group: 9

