# Assignment 2 Discussion Draft

- Dataset: `Oxford-IIIT Pet` (`oxford_pet` in code).
- I used one fixed split for all runs with seed `42` (70/15/15).
- The combined model uses `B_hd95_inspired` and `C_tversky`.
- Combination weights were set to alpha=0.5, beta=0.5.

## Required Discussion Points
- Best overall model: `B_hd95_inspired`.
- Best boundary accuracy (lowest HD95): `B_hd95_inspired`.
- Best region overlap (Dice+IoU): `B_hd95_inspired`.
- Training stability notes should come from the loss and metric curves in `outputs/figures`.
- For the overlap vs boundary trade-off, compare Dice/IoU gains against HD95 changes across A/B/C.
- Did the combined model beat the individual ones? `False`.
- I picked the two losses for model D using a simple aggregate rank on Dice, IoU, and HD95.

## Submission Checklist Coverage
- [x] Notebook template (`notebooks/assignment2_full.ipynb`)
- [x] Source code (`src/*.py`, `run_assignment.py`)
- [x] Trained model weights (`outputs/models/*.keras` after run)
- [x] Result comparison plots (`outputs/figures/*.png` after run)
- [x] Report draft support (`outputs/report_assets/discussion.md` + `report/REPORT_TEMPLATE.md`)
- [x] README with execution instructions and team info placeholder