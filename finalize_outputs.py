import json

import numpy as np
import pandas as pd
import torch

from run_assignment import (
    build_discussion_markdown,
    choose_best_two,
    predict_dataset,
    save_visual_comparison,
    set_seed,
)
from src.config import AssignmentConfig
from src.data import build_tf_datasets, get_dataset_splits
from src.metrics import evaluate_segmentation
from src.model import SmallUNet


def load_model(path: str, device: torch.device) -> torch.nn.Module:
    model = SmallUNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def main() -> None:
    cfg = AssignmentConfig()
    set_seed(cfg.seed)
    device = torch.device("cpu")

    split_data = get_dataset_splits(cfg)
    test_loaders = {
        "A_dice": build_tf_datasets(split_data, cfg, for_hausdorff=False)["test"],
        "B_hd95_inspired": build_tf_datasets(split_data, cfg, for_hausdorff=True)["test"],
        "C_tversky": build_tf_datasets(split_data, cfg, for_hausdorff=False)["test"],
        "D_combined": build_tf_datasets(split_data, cfg, for_hausdorff=False)["test"],
    }

    model_dir = cfg.output_path / "models"
    models = {
        "A_dice": load_model(str(model_dir / "A_dice.pt"), device),
        "B_hd95_inspired": load_model(str(model_dir / "B_hd95_inspired.pt"), device),
        "C_tversky": load_model(str(model_dir / "C_tversky.pt"), device),
        "D_combined": load_model(str(model_dir / "D_combined.pt"), device),
    }

    test_metrics = {}
    test_probs = {}
    for name, model in models.items():
        is_h = name == "B_hd95_inspired"
        y_true, y_prob = predict_dataset(model, test_loaders[name], is_hausdorff=is_h, device=device)
        test_metrics[name] = evaluate_segmentation(y_true, y_prob, threshold=0.5)
        test_probs[name] = y_prob

    save_visual_comparison(cfg, split_data, test_probs)

    report_assets = cfg.output_path / "report_assets"
    report_assets.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(test_metrics).T.to_csv(report_assets / "metrics_comparison.csv")
    with open(report_assets / "metrics_comparison.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    best1, best2 = choose_best_two({k: test_metrics[k] for k in ["A_dice", "B_hd95_inspired", "C_tversky"]})
    discussion = build_discussion_markdown(cfg, test_metrics, (best1, best2), cfg.alpha_combined, cfg.beta_combined)
    with open(report_assets / "discussion.md", "w", encoding="utf-8") as f:
        f.write(discussion)

    print("Final outputs generated under outputs/report_assets and outputs/figures.")


if __name__ == "__main__":
    main()
