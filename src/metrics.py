from typing import Dict, List

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


EPS = 1e-7


def dice_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.uint8)
    y_pred = y_pred.astype(np.uint8)
    intersection = np.sum(y_true * y_pred)
    denom = np.sum(y_true) + np.sum(y_pred)
    return float((2.0 * intersection + EPS) / (denom + EPS))


def iou_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    inter = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    return float((inter + EPS) / (union + EPS))


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
    eroded = binary_erosion(mask, iterations=1, border_value=0)
    return np.logical_xor(mask, eroded)


def hd95_single(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    if y_true.sum() == 0 and y_pred.sum() == 0:
        return 0.0
    if y_true.sum() == 0 or y_pred.sum() == 0:
        return float("inf")

    b_true = _extract_boundary(y_true)
    b_pred = _extract_boundary(y_pred)

    if b_true.sum() == 0 or b_pred.sum() == 0:
        return float("inf")

    dt_true = distance_transform_edt(~b_true)
    dt_pred = distance_transform_edt(~b_pred)

    d_pred_to_true = dt_true[b_pred]
    d_true_to_pred = dt_pred[b_true]
    all_d = np.concatenate([d_pred_to_true, d_true_to_pred], axis=0)
    return float(np.percentile(all_d, 95))


def evaluate_segmentation(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.uint8)
    dices: List[float] = []
    ious: List[float] = []
    hd95s: List[float] = []
    for i in range(len(y_true)):
        gt = y_true[i, ..., 0]
        pr = y_pred[i, ..., 0]
        dices.append(dice_score(gt, pr))
        ious.append(iou_score(gt, pr))
        hd95s.append(hd95_single(gt, pr))

    finite_hd95 = [x for x in hd95s if np.isfinite(x)]
    return {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "hd95": float(np.mean(finite_hd95)) if finite_hd95 else float("inf"),
        "hd95_inf_count": int(sum(not np.isfinite(x) for x in hd95s)),
    }
