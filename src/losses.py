from typing import Callable, Tuple

import torch
import torch.nn.functional as F


EPS = 1e-7


def dice_loss(y_true: torch.Tensor, y_pred_logits: torch.Tensor) -> torch.Tensor:
    y_prob = torch.sigmoid(y_pred_logits)
    intersection = torch.sum(y_true * y_prob, dim=(1, 2, 3))
    denom = torch.sum(y_true + y_prob, dim=(1, 2, 3))
    dice = (2.0 * intersection + EPS) / (denom + EPS)
    return 1.0 - dice.mean()


def tversky_loss(
    y_true: torch.Tensor,
    y_pred_logits: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
) -> torch.Tensor:
    y_prob = torch.sigmoid(y_pred_logits)
    tp = torch.sum(y_true * y_prob, dim=(1, 2, 3))
    fp = torch.sum((1.0 - y_true) * y_prob, dim=(1, 2, 3))
    fn = torch.sum(y_true * (1.0 - y_prob), dim=(1, 2, 3))
    tversky = (tp + EPS) / (tp + alpha * fp + beta * fn + EPS)
    return 1.0 - tversky.mean()


def preprocess_distance_maps(mask: torch.Tensor) -> torch.Tensor:
    """
    Computes foreground/background approximate distance proxies with local pooling.
    This is a trainable-friendly approximation replacing exact EDT in graph mode.
    """
    mask = mask.float()
    inv_mask = 1.0 - mask
    dt_fg = F.avg_pool2d(mask, kernel_size=7, stride=1, padding=3)
    dt_bg = F.avg_pool2d(inv_mask, kernel_size=7, stride=1, padding=3)
    return torch.cat([mask, dt_fg, dt_bg], dim=1)


def hausdorff_inspired_loss(y_true_packed: torch.Tensor, y_pred_logits: torch.Tensor) -> torch.Tensor:
    """
    Assignment-provided differentiable HD95-inspired formulation:
    pos_term = dt_fg * softplus(-y_pred)
    neg_term = dt_bg * softplus( y_pred)
    """
    mask = y_true_packed[:, 0:1, :, :]
    dt_fg = y_true_packed[:, 1:2, :, :].float()
    dt_bg = y_true_packed[:, 2:3, :, :].float()

    pos_term = dt_fg * F.softplus(-y_pred_logits)
    neg_term = dt_bg * F.softplus(y_pred_logits)
    return ((pos_term + neg_term) * (mask * 0.0 + 1.0)).mean()


def combined_loss_factory(
    loss_a: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    loss_b: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    alpha: float,
    beta: float,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    def _combined(y_true: torch.Tensor, y_pred_logits: torch.Tensor) -> torch.Tensor:
        return alpha * loss_a(y_true, y_pred_logits) + beta * loss_b(y_true, y_pred_logits)

    return _combined


def make_losses(alpha_combined: float, beta_combined: float) -> Tuple[dict, str]:
    """
    Model A: Dice
    Model B: HD95-inspired
    Model C: Tversky (custom chosen)
    Model D: Combined best two set later by run script using best ranking from A/B/C.
    """
    losses = {
        "A_dice": dice_loss,
        "B_hd95_inspired": hausdorff_inspired_loss,
        "C_tversky": tversky_loss,
        "combined_alpha_beta": (alpha_combined, beta_combined),
    }
    return losses, "C_tversky"
