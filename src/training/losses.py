"""
Loss functions — focal loss + weighted BCE, implemented from scratch.

WHY not just use PyTorch's BCEWithLogitsLoss(pos_weight=...):
  Focal loss (Lin et al. 2017, RetinaNet paper) is not in torch.nn out of the
  box. We implement both so we can toggle between weighted-BCE and focal
  loss to see which handles the 4% class imbalance better on this dataset.

Both take LOGITS (raw pre-sigmoid outputs) — do not double-apply sigmoid.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float,
) -> torch.Tensor:
    """Standard binary cross-entropy with a positive-class weight.

    WHY pos_weight:
      Multiplies loss on the positive examples by pos_weight, letting the
      minority class "pull harder" on the gradient. Equivalent to XGBoost's
      scale_pos_weight. Typical value = n_neg / n_pos.
    """
    pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(
        logits, targets.float(), pos_weight=pw
    )


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal loss — down-weights easy examples so the model focuses on hard ones.

    Original paper: Lin, Goyal, Girshick, He, Dollar 2017 (RetinaNet).

    Formula (per-example):
        p_t = p    if y=1 else (1-p)         # model's confidence in the true class
        FL = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where alpha_t = alpha if y=1 else (1 - alpha).

    WHY this formulation:
      * (1 - p_t)^gamma dampens the loss on well-classified examples
        (small p_t means confused → loss stays high; p_t near 1 means
        confident correct → loss shrinks toward zero).
      * gamma=2 is the paper's default.
      * alpha addresses class imbalance (like pos_weight), typically 0.25
        for the RARE positive class in the RetinaNet setup — but on our
        dataset the positives ARE the rare class we want to catch, so
        the choice depends on which side needs weighting.
    """
    # WHY compute probs via sigmoid inside the function:
    #   Numerical stability. F.binary_cross_entropy_with_logits does the
    #   log-sum-exp trick internally; we replicate that here to avoid
    #   overflowing on large logits.
    log_pt = F.logsigmoid(logits * (2 * targets - 1))  # = log(p) if y=1 else log(1-p)
    pt = torch.exp(log_pt)
    alpha_t = torch.where(targets == 1, torch.tensor(alpha, device=logits.device),
                          torch.tensor(1 - alpha, device=logits.device))
    loss = -alpha_t * (1 - pt) ** gamma * log_pt
    return loss.mean()
