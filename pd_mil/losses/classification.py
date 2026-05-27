"""Task losses for multi-class, binary and multi-label slide classification."""

from typing import Optional

import torch
import torch.nn as nn

TASK_TYPES = ("multiclass", "binary", "multilabel")


def scores_to_logits(scores: torch.Tensor) -> torch.Tensor:
    """Reduce per-prototype scores ``[B, C, K]`` to bag logits ``[B, C]``.

    Mirrors PDiscoFormer's ``scores.mean(dim=-1)``: the slide prediction is the mean
    of the foreground prototypes' class scores.
    """
    return scores.mean(dim=-1)


def build_task_loss(
    task_type: str,
    num_classes: int,
    label_smoothing: float = 0.0,
    pos_weight: Optional[torch.Tensor] = None,
    class_weight: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Return the appropriate classification criterion for the task.

    - multiclass: CrossEntropyLoss over ``C`` classes, integer targets.
    - binary:     CrossEntropyLoss with ``C == 2`` (tumour absent/present).
    - multilabel: BCEWithLogitsLoss over ``C`` independent labels, multi-hot targets.
    """
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type must be one of {TASK_TYPES}, got {task_type}")

    if task_type == "multilabel":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if task_type == "binary" and num_classes != 2:
        raise ValueError(f"binary task requires num_classes == 2, got {num_classes}")

    return nn.CrossEntropyLoss(weight=class_weight, label_smoothing=label_smoothing)
