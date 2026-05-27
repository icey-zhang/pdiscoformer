"""Task-aware metric accumulation for slide-level classification."""

from typing import Dict, List

import torch
import torchmetrics.functional as tmf


class MetricTracker:
    """Accumulates logits/targets over an epoch and computes task-specific metrics.

    - multiclass: accuracy (micro), balanced accuracy (macro recall), macro AUROC.
    - binary:     accuracy, AUROC, macro F1.
    - multilabel: macro AUROC, macro F1@0.5, sample-averaged accuracy.
    """

    def __init__(self, task_type: str, num_classes: int) -> None:
        self.task_type = task_type
        self.num_classes = num_classes
        self._logits: List[torch.Tensor] = []
        self._targets: List[torch.Tensor] = []

    def reset(self) -> None:
        self._logits.clear()
        self._targets.clear()

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        self._logits.append(logits.detach().float().cpu())
        self._targets.append(targets.detach().cpu())

    def compute(self) -> Dict[str, float]:
        if not self._logits:
            return {}
        logits = torch.cat(self._logits, dim=0)
        targets = torch.cat(self._targets, dim=0)

        if self.task_type == "multilabel":
            probs = torch.sigmoid(logits)
            tgt = targets.int()
            out = {
                "auroc_macro": _safe(tmf.auroc, probs, tgt, task="multilabel", num_labels=self.num_classes, average="macro"),
                "f1_macro": _safe(tmf.f1_score, probs, tgt, task="multilabel", num_labels=self.num_classes, average="macro"),
                "acc": _safe(tmf.accuracy, probs, tgt, task="multilabel", num_labels=self.num_classes, average="micro"),
            }
            return out

        probs = torch.softmax(logits, dim=1)
        tgt = targets.long()
        if self.task_type == "binary":
            return {
                "acc": _safe(tmf.accuracy, probs[:, 1], tgt, task="binary"),
                "auroc": _safe(tmf.auroc, probs[:, 1], tgt, task="binary"),
                "f1": _safe(tmf.f1_score, probs[:, 1], tgt, task="binary"),
            }
        return {
            "acc": _safe(tmf.accuracy, probs, tgt, task="multiclass", num_classes=self.num_classes, average="micro"),
            "bal_acc": _safe(tmf.accuracy, probs, tgt, task="multiclass", num_classes=self.num_classes, average="macro"),
            "auroc_macro": _safe(tmf.auroc, probs, tgt, task="multiclass", num_classes=self.num_classes, average="macro"),
        }

    def primary_metric(self, metrics: Dict[str, float]) -> float:
        """The scalar used for model selection (higher is better)."""
        for key in ("auroc", "auroc_macro", "acc"):
            if key in metrics:
                return metrics[key]
        return 0.0


def _safe(fn, preds, target, **kwargs) -> float:
    try:
        return float(fn(preds, target, **kwargs))
    except Exception:
        return float("nan")
