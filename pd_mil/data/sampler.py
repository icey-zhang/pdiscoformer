"""Label-balanced sampling for class-imbalanced WSI cohorts."""

from typing import List, Union

import torch
from torch.utils.data import Sampler

Label = Union[int, List[int]]


class LabelBalancedSampler(Sampler):
    """Inverse-frequency weighted sampling with replacement.

    For multi-class / binary labels the weight of a slide is the inverse frequency
    of its class. For multi-label slides the weight is the mean inverse frequency
    over its positive classes (rare positives are up-weighted).
    """

    def __init__(self, labels: List[Label], multi_label: bool = False, num_samples: int = None) -> None:
        self.num_samples = len(labels) if num_samples is None else num_samples

        if multi_label:
            label_mat = torch.tensor([list(map(float, lb)) for lb in labels], dtype=torch.float32)
            pos_freq = label_mat.sum(dim=0).clamp_min(1.0)
            class_w = 1.0 / pos_freq
            weights = (label_mat * class_w).sum(dim=1) / label_mat.sum(dim=1).clamp_min(1.0)
            weights = torch.where(weights > 0, weights, weights.mean())
        else:
            label_t = torch.tensor([int(lb) for lb in labels], dtype=torch.long)
            counts = torch.bincount(label_t).clamp_min(1)
            class_w = 1.0 / counts.float()
            weights = class_w[label_t]

        self.weights = (weights / weights.sum()).double()

    def __iter__(self):
        idx = torch.multinomial(self.weights, self.num_samples, replacement=True)
        return iter(idx.tolist())

    def __len__(self) -> int:
        return self.num_samples
