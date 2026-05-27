"""Combined PD-MIL objective: task loss + part-discovery regularizers."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from pd_mil.losses.classification import scores_to_logits
from pd_mil.losses.regularizers import (
    assignment_entropy_loss,
    orthogonality_loss,
    presence_loss_bag,
)
from pd_mil.losses.spatial import graph_tv_loss, spatial_concentration_loss


class PDMILLoss(nn.Module):
    """Aggregates the classification loss with the discovery priors.

    Spatial priors (graph TV, concentration) are only applied when patch coordinates
    are available in the batch; otherwise they contribute zero.
    """

    def __init__(
        self,
        task_criterion: nn.Module,
        num_foreground: int,
        l_class: float = 1.0,
        l_presence: float = 1.0,
        l_orth: float = 1.0,
        l_entropy: float = 0.0,
        l_tv: float = 1.0,
        l_conc: float = 0.0,
        knn_k: int = 8,
        tv_max_patches: int = 2048,
        conc_max_patches: int = 4096,
    ) -> None:
        super().__init__()
        self.criterion = task_criterion
        self.num_foreground = num_foreground
        self.l_class = l_class
        self.l_presence = l_presence
        self.l_orth = l_orth
        self.l_entropy = l_entropy
        self.l_tv = l_tv
        self.l_conc = l_conc
        self.knn_k = knn_k
        self.tv_max_patches = tv_max_patches
        self.conc_max_patches = conc_max_patches

    def forward(
        self,
        scores: torch.Tensor,
        maps: torch.Tensor,
        all_features: torch.Tensor,
        mask: torch.Tensor,
        targets: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        compute_reg: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        logits = scores_to_logits(scores)
        loss_class = self.criterion(logits, targets) * self.l_class

        if not compute_reg:
            return loss_class, logits, {"loss_class": loss_class.item(), "loss_total": loss_class.item()}

        zero = logits.new_zeros(())
        fg_maps = maps[:, : self.num_foreground, :]

        loss_presence = presence_loss_bag(fg_maps, mask) * self.l_presence if self.l_presence > 0 else zero
        loss_orth = orthogonality_loss(all_features) * self.l_orth if self.l_orth > 0 else zero
        loss_entropy = assignment_entropy_loss(maps, mask) * self.l_entropy if self.l_entropy > 0 else zero

        loss_tv = zero
        loss_conc = zero
        if coords is not None:
            if self.l_tv > 0:
                loss_tv = graph_tv_loss(maps, coords, mask, k=self.knn_k, max_patches=self.tv_max_patches) * self.l_tv
            if self.l_conc > 0:
                loss_conc = spatial_concentration_loss(
                    maps, coords, mask, self.num_foreground, max_patches=self.conc_max_patches) * self.l_conc

        loss_total = loss_class + loss_presence + loss_orth + loss_entropy + loss_tv + loss_conc
        components = {
            "loss_class": loss_class.item(),
            "loss_presence": float(loss_presence),
            "loss_orth": float(loss_orth),
            "loss_entropy": float(loss_entropy),
            "loss_tv": float(loss_tv),
            "loss_conc": float(loss_conc),
            "loss_total": loss_total.item(),
        }
        return loss_total, logits, components
