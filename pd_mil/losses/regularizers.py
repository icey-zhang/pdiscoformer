"""Non-spatial part-discovery regularizers, adapted to feature bags.

These mirror PDiscoFormer's presence/orthogonality priors but operate over the patch
axis ``N`` of a bag (with a validity mask) instead of a 2D ``H x W`` grid.
"""

import torch
import torch.nn.functional as F


def _masked_fill_maps(maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero out padded patches in ``maps`` ([B, P, N]) given ``mask`` ([B, N])."""
    return maps * mask.unsqueeze(1).to(maps.dtype)


def presence_loss_bag(maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Encourage every foreground prototype to be strongly present somewhere.

    ``maps`` is the foreground assignment ``[B, K, N]``. We take, per prototype, the
    maximum assignment over valid patches and over the batch, then push it towards 1.
    This is the bag-space analogue of PDiscoFormer's presence loss (which max-pools the
    spatial map).
    """
    valid = mask.unsqueeze(1).to(maps.dtype)            # [B, 1, N]
    masked = maps * valid + (valid - 1.0)               # padded -> -1 so they never win the max
    per_proto = masked.amax(dim=2).amax(dim=0)          # max over patches, then batch -> [K]
    return (1.0 - per_proto).mean()


def orthogonality_loss(all_features: torch.Tensor) -> torch.Tensor:
    """Decorrelate prototype feature vectors (``[B, D, P]``).

    Identical to PDiscoFormer: penalise off-diagonal cosine similarities between the
    per-prototype feature vectors so prototypes capture distinct patterns.
    """
    normed = F.normalize(all_features, dim=1)
    total = all_features.shape[-1]
    sim = torch.matmul(normed.permute(0, 2, 1).contiguous(), normed)   # [B, P, P]
    sim = sim - torch.eye(total, device=all_features.device)
    return torch.mean(sim.pow(2))


def assignment_entropy_loss(maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Encourage confident (peaky) per-patch assignments over valid patches.

    ``maps`` is ``[B, P, N]``. Minimising mean per-patch entropy sharpens the soft
    prototype assignment, helping each patch commit to one prototype.
    """
    probs = maps.clamp_min(1e-8)
    ent = -(probs * probs.log()).sum(dim=1)             # [B, N]
    valid = mask.to(maps.dtype)
    denom = valid.sum().clamp_min(1.0)
    return (ent * valid).sum() / denom
