"""PD-MIL: part-discovery aggregation over a bag of WSI patch features.

PDiscoFormer discovers ``K`` object parts on a ViT patch *grid* by learning ``K+1``
prototype kernels, assigning every spatial location to a prototype via a softmax over
a (negative) squared-distance score, and pooling per-prototype features for
classification. PD-MIL keeps this mechanism but replaces the 2D grid with an unordered,
variable-length bag of pre-extracted patch features:

    feats [B, N, D_in]  ->  project -> x [B, N, D]
    assign[b, n, k] = softmax_k( -||x[b,n] - w_k||^2 )           # K+1 prototypes
    proto[b, :, k]  = sum_n assign[b,n,k] * x[b,n] / sum_n assign # masked weighted mean
    scores[b, c, j] = classifier_j(proto[b, :, j])               # j over K foreground
    logits[b, c]    = mean_j scores[b, c, j]

Prototype ``K`` (0-indexed last) is the background/uninformative prototype and is
excluded from classification, mirroring PDiscoFormer's background landmark.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pd_mil.models.modules import IndependentMLPs, build_modulation


class PDMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_prototypes: int = 8,
        feature_dim: Optional[int] = None,
        part_dropout: float = 0.3,
        modulation_type: str = "layer_norm",
        modulation_orth: bool = True,
        classifier_type: str = "linear",
        gumbel_softmax: bool = False,
        gumbel_softmax_temperature: float = 1.0,
        gumbel_softmax_hard: bool = False,
        noise_variance: float = 0.0,
        pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        # `num_prototypes` foreground prototypes + 1 background, named to mirror PDiscoFormer.
        self.num_landmarks = num_prototypes
        self.num_parts = num_prototypes + 1
        self.feature_dim = input_dim if feature_dim is None else feature_dim
        self.modulation_orth = modulation_orth
        self.gumbel_softmax = gumbel_softmax
        self.gumbel_softmax_temperature = gumbel_softmax_temperature
        self.gumbel_softmax_hard = gumbel_softmax_hard
        self.noise_variance = noise_variance

        self.pre_norm = nn.LayerNorm(input_dim) if pre_norm else nn.Identity()
        if self.feature_dim != input_dim:
            self.proj = nn.Sequential(nn.Linear(input_dim, self.feature_dim), nn.GELU())
        else:
            self.proj = nn.Identity()

        # Prototype kernels W: [num_parts, feature_dim]; assignment uses negative sq. distance.
        self.prototypes = nn.Parameter(torch.empty(self.num_parts, self.feature_dim))

        self.modulation_type = modulation_type
        self.modulation = build_modulation(modulation_type, self.feature_dim, self.num_parts)

        self.dropout_full_landmarks = nn.Dropout1d(part_dropout)
        self.classifier_type = classifier_type
        if classifier_type == "independent_mlp":
            self.classifier = IndependentMLPs(
                part_dim=self.num_landmarks, latent_dim=self.feature_dim, num_lin_layers=1,
                act_layer=False, out_dim=num_classes, bias=False, stack_dim=1)
        elif classifier_type == "linear":
            self.classifier = nn.Linear(self.feature_dim, num_classes, bias=False)
        else:
            raise ValueError(f"Unsupported classifier_type: {classifier_type}")

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.prototypes, std=0.02)
        if self.classifier_type == "independent_mlp":
            self.classifier.reset_weights()
        else:
            nn.init.trunc_normal_(self.classifier.weight, std=0.02)

    def forward(
        self, feats: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args:
            feats: [B, N, input_dim] patch features.
            mask:  [B, N] bool, True for real patches (None => all valid).
        Returns:
            all_features: [B, feature_dim, num_parts] per-prototype pooled features.
            maps:         [B, num_parts, N] per-patch soft assignment to prototypes.
            scores:       [B, num_classes, num_landmarks] per-prototype class scores.
        """
        b, n, _ = feats.shape
        if mask is None:
            mask = feats.new_ones((b, n), dtype=torch.bool)
        mask_f = mask.to(feats.dtype)  # [B, N]

        x = self.proj(self.pre_norm(feats))  # [B, N, feature_dim]

        # Negative squared-distance assignment scores: -(||x||^2 - 2 x.w + ||w||^2).
        ab = torch.matmul(x, self.prototypes.t())                 # [B, N, P]
        b_sq = x.pow(2).sum(-1, keepdim=True)                     # [B, N, 1]
        a_sq = self.prototypes.pow(2).sum(-1).view(1, 1, -1)      # [1, 1, P]
        logits = -(b_sq - 2 * ab + a_sq)                          # [B, N, P]

        # Padded patches must never win a prototype: push their scores to -inf.
        logits = logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))

        if self.gumbel_softmax:
            assign = F.gumbel_softmax(
                logits, dim=-1, tau=self.gumbel_softmax_temperature, hard=self.gumbel_softmax_hard)
        else:
            assign = F.softmax(logits, dim=-1)                    # [B, N, P]
        assign = torch.nan_to_num(assign, nan=0.0)                # rows of all-padding -> 0

        # Masked weighted mean over patches -> per-prototype features.
        assign_m = assign * mask_f.unsqueeze(-1)                  # [B, N, P]
        num = torch.einsum("bnp,bnd->bdp", assign_m, x)           # [B, D, P]
        den = assign_m.sum(dim=1, keepdim=True).clamp_min(1e-6)   # [B, 1, P]
        all_features = num / den                                  # [B, D, P]

        if self.noise_variance > 0.0 and self.training:
            all_features = all_features + torch.randn_like(all_features) * x.std().detach() * self.noise_variance

        all_features_mod = self.modulation(all_features)

        # Classify foreground prototypes only (drop background prototype P-1).
        fg = all_features_mod[..., :-1].permute(0, 2, 1).contiguous()  # [B, K, D]
        fg = self.dropout_full_landmarks(fg)
        scores = self.classifier(fg).permute(0, 2, 1).contiguous()     # [B, num_classes, K]

        maps = assign.permute(0, 2, 1).contiguous()                    # [B, P, N]
        feats_for_reg = all_features_mod if self.modulation_orth else all_features
        return feats_for_reg, maps, scores


def build_pd_mil(args) -> PDMIL:
    """Construct a PDMIL model from a parsed-args namespace (see pd_mil.config)."""
    return PDMIL(
        input_dim=args.input_dim,
        num_classes=args.num_classes,
        num_prototypes=args.num_prototypes,
        feature_dim=args.feature_dim,
        part_dropout=args.part_dropout,
        modulation_type=args.modulation_type,
        modulation_orth=args.modulation_orth,
        classifier_type=args.classifier_type,
        gumbel_softmax=args.gumbel_softmax,
        gumbel_softmax_temperature=args.gumbel_softmax_temperature,
        gumbel_softmax_hard=args.gumbel_softmax_hard,
        noise_variance=args.noise_variance,
        pre_norm=not args.no_pre_norm,
    )
