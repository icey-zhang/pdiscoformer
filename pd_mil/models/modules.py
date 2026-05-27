"""Reusable building blocks for PD-MIL (ported from PDiscoFormer's layers)."""

import torch
import torch.nn as nn


class IndependentMLPs(nn.Module):
    """A separate (optionally multi-layer) MLP per prototype.

    Input is ``[B, latent_dim, part_dim]`` (stack_dim=-1) or ``[B, part_dim, latent_dim]``
    (stack_dim=1); each prototype slice gets its own linear stack.
    """

    def __init__(self, part_dim, latent_dim, bias=False, num_lin_layers=1, act_layer=True,
                 out_dim=None, stack_dim=-1):
        super().__init__()
        self.bias = bias
        self.latent_dim = latent_dim
        self.out_dim = latent_dim if out_dim is None else out_dim
        self.part_dim = part_dim
        self.stack_dim = stack_dim

        layer_stack = nn.ModuleList()
        for i in range(part_dim):
            layer_stack.append(nn.Sequential())
            for j in range(num_lin_layers):
                layer_stack[i].add_module(f"fc_{j}", nn.Linear(latent_dim, self.out_dim, bias=bias))
                if act_layer:
                    layer_stack[i].add_module(f"act_{j}", nn.GELU())
        self.feature_layers = layer_stack
        self.reset_weights()

    def reset_weights(self):
        for layer in self.feature_layers:
            for m in layer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x):
        outputs = []
        for i, layer in enumerate(self.feature_layers):
            in_ = x[..., i] if self.stack_dim == -1 else x[:, i, ...]
            outputs.append(layer(in_))
        return torch.stack(outputs, dim=self.stack_dim)


def build_modulation(modulation_type: str, feature_dim: int, num_parts: int) -> nn.Module:
    """Per-prototype feature modulation. ``num_parts`` includes the background prototype."""
    if modulation_type == "layer_norm":
        return nn.LayerNorm([feature_dim, num_parts])
    if modulation_type == "original":
        return _ScalarModulation(feature_dim, num_parts)
    if modulation_type == "parallel_mlp":
        return IndependentMLPs(part_dim=num_parts, latent_dim=feature_dim, num_lin_layers=1, act_layer=True, bias=True)
    if modulation_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported modulation_type: {modulation_type}")


class _ScalarModulation(nn.Module):
    """Learnable per-(channel, prototype) scale, matching PDiscoFormer's 'original' mode."""

    def __init__(self, feature_dim: int, num_parts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, feature_dim, num_parts))

    def forward(self, x):
        return x * self.weight
