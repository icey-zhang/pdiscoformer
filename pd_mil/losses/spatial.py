"""Spatial part-discovery priors mapped from the 2D image grid into patch space.

PDiscoFormer relies on the regular pixel grid for two geometric priors:

* **Total variation** — neighbouring locations should share a part assignment, giving
  spatially smooth / connected parts.
* **Concentration** — each part's attention mass should be spatially compact.

A WSI feature bag has no implicit grid, but every patch carries its slide coordinate
``(x, y)``. We recover patch adjacency by building a k-nearest-neighbour graph over
those coordinates, then express both priors on that graph. Coordinates are normalised
to the slide's unit bounding box per sample so the priors are scale invariant.
"""

from typing import Optional, Tuple

import torch


def _normalise_coords(coords: torch.Tensor) -> torch.Tensor:
    """Scale coords to [0, 1] using their bounding box (per sample, valid patches)."""
    cmin = coords.min(dim=0, keepdim=True).values
    cmax = coords.max(dim=0, keepdim=True).values
    extent = (cmax - cmin).clamp_min(1e-6)
    return (coords - cmin) / extent


def build_knn_adjacency(coords: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """k-NN edges over patch coordinates.

    Args:
        coords: [n, 2] coordinates of the valid patches of one slide.
        k:      number of neighbours per patch.
    Returns:
        src, dst: [n*k_eff] index tensors of directed edges (i -> neighbour).
    """
    n = coords.shape[0]
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        empty = coords.new_zeros(0, dtype=torch.long)
        return empty, empty
    dist = torch.cdist(coords, coords)                       # [n, n]
    dist.fill_diagonal_(float("inf"))
    nn_idx = dist.topk(k_eff, dim=1, largest=False).indices  # [n, k_eff]
    src = torch.arange(n, device=coords.device).repeat_interleave(k_eff)
    dst = nn_idx.reshape(-1)
    return src, dst


def _iter_valid(
    coords: torch.Tensor, mask: torch.Tensor, max_patches: int, generator: Optional[torch.Generator]
):
    """Yield (sample_index, valid_patch_indices) with optional subsampling."""
    bsz = coords.shape[0]
    for b in range(bsz):
        idx = mask[b].nonzero(as_tuple=False).squeeze(1)
        if idx.numel() > max_patches:
            perm = torch.randperm(idx.numel(), device=idx.device, generator=generator)[:max_patches]
            idx = idx[perm]
        yield b, idx


def graph_tv_loss(
    maps: torch.Tensor,
    coords: torch.Tensor,
    mask: torch.Tensor,
    k: int = 8,
    max_patches: int = 2048,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Total-variation smoothness of prototype assignments over the patch k-NN graph.

    Penalises squared assignment differences between neighbouring patches so prototypes
    form spatially coherent regions on the slide.

    Args:
        maps:   [B, P, N] soft prototype assignments.
        coords: [B, N, 2] patch coordinates.
        mask:   [B, N] validity mask.
    """
    total = maps.new_zeros(())
    count = 0
    for b, idx in _iter_valid(coords, mask, max_patches, generator):
        if idx.numel() < 2:
            continue
        c = _normalise_coords(coords[b, idx])                # [n, 2]
        a = maps[b, :, idx].transpose(0, 1)                  # [n, P]
        src, dst = build_knn_adjacency(c, k)
        if src.numel() == 0:
            continue
        diff = a[src] - a[dst]                               # [E, P]
        total = total + diff.pow(2).sum(dim=1).mean()
        count += 1
    return total / max(count, 1)


def spatial_concentration_loss(
    maps: torch.Tensor,
    coords: torch.Tensor,
    mask: torch.Tensor,
    num_foreground: int,
    max_patches: int = 4096,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Spatial compactness of each foreground prototype's assignment mass.

    For every foreground prototype we compute the assignment-weighted coordinate
    centroid and the weighted spatial variance (in normalised slide coordinates), then
    average. Lower variance => the prototype concentrates on a compact slide region.
    """
    total = maps.new_zeros(())
    count = 0
    for b, idx in _iter_valid(coords, mask, max_patches, generator):
        if idx.numel() < 2:
            continue
        c = _normalise_coords(coords[b, idx])                # [n, 2]
        w = maps[b, :num_foreground, idx]                    # [K, n]
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)   # normalise per prototype
        centroid = w @ c                                     # [K, 2]
        # weighted variance: sum_n w * ||c - centroid||^2
        diff_sq = (c.unsqueeze(0) - centroid.unsqueeze(1)).pow(2).sum(-1)  # [K, n]
        var = (w * diff_sq).sum(dim=1)                       # [K]
        total = total + var.mean()
        count += 1
    return total / max(count, 1)
