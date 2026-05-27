"""Collate variable-length feature bags into padded, masked batches."""

from typing import List, Optional, Tuple

import torch

from pd_mil.data.dataset import Label


class BagCollator:
    """Pads bags to the largest bag in the batch and builds a validity mask.

    Returns a dict with:
        feats:   FloatTensor [B, N_max, D]
        coords:  FloatTensor [B, N_max, 2] or None (only if every bag has coords)
        mask:    BoolTensor  [B, N_max]   (True = real patch, False = padding)
        labels:  LongTensor  [B]          (multi-class / binary)
                 FloatTensor [B, C]       (multi-label, multi-hot)
        names:   list[str]
    """

    def __init__(self, multi_label: bool = False) -> None:
        self.multi_label = multi_label

    def __call__(
        self, batch: List[Tuple[torch.Tensor, Optional[torch.Tensor], Label, str]]
    ) -> dict:
        feats_list, coords_list, labels, names = zip(*batch)

        dim = feats_list[0].shape[1]
        lengths = [f.shape[0] for f in feats_list]
        n_max = max(lengths)
        bsz = len(feats_list)

        feats = feats_list[0].new_zeros((bsz, n_max, dim))
        mask = torch.zeros((bsz, n_max), dtype=torch.bool)
        for i, (f, n) in enumerate(zip(feats_list, lengths)):
            feats[i, :n] = f
            mask[i, :n] = True

        coords = None
        if all(c is not None for c in coords_list):
            coords = torch.zeros((bsz, n_max, coords_list[0].shape[1]), dtype=torch.float32)
            for i, (c, n) in enumerate(zip(coords_list, lengths)):
                coords[i, :n] = c

        if self.multi_label:
            labels_t = torch.tensor([list(map(float, lb)) for lb in labels], dtype=torch.float32)
        else:
            labels_t = torch.tensor([int(lb) for lb in labels], dtype=torch.long)

        return {
            "feats": feats,
            "coords": coords,
            "mask": mask,
            "labels": labels_t,
            "names": list(names),
        }
