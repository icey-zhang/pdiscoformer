"""Dataset for bags of pre-extracted WSI patch features.

A "bag" is a single whole-slide image represented by a variable number of patch
feature vectors ``[N, D]`` (optionally with patch coordinates ``[N, 2]`` used by the
spatial regularizers). Features are read from a manifest that lists, for every slide,
its id, label and the path to a ``.pt``/``.h5`` feature file.

Manifest format (JSON)::

    {
      "samples": [
        {"id": "slide_001", "label": "3",     "feat_path": "slide_001.h5"},
        {"id": "slide_002", "label": "0,1,1", "feat_path": "slide_002.pt"}
      ]
    }

``label`` is a single integer for multi-class / binary tasks, or a comma separated
multi-hot vector for multi-label tasks.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

try:
    import h5py
except ImportError:  # h5py is only needed for .h5 features
    h5py = None

Label = Union[int, List[int]]
Sample = Tuple[str, str, Label]


def _mmap_paths(cache_dir: str, slide_index: int) -> Tuple[str, str]:
    mmap_path = os.path.join(cache_dir, f"feats_{slide_index:06d}.mmap")
    meta_path = os.path.join(cache_dir, f"feats_{slide_index:06d}.json")
    return mmap_path, meta_path


def _write_memmap(mmap_path: str, meta_path: str, feats: torch.Tensor) -> None:
    os.makedirs(os.path.dirname(mmap_path), exist_ok=True)
    feats_np = feats.detach().cpu().numpy()
    mm = np.memmap(mmap_path, mode="w+", dtype=feats_np.dtype, shape=feats_np.shape)
    mm[:] = feats_np[:]
    mm.flush()
    meta = {"shape": list(feats_np.shape), "dtype": str(feats_np.dtype)}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _open_memmap(mmap_path: str, meta_path: str) -> np.memmap:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    shape = tuple(int(x) for x in meta["shape"])
    dtype = np.dtype(meta["dtype"])
    return np.memmap(mmap_path, mode="r", dtype=dtype, shape=shape)


class WSIBagDataset(Dataset):
    """Loads ``(features, coords, label, slide_name)`` for every slide in a manifest."""

    def __init__(
        self,
        manifest_path: str,
        feat_dir: str,
        multi_label: bool = False,
        preload_mode: str = "lazy",  # "lazy" | "preload" | "mmap"
        mmap_cache_dir: Optional[str] = None,
        feat_key: str = "features",
        coords_key: str = "coords",
        load_coords: bool = True,
    ) -> None:
        self.multi_label = bool(multi_label)
        self.preload_mode = self._normalize_mode(preload_mode)
        self.feat_key = feat_key
        self.coords_key = coords_key
        self.load_coords = load_coords
        self.mmap_cache_dir = self._init_mmap_dir(self.preload_mode, mmap_cache_dir)

        self.samples: List[Sample] = self.load_manifest(manifest_path, feat_dir, self.multi_label)

        self._label_length: Optional[int] = None
        for _, _, label in self.samples:
            self._label_length = self._validate_label(label, self._label_length)

        # In "preload"/"mmap" mode all bags are materialised up front. In "lazy"
        # mode features are read from disk on every __getitem__ (preferred for large
        # cohorts that do not fit in RAM).
        self._cache: List[Optional[Tuple[Any, Optional[Any]]]] = [None] * len(self.samples)
        if self.preload_mode in ("preload", "mmap"):
            for index, (_, feat_path, _) in enumerate(
                tqdm(self.samples, desc=f"load slides ({self.preload_mode})", dynamic_ncols=True)
            ):
                self._cache[index] = self._materialise(index, feat_path)

        print(f"[PD-MIL DATA] num_slides={len(self.samples)} multi_label={self.multi_label}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Optional[torch.Tensor], Label, str]:
        slide_name, feat_path, label = self.samples[index]
        cached = self._cache[index]
        if cached is None:
            feats, coords = self._materialise(index, feat_path)
        else:
            feats, coords = cached

        feats = torch.as_tensor(np.asarray(feats), dtype=torch.float32)
        coords_t = None if coords is None else torch.as_tensor(np.asarray(coords), dtype=torch.float32)
        return feats, coords_t, label, slide_name

    @property
    def labels(self) -> List[Label]:
        """All slide labels in dataset order (used by the balanced sampler)."""
        return [label for _, _, label in self.samples]

    @property
    def label_length(self) -> Optional[int]:
        """Number of classes for multi-label tasks, ``None`` otherwise."""
        return self._label_length

    @staticmethod
    def _normalize_mode(preload_mode: str) -> str:
        mode = str(preload_mode).lower().strip()
        if mode not in ("lazy", "preload", "mmap"):
            raise ValueError(f"Unsupported preload_mode: {mode}. Use 'lazy', 'preload' or 'mmap'.")
        return mode

    @staticmethod
    def _init_mmap_dir(mode: str, mmap_cache_dir: Optional[str]) -> Optional[str]:
        if mode != "mmap":
            return None
        if not mmap_cache_dir:
            raise ValueError("preload_mode='mmap' requires mmap_cache_dir")
        os.makedirs(mmap_cache_dir, exist_ok=True)
        return str(mmap_cache_dir)

    @staticmethod
    def load_manifest(manifest_path: str, feat_dir: str, multi_label: bool) -> List[Sample]:
        with open(manifest_path, "r", encoding="utf-8") as file:
            manifest: Dict[str, Any] = json.load(file)

        results: List[Sample] = []
        for item in manifest["samples"]:
            slide_name = str(item["id"])
            raw_label = str(item["label"])
            if multi_label:
                label: Label = [int(x) for x in raw_label.split(",")]
            else:
                label = int(raw_label)
            feat_path = os.path.join(feat_dir, os.path.basename(item["feat_path"]))
            results.append((slide_name, feat_path, label))
        return results

    def _validate_label(self, label: Label, label_length: Optional[int]) -> Optional[int]:
        if self.multi_label:
            if not isinstance(label, list):
                raise TypeError(f"multi_label=True but got non-list label: {type(label)}")
            if label_length is None:
                return len(label)
            if len(label) != label_length:
                raise ValueError(f"Inconsistent multi-hot length: {len(label)} vs {label_length}")
            return label_length
        if isinstance(label, list):
            raise TypeError("multi_label=False but got list label. Set multi_label=True or fix the manifest.")
        return label_length

    def _materialise(self, index: int, feat_path: str) -> Tuple[Any, Optional[Any]]:
        if self.preload_mode == "mmap":
            mmap_path, meta_path = _mmap_paths(self.mmap_cache_dir, index)
            if not (os.path.exists(mmap_path) and os.path.exists(meta_path)):
                feats, coords = self._read_features(feat_path)
                _write_memmap(mmap_path, meta_path, feats)
                return _open_memmap(mmap_path, meta_path), coords
            # Coords are not memmapped (small); re-read them from the source file.
            _, coords = self._read_features(feat_path, feats_needed=False)
            return _open_memmap(mmap_path, meta_path), coords
        return self._read_features(feat_path)

    def _read_features(
        self, feat_path: str, feats_needed: bool = True
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if feat_path.endswith(".pt"):
            obj = torch.load(feat_path, map_location="cpu", weights_only=False)
            coords = None
            if isinstance(obj, dict):
                feats = obj.get("features", obj.get("feats"))
                if self.load_coords and self.coords_key in obj:
                    coords = obj[self.coords_key]
            else:
                feats = obj
            feats = self._to_2d_float(feats)
            coords = None if coords is None else torch.as_tensor(np.asarray(coords), dtype=torch.float32)
            return feats, coords

        if feat_path.endswith((".h5", ".hdf5")):
            if h5py is None:
                raise ImportError("Reading .h5 features requires h5py. Install with `pip install h5py`.")
            with h5py.File(feat_path, "r") as f:
                if self.feat_key not in f:
                    raise KeyError(
                        f"feat_key='{self.feat_key}' not found in {feat_path}. "
                        f"datasets={list(f.keys())}"
                    )
                feats = self._to_2d_float(torch.from_numpy(np.asarray(f[self.feat_key][()]))) if feats_needed else None
                coords = None
                if self.load_coords and self.coords_key in f:
                    coords = torch.as_tensor(np.asarray(f[self.coords_key][()]), dtype=torch.float32)
            return feats, coords

        raise ValueError(f"Unsupported feature file extension: {feat_path}")

    @staticmethod
    def _to_2d_float(feats: Any) -> torch.Tensor:
        if not torch.is_tensor(feats):
            feats = torch.as_tensor(np.asarray(feats))
        feats = feats.to(dtype=torch.float32)
        if feats.ndim != 2:
            raise ValueError(f"Expected patch features of shape [N, D], got {tuple(feats.shape)}")
        return feats
