"""Portable MetalSet (DATA-0001) Dataset Loader for EXP-0004.

Reads portable forward-slash relative-path CSV manifests produced by
scripts/audit_metalset.py combined with a runtime --data-root argument.
Zero hardcoded machine paths; works identically on Windows, Linux, and Colab.
"""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

TARGET_COLUMN_MAP: Dict[str, str] = {
    "litho": "litho_relpath",
    "resist": "resist_relpath",
    "printed": "printed_relpath",
}


def _load_grayscale_png(path: Path) -> torch.Tensor:
    """Load an 8-bit grayscale PNG as float32 tensor in [0, 1] of shape (H, W)."""
    with Image.open(path) as im:
        gray = im.convert("L")
        arr = np.asarray(gray, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.copy())


def _resize_2d(img: torch.Tensor, target_size: Tuple[int, int], mode: str = "area") -> torch.Tensor:
    """Deterministically resize a 2D (H, W) float tensor to target_size."""
    if tuple(img.shape) == target_size:
        return img
    x = img.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    if mode == "area":
        out = F.interpolate(x, size=target_size, mode="area")
    elif mode == "bilinear":
        out = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
    else:
        raise ValueError(f"Unsupported resize_mode {mode!r}; expected 'area' or 'bilinear'.")
    return out[0, 0]


class MetalSetDataset(Dataset):
    """Dataset returning (mask, target, stem) from a portable EXP-0004 CSV manifest.

    Args:
        manifest_csv: Path to CSV with header
            stem,mask_relpath,litho_relpath,resist_relpath,printed_relpath,family_id
        data_root: Root directory containing pixelILT/, litho/, resist/, printed/.
        target_channel: One of "litho", "resist", "printed".
        image_size: Target spatial resolution (int or (H, W)).
        resize_mode: "area" (default anti-aliased downsample) or "bilinear".
        random_shift: If True, apply identical random integer circular shift torch.roll
            to both mask and target.
        max_samples: Optional cap on number of samples (for smoke tests / debugging).
        cache_in_ram: Decode and resize once, before any random shifts.
        max_cache_mb: Limit for the cached float32 pairs in MiB.
    """

    def __init__(
        self,
        manifest_csv: Optional[Union[str, Path]],
        data_root: Union[str, Path],
        target_channel: str = "litho",
        image_size: Union[int, Tuple[int, int]] = 128,
        resize_mode: str = "area",
        random_shift: bool = False,
        max_samples: Optional[int] = None,
        *,
        cache_in_ram: bool = False,
        max_cache_mb: float = 1024.0,
        _records: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        super().__init__()
        tc = target_channel.lower().strip()
        if tc not in TARGET_COLUMN_MAP:
            raise ValueError(
                f"target_channel must be one of {tuple(TARGET_COLUMN_MAP)}, got {target_channel!r}"
            )
        if resize_mode not in ("area", "bilinear"):
            raise ValueError(f"resize_mode must be 'area' or 'bilinear', got {resize_mode!r}")

        self.data_root = Path(data_root)
        self.target_channel = tc
        self.target_col = TARGET_COLUMN_MAP[tc]
        self.image_size: Tuple[int, int] = (
            (int(image_size), int(image_size))
            if isinstance(image_size, int)
            else (int(image_size[0]), int(image_size[1]))
        )
        self.resize_mode = resize_mode
        self.random_shift = bool(random_shift)

        if _records is not None:
            records = list(_records)
        else:
            if manifest_csv is None:
                raise ValueError("manifest_csv must be provided unless using from_directory()")
            csv_path = Path(manifest_csv)
            if not csv_path.is_file():
                raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")
            records = []
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                required = {"stem", "mask_relpath", self.target_col}
                if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                    raise ValueError(
                        f"Manifest {csv_path} missing required columns {required}; "
                        f"found {reader.fieldnames}"
                    )
                for row in reader:
                    records.append(row)

        if max_samples is not None:
            records = records[: int(max_samples)]
        if len(records) == 0:
            raise ValueError("MetalSetDataset initialized with zero samples.")
        self.records: List[Dict[str, str]] = records
        self._cache: Optional[torch.Tensor] = None
        self.cache_build_sec = 0.0
        if cache_in_ram:
            build_ram_cache((self,), max_cache_mb)

    @property
    def cache_enabled(self) -> bool:
        return self._cache is not None

    @property
    def cache_samples(self) -> int:
        return len(self._cache) if self._cache is not None else 0

    @property
    def cache_bytes(self) -> int:
        return self._cache.nbytes if self._cache is not None else 0

    @classmethod
    def from_directory(
        cls,
        data_root: Union[str, Path],
        target_channel: str = "litho",
        image_size: Union[int, Tuple[int, int]] = 128,
        resize_mode: str = "area",
        random_shift: bool = False,
        max_samples: Optional[int] = None,
        *,
        cache_in_ram: bool = False,
        max_cache_mb: float = 1024.0,
    ) -> "MetalSetDataset":
        """Direct directory fallback matching pixelILT/<stem>.png and <target_channel>/<stem>.png."""
        root = Path(data_root)
        mask_dir = root / "pixelILT"
        tgt_dir = root / target_channel
        if not mask_dir.is_dir() or not tgt_dir.is_dir():
            raise FileNotFoundError(
                f"Expected subdirectories pixelILT/ and {target_channel}/ under {root}"
            )
        mask_stems = {p.stem for p in mask_dir.glob("*.png")}
        tgt_stems = {p.stem for p in tgt_dir.glob("*.png")}
        matched = sorted(mask_stems & tgt_stems)
        if max_samples is not None:
            matched = matched[: int(max_samples)]
        target_col = TARGET_COLUMN_MAP[target_channel]
        records = [
            {
                "stem": s,
                "mask_relpath": f"pixelILT/{s}.png",
                target_col: f"{target_channel}/{s}.png",
                "family_id": s,
            }
            for s in matched
        ]
        return cls(
            manifest_csv=None,
            data_root=root,
            target_channel=target_channel,
            image_size=image_size,
            resize_mode=resize_mode,
            random_shift=random_shift,
            max_samples=max_samples,
            cache_in_ram=cache_in_ram,
            max_cache_mb=max_cache_mb,
            _records=records,
        )

    def __len__(self) -> int:
        return len(self.records)

    def _load_pair(self, row: Dict[str, str]) -> Tuple[torch.Tensor, torch.Tensor]:
        mask_path = self.data_root / Path(row["mask_relpath"])
        target_path = self.data_root / Path(row[self.target_col])

        mask = _resize_2d(_load_grayscale_png(mask_path), self.image_size, mode=self.resize_mode)
        target = _resize_2d(_load_grayscale_png(target_path), self.image_size, mode=self.resize_mode)
        return mask, target

    def _build_cache(self) -> None:
        start = time.perf_counter()
        # Fill one allocation directly so building the cache never stacks a second copy.
        pairs = torch.empty((len(self), 2, *self.image_size), dtype=torch.float32, device="cpu")
        for i, row in enumerate(self.records):
            pairs[i, 0], pairs[i, 1] = self._load_pair(row)
        self._cache = pairs
        self.cache_build_sec = time.perf_counter() - start

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.records[idx]
        if self._cache is None:
            mask, target = self._load_pair(row)
        else:
            mask, target = self._cache[idx].clone().unbind(0)

        if self.random_shift:
            h, w = self.image_size
            dy = random.randint(0, h - 1)
            dx = random.randint(0, w - 1)
            mask = torch.roll(mask, shifts=(dy, dx), dims=(-2, -1))
            target = torch.roll(target, shifts=(dy, dx), dims=(-2, -1))

        return mask, target, row["stem"]


def build_ram_cache(datasets: Sequence[MetalSetDataset], max_cache_mb: float) -> None:
    """Check the combined payload of all splits before allocating or decoding any PNG."""
    if not math.isfinite(max_cache_mb) or max_cache_mb <= 0:
        raise ValueError("max_cache_mb must be finite and positive")
    required_bytes = 0
    for ds in datasets:
        h, w = ds.image_size
        if h <= 0 or w <= 0:
            raise ValueError("Cached image dimensions must be positive")
        required_bytes += len(ds) * 2 * h * w * torch.float32.itemsize
    if required_bytes > max_cache_mb * 2**20:
        raise ValueError(
            f"Resized RAM cache needs {required_bytes / 2**20:g} MiB, "
            f"exceeding max_cache_mb={max_cache_mb:g} MiB"
        )
    for ds in datasets:
        if not ds.cache_enabled:
            ds._build_cache()
