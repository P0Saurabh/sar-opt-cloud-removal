"""
PyTorch Dataset for SEN12MS-CR (ROIs1158_spring or full dataset).

Supports both directory layouts:
  1. Nested official layout: <root>/ROIs1158_spring/s1_<id>/...
  2. Flat extracted layout: <root>/ROIs1158_spring_s1/s1_<id>/...
"""

import os
import re
from glob import glob
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


def normalize_s1(s1: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-1 VV/VH dB backscatter from [-25, 0] to [0, 1]."""
    s1 = np.nan_to_num(s1.astype(np.float32), nan=-25.0, posinf=0.0, neginf=-25.0)
    s1 = np.clip(s1, -25.0, 0.0)
    return (s1 + 25.0) / 25.0


def normalize_s2(s2: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-2 13-band reflectance from [0, 10000] to [0, 1]."""
    s2 = np.nan_to_num(s2.astype(np.float32), nan=0.0, posinf=10000.0, neginf=0.0)
    s2 = np.clip(s2, 0.0, 10000.0)
    return s2 / 10000.0


def _find_sensor_root(base_dir: str, season: str, sensor: str) -> Optional[str]:
    """Locate sensor directory in either flat or nested SEN12MS-CR layout."""
    flat_dir = os.path.join(base_dir, f"{season}_{sensor}")
    if os.path.isdir(flat_dir):
        return flat_dir
    nested_dir = os.path.join(base_dir, season)
    if os.path.isdir(nested_dir):
        return nested_dir
    return None


def _discover_triplets(
    base_dir: str,
    season: str = "ROIs1158_spring",
    max_scenes: Optional[int] = None,
    allow_synthetic_cloudy: bool = False,
) -> Tuple[List[Dict[str, str]], bool]:
    """Discover matched (s1, s2, s2_cloudy) GeoTIFF triplets."""
    s1_root = _find_sensor_root(base_dir, season, "s1")
    s2_root = _find_sensor_root(base_dir, season, "s2")
    s2c_root = _find_sensor_root(base_dir, season, "s2_cloudy")

    if s1_root is None or s2_root is None:
        raise FileNotFoundError(
            f"Could not find extracted {season}_s1 and {season}_s2 under {base_dir}. "
            "Extract ROIs1158_spring_s1.tar.gz and ROIs1158_spring_s2.tar.gz first."
        )

    has_real_cloudy = s2c_root is not None
    if not has_real_cloudy and not allow_synthetic_cloudy:
        raise FileNotFoundError(
            f"Could not find {season}_s2_cloudy under {base_dir}. "
            "Extract ROIs1158_spring_s2_cloudy.tar.gz or pass --synthetic-cloud for smoke testing."
        )

    s1_scenes = sorted(glob(os.path.join(s1_root, "s1_*")))
    if max_scenes is not None:
        s1_scenes = s1_scenes[:max_scenes]

    samples: List[Dict[str, str]] = []
    patch_re = re.compile(r"_p(\d+)\.tif$")

    for s1_scene_dir in s1_scenes:
        scene_folder = os.path.basename(s1_scene_dir)
        scene_id = scene_folder.split("_", 1)[1]
        s2_scene_dir = os.path.join(s2_root, f"s2_{scene_id}")
        if not os.path.isdir(s2_scene_dir):
            continue

        s2c_scene_dir = os.path.join(s2c_root, f"s2_cloudy_{scene_id}") if has_real_cloudy else None
        if has_real_cloudy and not os.path.isdir(s2c_scene_dir):
            continue

        for s1_path in sorted(glob(os.path.join(s1_scene_dir, "*.tif"))):
            m = patch_re.search(os.path.basename(s1_path))
            if not m:
                continue
            pid = m.group(1)
            s2_path = os.path.join(s2_scene_dir, f"{season}_s2_{scene_id}_p{pid}.tif")
            if not os.path.isfile(s2_path):
                continue

            if has_real_cloudy:
                s2c_path = os.path.join(s2c_scene_dir, f"{season}_s2_cloudy_{scene_id}_p{pid}.tif")
                if not os.path.isfile(s2c_path):
                    continue
            else:
                s2c_path = ""

            samples.append(
                {
                    "scene_id": scene_id,
                    "patch_id": pid,
                    "s1": s1_path,
                    "s2": s2_path,
                    "s2_cloudy": s2c_path,
                }
            )

    return samples, has_real_cloudy


def _apply_synthetic_cloud(s2_clear: np.ndarray, seed: int) -> np.ndarray:
    """Fallback synthetic cloud mask when s2_cloudy archive is not yet extracted."""
    rng = np.random.default_rng(seed)
    _, h, w = s2_clear.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cloud_map = np.zeros((h, w), dtype=np.float32)
    for _ in range(rng.integers(2, 6)):
        cy = rng.uniform(0.15 * h, 0.85 * h)
        cx = rng.uniform(0.15 * w, 0.85 * w)
        ry = rng.uniform(0.12 * h, 0.35 * h)
        rx = rng.uniform(0.12 * w, 0.35 * w)
        blob = np.exp(-(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))
        cloud_map = np.maximum(cloud_map, blob)
    alpha = np.clip((cloud_map - 0.25) / 0.55, 0.0, 0.95)[None, :, :]
    cloud_val = rng.uniform(0.65, 0.95)
    return np.clip(s2_clear * (1.0 - alpha) + cloud_val * alpha, 0.0, 1.0).astype(np.float32)


class SEN12MSCRTorchDataset(Dataset):
    """Scene-split PyTorch dataset for SEN12MS-CR triplets."""

    def __init__(
        self,
        samples: List[Dict[str, str]],
        has_real_cloudy: bool = True,
        crop_size: Optional[int] = None,
        is_train: bool = True,
        augment: bool = False,
    ):
        self.samples = samples
        self.has_real_cloudy = has_real_cloudy
        self.crop_size = crop_size
        self.is_train = is_train
        self.augment = augment and is_train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        with rasterio.open(item["s1"]) as src:
            s1 = normalize_s1(src.read())
        with rasterio.open(item["s2"]) as src:
            s2_clear = normalize_s2(src.read())

        if self.has_real_cloudy and item["s2_cloudy"]:
            with rasterio.open(item["s2_cloudy"]) as src:
                s2_cloudy = normalize_s2(src.read())
        else:
            s2_cloudy = _apply_synthetic_cloud(s2_clear, seed=int(item["patch_id"]) + idx)

        if self.crop_size is not None and self.crop_size < s2_clear.shape[1]:
            h, w = s2_clear.shape[1], s2_clear.shape[2]
            if self.is_train:
                top = np.random.randint(0, h - self.crop_size + 1)
                left = np.random.randint(0, w - self.crop_size + 1)
            else:
                top = (h - self.crop_size) // 2
                left = (w - self.crop_size) // 2
            s1 = s1[:, top : top + self.crop_size, left : left + self.crop_size]
            s2_clear = s2_clear[:, top : top + self.crop_size, left : left + self.crop_size]
            s2_cloudy = s2_cloudy[:, top : top + self.crop_size, left : left + self.crop_size]

        if self.augment:
            # The same spatial transform must apply to all sensors and the target.
            axes = tuple(axis for axis in (1, 2) if np.random.randint(2))
            if axes:
                s1 = np.flip(s1, axes).copy()
                s2_cloudy = np.flip(s2_cloudy, axes).copy()
                s2_clear = np.flip(s2_clear, axes).copy()

        return {
            "s1": torch.from_numpy(s1),
            "s2_cloudy": torch.from_numpy(s2_cloudy),
            "s2_clear": torch.from_numpy(s2_clear),
            "scene_id": item["scene_id"],
            "patch_id": item["patch_id"],
        }


def _balanced_subset(samples, limit, rng):
    """Draw without replacement, taking one random patch per scene per round."""
    if limit >= len(samples):
        return samples
    groups = {}
    for item in samples:
        groups.setdefault(item["scene_id"], []).append(item)
    active = list(groups.values())
    for group in active:
        rng.shuffle(group)
    selected = []
    while active and len(selected) < limit:
        rng.shuffle(active)
        for group in active:
            selected.append(group.pop())
            if len(selected) == limit:
                break
        active = [group for group in active if group]
    return selected


def build_scene_splits(
    base_dir: str,
    season: str = "ROIs1158_spring",
    max_scenes: Optional[int] = 10,
    max_patches_per_split: Optional[int] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    allow_synthetic_cloudy: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]], bool]:
    """Split dataset by scene_id so patches from the same scene never leak across splits."""
    all_samples, has_real_cloudy = _discover_triplets(
        base_dir=base_dir,
        season=season,
        max_scenes=max_scenes,
        allow_synthetic_cloudy=allow_synthetic_cloudy,
    )
    if not all_samples:
        raise RuntimeError("No matched S1/S2 triplets found.")

    scene_ids = sorted({s["scene_id"] for s in all_samples})
    rng = np.random.default_rng(seed)
    rng.shuffle(scene_ids)

    n = len(scene_ids)
    if n < 3:
        raise ValueError("At least three matched scenes are required for independent splits.")
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_test + n_val >= n:
        raise ValueError("Split ratios leave no training scenes.")

    test_scenes = set(scene_ids[:n_test])
    val_scenes = set(scene_ids[n_test : n_test + n_val])
    train_scenes = set(scene_ids[n_test + n_val :])

    train_s = [s for s in all_samples if s["scene_id"] in train_scenes]
    val_s = [s for s in all_samples if s["scene_id"] in val_scenes]
    test_s = [s for s in all_samples if s["scene_id"] in test_scenes]

    if max_patches_per_split is not None:
        if max_patches_per_split < 1:
            raise ValueError("Patch limit must be positive.")
        eval_limit = max(1, max_patches_per_split // 4)
        train_s = _balanced_subset(train_s, max_patches_per_split, rng)
        val_s = _balanced_subset(val_s, eval_limit, rng)
        test_s = _balanced_subset(test_s, eval_limit, rng)

    return train_s, val_s, test_s, has_real_cloudy
