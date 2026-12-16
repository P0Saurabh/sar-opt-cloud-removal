"""
SEN12MS-CR evaluation metrics matching the official benchmark protocol:
  - MAE  (down): Mean Absolute Error in [0, 1] reflectance
  - SAM  (down): Spectral Angle Mapper in degrees
  - PSNR (up):   Peak Signal-to-Noise Ratio (dB, data_range=1.0)
  - SSIM (up):   Structural Similarity Index (data_range=1.0)
  - NDVI Error (down): Mean absolute error on (B8 - B4) / (B8 + B4 + eps)
"""

import math
from typing import Dict

import torch
import torch.nn.functional as F


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target))


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    psnr = 10.0 * torch.log10((data_range ** 2) / mse)
    return torch.mean(psnr)


def compute_sam(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute Spectral Angle Mapper in degrees over spectral dimension (dim=1)."""
    dot = torch.sum(pred * target, dim=1)
    norm_p = torch.norm(pred, dim=1)
    norm_t = torch.norm(target, dim=1)
    cos_sim = torch.clamp(dot / (norm_p * norm_t + eps), -1.0 + 1e-7, 1.0 - 1e-7)
    angles = torch.acos(cos_sim) * (180.0 / math.pi)
    return torch.mean(angles)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 13, device=None, dtype=None):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] * g[None, :]
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def compute_ssim_map(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, data_range: float = 1.0) -> torch.Tensor:
    """Per-band Gaussian-window SSIM map."""
    channels = pred.shape[1]
    window = _gaussian_window(window_size, 1.5, channels, device=pred.device, dtype=pred.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, data_range: float = 1.0) -> torch.Tensor:
    """Fast GPU-friendly SSIM across all spectral bands."""
    return compute_ssim_map(pred,target,window_size,data_range).mean()


def compute_ndvi_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """NDVI uses Sentinel-2 B04 (index 3, Red) and B08 (index 7, NIR)."""
    red_p, nir_p = pred[:, 3], pred[:, 7]
    red_t, nir_t = target[:, 3], target[:, 7]
    ndvi_p = (nir_p - red_p) / (nir_p + red_p + eps)
    ndvi_t = (nir_t - red_t) / (nir_t + red_t + eps)
    return torch.mean(torch.abs(ndvi_p - ndvi_t))


@torch.no_grad()
def evaluate_batch(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    pred = torch.clamp(pred, 0.0, 1.0)
    target = torch.clamp(target, 0.0, 1.0)
    return {
        "MAE": float(compute_mae(pred, target).item()),
        "SAM": float(compute_sam(pred, target).item()),
        "PSNR": float(compute_psnr(pred, target).item()),
        "SSIM": float(compute_ssim(pred, target).item()),
        "NDVI_Err": float(compute_ndvi_error(pred, target).item()),
    }
