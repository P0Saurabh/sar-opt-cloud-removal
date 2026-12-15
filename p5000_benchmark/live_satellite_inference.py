"""
Live Satellite Fetch + Time-Gap Matching + Cloud-Removal Inference Pipeline.

Fetches real Sentinel-2 (optical) and Sentinel-1 (SAR VV/VH) frames for any
Area of Interest (AOI) and date range via Microsoft Planetary Computer's free
STAC API (no API key required), aligns them onto a common 10 m grid, runs
tiled inference with a trained model (dsen2_cr / sar_opt_cgan / etc.), and
saves the reconstructed cloud-free GeoTIFF + visual comparison PNG.
"""

import argparse
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
import torch

from dataset import normalize_s1, normalize_s2
from models import build_model

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# SEN12MS-CR 13-band Sentinel-2 order:
# B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12
# Note: Sentinel-2 L2A omits B10 (cirrus), so B10 is zero-filled when using L2A.
S2_L2A_BANDS: List[Optional[str]] = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", None, "B11", "B12",
]


def _parse_iso_dt(dt_str: str) -> datetime:
    return datetime.fromisoformat(dt_str.replace("Z", "+00:00"))


def search_time_matched_pair(
    bbox: List[float],
    date_range: str,
    min_cloud_pct: float = 20.0,
    max_time_gap_days: int = 12,
) -> Dict:
    """
    Search Planetary Computer STAC for a cloudy Sentinel-2 L2A frame and the
    closest-in-time Sentinel-1 RTC (VV+VH) frame covering `bbox`.
    """
    try:
        import planetary_computer
        from pystac_client import Client
    except ImportError as exc:
        raise ImportError(
            "Missing live satellite dependencies. Install with:\n"
            "  pip install pystac-client planetary-computer"
        ) from exc

    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    s2_search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"gte": min_cloud_pct}},
        max_items=25,
    )
    s2_items = list(s2_search.items())
    if not s2_items:
        # Fallback: accept any cloud cover in the window
        s2_search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=date_range,
            max_items=25,
        )
        s2_items = list(s2_search.items())
    if not s2_items:
        raise RuntimeError(f"No Sentinel-2 L2A items found for bbox={bbox}, datetime={date_range}")

    s1_search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=date_range,
        max_items=40,
    )
    s1_items = list(s1_search.items())
    if not s1_items:
        raise RuntimeError(f"No Sentinel-1 RTC items found for bbox={bbox}, datetime={date_range}")

    # Pick the (S2, S1) pair with the smallest time gap (preferring moderate-to-high cloud S2)
    best_pair = None
    best_gap_hours = float("inf")
    for s2_it in s2_items:
        t2 = _parse_iso_dt(s2_it.properties["datetime"])
        for s1_it in s1_items:
            if "vv" not in s1_it.assets or "vh" not in s1_it.assets:
                continue
            t1 = _parse_iso_dt(s1_it.properties["datetime"])
            gap_hours = abs((t2 - t1).total_seconds()) / 3600.0
            if gap_hours <= max_time_gap_days * 24.0 and gap_hours < best_gap_hours:
                best_gap_hours = gap_hours
                best_pair = (s2_it, s1_it)

    if best_pair is None:
        raise RuntimeError(
            f"Found {len(s2_items)} S2 and {len(s1_items)} S1 items, "
            f"but none within ±{max_time_gap_days} days."
        )

    s2_item, s1_item = best_pair

    # Optional: also look for a near-clear reference S2 frame in the same window
    ref_search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lte": 10.0}},
        max_items=10,
    )
    ref_items = list(ref_search.items())
    ref_item = min(
        ref_items,
        key=lambda it: abs((_parse_iso_dt(it.properties["datetime"]) - _parse_iso_dt(s2_item.properties["datetime"])).total_seconds()),
    ) if ref_items else None

    return {
        "s2_cloudy": s2_item,
        "s1": s1_item,
        "s2_clear_ref": ref_item,
        "time_gap_hours": best_gap_hours,
    }


def _build_target_grid(bbox: List[float], target_crs: CRS, out_size: Tuple[int, int]):
    """Create destination affine transform & dimensions for an EPSG:4326 bbox."""
    h, w = out_size
    left, bottom, right, top = transform_bounds(CRS.from_epsg(4326), target_crs, *bbox)
    transform = from_bounds(left, bottom, right, top, w, h)
    return transform, h, w


def _read_reprojected_asset(
    href: str,
    dst_crs: CRS,
    dst_transform,
    dst_h: int,
    dst_w: int,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Read a remote COG asset window and reproject onto the target 10 m grid."""
    dst = np.zeros((dst_h, dst_w), dtype=np.float32)
    with rasterio.open(href) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
        )
    return dst


def fetch_aligned_pair(
    pair: Dict,
    bbox: List[float],
    grid_size: Tuple[int, int] = (512, 512),
) -> Dict[str, object]:
    """
    Download and co-register Sentinel-2 (13 bands) + Sentinel-1 (VV/VH in dB)
    onto a common `grid_size` (H, W) UTM grid.
    """
    s2_item = pair["s2_cloudy"]
    s1_item = pair["s1"]

    with rasterio.open(s2_item.assets["B04"].href) as ref_src:
        dst_crs = ref_src.crs

    dst_transform, dst_h, dst_w = _build_target_grid(bbox, dst_crs, grid_size)

    s2_bands = []
    for band_name in S2_L2A_BANDS:
        if band_name is None or band_name not in s2_item.assets:
            s2_bands.append(np.zeros((dst_h, dst_w), dtype=np.float32))
        else:
            arr = _read_reprojected_asset(s2_item.assets[band_name].href, dst_crs, dst_transform, dst_h, dst_w)
            s2_bands.append(arr)
    s2_raw = np.stack(s2_bands, axis=0)

    # Sentinel-1 RTC is linear backscatter power -> convert to dB before normalize_s1
    s1_vv_lin = _read_reprojected_asset(s1_item.assets["vv"].href, dst_crs, dst_transform, dst_h, dst_w)
    s1_vh_lin = _read_reprojected_asset(s1_item.assets["vh"].href, dst_crs, dst_transform, dst_h, dst_w)
    s1_vv_db = 10.0 * np.log10(np.clip(s1_vv_lin, 1e-6, None))
    s1_vh_db = 10.0 * np.log10(np.clip(s1_vh_lin, 1e-6, None))
    s1_raw = np.stack([s1_vv_db, s1_vh_db], axis=0)

    s2_clear_norm = None
    if pair.get("s2_clear_ref") is not None:
        ref_bands = []
        ref_item = pair["s2_clear_ref"]
        for band_name in S2_L2A_BANDS:
            if band_name is None or band_name not in ref_item.assets:
                ref_bands.append(np.zeros((dst_h, dst_w), dtype=np.float32))
            else:
                ref_bands.append(
                    _read_reprojected_asset(ref_item.assets[band_name].href, dst_crs, dst_transform, dst_h, dst_w)
                )
        s2_clear_norm = normalize_s2(np.stack(ref_bands, axis=0))

    return {
        "s2_cloudy": normalize_s2(s2_raw),
        "s1": normalize_s1(s1_raw),
        "s2_clear_ref": s2_clear_norm,
        "crs": dst_crs,
        "transform": dst_transform,
    }


def load_trained_model(
    checkpoint_path: str,
    model_name: Optional[str] = None,
    base_ch: int = 48,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, str, torch.device]:
    """Load a saved *_best.pt, *_last.pt, or *_bundle.pt checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        model_name = model_name or ckpt.get("model_name")
        base_ch = int(ckpt.get("base_ch", base_ch))
        state = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt))
    else:
        state = ckpt

    if not model_name:
        raise ValueError("Specify `model_name` (e.g. 'dsen2_cr' or 'sar_opt_cgan').")

    model = build_model(model_name, base_ch=base_ch).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, model_name, device


@torch.no_grad()
def run_tiled_inference(
    model: torch.nn.Module,
    s2_cloudy: np.ndarray,
    s1: np.ndarray,
    device: torch.device,
    tile_size: int = 256,
    stride: int = 192,
) -> np.ndarray:
    """Run overlap-blended tiled inference over a (13, H, W) + (2, H, W) scene."""
    _, h, w = s2_cloudy.shape
    if not 0 < stride <= tile_size or tile_size % 8:
        raise ValueError("Use a tile size divisible by eight and a stride between one and the tile size.")
    if s1.shape != (2, h, w) or s2_cloudy.shape[0] != 13 or not min(h, w):
        raise ValueError("Expected aligned nonempty 13-band optical and 2-band SAR inputs.")
    original_h, original_w = h, w
    if min(h, w) < tile_size:
        padding = ((0, 0), (0, max(0, tile_size - h)), (0, max(0, tile_size - w)))
        s2_cloudy = np.pad(s2_cloudy, padding, mode="edge")
        s1 = np.pad(s1, padding, mode="edge")
        _, h, w = s2_cloudy.shape
    pred_acc = np.zeros_like(s2_cloudy, dtype=np.float32)
    weight_acc = np.zeros((1, h, w), dtype=np.float32)

    # Smooth 2D cosine window so tile boundaries blend seamlessly
    win_1d = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    win_2d = np.outer(win_1d, win_1d)[None, :, :]

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(h - tile_size)
    if xs[-1] + tile_size < w:
        xs.append(w - tile_size)

    for y in ys:
        for x in xs:
            s2_t = torch.from_numpy(s2_cloudy[:, y : y + tile_size, x : x + tile_size]).unsqueeze(0).to(device)
            s1_t = torch.from_numpy(s1[:, y : y + tile_size, x : x + tile_size]).unsqueeze(0).to(device)
            out_t, _ = model(s2_t, s1_t)
            pred_acc[:, y : y + tile_size, x : x + tile_size] += out_t[0].cpu().numpy() * win_2d
            weight_acc[:, y : y + tile_size, x : x + tile_size] += win_2d

    # The cropped Hann window is strictly positive, even at the four corners.
    pred_acc /= weight_acc
    return np.clip(pred_acc[:, :original_h, :original_w], 0.0, 1.0)


def enhanced_rgb(pred: np.ndarray) -> np.ndarray:
    """Display-only stretch and bounded luminance sharpening for Sentinel-2 RGB."""
    rgb = np.clip(pred[[3, 2, 1]].transpose(1, 2, 0), 0, 1).astype(np.float32)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    low, high = np.percentile(luminance, [1, 99])
    # Bound the stretch for flat, dark or completely cloud-covered patches.
    black = min(float(low) * 0.8, 0.06)
    white = max(float(high), 0.22)
    scaled = np.clip((rgb - black) / (white - black), 0, 1) ** 0.77
    intensity = torch.from_numpy(scaled.mean(axis=2))[None, None]
    smooth = torch.nn.functional.avg_pool2d(intensity, 3, 1, 1, count_include_pad=False)
    detail = (intensity - smooth)[0, 0].numpy().clip(-0.06, 0.06)
    return np.clip(scaled + 0.45 * detail[..., None], 0, 1)


def save_outputs(
    out_dir: str,
    model_name: str,
    aligned: Dict[str, object],
    pred: np.ndarray,
) -> Tuple[str, str]:
    """Save reconstructed 13-band GeoTIFF and RGB visual comparison PNG."""
    os.makedirs(out_dir, exist_ok=True)
    tif_path = os.path.join(out_dir, f"live_{model_name}_reconstructed.tif")
    png_path = os.path.join(out_dir, f"live_{model_name}_comparison.png")

    _, h, w = pred.shape
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=pred.shape[0],
        dtype="uint16",
        crs=aligned["crs"],
        transform=aligned["transform"],
    ) as dst:
        dst.write(np.clip(pred * 10000.0, 0, 10000).astype(np.uint16))

    import matplotlib.pyplot as plt

    def to_rgb(arr: np.ndarray) -> np.ndarray:
        rgb = arr[[3, 2, 1]].transpose(1, 2, 0)
        return np.clip(rgb * 3.0, 0.0, 1.0)

    has_ref = aligned.get("s2_clear_ref") is not None
    preview = enhanced_rgb(pred)
    plt.imsave(os.path.join(out_dir, f"live_{model_name}_enhanced.png"), preview)
    cols = 5 if has_ref else 4
    fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 4.2))
    axes[0].imshow(aligned["s1"][0], cmap="gray")
    axes[0].set_title("Sentinel-1 VV")
    axes[1].imshow(to_rgb(aligned["s2_cloudy"]))
    axes[1].set_title("Cloudy Sentinel-2")
    axes[2].imshow(to_rgb(pred))
    axes[2].set_title(f"Reconstruction ({model_name})", fontsize=10)
    axes[3].imshow(preview)
    axes[3].set_title("Enhanced RGB preview")
    if has_ref:
        axes[4].imshow(to_rgb(aligned["s2_clear_ref"]))
        axes[4].set_title("Clear reference")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return tif_path, png_path


def main():
    parser = argparse.ArgumentParser(description="Live Satellite Fetch + Cloud Removal Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to *_best.pt or *_bundle.pt")
    parser.add_argument("--model", type=str, default="dsen2_cr", help="Model name (e.g. dsen2_cr, sar_opt_cgan)")
    parser.add_argument("--bbox", nargs=4, type=float, default=[73.75, 18.45, 73.85, 18.55], help="min_lon min_lat max_lon max_lat")
    parser.add_argument("--date-range", type=str, default="2024-07-01/2024-08-15")
    parser.add_argument("--max-gap-days", type=int, default=12)
    parser.add_argument("--grid-size", type=int, default=512, help="Output square pixel size (multiple of 256)")
    parser.add_argument("--out-dir", type=str, default="outputs_live")
    args = parser.parse_args()

    pair = search_time_matched_pair(
        bbox=args.bbox,
        date_range=args.date_range,
        max_time_gap_days=args.max_gap_days,
    )
    print(
        f"Matched S2 ({pair['s2_cloudy'].properties['datetime']}) + "
        f"S1 ({pair['s1'].properties['datetime']}) | gap = {pair['time_gap_hours']:.1f} hrs"
    )
    aligned = fetch_aligned_pair(pair, bbox=args.bbox, grid_size=(args.grid_size, args.grid_size))
    model, m_name, device = load_trained_model(args.checkpoint, model_name=args.model)
    pred = run_tiled_inference(model, aligned["s2_cloudy"], aligned["s1"], device=device)
    tif_path, png_path = save_outputs(args.out_dir, m_name, aligned, pred)
    print(f"Saved GeoTIFF: {tif_path}\nSaved PNG:     {png_path}")


if __name__ == "__main__":
    main()
