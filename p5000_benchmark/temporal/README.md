# Multi-temporal satellite reconstruction pilot

This is an independent research path alongside CloudGated V5. It does not change V5, its checkpoint, or its benchmark. The new model is initially trained from scratch because its inputs and output bands differ from the old model. No real temporal model quality has been established yet.

## What the collection pipeline does

- Queries Microsoft Planetary Computer STAC for actual Sentinel-2 L2A and Sentinel-1 RTC observations over twelve geographically separate Indian pilot AOIs. Eight train, two validation, two test locations are fixed in `collect.py`.
- Reads windowed assets over the same projected 10 m grid, preserving georeferencing. Lower-resolution Sentinel-2 bands are resampled; this does not increase their physical resolution.
- Stores twelve L2A reflectance bands (B10 is absent), matched VV/VH radar, SCL-derived clear/cloud masks, radar validity, acquisition IDs, dates, matching gaps, and radiometric metadata. Invalid SCL classes are excluded. If band calibration is absent, the collector uses the Planetary Computer item's `s2:processing_baseline` to determine calibration.
- Uses an atomic per-AOI manifest after four or more usable dates. Completed AOIs are skipped on rerun; incomplete AOIs are recollected. Changes to collection settings require a new directory.
- Key flags and thresholds: `--balanced-clouds` stratifies selection using tile-level `eo:cloud_cover` (defaulting to `50.0` when absent; ~50% `<20%`, ~30% `20–70%`, ~20% `>70%`) and appends `'balanced_clouds'` to `manifest.json` `settings`; `--max-sar-gap` defaults to `12` days; STAC searches use `max_items=500`. SCL classes `[4, 5, 6]` map to `clear` and `[3, 8, 9, 10]` to `cloud` (frames need `(clear | cloud).mean() >= 0.95` and `sar_valid.mean() >= 0.95`). SAR RTC power is converted via `10*log10(max(x, 1e-6))`, clipped to `[-25, 0]`, scaled to `[0, 1]`; both `optical` and `sar` are saved in compressed `float16` `.npz` files.

## Run from the repository root on an internet-connected machine

Use the same Python environment as the existing project; install any missing dependencies with `python -m pip install -r p5000_benchmark/requirements.txt`. PyTorch must already be installed for your CUDA/CPU environment.

First inspect one AOI. This command downloads real observations if the archive is reachable; it is not a synthetic-data generator.

The Telangana check collects up to 16 paired dates. The full pilot includes Telangana and covers 12 locations with up to 192 paired observations. The collector needs at least four usable dates to finish each AOI. Training samples are constructed later from the stored observations, subject to cloud coverage, clear targets, and neighboring dates.

```bash
python -m p5000_benchmark.temporal.collect --area telangana_fields --out data/temporal_pilot --dates 2025-06-01/2025-09-30 --size 768 --max-dates 16
```

Then collect all twelve pilot AOIs with identical settings:

```bash
python -m p5000_benchmark.temporal.collect --out data/temporal_pilot_v2 --dates 2025-01-01/2025-12-31 --size 768 --max-dates 16 --balanced-clouds
```

*(Note: `--balanced-clouds` is stored in `manifest.json` `settings`, so use the same flags across all AOIs in a given `--out` directory to avoid `ValueError: settings changed`.)*

The 768 x 768 grid covers approximately 7.68 x 7.68 km and produces up to nine nonoverlapping 256 x 256 patches per date. Actual sample counts depend on cloud cover, valid radar and available neighboring observations. The archive can rate-limit or lack usable observations, especially during monsoon. If a split has no usable samples, extend the collection window or add new nonoverlapping locations rather than crossing the train/test boundary. Full scenes are not retained. Monitor disk use and network throughput during the pilot.

For Planetary Computer assets without explicit band calibration, the collector uses a quantification factor of 10,000 and applies a DN offset of −1,000 for baseline 04.00 and newer, or zero for earlier baselines. `--dn-offset` overrides this fallback if the raw DN convention has been independently verified. The manifest records each scene's processing baseline and per-band calibration. [Planetary Computer baseline guidance](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a#Baseline-Change)

## Verify and transfer the dataset

From the Windows project root, run this after collecting all twelve locations:

```powershell
.\.venv\Scripts\python.exe -m p5000_benchmark.temporal.validate --data data/temporal_pilot
```

The validator checks the manifests, reads every referenced observation, checks band and mask shapes, and counts usable 256 × 256 training and evaluation samples per location using the actual dataset loader. A pilot with twelve complete locations can still have an empty split if there are too few suitable clear and cloudy dates. A location with zero samples is shown in the breakdown. The validator checks file integrity and sample availability. Visual inspection is still needed to assess image alignment and cloud-mask quality.

After it passes, copy the entire `data/temporal_pilot` folder, including `.npz` files and manifests, into the same relative path in the project on Shavak. Run `python -m p5000_benchmark.temporal.validate --data data/temporal_pilot` on Shavak before starting training. Keep the dataset out of Git.

## Training and matched experiment

The controlled protocol takes an authentic clear-date reference and transplants real cloudy pixels from a distinct donor date at the same place. Unobscured target-date pixels stay unchanged, and only the corresponding radar and two distinct neighboring optical dates are supplied; the target and donor dates cannot be context frames. This creates an exact known target under *constructed* occlusion, not an actual same-date cloud-free ground truth for a genuinely cloudy satellite acquisition. The training and real-cloud deployment distributions can differ. Both past and future context are allowed for retrospective reconstruction.

The network includes shared date-aware optical encoding (masking out cloudy input pixels via `observed * (1 - cloud)`), **per-pixel scalar temporal weighting** (`Conv2d(width, 1, 1) - 2 * |delta|` followed by masked `softmax`), SAR fusion, and a lightweight U-Net (`GroupNorm(4)`, requiring `width % 4 == 0`) with exact clear-pixel preservation. Context dates are ranked by `clear_frac / (1 + abs_gap / max_gap)` over each patch (`--max-gap 45`, `--contexts 2`, `--min-target-valid 0.90`). Loss weights are `1.0 * Charbonnier + 0.2 * cosine_spectral + 0.1 * NDVI + 0.1 * interior_edge` (gradient clip `1.0`). Also supports `--patch` (`256`), `--lr` (`3e-4`), `--seed` (`42`), and `--resume` (reads `last.pt` saved every epoch; without `--resume`, existing `best.pt` raises `FileExistsError`). The same dataset and seed can be used for a single-date ablation:

```bash
python -m p5000_benchmark.temporal.train --data data/temporal_pilot_v2 --out p5000_benchmark/outputs/temporal_v1 --epochs 12 --batch-size 2 --width 32 --workers 2
python -m p5000_benchmark.temporal.train --data data/temporal_pilot_v2 --out p5000_benchmark/outputs/temporal_single --epochs 12 --batch-size 2 --width 32 --workers 2 --single-date
```

Start with batch size 1 if P5000 memory is limited. These are FP32 pilot settings; VRAM utilization and duration have not yet been measured on that GPU. Outputs include `config.json`, `sample_manifest.json`, `history.json`, `best.pt`, `last.pt`, and `test.json` (which includes `cloud_PSNR`, `cloud_MAE`, `cloud_SAM`, `cloud_NDVI_Err`, `ctx_coverage`, `per_aoi` breakdowns, and a non-learned `nearest_clear_baseline`). Selection uses validation cloud-only PSNR, and test is evaluated after choosing the checkpoint. Full-image metrics are also reported but may be inflated by preserved pixels. Do not compare these twelve-band constructed-occlusion metrics directly against the original thirteen-band V5 SEN12MS-CR benchmark.

## Reconstruct an actual cloudy date

Choose the target index from the area manifest. For multi-date checkpoints, the predictor selects `contexts` neighboring dates within `max_gap` days (both read from `checkpoint['config']`) ranked by `clear_frac / (1 + abs_gap / max_gap)`; for `--single-date` checkpoints, neighbor lookup is skipped. It tiles with `stride = max(1, patch * 3 // 4)` and 2D Hanning overlap blending, reconstructs all non-clear pixels (`~clear_mask`) wherever SAR is valid, preserves valid clear optical pixels even where SAR is invalid, and writes a deflate-compressed 12-band `float32` GeoTIFF (`nodata=-9999`) plus a provenance JSON (`dest.with_suffix('.json')`, e.g., `real_cloudy.json`) with pixel fraction stats. No reference image is passed to the model.

```bash
python -m p5000_benchmark.temporal.predict --area-dir data/temporal_pilot/karnataka_fields --target-index 3 --checkpoint p5000_benchmark/outputs/temporal_v1/best.pt --out p5000_benchmark/outputs/temporal_v1/real_cloudy.tif
```

For scientifically meaningful real-cloud evaluation, acquire independent nearby clear-date references, keep those dates out of the model context, report the acquisition gap, stratify by cloud coverage and test temporal-change errors. Real-cloud estimates are uncertain where every observation is opaque; a calibrated uncertainty head, true real-cloud paired training and transfer from V5 are future work.

## Offline verification

```bash
python -m p5000_benchmark.temporal.smoke_test
```

This creates only temporary synthetic random arrays to check shape, gradient flow, preservation and evaluation. It cannot establish satellite image quality.

## Verified `8 GB` VRAM Pilot Results (`data/temporal_pilot_v2`)

Tested on `shavak` (Quadro P5000, hard-capped via `--max-vram-gb 8.0`) on the `data/temporal_pilot_v2` split (`train=68`, `val=68`, `test=23` on `west_bengal_fields`):

| Model | Params | Val `cloud_PSNR` | Test `cloud_PSNR` ↑ | `cloud_MAE` ↓ | `cloud_SAM` (°) ↓ | `cloud_NDVI_Err` ↓ | Peak VRAM | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nearest_clear_baseline` | 0 | — | 23.68 dB | 0.0525 | 14.15 | 0.2908 | — | — |
| `dsen2_cr_lite` | 0.606 M | 25.40 dB | 25.24 dB | 0.0398 | 13.17 | 0.6702 | 0.782 GB | 28.7 |
| `temporal_single` | 0.404 M | 25.10 dB | 25.85 dB | 0.0418 | **8.66** | **0.1372** | 0.794 GB | 18.9 |
| `temporal_v1` | 0.404 M | 27.30 dB | 25.60 dB | 0.0434 | 9.13 | 0.1676 | 0.794 GB | 22.8 |
| `temporal_v2` (`w=48`) | 0.936 M | **29.85 dB** | 25.91 dB | 0.0411 | 10.36 | 0.1858 | 1.232 GB | 31.8 |
| `uncrtaints_lite` | **0.091 M** | 28.63 dB | 27.01 dB | 0.0358 | 9.16 | 0.1507 | **0.622 GB** | 15.7 |
| **`temporal_v4` + `skip_res` (`12 GB` cap)** | 0.24 M | 29.26 dB | **27.77 dB** | **0.0321** | **7.70** | **0.1246** | 0.696 GB | **9.56** |

*(Do not compare these 12-band constructed-occlusion metrics directly against 13-band `SEN12MS-CR` `V5` or full-season published papers. Default `--max-vram-gb` is `12.0` in `train.py`; `predict.py` supports `temporal_v1`–`temporal_v5`, `dsen2_cr_lite`, and `uncrtaints_lite`.)*
