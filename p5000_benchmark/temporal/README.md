# Multi-temporal satellite reconstruction pilot

This is an independent research path alongside CloudGated V5. It does not change V5, its checkpoint, or its benchmark. The new model is initially trained from scratch because its inputs and output bands differ from the old model. The final expanded V4 checkpoint and monsoon evaluation are documented in the [research manuscript](../../research/CLOUD_REMOVAL_PAPER.md).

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

## Unattended Shavak benchmark (expanded AOIs)

Run the launcher from the Windows project root **while still on the Shavak network**:

```powershell
.\p5000_benchmark\temporal\launch_overnight.ps1 -MaxHours 12
```

It checks SSH, validates and copies only complete AOIs into an independent snapshot,
hashes every referenced frame/manifest and all ordered split samples, transfers the
snapshot and an isolated copy of the Python code, verifies the hashes on Shavak,
and starts one detached `nohup` queue. The existing server project and old results
are not overwritten. The default training stride is 128; validation/test stride
remains 256. A snapshot must contain usable samples in all splits, at least two
usable test AOIs, and consistent collection settings. The queue rejects changed
sample lists on resume/evaluation.

If time runs out before a second test AOI becomes usable, the following explicitly
marks the resulting experiment as a limited one-test-AOI **pilot**:

```powershell
.\p5000_benchmark\temporal\launch_overnight.ps1 -MaxHours 12 -AllowOneTestAoi
```

Do not stop a dataset collector merely to inspect completed AOIs; it can finish
independently of a frozen copy. Use a new run ID for a new snapshot. If two
collectors target the same AOI, stop one before restarting collection.

### Queue order

1. V4 width 32; UnCRtainTS Lite; GLF-CR Lite; DSen2-CR Lite; V4 width 48.
   All use 20 epochs, batch size 2, cosine learning rate, the same train/validation/test
   samples, context erosion, augmentation, learning rate and edge-loss weight.
2. Select the better V4 width by validation cloud PSNR. Train matched no-SAR,
   single-date (zero temporal inputs), and no-edge-loss ablations. These change
   one factor at a time. Do **not** choose the winner from the test set.
3. If the time window permits, train the selected width from scratch for 40 epochs.
   Report this extra-budget model separately from the matched 20-epoch comparison.
4. Freeze selection, evaluate all completed models on the held-out test split, and
   calculate the parameter-free nearest-clear baseline with the same optical context.
   Results include cloud-only PSNR, MAE, SAM, NDVI error, cloud-interior SSIM,
   valid-clear preservation, per-AOI and 20-percentage-point cloud-coverage
   bins (including empty-bin counts), and fixed first-example panels per
   populated bin. Whole-patch metrics are retained but can be inflated by copied
   pixels; cloud-interior SSIM uses only fully valid cloudy 11x11 windows.
5. If approximately 3.5 hours remain, run the separate single-date CloudGatedV4
   ablation using the original V5 41-scene split manifest. The existing
   single-date trainer rejects any manifest/settings mismatch before training.

GLF-CR Lite, DSen2-CR Lite, and UnCRtainTS Lite are **local paper-inspired
adaptations**, not official implementations or published-score reproductions.
UnCRtainTS Lite is evaluated for reflectance reconstruction only; its variance
head is not trained/calibrated under the shared reconstruction loss. Parameter
counts and differing input modalities must be disclosed. This temporal
constructed-occlusion protocol is distinct from the SEN12MS-CR benchmark.

All GPU jobs are sequential (12 GiB cap for temporal, 14 GiB cap for single-date).
The hours limit is a soft planning window for optional experiments; essential
experiments and final test evaluation can extend past it, up to a hard GPU
deadline of two additional hours by default (only queue-owned processes are
stopped, retaining completed epoch checkpoints). A CUDA/free-memory
and disk check prevents silent CPU training or starting on a busy GPU. Checkpoints
are atomically saved each epoch; interruptions are retried once with optimizer
and scheduler state restored. New checkpoints require matching configuration and
sample hashes; do not attempt to resume older checkpoints without these fields.

Results and periodic resumable checkpoint progress are uploaded to the configured
Hugging Face repository (no raw dataset uploaded). The local results survive
failed uploads; final pending uploads are retried. Before leaving, verify that
the queue PID is alive, the first run log has entered training, and `nvidia-smi`
shows the expected job. The launcher prints the server log path and HF URL.

```powershell
# Offline verification (synthetic fixture, not a quality result)
.\.venv\Scripts\python.exe -m p5000_benchmark.temporal.overnight_smoke_test
```

## Verified Overnight Benchmark (`20261216_170405`) & Next Steps

The full 10-job overnight queue completed cleanly on `shavak` (`p5000_benchmark/outputs/20261216_170405/`, `train=340`, `val=68`, `test=39` across `gujarat_coast_test`, `odisha_delta_test`, `west_bengal_fields`):
- **Matched 20-epoch comparison:** `v4_w48` (**28.29 dB** `cloud_PSNR`, `6.65°` SAM, `0.8423` interior SSIM) > `v4_w32` (`28.27 dB`) > `uncrtaints_lite` (`28.18 dB`) > `glf_cr_lite` (`27.26 dB`) > `dsen2_cr_lite` (`26.27 dB`) > `nearest_clear` (`25.38 dB`).
- **40-epoch validation winner (`v4_w48_extended`):** **28.60 dB** `cloud_PSNR`, `6.19°` SAM, `0.1038` NDVI Err, `0.8516` interior SSIM, and **27.95 dB** under `80–100%` clouds (`+4.16 dB` over `nearest_clear`).
- **Ablations (20 ep):** `v4_w48_no_temporal` dropped to `26.97 dB` (`-1.33 dB`), `v4_w48_no_edge` dropped to `27.92 dB`, and `v4_w48_no_sar` scored `28.48 dB` because standard test context coverage was `99.86%`.

### Next Controlled Experiment on Shavak (`--context-dropout 0.5`)
Because high context coverage (`99.86%`) did not force `V4` to reconstruct pixels hidden across all dates, `train.py` now supports `--context-dropout`. Next on `shavak`:
1. Collect harder validation/test patches from held-out monsoon locations where the *same* pixels are obscured in target and both context dates.
2. Run the matched 20-epoch `V4` experiment with `--context-dropout 0.5` on the same frozen training split:
```bash
python -m p5000_benchmark.temporal.train --data data/overnight_snapshot_20261216_170405 --out results/v4_w48_ctxdrop --model temporal_v4 --width 48 --epochs 20 --batch-size 2 --augment --cosine --edge-weight 0.2 --context-dropout 0.5 --require-cuda
```
3. Compare against `v4_w48` (`28.29 dB`) and `v4_w48_no_temporal` (`26.97 dB`) on all-dates-obscured pixels before deciding whether to expand persistent-cloud training data or use a single-date fallback.
