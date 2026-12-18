# Experimental Protocol, Evidence Ledger & Ablation Plan

## Multi-temporal pilot evidence

| Item | Status |
|---|---|
| Collection plan | 12 geographically disjoint locations, with 8 train, 2 validation, and 2 test AOIs |
| Observation budget | Up to 16 dates per AOI and 192 across the pilot, with a four-date minimum to write an AOI manifest |
| Controlled evaluation | Transplant real cloud pixels onto clear acquisitions. The clear acquisition and cloud donor are excluded from the temporal context |
| Matched ablation | Train with and without the two context dates on the same sample manifests. Select checkpoints using validation cloud-only PSNR |
| Offline verification | Synthetic fixtures exercised CPU training, clear-pixel preservation, metrics, and GeoTIFF export. Calibration checks covered both sides of processing baseline 04.00 |
| Real-satellite experiments | Complete. See the [final temporal evidence](#93-context-dropout-and-expanded-monsoon-training). |

Run the [dataset validator](../p5000_benchmark/temporal/README.md#verify-and-transfer-the-dataset) to record actual usable sample counts per location before the paired training runs. Collection counts measure observation dates. Training counts measure eligible target, cloud donor, context, and patch combinations.

The V5 results below use the SEN12MS-CR benchmark. Any scores from the temporal pilot will use a different test population and 12-band inputs. Use the [temporal pilot guide](../p5000_benchmark/temporal/README.md) to reproduce the matched comparison.

This document audits every recorded run in the repository, documents the exact dataset and evaluation protocol, reconciles discrepancies across logs and tables, and outlines proposed ablations.

---

## 1. Dataset Provenance & Preprocessing

- **Dataset:** `SEN12MS-CR` (Ebel et al., IEEE TGRS 2020; [SupportingDocument.txt](../SupportingDocument.txt)).
- **Local subset on disk:** `ROIs1158_spring` — verified **`41` matched scenes** containing **`29,117` co-registered `(s1, s2, s2_cloudy)` `256×256` 16-bit GeoTIFF triplets** across `ROIs1158_spring_s1/`, `ROIs1158_spring_s2/`, and `ROIs1158_spring_s2_cloudy/`.
- **Normalization (`p5000_benchmark/dataset.py`):**
  - `s1` (`2` channels: `VV`, `VH` in dB): NaNs → `-25.0`, clipped to `[-25.0, 0.0]`, scaled via `(s1 + 25.0) / 25.0` → `[0, 1]`.
  - `s2` / `s2_cloudy` (`13` channels: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`): NaNs → `0.0`, clipped to `[0.0, 10000.0]`, divided by `10000.0` → `[0, 1]`.
- **Cropping & Augmentation (`SEN12MSCRTorchDataset`):**
  - Training: random crop if `crop_size < 256`; optional synchronized random horizontal/vertical flips across `s1`, `s2_cloudy`, and `s2_clear` when `--augment` is passed.
  - Validation / Test: deterministic center crop if `crop_size < 256`; no flips.

---

## 2. Scene-Level Split Rules & Patch Sampling Audit

`build_scene_splits()` in [p5000_benchmark/dataset.py](../p5000_benchmark/dataset.py) splits strictly by `scene_id` (alphabetically sorted `s1_*`, shuffled with `np.random.default_rng(seed=42)`):
- Ratios: `test_ratio = 0.15`, `val_ratio = 0.15`, remainder `train` (`70% / 15% / 15%`).
- For all **`41` scenes**: **`29` train / `6` validation / `6` test scenes** (`seed=42`).
  - Verified test scenes (`41`-scene split): `8`, `58`, `97`, `109`, `115`, `140`.
  - Verified validation scenes (`41`-scene split): `21`, `39`, `110`, `132`, `142`, `145`.
- For the **`20` scenes** subset (`max_scenes=20`, first 20 sorted scenes): **`14` train / `3` validation / `3` test scenes**.

### Critical Audit: Historical Slicing vs. Balanced Sampling (`_balanced_subset`)

| Sampling Regime | Code Behavior | Impact on Earlier Runs |
|---|---|---|
| **Pre-manifest slicing** (used in `outputs/`, `outputs_1gb/`, `outputs_phase1_20s/`, `outputs_phase2_full41/`) | `train_s[:N]`, `val_s[:N//4]`, `test_s[:N//4]` in sorted `scene_id` order. | **Severe scene concentration in held-out test sets:** On `outputs_phase1_20s` (`20` scenes, `500` test patches), all `500` test patches came from **one single scene (`scene_id=119`)**. On `outputs_phase2_full41` (`41` scenes, `1,500` test patches), test patches covered **only `3` of `6` test scenes** (`115`: 781, `140`: 403, `109`: 316; omitting `8`, `58`, `97`). |
| **Current balanced sampling** (`_balanced_subset` + `split_manifest.json`, used in `outputs/{v4,v5}_*_pilot/` and all future runs) | Round-robin draw without replacement (1 random patch per scene per round). `split_manifest.json` locks exact patch IDs and CLI settings on resume. | On `41` scenes with `--max-patches 6000 --seed 42`, produces **`6,000` train (29 scenes) / `1,500` val (6 scenes, 250/scene) / `1,500` test (6 scenes, 250/scene)**. **Never compare unbalanced runs directly against balanced runs.** |

---

## 3. Evaluation Metrics, Units & Checkpoint Selection

Implemented in [p5000_benchmark/metrics.py](../p5000_benchmark/metrics.py) on `[0, 1]` clamped predictions and targets across all 13 bands:

| Metric | Units | Direction | Exact Implementation (`metrics.py`) |
|---|---|---|---|
| **PSNR** | dB | Higher ↑ | Per-sample MSE across `(13, H, W)` clamped to $\ge 10^{-10}$; $10\log_{10}(1.0 / \text{MSE})$, batch mean. |
| **SSIM** | Unitless `[−1, 1]` | Higher ↑ | Channel-wise 2D Gaussian window (`size=11`, $\sigma=1.5$, `data_range=1.0`, `groups=13`), spatial & channel mean. |
| **SAM** | Degrees (°) | Lower ↓ | Pixel-wise $\arccos(\operatorname{clamp}(\langle \hat{y}, y \rangle / (\|\hat{y}\|_2 \|y\|_2 + 10^{-8}), -1+10^{-7}, 1-10^{-7})) \cdot \frac{180}{\pi}$, spatial mean. |
| **MAE** | Reflectance `[0, 1]` | Lower ↓ | $\operatorname{mean}(\|\hat{y} - y\|)$ over all 13 bands and pixels. |
| **NDVI Error** | Unitless | Lower ↓ | $\operatorname{mean}(\|\text{NDVI}(\hat{y}) - \text{NDVI}(y)\|)$ where $\text{NDVI} = (B08 - B04)/(B08 + B04 + 10^{-6})$ (indices `7`, `3`). |

- **Checkpoint selection:** After each epoch, `evaluate_loader(model, val_loader, device)` computes mean validation metrics; `<model>_best.pt` is saved whenever `val_psnr > best_psnr`. At completion, `<model>_best.pt` is reloaded and evaluated once on `test_loader` (`evaluate_loader` writes per-scene averages to `<model>_test_scenes.csv`).
- **Latency & VRAM measurement:** `Peak_VRAM_GB` uses `torch.cuda.max_memory_allocated(device) / 2**30` across the training loop; `Infer_ms` measures single-patch (`batch_size=1`) forward latency on `next(iter(test_loader))` after 2 warmup passes (except early runs prior to warmup).

---

## 4. Master Evidence Ledger & Run Tables

### 4.1 Run Inventory & Provenance

| Run Folder (`p5000_benchmark/`) | Dataset & Splits (Train / Val / Test) | Crop / Epochs / Batch | Hardware | Status & Evidence Artifacts |
|---|---|---|---|---|
| `outputs/` | `ROIs1158_spring`; scenes **Unknown** (`6` in `New Text Document.txt` vs `10` in `EXPERIMENT_LOG_COLAB_TOP2.md`, pre-manifest); test=`50` patches (train/val **Unknown**, inferred `200`/`50`) | `256×256` (inferred default) / `5` ep / `bs=8` | Quadro P5000 (16 GB) | **Completed (Historical)** — [outputs/completed_models.json](../p5000_benchmark/outputs/completed_models.json), [outputs/benchmark_comparison.csv](../p5000_benchmark/outputs/benchmark_comparison.csv) |
| `outputs_1gb/` | `data_1gb` subset (`train_1gb_all3.sh`: `10` scenes, `27` patches/scene target); test=`54` patches (train/val inferred `162`/`54`, pre-manifest) | `256×256` / `10` ep / `bs=8` | Quadro P5000 (16 GB) | **Completed (Historical)** — [outputs_1gb/completed_models.json](../p5000_benchmark/outputs_1gb/completed_models.json), [outputs_1gb/benchmark_comparison.csv](../p5000_benchmark/outputs_1gb/benchmark_comparison.csv) |
| `outputs_phase1_20s/` | `ROIs1158_spring` (`20` sorted scenes: `14`/`3`/`3` scenes); `2,000` / `500` / `500` patches (unbalanced `[:500]`, all test patches from scene `119`) | `256×256` / `10` (`v1`, baselines), `15` (`v2`), `8` (`v3` FT) / `bs=24,16,8` | Quadro P5000 (`14 GB` cap) | **Completed (Matched 20-scene)** — [outputs_phase1_20s/completed_models.json](../p5000_benchmark/outputs_phase1_20s/completed_models.json), [outputs_phase1_20s/benchmark_comparison.csv](../p5000_benchmark/outputs_phase1_20s/benchmark_comparison.csv) |
| `outputs_phase2_full41/` | `ROIs1158_spring` (`41` scenes: `29`/`6`/`6` scenes); `6,000` / `1,500` / `1,500` patches (unbalanced `[:1500]` covers 3/6 test scenes) | `256×256` / `12` ep / `bs=8` | Quadro P5000 (`14 GB` cap) | **Completed (`v2` only)** — [outputs_phase2_full41/completed_models.json](../p5000_benchmark/outputs_phase2_full41/completed_models.json), [outputs_phase2_full41/benchmark_comparison.csv](../p5000_benchmark/outputs_phase2_full41/benchmark_comparison.csv) |
| `outputs/v4_cpu_pilot/` | Balanced `41` scenes (`29`/`6`/`6` scenes); `48` / `12` / `12` patches (`split_manifest.json`) | `64×64` / `2` ep / `bs=4` | Local CPU (`12` logical CPUs) | **Completed (CPU Pilot)** — [outputs/v4_cpu_pilot/split_manifest.json](../p5000_benchmark/outputs/v4_cpu_pilot/split_manifest.json), [outputs/v4_cpu_pilot/completed_models.json](../p5000_benchmark/outputs/v4_cpu_pilot/completed_models.json) |
| `outputs/v5_cpu_pilot/` | Same balanced `41`-scene `48`/`12`/`12` split (`split_manifest.json`) | `64×64` / `2` ep / `bs=4` | Local CPU | **Completed (CPU Pilot)** — [outputs/v5_cpu_pilot/split_manifest.json](../p5000_benchmark/outputs/v5_cpu_pilot/split_manifest.json), [outputs/v5_cpu_pilot/completed_models.json](../p5000_benchmark/outputs/v5_cpu_pilot/completed_models.json) |
| `outputs/v5_detail_pilot/` | Same balanced `41`-scene `48`/`12`/`12` split (`augment=True`, `edge_weight=0.15`) | `64×64` / `2` ep / `bs=4` | Local CPU | **Completed (CPU Pilot + Live Smoke)** — [outputs/v5_detail_pilot/split_manifest.json](../p5000_benchmark/outputs/v5_detail_pilot/split_manifest.json), [outputs/v5_detail_pilot/completed_models.json](../p5000_benchmark/outputs/v5_detail_pilot/completed_models.json) |
| `outputs_top2/` | Configured for `25` sorted scenes, `max_patches=25000` | `256×256` / `10` ep / `bs=16` | Colab T4 / Local | **Pending / Not present in repo** (`run_top2_*.ipynb`, `EXPERIMENT_LOG_COLAB_TOP2.md`) |
| **`v5_edge_full41/`** *(Hugging Face archive)* | `29` / `6` / `6` scenes, `6,000` / `1,500` / `1,500` patches (`250`/test scene) | `256 × 256`, `20` epochs, `bs=4`, flips, edge `0.15` | Quadro P5000 (`14 GB` cap) | **Completed (`cloud_gated_v5`)** — Archived at `saurabh04/pgcp-ai-cloud-removal-results` (`v5_edge_full41/`, commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`). |
| **`v2_edge_full41/`** *(Hugging Face archive)* | **Byte-for-byte identical** `split_manifest.json` (`29` / `6` / `6` scenes, `6,000` / `1,500` / `1,500` patches) | `256 × 256`, `20` epochs, `bs=4`, flips, edge `0.15` | Quadro P5000 (`14 GB` cap) | **Completed (`proposed_swin_cgan_v2`)** — Archived at `saurabh04/pgcp-ai-cloud-removal-results` (`v2_edge_full41/`, commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`). |

---

### 4.2 Historical P5000 Runs (`outputs/` & `outputs_1gb/`) — Do Not Mix

#### A. Early 5-Epoch P5000 Run (`p5000_benchmark/outputs/`, `50` test patches)

| Model | Ep | Best Val PSNR (Ep) | Test MAE ↓ | Test SAM (°) ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ | Test NDVI Err ↓ | Peak VRAM (GB) | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `optical_unet` | 5 | 18.64 dB (E05) | 0.0476 | 15.963 | 24.28 | 0.726 | 0.3881 | 3.67 | 53.8 |
| `sar_opt_unet` | 5 | 18.30 dB (E05) | 0.0784 | 27.260 | 20.63 | 0.403 | 0.5502 | 5.40 | 22.8 |
| `sar_opt_cgan` | 5 | 20.20 dB (E02) | 0.0468 | 11.490 | 24.73 | 0.594 | 0.1217 | 3.67 | 17.9 |
| `spa_gan` | 5 | 17.62 dB (E03) | 0.0811 | 19.355 | 19.94 | 0.542 | 0.2102 | 1.96 | 12.4 |
| `dsen2_cr` | 5 | 23.20 dB (E01) | 0.0357 | 9.935 | 26.30 | 0.799 | 0.1009 | 2.27 | 30.6 |
| `proposed_swin_cgan` (V1) | 5 | 18.78 dB (E05) | 0.0530 | 17.239 | 23.12 | 0.664 | 0.2797 | 5.44 | 72.0 |

#### B. 1 GB Subset 10-Epoch P5000 Run (`p5000_benchmark/outputs_1gb/`, `54` test patches)

| Model | Ep | Best Val PSNR (Ep) | Test MAE ↓ | Test SAM (°) ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ | Test NDVI Err ↓ | Peak VRAM (GB) | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsen2_cr` | 10 | 24.85 dB (E10) | 0.0373 | 8.536 | 25.83 | 0.766 | 0.1317 | 0.02* | 31.0 |
| `sar_opt_cgan` | 10 | 25.04 dB (E02) | 0.0428 | 11.606 | 25.24 | 0.626 | 0.2277 | 3.67 | 56.2 |
| `proposed_swin_cgan` (V1) | 10 | 18.33 dB (E10) | 0.0781 | 10.499 | 20.24 | 0.664 | 0.1903 | 5.42 | 42.8 |

*\*`0.02 GB` reflects evaluation-only resumption after `dsen2_cr_last.pt` had already completed 10/10 epochs.*

---

### 4.3 Matched 20-Scene P5000 Benchmark (`p5000_benchmark/outputs_phase1_20s/`)

All 5 runs share the same `20`-scene split (`2,000` train / `500` val / `500` test patches, `256×256`, `base_ch=48`, Quadro P5000 `14 GB` cap):

| Model | Ep (bs, lr) | Best Val PSNR (Ep) | Test MAE ↓ | Test SAM (°) ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ | Test NDVI Err ↓ | Params (M) | Peak VRAM (GB) | Infer (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sar_opt_cgan` | 10 (`16`, `3e-4`) | 30.06 dB (E10) | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 4.53 | 8.38 | 59.5 |
| `dsen2_cr` | 10 (`24`, `3e-4`) | 31.33 dB (E09) | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 1.35 | 6.21 | 31.0 |
| `proposed_swin_cgan` (V1) | 10 (`8`, `3e-4`) | 31.39 dB (E10) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 4.89 | 5.42 | 72.4 |
| **`proposed_swin_cgan_v2` (V2)** | 15 (`8`, `3e-4`) | 32.85 dB (E14) | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 4.90 | 13.46 | `2004.2` recorded* |
| `proposed_swin_cgan_v3` (V3 FT) | 8 (`8`, `8e-5`) | **33.32 dB** (E08) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | 4.90 | 13.46 | **20.6** |

*\*See Section 5 for the `v2` inference latency discrepancy.*

---

### 4.4 41-Scene P5000 Scale-Up (`p5000_benchmark/outputs_phase2_full41/`)

Single completed model on the `41`-scene unbalanced split (`6,000` train / `1,500` val / `1,500` test patches across `3` of `6` test scenes, `12` epochs, `batch_size=8`, `lr=3e-4`, `14 GB` cap):

| Model | Ep | Best Val PSNR (Ep) | Test MAE ↓ | Test SAM (°) ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ | Test NDVI Err ↓ | Params (M) | Peak VRAM (GB) | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed_swin_cgan_v2` | 12 | 29.33 dB (E06) | 0.0351 | 10.384 | 27.16 | 0.824 | 0.1239 | 4.90 | 13.46 | 20.7 |

---

### 4.5 Matched Balanced 41-Scene GPU Runs (`v5_edge_full41` vs `v2_edge_full41`, Hugging Face Archive)

Both completed runs use **byte-for-byte identical `split_manifest.json`** (`_balanced_subset`: `29` train / `6` val / `6` test scenes; `6,000` / `1,500` / `1,500` patches; `250` patches per test scene), **`256×256`** crops, **`--augment`**, **`--edge-weight 0.15`**, **`20` epochs**, **`batch_size=4`**, **`lr=3e-4`**, **`14 GB` VRAM cap** on Quadro P5000. Archived at `https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/commit/66b10e0819b2f4ce8a146d944f8d15eb841f6efd`:

| Model | Ep | Best Val PSNR (Ep) | Test MAE ↓ | Test SAM (°) ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ | Test NDVI Err ↓ | Params (M) | Peak VRAM (GB) | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed_swin_cgan_v2` (`V2`) | 20 | 27.77 dB (E06) | 0.0353 | 10.260 | 27.33 | 0.837 | 0.1573 | 4.90 | **11.29** | 21.8 |
| **`cloud_gated_v5` (`V5`)** | 20 | **28.01 dB (E14)** | **0.0285** | **8.132** | **28.95** | **0.868** | **0.1201** | 4.90 | 11.45 | **21.2** |
| **Delta (`V5 − V2`)** | — | **+0.24 dB** | **−0.0068 (−19.2%)** | **−2.128° (−20.7%)** | **+1.62 dB** | **+0.032** | **−0.0372 (−23.7%)** | +0.0016 M | +0.16 GB | **−0.6 ms** |

- **Training curves:** `V2` peaked early at **E06** (`27.77 dB`, `train_loss=0.0892`) and then oscillated below peak (`27.02–27.66 dB`) while `train_loss` continued dropping to `0.0605` (E20). `V5` climbed steadily to **E14** (`28.01 dB`, `SSIM=0.848`, `SAM=8.84°`, `MAE=0.0405`, `NDVI_Err=0.1138`) and plateaued at `27.41–27.97 dB` through E20 (`train_loss=0.0846`), showing stronger held-out generalization (**`+1.62 dB` on test**).
- **Per-scene held-out test breakdown (`*_test_scenes.csv`, `250` patches/scene):**

| Scene ID | Patches | `V2` PSNR / SSIM / SAM / MAE / NDVI Err | `V5` PSNR / SSIM / SAM / MAE / NDVI Err | PSNR Δ (`V5 − V2`) |
|---|---:|---|---|---:|
| `115` | 250 | 31.42 dB / 0.902 / 7.648° / 0.0231 / **0.0810** | **32.26 dB** / **0.905** / **7.402°** / **0.0209** / 0.0924 | **+0.84 dB** |
| `97` | 250 | 27.84 dB / 0.887 / 6.254° / 0.0342 / 0.1092 | **31.31 dB** / **0.909** / **5.448°** / **0.0210** / **0.0818** | **+3.47 dB** |
| `58` | 250 | 28.28 dB / 0.914 / 10.867° / 0.0318 / 0.2044 | **29.49 dB** / **0.930** / **6.891°** / **0.0264** / **0.1074** | **+1.21 dB** |
| `8` | 250 | 24.92 dB / 0.708 / 15.646° / 0.0462 / 0.1805 | **28.48 dB** / **0.832** / **10.367°** / **0.0331** / **0.1451** | **+3.56 dB** |
| `109` | 250 | 27.47 dB / 0.829 / 8.380° / 0.0313 / 0.1476 | **27.77 dB** / **0.843** / **7.744°** / **0.0285** / **0.1128** | **+0.31 dB** |
| `140` *(hardest)* | 250 | 24.08 dB / 0.778 / 12.765° / 0.0453 / 0.2212 | **24.39 dB** / **0.791** / **10.938°** / **0.0412** / **0.1809** | **+0.31 dB** |

- **`V5` wins 6/6 test scenes** on PSNR, SSIM, SAM, and MAE, and **5/6 scenes** on NDVI Err (`scene 115` favors `V2`: `0.0810` vs `0.0924`).
- **Scope caveat:** `V5` vs `V2` measures the **combined** effect of `detail_gate`, `change_logits` (+ weak BCE `0.05`), and `2×2` pooled K/V attention. Isolating pooled attention alone requires a matched `V4` GPU run. Do **not** compare these balanced runs directly against unbalanced `outputs_phase2_full41`.

---

### 4.6 CPU Pilot Smoke Tests (`64×64`, `2` epochs, `48/12/12` balanced split)

**Important:** These runs exist only to verify code paths, `split_manifest.json`, and loss terms on CPU (`batch_size=4`, `12` test patches = `2` patches/scene across all 6 test scenes). Do not extrapolate convergence or GPU performance from 2-epoch `64×64` CPU runs.

| Pilot Folder | Model | Aug / Edge | Best Val PSNR | Test MAE ↓ | Test SAM (°) ↓ | Test PSNR (dB) ↑ | Test SSIM ↑ | Test NDVI Err ↓ | CPU Infer (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `outputs/v4_cpu_pilot/` | `proposed_swin_cgan_v2` | `False` / `0.0` | 27.26 dB (E02) | 0.1001 | 17.900 | 20.80 | 0.651 | 0.2987 | 29.0 |
| `outputs/v4_cpu_pilot/` | `cloud_gated_v4` | `False` / `0.0` | 27.23 dB (E02) | 0.1010 | 16.990 | 20.72 | 0.655 | 0.2701 | 30.0 |
| `outputs/v5_cpu_pilot/` | `cloud_gated_v4` | `False` / `0.0` | 27.23 dB (E02) | 0.1010 | 16.990 | 20.72 | 0.655 | 0.2701 | 34.3 |
| `outputs/v5_cpu_pilot/` | `cloud_gated_v5` | `False` / `0.0` | 27.23 dB (E02) | 0.1010 | 16.990 | 20.72 | 0.655 | 0.2701 | 32.0 |
| `outputs/v5_detail_pilot/` | `cloud_gated_v5` | `True` / `0.15` | 27.23 dB (E02) | 0.1017 | 16.684 | 20.63 | 0.661 | 0.2701 | 38.2 |

#### Per-Scene Breakdown from CPU Pilots (`*_test_scenes.csv`, `2` patches per scene)
Per-scene CSVs (`*_test_scenes.csv`) were introduced after `outputs_phase2_full41/`, so per-scene test breakdowns currently exist **only** for the CPU pilots (below from `outputs/v4_cpu_pilot/` and `outputs/v5_detail_pilot/`):

| Scene ID | Patches | `V2` Pilot PSNR / SSIM / MAE | `V4` Pilot PSNR / SSIM / MAE | `V5` (`edge=0.15`) Pilot PSNR / SSIM / MAE |
|---|---:|---:|---:|---:|
| `58` | 2 | 31.46 dB / 0.879 / 0.0330 | 30.94 dB / 0.884 / 0.0321 | 30.52 dB / 0.886 / 0.0326 |
| `8` | 2 | 22.97 dB / 0.676 / 0.0496 | 23.53 dB / 0.698 / 0.0478 | 23.83 dB / 0.731 / 0.0458 |
| `97` | 2 | 22.53 dB / 0.698 / 0.1058 | 22.46 dB / 0.696 / 0.1073 | 22.33 dB / 0.695 / 0.1084 |
| `109` | 2 | 18.18 dB / 0.631 / 0.1117 | 18.02 dB / 0.634 / 0.1136 | 17.89 dB / 0.637 / 0.1149 |
| `140` | 2 | 15.15 dB / 0.508 / 0.1505 | 15.02 dB / 0.509 / 0.1530 | 14.94 dB / 0.509 / 0.1546 |
| `115` | 2 | 14.52 dB / 0.513 / 0.1497 | 14.37 dB / 0.509 / 0.1524 | 14.26 dB / 0.506 / 0.1542 |

Even in 2-epoch pilots, scene difficulty varies by **> 16 dB** across test scenes (e.g., `scene 58` at `~31 dB` vs `scenes 115/140` at `~14–15 dB`), underscoring why unbalanced scene slicing skewed earlier benchmarks.

---

## 5. Audit of Discrepancies & Comparison Guardrails

### December 15 P5000 run and overnight comparison

| Run | Evidence available | Final test results |
|---|---|---|
| V5 with flips and edge loss | Completed on `shavak` (`v5_edge_full41`, archived on Hugging Face `saurabh04/pgcp-ai-cloud-removal-results`, commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`). | **`28.95 dB` PSNR**, `0.868` SSIM, `8.132°` SAM, `0.0285` MAE, `0.1201` NDVI Err (`11.45 GB` peak VRAM, `21.2 ms`) |
| Matched V2 | Completed on `shavak` (`v2_edge_full41`, byte-for-byte identical `split_manifest.json`, commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`). | `27.33 dB` PSNR, `0.837` SSIM, `10.260°` SAM, `0.0353` MAE, `0.1573` NDVI Err (`11.29 GB` peak VRAM, `21.8 ms`) |
| Historical `outputs_phase2_full41` `DSen2-CR` | Completed 12 epochs on unbalanced 41-scene split (archived on HF commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`). | `18.81 dB` PSNR, `0.672` SSIM, `16.778°` SAM, `0.1116` MAE, `0.2447` NDVI Err (`8.17 GB`, `27.0 ms`; val stalled at `19.90 dB` across epochs 1–12) |

The V5 and planned V2 runs use seed 42, 20 epochs, batch size 4, 256 × 256 crops, 48 base channels, six loader workers, a learning rate of 0.0003, synchronized flips, and edge-loss weight 0.15. The GPU memory cap is 14 GiB. Three V5 GPU samples showed 99–100% utilization and 4,074 MiB device memory use. Those samples provide neither peak training allocation nor an inference-speed measurement.

Import both run manifests, per-epoch histories, per-scene CSVs, and completed-model records before reporting a winner. Compare the manifests for identical patch IDs and settings. V2 versus V5 measures the combined model changes, including V5's gate supervision. A matched V4 versus V5 experiment isolates pooled attention. See the [overnight runbook](reproduction.md#overnight-v2-after-v5).

1. **`v2` Inference Latency in `outputs_phase1_20s` (`2004.2 ms` vs `20.6 ms`):**
   - `outputs_phase1_20s/completed_models.json`, `benchmark_comparison.csv`, and `benchmark_comparison.md` record `2004.2486 ms` for `proposed_swin_cgan_v2`.
   - Earlier docs report `20.6 ms` (with an asterisk in `README.md`). That `20.6 ms` figure comes from `proposed_swin_cgan_v3` (`20.6156 ms` in the same `completed_models.json`, identical network architecture after the 2-pass warmup loop was added) and matches `v2`'s `20.6752 ms` in `outputs_phase2_full41/completed_models.json`. The `2004.2 ms` reading was an un-warmed CUDA initialization spike.
2. **`outputs_1gb` `dsen2_cr` VRAM (`0.02 GB`):**
   - `outputs_1gb/completed_models.json` logs `Peak_VRAM_GB = 0.0202`, because `dsen2_cr_last.pt` had already reached epoch `10/10` before a resumed run that executed evaluation only (`2.27 GB` in `outputs/`, `6.21 GB` at `bs=24` in `outputs_phase1_20s/`).
3. **VRAM Cap (`12 GB` vs `14 GB`):**
   - Legacy `research/*.md` documents state a `12 GB VRAM cap`, whereas all P5000 training shell scripts (`scripts/train_*_safe.sh`) pass `--max-vram-gb 14`, and `v2`/`v3` consumed **`13.46 GB`** peak VRAM at `batch_size=8` (which exceeds 12 GB!). Use `--batch-size 4` under a 14 GB cap when comparing `v2`, `v4`, and `v5` on `256×256` crops.
4. **Early `outputs/` Scene Count (`6` vs `10`):**
   - `New Text Document.txt` shows `-MaxScenes 6 -MaxPatches 200 -Epochs 5`, whereas `EXPERIMENT_LOG_COLAB_TOP2.md` lists `10 scenes`. No `split_manifest.json` exists in `outputs/`, so only `50` test patches (`5` epochs) is directly verified.
5. **Unmet NDVI Target & Unmeasured Error Calibration:**
   - [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) specifies an acceptance target of `NDVI Error < 0.05`, which **no trained model has met on held-out test sets** (best test `NDVI_Err` is `0.0973` for `v1` and `0.1118` for `v2` on 20 scenes; `0.1239` for `v2` on 41 scenes). Likewise, `live_map_app.py` UI badges still display `DSen2-CR Rank #1 · PSNR 26.30` from the early 5-epoch `outputs/` run rather than `outputs_phase1_20s/`.
6. **Published SEN12MS-CR Benchmarks (`PUBLISHED_BENCHMARKS` in `run_benchmark.py`):**
   - Published numbers (e.g., `DSen2-CR` `27.76 dB`, `GLF-CR` `28.64 dB`, `DiffCR` `31.77 dB`, `ECRformer` `33.37 dB`) are evaluated across **all 4 seasons** (`122,218` triplets) under each paper's split and model capacity (e.g., full `DSen2-CR` uses `16` ResBlocks / `256` channels vs our `8` ResBlocks / `96` channels). **Direct comparisons are valid only within the same local split**; we do **not** claim state-of-the-art against full-dataset papers.

---

## 6. Qualitative Analysis & Thick-Cloud Limitations

### Heavy-Cloud Showcase (`ProposedSwinCGANV2`, 20-Scene Split)

![Heavy-cloud 4-patch reconstruction showcase](../p5000_benchmark/outputs_phase1_20s/heavy_cloud_showcase_v2.png)

*Source: [p5000_benchmark/outputs_phase1_20s/heavy_cloud_showcase_v2.png](../p5000_benchmark/outputs_phase1_20s/heavy_cloud_showcase_v2.png). Four test patches with `72%–87%` cloud cover (`6.7–8.9 dB` input PSNR → `25.22–27.28 dB` reconstructed PSNR). Display uses `3×` linear RGB scaling.*

### Thick-Cloud Failure Mode & Error-Head Observation

![Phase 2 41-scene V2 test sample](../p5000_benchmark/outputs_phase2_full41/proposed_swin_cgan_v2_sample.png)

*Source: [p5000_benchmark/outputs_phase2_full41/proposed_swin_cgan_v2_sample.png](../p5000_benchmark/outputs_phase2_full41/proposed_swin_cgan_v2_sample.png). Representative thick-cloud failure mode from the 41-scene `ProposedSwinCGANV2` evaluation.*

Observed physical and modeling limitations:
1. **Spectral smoothing under opaque clouds:** Because `V2` removed adversarial loss and optimizes pixel-wise `Charbonnier + cosine + SSIM`, large contiguous cloud interiors (`> 70%` occlusion) recover macro-geometry from SAR (`roads`, `field parcels`) but remain visibly blurred and desaturated relative to clear ground truth (e.g., bright disturbed soil/industrial sites in `cloud_levels_showcase_v2.png` row 3 and field interiors in `outputs_phase2_full41/proposed_swin_cgan_v2_sample.png`).
2. **Error-head under-responsiveness:** In `outputs_phase2_full41/proposed_swin_cgan_v2_sample.png`, the `Abs Error Heatmap` exhibits bright high-error patches under the thick cloud and top-right edge, whereas the `Uncertainty Map` (`head_unc`, `weight=0.02`) appears nearly uniform. Until sparsification/correlation metrics are measured, `head_unc` should not be treated as a calibrated confidence bound.
3. **2-epoch CPU live preview caveat:** [outputs/v5_detail_pilot/live_cloud_gated_v5_comparison.png](../p5000_benchmark/outputs/v5_detail_pilot/live_cloud_gated_v5_comparison.png) was generated from a 2-epoch, 48-patch CPU pilot checkpoint solely to verify GeoTIFF/PNG export plumbing; it leaves clouds mostly unremoved and must not be cited as model performance.

---

## 7. Proposed Ablation Plan (Unexecuted / Pending GPU Verification)

All experiments below are **proposed** on the balanced `41`-scene `ROIs1158_spring` split (`29`/`6`/`6` scenes; `6,000`/`1,500`/`1,500` patches; `256×256` crops; `batch_size=4`; `seed=42`; `--max-vram-gb 14`) using `run_benchmark.py`:

| ID | Status | Model & Flags | Hypothesis Tested | Primary Measurements |
|---|---|---|---|---|
| **A0 (Baseline)** | **Proposed** | `dsen2_cr`, `proposed_swin_cgan_v2` (`12` ep, no aug, `edge=0.0`) | Fair matched baseline on balanced 6-scene test set (`250`/scene). | 5 metrics + `*_test_scenes.csv`, VRAM, latency |
| **A1 (SAR Filter + Gate)** | **Proposed** | `cloud_gated_v4` (`12` ep, no aug, `edge=0.0`) | Isolates `detail_gate` + `change_logits` (`strength ∈ [0.1, 1.0]`) vs `V2`. | Clear-sky preservation vs thick-cloud PSNR/SAM |
| **A2 (Pooled Attention)** | **Proposed** | `cloud_gated_v5` (`12` ep, no aug, `edge=0.0`) | Isolates `2×2` K/V pooling (`1024×256` vs `1024×1024`) vs `V4`. | Measured GPU VRAM (GB), ms/patch, PSNR/SSIM delta |
| **A3 (Aug + Edge, 20 ep)** | **Proposed** | `cloud_gated_v5` (`20` ep, `--augment`, `--edge-weight 0.15`) | Tests whether longer training + synchronized flips + 13-band directional gradient loss reduces thick-cloud blur and improves `SAM`/`SSIM`. | Compare vs 12-ep `V5` and `V2` on same `split_manifest.json` |
| **A4 (Component Ablations)** | **Proposed** | `V4` w/o `detail_gate`; `V4` w/o `change_logits`; `head_unc` calibration script | Separates SAR filtering from optical gating; measures Pearson $r$ and sparsification error between `head_unc` and `|pred - target|`. | Required before claiming calibrated uncertainty or modular attribution |

---

## 8. Multi-Temporal `8 GB` VRAM Pilot (`data/temporal_pilot_v2`, 12-Band L2A + 2-SAR)

All models below were trained and evaluated on the **exact same geographically disjoint `data/temporal_pilot_v2` split** (`10/12` Indian AOIs completed with `--balanced-clouds` across `2025-01-01/2025-12-31`: `7` train AOIs = `68` patches, `2` val AOIs = `68` patches, `1` held-out test AOI `west_bengal_fields` = `23` patches; `256×256`, `bs=2`, **`--max-vram-gb 8.0`** hard cap on Quadro P5000). **Do not compare 12-band constructed-occlusion metrics directly against 13-band `SEN12MS-CR` (`V2`/`V5`) or full-season published papers.**

| Model | Recipe / Params | Best Val `cloud_PSNR` (Ep) | Test `cloud_PSNR` ↑ | `cloud_MAE` ↓ | `cloud_SAM` (°) ↓ | `cloud_NDVI_Err` ↓ | Full `PSNR` ↑ | `SSIM` ↑ | Peak VRAM (GB) | Infer (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nearest_clear_baseline` | Non-learned pixel copy (`0 M`) | — | 23.68 dB | 0.0525 | 14.15 | 0.2908 | 25.81 dB | 0.788 | — | — |
| `dsen2_cr_lite` (Meraner 2020 style) | 12 ep, `0.606 M` | 25.40 dB (E12) | 25.24 dB | 0.0398 | 13.17 | 0.6702 | 27.37 dB | 0.825 | 0.782 | 28.7 |
| `temporal_single` (`V1 --single-date`) | 12 ep, `0.404 M` | 25.10 dB (E12) | 25.85 dB | 0.0418 | **8.66** | **0.1372** | 27.99 dB | 0.841 | 0.794 | 18.9 |
| `temporal_v1` (Ours V1, multi-date) | 12 ep, `0.404 M` | 27.30 dB (E12) | 25.60 dB | 0.0434 | 9.13 | 0.1676 | 27.73 dB | 0.846 | 0.794 | 22.8 |
| `temporal_v2_compact` (Ours V2, `w=24`) | 12 ep, aug+cos, `0.24 M` | 29.84 dB (E01) | 25.67 dB | 0.0420 | 10.76 | 0.1845 | 27.81 dB | 0.840 | 0.662 | 17.8 |
| `temporal_v2` (Ours V2, `w=48`) | 24 ep, aug+cos, `0.936 M` | **29.85 dB (E02)** | 25.91 dB | 0.0411 | 10.36 | 0.1858 | 28.05 dB | 0.844 | 1.232 | 31.8 |
| `uncrtaints_lite` (Ebel 2023 style) | 12 ep, `0.091 M` | 28.63 dB (E11) | 27.01 dB | 0.0358 | 9.16 | 0.1507 | 29.15 dB | 0.860 | **0.622** | 15.7 |
| **`temporal_v4` + `skip_res` (`12 GB` cap)** | 28 ep, `w=24`, erode=2, aug+cos, `0.24 M` | 29.26 dB (E26) | **27.77 dB** | **0.0321** | **7.70** | **0.1246** | **29.91 dB** | **0.869** | 0.696 | **9.56** |

### Key Findings from the `8 GB` Pilot
1. **Every model fits comfortably under `1.25 GB` VRAM** (well inside the `8.00 GB` cap) and runs in `15.7–31.8 ms` per `256×256` patch.
2. **Multi-temporal beats non-learned & single-date baselines:** `uncrtaints_lite` (`27.01 dB`) beats `nearest_clear_baseline` by **`+3.33 dB`**, `dsen2_cr_lite` by **`+1.77 dB`**, and `temporal_single` by **`+1.16 dB`**.
3. **Why `temporal_v2` won Val (`29.85 dB`) while `uncrtaints_lite` won Test (`27.01 dB`):** `temporal_v2` uses a direct weighted-context optical residual skip (`ctx_prior * available + head(x2)`), which recovers sharp roads/fields when context is clean (`29.29 dB` on Test `#3`, `78%` cloud) **but** inherits residual `SCL`-missed haze or seasonal crop changes when context frames have undetected cloud fringes (seen in `p5000_benchmark/outputs/temporal_8gb_summary/temporal_6way_showcase.png`). `UnCRtainTSLite` decodes learned features without copying `ctx_prior` directly, making it more robust to imperfect `SCL` masks on `west_bengal_fields`.

---

## 9. Completed Overnight Benchmark (`20261216_170405`, Shavak Quadro P5000)

All 10 jobs in `p5000_benchmark/outputs/20261216_170405/` completed with `returncode=0` and are archived in `saurabh04/pgcp-ai-cloud-removal-results/20261216_170405/`.

### 9.1 Matched 20-Epoch Multi-Temporal Benchmark & Ablations
Frozen snapshot (`lock SHA-256: 08feb77fe5120d3840eddc57cca72fb7d1e086f311c859e05b7937bc7debc006`, `train=340` across 9 AOIs, `val=68` across 2 AOIs, `test=39` across 3 unseen test AOIs: `gujarat_coast_test` `13`, `odisha_delta_test` `3`, `west_bengal_fields` `23`):

| Run | Ep | Val `cloud_PSNR` | Test `cloud_PSNR` ↑ | `cloud_MAE` ↓ | `cloud_SAM` (°) ↓ | `cloud_NDVI_Err` ↓ | `cloud_interior_SSIM` ↑ | `SSIM` ↑ | Params | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nearest_clear` | 0 | — | 25.38 dB | 0.0430 | 10.45° | 0.2051 | 0.7654 | 0.8442 | 0 | — |
| `dsen2_cr_lite` *(2020-inspired)* | 20 | 27.58 dB | 26.27 dB | 0.0386 | 8.65° | 0.1631 | 0.7647 | 0.8647 | 606,476 | 14.44 |
| `glf_cr_lite` *(2022-inspired)* | 20 | 28.39 dB | 27.26 dB | 0.0342 | 7.57° | 0.1144 | 0.7841 | 0.8731 | 103,916 | 7.12 |
| `uncrtaints_lite` *(2023-inspired)* | 20 | 30.81 dB | 28.18 dB | 0.0299 | 6.90° | 0.1155 | 0.8308 | 0.8914 | 90,573 | 8.28 |
| `v4_w32` (`TemporalCloudNetV4`) | 20 | 30.77 dB | 28.27 dB | 0.0294 | 6.65° | 0.1194 | 0.8316 | 0.8916 | 430,552 | 11.85 |
| **`v4_w48` (`TemporalCloudNetV4`)** | **20** | **31.08 dB** | **28.29 dB** | **0.0294** | **6.65°** | 0.1190 | **0.8423** | **0.8979** | 959,358 | 18.76 |
| `v4_w48_no_temporal` *(ablation)* | 20 | 27.91 dB | 26.97 dB | 0.0354 | 7.73° | 0.1216 | 0.7802 | 0.8699 | 959,358 | 18.76 |
| `v4_w48_no_edge` *(ablation)* | 20 | 30.96 dB | 27.92 dB | 0.0310 | 7.02° | 0.1312 | 0.8304 | 0.8897 | 959,358 | 18.74 |
| `v4_w48_no_sar` *(ablation)* | 20 | 31.44 dB | 28.48 dB | 0.0284 | 6.58° | 0.1243 | 0.8423 | 0.9001 | 959,358 | 18.82 |
| **`v4_w48_extended` *(40-ep budget)*** | **40** | **31.54 dB** | **28.60 dB** | **0.0284** | **6.19°** | **0.1038** | **0.8516** | **0.9056** | 959,358 | 18.69 |

- **Cloud-coverage bins (`v4_w48_extended`):** `0–20%` (`n=4`): `27.74 dB`; `20–40%` (`n=4`): `29.56 dB`; `40–60%` (`n=10`): `29.43 dB`; `60–80%` (`n=11`): `28.42 dB`; `80–100%` (`n=10`): **`27.95 dB`** (`+4.16 dB` vs `nearest_clear` `23.78 dB`). Exact clear-pixel preservation (`clear_valid_MAE = 0.0`).
- **Matched 41-scene single-date ablation (`single_date_cloud_gated_v4`):** On the exact same `ROIs1158_spring` balanced `1,500`-patch test split, `CloudGatedV4` achieved **`28.18 dB` PSNR**, `0.846` SSIM, `9.504°` SAM, `0.0316` MAE, `0.1394` NDVI Err (`4.90 M` params, `11.44 GB` peak VRAM, `21.6 ms`), isolating a **`+0.77 dB`** gain from adding `2×2` pooled attention in `CloudGatedV5` (`28.95 dB`).

### 9.2 Persistent-Cloud Stress Test & `--context-dropout` Fix
Because the standard frozen test split had **`99.86%`** combined context coverage (`ctx_coverage = 0.9986`), `v4_w48_extended` relied heavily on `Context 1/2` (explaining why `v4_w48_no_sar` scored `28.48 dB` at 20 epochs). When stressed locally with overlapping heavy clouds on both target and context (`gujarat_coast_test` `idx=1`: `84.5%` target / `85%` context, `ctx_coverage=29.5%` → `25.84 dB`; `idx=8`: `58.9%` target / `60%+100%` context, `ctx_coverage=28.4%` → `23.53 dB`), regions occluded across all dates blurred instead of reconstructing sharp SAR structure.
- **Fix implemented:** Added `apply_context_cloud_dropout(...)` and `--context-dropout` to [p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py) (verified locally with `smoke_test.py`, `overnight_smoke_test.py`, and gradient checks).

---

### 9.3 Context dropout and expanded monsoon training

The standard test uses the same 39 patch tuples in all listed runs, verified by the matching test sample digest. The monsoon test uses real donor clouds and cloudy neighboring acquisitions with a constructed cloudy target and a clear reference for scoring. Eligibility requires at least 10% of the full patch to contain valid target-cloudy pixels with neither context clear. The hidden subset includes 109 patches from Brahmaputra (22), Malabar (42), and Sundarbans (45). It covers 13 reference acquisitions and 26 reference–donor pairs. The mean hidden share of valid cloudy pixels is 89.53%. The context-visible subset is nonempty in 41 patches.

| Run | Train Patches (AOIs) | Completed epochs | Std `cloud_PSNR` ↑ | Std `SAM` ↓ | Std `NDVI_Err` ↓ | Persist `both_hidden` (`n=109`) PSNR ↑ | Persist `both_hidden` SAM ↓ | Persist `both_hidden` NDVI ↓ | Persist `ctx_visible` (`n=41`) PSNR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4_no_temporal` *(single-date)* | 340 (9) | 20 | 26.97 dB | 7.73° | 0.1216 | 24.70 dB | 13.46° | 0.1638 | 23.40 dB |
| `v4_w48` *(no dropout)* | 340 (9) | 20 | 28.29 dB | 6.65° | 0.1190 | 24.28 dB | 14.89° | 0.2440 | 24.01 dB |
| `v4_w48_ctxdrop` (`--context-dropout 0.5`) | 340 (9) | 20 | 28.68 dB | 6.20° | 0.1009 | 24.56 dB | 13.45° | 0.1568 | 25.03 dB |
| `v4_w48_expanded_ctxdrop` | 480 (10) | 27 | 28.78 dB | 6.08° | 0.1044 | 24.75 dB | 13.42° | 0.1796 | 24.42 dB |
| `v4_w48_expanded_v2` | 657 (12) | 40 | 29.29 dB | 5.70° | **0.0878** | 26.12 dB | 11.48° | 0.1486 | 25.45 dB |
| **`v4_w48_expanded_v3` *(Best Temporal)*** | **1,027 (14)** | **50** | **29.32 dB** | **5.52°** | 0.0912 | **26.57 dB** | **10.12°** | **0.1381** | **26.04 dB** |

The AOI counts above refer to areas contributing eligible training patches, as recorded in each run config. Expanded V1 was configured for 50 epochs and stopped after 27. Expanded V3 completed 50 epochs, selected epoch 44 (33.1227 dB validation cloud PSNR) and recorded 1.306 GiB peak allocated training memory. Its standard-test cloud-interior SSIM was 0.8678 and its clear-valid MAE was zero. Expanded V3 exceeds V2 by 0.03 dB on standard PSNR and 0.45 dB on hidden PSNR. Standard NDVI error favors V2 (0.0878 versus 0.0912).

The matched 340-patch, 20-epoch dropout comparison gains 0.39 dB standard and 0.28 dB hidden PSNR. The expanded recipe also changes training sample count, AOIs, and epoch budget, so its 2.29 dB hidden-subset gain over original V4 is the combined effect of the recipe. The models already train with spectral and NDVI losses. One seed and repeated acquisitions limit the scope of the comparison.

Evidence: [expanded V3 archive](https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/commit/24da9d02cba3f0e11a02aaeaa9d225c7896b4cc6), [monsoon evaluation archive](https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/commit/ee39b7a3ab87549f6ad5967dc3f59e29557a1e21), [evaluation implementation](../p5000_benchmark/temporal/eval_persistent.py), and [research manuscript](CLOUD_REMOVAL_PAPER.md).

---

## 10. Final checkpoints

1. **Freeze `CloudGatedV5` as the submission & demo model:** Keep the `28.95 dB` balanced 41-scene checkpoint as the final single-date deliverable, backed by the matched `V4` (`28.18 dB`) → `V5` (`28.95 dB`, `+0.77 dB`) pooled-attention ablation.
2. **Freeze `TemporalCloudNetV4` (`v4_w48_expanded_v3`, `29.32 dB` std / `26.57 dB` persistent) as the final multi-temporal checkpoint** (archived on Hugging Face and synced locally).
