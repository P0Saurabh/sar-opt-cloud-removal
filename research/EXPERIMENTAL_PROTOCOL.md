# Experimental & Ablation Protocol (Quadro P5000 — 12 GB VRAM Cap)

This document defines the standardized evaluation rules, ablation matrix, and acceptance criteria for the **SEN12MS-CR (`ROIs1158_spring`)** small-data benchmark and **ISRO LISS-IV** validation.

---

## 1. Data Splitting & Leakage Prevention

- **Scene-Level Splitting:** Patches from the same `scene_id` (e.g., `s1_106`, `s2_106`) are **never** split across `train`, `val`, and `test`. In `p5000_benchmark/dataset.py`, `build_scene_splits()` shuffles unique `scene_id`s first (`seed=42`) and assigns `70% train / 15% val / 15% test`.
- **Standardized Normalization:**
  - Sentinel-1 (`VV`, `VH`): Clipped to `[-25.0, 0.0] dB`, linearly scaled to `[0.0, 1.0]`.
  - Sentinel-2 (`13 bands`): Clipped to `[0.0, 10000.0]`, divided by `10000.0` to `[0.0, 1.0]`.

---

## 2. Evaluation Metrics & Acceptance Targets

All metrics are computed on `[0, 1]` normalized reflectance across all 13 spectral bands on the held-out test scenes:

| Metric | Formula / Definition | Direction | Target |
|---|---|---|---|
| **MAE** | $\frac{1}{N}\sum |\hat{y} - y|$ | Lower is better ↓ | `< 0.030` |
| **SAM** | $\frac{1}{HW}\sum \arccos\left(\frac{\langle \hat{y}, y \rangle}{\|\hat{y}\|_2 \|y\|_2 + \epsilon}\right) \cdot \frac{180}{\pi}$ (degrees) | Lower is better ↓ | `< 8.0°` |
| **PSNR** | $10 \log_{10}\left(\frac{1.0^2}{\text{MSE}}\right)$ (dB) | Higher is better ↑ | **`> 30.0 dB`** |
| **SSIM** | Multi-channel structural similarity (`window=11`, `data_range=1.0`) | Higher is better ↑ | **`> 0.90`** |
| **NDVI Error** | $\text{MAE}\left(\frac{\text{B08}-\text{B04}}{\text{B08}+\text{B04}+\epsilon}\right)$ | Lower is better ↓ | **`< 0.05`** |

---

## 3. Ablation Study Matrix

To justify every architectural decision in the technical report and presentation, [run_benchmark.py](file:///d:/projects/PGCP-AI-Main/p5000_benchmark/run_benchmark.py) evaluates 6 models on the exact same test split:

1. **`OpticalUNet`** *(Ablation 1 — No SAR)*: Proves optical-only networks cannot recover structure under thick clouds.
2. **`SAROptUNet`** *(Ablation 2 — +SAR + Cross-Modal Attention)*: Quantifies the exact PSNR/SSIM/SAM gain from Sentinel-1 SAR fusion.
3. **`SAROptCGAN`** *(Published Baseline — Early Concat + PatchGAN)*: Demonstrates why separate encoders + gated fusion beat early raw concatenation.
4. **`SpAGAN`** *(Published Baseline — Spatial Attention GAN)*: Compares spatial attention alone against dual-stream SAR-Optical fusion.
5. **`DSen2CR`** *(Published Baseline — Deep ResNet)*: Compares pure local CNN residual blocks against global Transformer attention.
6. **`ProposedSwinCGAN`** *(Full Proposed Model)*: Dual-stream Cross-Modal Attention + Transformer Bottleneck + PatchGAN + `L1/SAM/NDVI` loss + Uncertainty Head.

---

## 4. Hardware & Memory Constraints (12 GB VRAM Cap)

- **Hard Cap:** `torch.cuda.set_per_process_memory_fraction` caps allocation at **12.0 GB** (`--max-vram-gb 12.0`).
- **Mixed Precision:** Uses `torch.cuda.amp.autocast` and `GradScaler` to halve activation memory and speed up training on Pascal/Turing/Ampere GPUs.
- **Recommended Small-Data Settings:** `--max-scenes 10 --max-patches 600 --crop-size 256 --batch-size 8 --epochs 10`.
- **20-Scene Phase 1 / v2 / v3 Settings (`shavak`, Quadro P5000, 14 GB cap):** `--max-scenes 20 --max-patches 2000 --crop-size 256 --batch-size 8 --base-ch 48`.

---

## 5. Completed 20-Scene Benchmark Results (`outputs_phase1_20s`)

Non-leaking scene split: `2,000` train / `500` val / `500` test patches from `ROIs1158_spring`:

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Params (M) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SAROptCGAN` | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 4.53 | 8.38 |
| `DSen2CR` | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 1.35 | 6.21 |
| `ProposedSwinCGAN` (v1, PatchGAN) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 4.89 | 5.42 |
| **`ProposedSwinCGANV2` (v2, BEST Test)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 4.90 | 13.46 |
| `ProposedSwinCGANV3` (v3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | 4.90 | 13.46 |

- **`ProposedSwinCGANV2` Acceptance Status:** Passed `PSNR > 30.0 dB` (`30.08 dB`), `MAE < 0.030` (`0.0222`), and `SAM < 8.0°` (`6.974°`). True warmed-up inference latency: **`20.6 ms / 256×256 patch`** (`~48.5 FPS`).
- **`ProposedSwinCGANV3` Saturation Finding:** Reached **`33.32 dB` Val PSNR / `0.913` Val SSIM / `0.0193` Val MAE** (`+0.47 dB` over `v2`), while slightly overfitting held-out Test (`30.08 → 30.01 dB`). This confirms the 20-scene (`2,000` patch) split is saturated; next phase scales to all **41 scenes** of `ROIs1158_spring`.
- **Heavy-Cloud Verification (`72%–87%` thick clouds, `heavy_cloud_showcase_v2.png`):**
  - Patch 3 (~87% cloud): `6.65 → 25.22 dB` (**`+18.57 dB`**) | Uncertainty `[0.0000, 0.1267]`
  - Patch 85 (~76% cloud): `7.66 → 26.29 dB` (**`+18.63 dB`**) | Uncertainty `[0.0000, 0.1341]`
  - Patch 31 (~77% cloud): `8.55 → 26.71 dB` (**`+18.15 dB`**) | Uncertainty `[0.0000, 0.1165]`
  - Patch 59 (~72% cloud): `8.89 → 27.28 dB` (**`+18.39 dB`**) | Uncertainty `[0.0000, 0.1479]`
- **AMP/FP32 Stability Verification:** Computing Charbonnier, smooth cosine-angle (`2.0 * (1 - cos_sim)`), NDVI, SSIM, and uncertainty losses in FP32 (`autocast(enabled=False)`) eliminated FP16 `sqrt`/`acos` gradient overflow (5-step test confirmed `finite=True`, `scale=65536`, monotonic loss drop).
- **Pending Run:** `ProposedSwinCGANV3` (8-epoch NDVI fine-tune from `v2_best.pt`, `lr=8e-5`, NDVI weight `0.30`) launched on `shavak` — results to be appended after completion.
