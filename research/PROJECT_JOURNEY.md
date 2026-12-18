# PGCP-AI Complete Project Journey: From Problem Physics to Multi-Temporal & Single-Date Cloud Removal

> **Purpose of this document:** A complete, technically exact chronicle of **PGCP-AI** — why we built it, the satellite physics behind it, every dataset bug we caught and fixed, every model iteration (`ProposedSwinCGAN V1 → V2 → V3 → CloudGatedV4 → CloudGatedV5` and `TemporalCloudNet V1 → V4`), every loss function and baseline, every benchmark table (including per-scene and per-cloud-bin breakdowns), what is genuinely unique to our work, what still fails, and what comes next.

---

## 1. The Problem & Satellite Physics

### 1.1 Why Optical Satellites Fail Under Clouds
Optical Earth-observation satellites such as **Sentinel-2** measure reflected sunlight across **13 spectral bands** (`10 m–60 m` spatial resolution):
- `B01` (Coastal aerosol, 443 nm), `B02/B03/B04` (Blue/Green/Red, 10 m), `B05/B06/B07/B8A` (Red-Edge, 20 m), `B08` (NIR, 10 m), `B09` (Water vapor), `B10` (Cirrus — present in L1C TOA `SEN12MS-CR`, absent in L2A bottom-of-atmosphere reflectance), `B11/B12` (SWIR, 20 m).
- Key downstream indices like vegetation health rely on **NDVI**:
  $$\text{NDVI} = \frac{B08 - B04}{B08 + B04 + \epsilon}$$
- When thick cumulus or monsoon clouds cover the ground, optical sensors record bright cloud tops and dark cloud shadows instead of crops, rivers, roads, or buildings. During the Indian monsoon (June–September), large agricultural belts, deltas, and coastal regions can remain obscured for weeks.

### 1.2 Why Sentinel-1 SAR Helps — And Why Naive SAR Fusion Fails
**Sentinel-1 C-band Synthetic Aperture Radar (SAR)** (`5.405 GHz`, dual-polarization `VV` and `VH`) uses active microwave pulses that **penetrate clouds, haze, and darkness**.
- **What SAR sees:** Terrain geometry, field parcel boundaries, water bodies (specular reflection → dark), and urban double-bounce structures (bright).
- **What SAR lacks:**
  1. **No spectral color:** SAR only measures microwave backscatter intensity (`VV`, `VH`), not optical reflectance or vegetation greenness.
  2. **Multiplicative speckle noise:** Raw SAR has grainy salt-and-pepper interference. Injecting raw SAR directly into an optical network corrupts **cloud-free** pixels and leaves noisy artifacts.

This creates the central engineering tension of the project:
1. **Preserve clear optical pixels** without distorting colors or edges.
2. **Use SAR structure without injecting SAR speckle.**
3. **Reconstruct accurate colors and sharp edges** under thick clouds.

---

## 2. Datasets, Preprocessing & Split-Integrity Fixes

We work across **two distinct datasets and protocols** (kept strictly separate so metrics are never mixed):

### 2.1 Single-Date Benchmark: `SEN12MS-CR` (`ROIs1158_spring`, 13-Band)
- **Source:** `SEN12MS-CR` (Ebel et al., IEEE TGRS 2020), local subset `ROIs1158_spring` with **`41` matched scenes** (`29,117` co-registered `(s1, s2, s2_cloudy)` `256×256` 16-bit GeoTIFF triplets).
- **Exact Normalization ([p5000_benchmark/dataset.py](../p5000_benchmark/dataset.py)):**
  - `s1` (`2` ch: `VV`, `VH` in dB): NaNs → `-25.0`, clipped to `[-25.0, 0.0]`, scaled via `(s1 + 25.0) / 25.0` → `[0, 1]`.
  - `s2` / `s2_cloudy` (`13` ch): NaNs → `0.0`, clipped to `[0.0, 10000.0]`, divided by `10000.0` → `[0, 1]`.
- **The Split-Bias Bug We Caught & Fixed:**
  - `build_scene_splits()` splits strictly by `scene_id` (`70% / 15% / 15%`, `seed=42`): for `41` scenes → `29` train / `6` val (`21, 39, 110, 132, 142, 145`) / `6` test (`8, 58, 97, 109, 115, 140`).
  - **Bug in early runs (`outputs_phase1_20s`, `outputs_phase2_full41`):** Slicing `[:N]` in sorted order caused **severe scene concentration** — all `500` test patches in the 20-scene run came from **one single scene (`119`)**, and the 41-scene `outputs_phase2_full41` test set only covered **3 of 6 test scenes** (`115`: 781, `140`: 403, `109`: 316; skipping `8, 58, 97`).
  - **Fix (`_balanced_subset` + `split_manifest.json`):** Round-robin sampling draws 1 patch per scene per round without replacement (`6,000` train / `1,500` val / `1,500` test = exact `250` patches per test scene across all 6 held-out scenes), and `split_manifest.json` locks every patch ID and CLI setting on resume. Even in 2-epoch pilots, scene difficulty varies by `>16 dB` (`scene 58` ~`31 dB` vs `scenes 115/140` ~`14–15 dB`), proving why balanced sampling was essential.

### 2.2 Multi-Temporal Benchmark: Indian AOI Time Series (`12`-Band L2A + `2`-SAR)
- **Why we built our own pipeline ([p5000_benchmark/temporal/collect.py](../p5000_benchmark/temporal/collect.py)):** `SEN12MS-CR` only gives a single cloudy/clear pair per scene. To test multi-date fusion over India, we built an automated Microsoft Planetary Computer STAC collector.
- **What it stores:**
  - `12` Sentinel-2 L2A bands (`B01–B09, B8A, B11, B12`; `B10` is absent in L2A) on a `768×768` (`7.68 × 7.68 km`) 10 m UTM grid (`float16` `.npz`).
  - Co-registered Sentinel-1 RTC `VV/VH` (`10 * log10(max(x, 1e-6))`, clipped `[-25, 0]`, scaled `[0, 1]`, matched within `--max-sar-gap 12` days).
  - `SCL`-derived masks: `clear` (`SCL ∈ {4, 5, 6}`), `cloud` (`SCL ∈ {3, 8, 9, 10}`), requiring `(clear | cloud).mean() >= 0.95` and `sar_valid.mean() >= 0.95`.
  - `--balanced-clouds` stratifies date selection (~50% `<20%`, ~30% `20–70%`, ~20% `>70%` tile cloud cover).
  - **Radiometric Calibration Fix:** When Planetary Computer assets lacked per-band scale/offset metadata, `collect.py` automatically reads `s2:processing_baseline` and applies the `-1000` DN offset for baseline `04.00+` (and `0` earlier), preventing clipped/corrupted reflectance.
- **Constructed-Occlusion Protocol ([p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py)):**
  - Takes a real clear-date target (`truth`, requiring `target_valid >= 0.90`) and transplants real cloud pixels (`10%–95%` coverage) from a distinct `donor` date at the same location (`observed = where(cloud, donor, truth)`).
  - Selects `contexts=2` distinct neighboring dates within `max_gap=45` days (excluding target & donor), ranked by `clear_frac / (1 + abs_gap / max_gap)`.
  - Every run freezes an immutable snapshot with SHA-256 verification ([freeze.py](../p5000_benchmark/temporal/freeze.py)) so all baselines and ablations train and test on byte-for-byte identical samples.

---

## 3. Single-Date Architecture Journey (`V1` → `V2` → `V3` → `V4` → `V5`)

### 3.1 Early Baselines & `ProposedSwinCGAN` (`V1`, PatchGAN)
We started by implementing and benchmarking standard baselines in [p5000_benchmark/models.py](../p5000_benchmark/models.py):
- `OpticalUNet` (optical-only U-Net), `SAROptUNet` (concatenated 15-ch U-Net), `DSen2CR` (compact ResNet with 8 ResBlocks / 96 ch vs published 16 ResBlocks / 256 ch), `SAROptCGAN` (conditional GAN), `SpAGAN` (spatial attention GAN), and our first `ProposedSwinCGAN` (`V1`, PatchGAN, `4.89 M` params).
- **Results:**
  - **5-epoch P5000 (`outputs/`, 50 test patches):** `V1` scored `23.12 dB` PSNR vs `26.30 dB` for `dsen2_cr`.
  - **10-epoch 20-scene (`outputs_phase1_20s/`, 500 test patches):** `V1` reached `28.78 dB` PSNR (`0.847` SSIM, `7.344°` SAM, `0.0973` NDVI Err), behind `dsen2_cr` (`29.08 dB`).
- **Lesson:** Adversarial PatchGAN training (`0.01 * bce`) was unstable and hallucinated high-frequency noise.

### 3.2 `ProposedSwinCGANV2` (`V2`, No-GAN) & `V3` (NDVI Fine-Tune)
- **Key architectural upgrades (`p5000_benchmark/models.py`):**
  - Dropped the GAN discriminator (`No-GAN`).
  - Decoupled `GroupNorm + SiLU` residual encoders for optical (`opt1/2/3`, `13` ch) and SAR (`sar1/2/3`, `2` ch), fused at three scales (`256²`, `128²`, `64²`).
  - Global `MultiheadAttention` bottleneck (`tx1`, `tx2`) at `32×32` (`1,024` tokens).
  - Decoder with Squeeze-and-Excitation (`SEBlock`), straight-through `[0, 1]` clamping (`raw + (raw.clamp(0,1) - raw).detach()`), and an auxiliary uncertainty/error head (`head_unc`).
  - **FP32 Composite Loss ([run_benchmark.py](../p5000_benchmark/run_benchmark.py#L249-L269)):**
    $$\mathcal{L} = \mathcal{L}_1 + 0.01\cdot\text{SAM} + 0.2\cdot\text{NDVI\_Err} + 0.1\cdot(1-\text{SSIM}) + 0.05\cdot|\text{unc} - \text{MAE}| + w_{\text{edge}}\cdot\frac{|\Delta_x r| + |\Delta_y r|}{2}$$
    *(with `0.02` uncertainty weight in early FP32 branches and optional `--edge-weight 0.15` directional gradient loss).*
- **Results:**
  - **20-scene split (`outputs_phase1_20s/`, 15 ep, single test scene `119`):** **`30.08 dB` PSNR**, `0.873` SSIM, `6.974°` SAM (`+1.00 dB` over compact `DSen2-CR` `29.08 dB`). `V3` NDVI fine-tune hit `30.01 dB` (`33.32 dB` val).
  - **Unbalanced 41-scene split (`outputs_phase2_full41/`, 12 ep, 3/6 test scenes):** `27.16 dB` PSNR (`13.46 GB` VRAM at `bs=8`).
  - **Balanced 41-scene split (`v2_edge_full41/`, 20 ep, `bs=4`, `--augment`, `--edge-weight 0.15`, 6 test scenes):** **`27.33 dB` PSNR**, `0.837` SSIM, `10.260°` SAM, `0.0353` MAE, `0.1573` NDVI Err (`4.90 M` params, `11.29 GB` VRAM, `21.8 ms`).
- **Remaining weakness:** Thick clouds (`>70%`) still blurred into desaturated patches, SAR speckle still leaked into thin-cloud/clear areas, and `V2` peaked early at Epoch 6 (`27.77 dB` val) then overfit.

### 3.3 `CloudGatedV4` & `CloudGatedV5` — Our Signature Single-Date Contribution
![CloudGatedV5 Architecture](images/cloud_gated_v5_architecture.png)

To fix speckle leakage and unselective editing, we designed **`CloudGatedV4`** and **`CloudGatedV5`** in [p5000_benchmark/models.py](../p5000_benchmark/models.py#L479-L527):

1. **Learned SAR Detail Gate (`detail_gate`):**
   - Splits `s1` (`VV, VH`) into a `3×3` local average (`local = avg_pool2d(s1, 3, padding=1)`) and high-frequency residual (`detail = s1 - local`).
   - A small CNN (`Conv2d(4→12, 3×3) → SiLU → Conv2d(12→2, 1×1) → Sigmoid`) outputs per-pixel `retain ∈ [0, 1]`, producing filtered radar `radar = local + retain * detail`. This suppresses random speckle on flat fields while keeping sharp edges/buildings.
2. **Coupled Optical Change Map (`change_logits`):**
   - Predicts a spatial correction map from `[opt1(s2_cloudy), s2_cloudy]` (`Conv2d(base_ch+13→16, 1×1) → SiLU → Conv2d(16→1, 3×3)`), yielding `strength = 0.1 + 0.9 * sigmoid(logits)` (keeping a `0.1` floor so thin clouds/shadows are never starved).
   - That **single learned `strength` map** performs two coupled jobs:
     - Gates SAR injection across **all three encoder scales** (`r1 * strength`, `r2 * avg_pool2d(strength, 2)`, `r3 * avg_pool2d(strength2, 2)`).
     - Gates the final optical residual edit (`raw = s2_cloudy + strength * head_res(features)`), protecting clear sky.
3. **`2×2` Pooled Bottleneck Attention (`CloudGatedV5`):**
   - `V5` inherits `V4` identically and enables `pool_context = True` on both bottleneck attention blocks (`tx1`, `tx2`), pooling keys/values `2×2` (`1,024 × 256` attention scores vs `1,024 × 1,024` in `V4`/`V2`).

#### Matched Balanced 41-Scene Ablation (`1,500` Test Patches, `250`/Scene, `20` Ep, `bs=4`, `--augment`, `--edge-weight 0.15`)
| Model | Best Val PSNR | Test PSNR ↑ | Test SSIM ↑ | Test SAM (°) ↓ | Test MAE ↓ | Test NDVI Err ↓ | Params | Peak VRAM | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ProposedSwinCGANV2` (`v2_edge_full41`) | 27.77 dB (E06) | 27.33 dB | 0.837 | 10.260° | 0.0353 | 0.1573 | 4.90 M | **11.29 GB** | 21.8 |
| `CloudGatedV4` (`20261216_170405/single_date_cloud_gated_v4`) | — | 28.18 dB | 0.846 | 9.504° | 0.0316 | 0.1394 | 4.90 M | 11.44 GB | 21.6 |
| **`CloudGatedV5` (`v5_edge_full41`, Frozen Submission)** | **28.01 dB (E14)** | **28.95 dB** | **0.868** | **8.132°** | **0.0285** | **0.1201** | 4.90 M | 11.45 GB | **21.2** |

#### Per-Scene Held-Out Test Breakdown (`V2` vs `V5`, `250` Patches/Scene)
| Scene ID | `V2` PSNR / SSIM / SAM / MAE / NDVI Err | `V5` PSNR / SSIM / SAM / MAE / NDVI Err | PSNR Δ (`V5 − V2`) |
|---:|---|---|---:|
| `115` | 31.42 dB / 0.902 / 7.648° / 0.0231 / **0.0810** | **32.26 dB** / **0.905** / **7.402°** / **0.0209** / 0.0924 | **+0.84 dB** |
| `97` | 27.84 dB / 0.887 / 6.254° / 0.0342 / 0.1092 | **31.31 dB** / **0.909** / **5.448°** / **0.0210** / **0.0818** | **+3.47 dB** |
| `58` | 28.28 dB / 0.914 / 10.867° / 0.0318 / 0.2044 | **29.49 dB** / **0.930** / **6.891°** / **0.0264** / **0.1074** | **+1.21 dB** |
| `8` | 24.92 dB / 0.708 / 15.646° / 0.0462 / 0.1805 | **28.48 dB** / **0.832** / **10.367°** / **0.0331** / **0.1451** | **+3.56 dB** |
| `109` | 27.47 dB / 0.829 / 8.380° / 0.0313 / 0.1476 | **27.77 dB** / **0.843** / **7.744°** / **0.0285** / **0.1128** | **+0.31 dB** |
| `140` *(hardest)* | 24.08 dB / 0.778 / 12.765° / 0.0453 / 0.2212 | **24.39 dB** / **0.791** / **10.938°** / **0.0412** / **0.1809** | **+0.31 dB** |

- **Key viva result:** `V4 → V5` isolates a clean **`+0.77 dB`** PSNR gain (`+0.022` SSIM, `-1.372°` SAM) from `2×2` pooled attention alone; `V2 → V5` delivers **`+1.62 dB`** PSNR (`-19.2%` MAE, `-20.7%` SAM, `-23.7%` NDVI Err), winning **6/6 held-out test scenes** (`+0.31 dB` to `+3.56 dB` per scene).

---

## 4. Multi-Temporal Journey (`TemporalCloudNet V1 → V4`)

### 4.1 Why We Started the Multi-Temporal Path
Even at `28.95 dB`, a single-date model has a fundamental information limit: under an opaque cloud, it must **guess** surface colors from SAR. Using nearby Sentinel-2 dates from the same location gives the model **real optical observations** instead of guesses.

### 4.2 Architecture Evolution & Paper-Inspired Baselines
![TemporalCloudNetV4 Architecture](images/temporal_cloud_net_v4_architecture.png)

- **Temporal models ([p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py)):**
  1. **`TemporalCloudNet` (`V1`):** Shared 14-ch optical encoder, per-pixel scalar temporal weighting (`Conv2d(w,1,1) - 2*|delta|`), SAR U-Net (`25.60 dB` on 8 GB pilot).
  2. **`TemporalCloudNetV2` (`V2`):** Added weighted-context optical residual skip (`ctx_prior * available + head(x2)`). Scored `29.85 dB` on Val, **but** dropped to `25.91 dB` on Test because directly copying `ctx_prior` inherited `SCL`-missed cloud fringes and seasonal shifts.
  3. **`TemporalCloudNetV4` (`V4`, [train.py](../p5000_benchmark/temporal/train.py#L248-L280)):**
     - **6 inputs:** `observed` (`12` bands), `cloud` (`1` mask), `sar` (`2` bands), `context` (`T×12` bands), `valid` (`T×1` masks), `delta` (`T` time gaps).
     - **Target-conditioned Q-K temporal attention:** `q_enc` encodes `[observed*(1-cloud), 1-cloud, sar]` (`15` ch); `k_enc` encodes `[context*valid, valid, sar, gap]` (`16` ch). Computes `logits = (q·k)/sqrt(w) - 2*|delta|` masked by `valid`, producing `ctx_feat` without copying raw `ctx_prior`.
     - **Multi-scale SE U-Net + `skip_res`:** Fuses `[q_feat, ctx_feat, sar, available]` through `down → bottleneck(Dropout2d) → up1(SE) → up2(SE)` with `0.2 * skip_res(x)` and exact clear-pixel preservation (`clear_valid_MAE = 0.0`).
     - **Temporal loss (`loss_fn`):** Masked Charbonnier (`sqrt(diff^2 + 1e-6)`) `+ 0.2*(1 - cosine_similarity) + 0.1*|NDVI_err| + edge_w*interior_edge` (including `0.5 *` 2×2-pooled interior edge differences when `edge_w > 0.1`).
- **Paper-inspired local baselines ([p5000_benchmark/temporal/baselines.py](../p5000_benchmark/temporal/baselines.py)):**
  - `DSen2CRLite` (2020-inspired, 8 ResBlocks, `606k` params): single-date optical + SAR ResNet with long optical skip.
  - `GLFCRLite` (2022-inspired, `104k` params): local SAR-guided gating + 1/8-scale global bottleneck `MultiheadAttention`.
  - `UnCRtainTSLite` (2023-inspired, `91k` params): per-frame optical+SAR+delta encoder, Q-K temporal attention, residual decoder + variance head.
  - `nearest_clear` (`0` params): copies the closest clear pixel in time.

### 4.3 Completed Overnight Benchmark (`20261216_170405`, Shavak Quadro P5000)
Frozen snapshot (`lock SHA-256: 08feb77fe5120d3840eddc57cca72fb7d1e086f311c859e05b7937bc7debc006`, `train=340` / 9 AOIs, `val=68` / 2 AOIs, `test=39` / 3 unseen test AOIs: `gujarat_coast_test` 13, `odisha_delta_test` 3, `west_bengal_fields` 23):

| Model | Ep | Val `cloud_PSNR` | Test `cloud_PSNR` ↑ | `cloud_SAM` (°) ↓ | `cloud_NDVI_Err` ↓ | `cloud_interior_SSIM` ↑ | `SSIM` ↑ | Params | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nearest_clear` | 0 | — | 25.38 dB | 10.45° | 0.2051 | 0.7654 | 0.8442 | 0 | — |
| `dsen2_cr_lite` *(2020-inspired)* | 20 | 27.58 dB | 26.27 dB | 8.65° | 0.1631 | 0.7647 | 0.8647 | 606k | 14.44 |
| `glf_cr_lite` *(2022-inspired)* | 20 | 28.39 dB | 27.26 dB | 7.57° | 0.1144 | 0.7841 | 0.8731 | 104k | 7.12 |
| `uncrtaints_lite` *(2023-inspired)* | 20 | 30.81 dB | 28.18 dB | 6.90° | 0.1155 | 0.8308 | 0.8914 | 91k | 8.28 |
| `v4_w32` (`TemporalCloudNetV4`) | 20 | 30.77 dB | 28.27 dB | 6.65° | 0.1194 | 0.8316 | 0.8916 | 431k | 11.85 |
| **`v4_w48` (`TemporalCloudNetV4`)** | **20** | **31.08 dB** | **28.29 dB** | **6.65°** | 0.1190 | **0.8423** | **0.8979** | 959k | 18.76 |
| `v4_w48_no_temporal` *(ablation)* | 20 | 27.91 dB | 26.97 dB | 7.73° | 0.1216 | 0.7802 | 0.8699 | 959k | 18.76 |
| `v4_w48_no_edge` *(ablation)* | 20 | 30.96 dB | 27.92 dB | 7.02° | 0.1312 | 0.8304 | 0.8897 | 959k | 18.74 |
| `v4_w48_no_sar` *(ablation)* | 20 | 31.44 dB | 28.48 dB | 6.58° | 0.1243 | 0.8423 | 0.9001 | 959k | 18.82 |
| **`v4_w48_extended` *(40-ep)*** | **40** | **31.54 dB** | **28.60 dB** | **6.19°** | **0.1038** | **0.8516** | **0.9056** | 959k | 18.69 |

#### Cloud-Coverage Bin Comparison (`v4_w48_extended` vs `v4_w48` vs `uncrtaints_lite`)
| Cloud Bin | `n` | `v4_w48_extended` PSNR / SAM / NDVI / intSSIM | `v4_w48` (20 ep) PSNR / SAM | `uncrtaints_lite` (20 ep) PSNR / SAM |
|---|---:|---|---|---|
| `0–20%` | 4 | **27.74 dB** / **5.17°** / **0.0877** / **0.8693** | 28.08 dB / 5.50° | 27.44 dB / 6.26° |
| `20–40%` | 4 | **29.56 dB** / **5.91°** / **0.0988** / **0.8720** | 29.42 dB / 6.04° | 29.27 dB / 6.35° |
| `40–60%` | 10 | **29.43 dB** / **6.32°** / **0.0994** / **0.8478** | 29.04 dB / 6.87° | 28.83 dB / 7.00° |
| `60–80%` | 11 | **28.42 dB** / **6.56°** / **0.1151** / **0.8424** | 27.91 dB / 7.18° | 28.32 dB / 7.19° |
| `80–100%` | 10 | **27.95 dB** / **6.17°** / **0.1043** / **0.8505** | 27.61 dB / 6.56° | 27.25 dB / 6.95° |

- **By unseen test AOI (`v4_w48_extended`):** `gujarat_coast_test` `29.52 dB` (`n=13`), `odisha_delta_test` `28.25 dB` (`n=3`), `west_bengal_fields` `28.13 dB` (`n=23`).

---

## 5. The Persistent-Cloud Stress Test & `--context-dropout` Fix

1. **The critical observation:** Standard test context coverage was **`99.86%`** (`ctx_coverage = 0.9986`), which meant `Context 1/2` almost always saw the ground (also explaining why `v4_w48_no_sar` scored `28.48 dB`).
2. **Stress test (`gujarat_coast_test`):** When we applied heavy overlapping clouds to **both** the target and context frames:
   - `84.5%` target cloud + `85.0%`/`85.7%` context cloud (`ctx_coverage = 29.5%`): `v4_w48_extended` dropped to **`25.84 dB`** (`nearest_clear`: `22.74 dB`).
   - `58.9%` target cloud + `60.0%`/`100.0%` context cloud (`ctx_coverage = 28.4%`): `v4_w48_extended` dropped to **`23.53 dB`** (`nearest_clear`: `11.48 dB`).
   - Visually, clear context windows remained sharp, while pixels hidden across **all** dates turned into a soft greenish-brown average instead of recovering urban/field edges from `SAR VV/VH`.
3. **Engineering fixes implemented:**
   - Added `apply_context_cloud_dropout(...)` and `--context-dropout` in [p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py) (masks `45%–95%` of context frames or drops all context on `15%` of dropped samples, forcing `V4` to learn `SAR` + spatial fallback).
   - Added [p5000_benchmark/temporal/collect_persistent_eval.py](../p5000_benchmark/temporal/collect_persistent_eval.py) and [p5000_benchmark/temporal/eval_persistent.py](../p5000_benchmark/temporal/eval_persistent.py), and downloaded `data/persistent_cloud_eval` across 5 held-out monsoon AOIs (`89` total dates: `konkan_monsoon_val` 17, `meghalaya_monsoon_val` 20, `malabar_monsoon_test` 20, `sundarbans_monsoon_test` 19, `brahmaputra_monsoon_test` 13). On the persistent-cloud test split (`n=109` patches across `brahmaputra` 22, `malabar` 42, `sundarbans` 45 with `≥10%` all-dates-obscured overlap; `89.53%` mean hidden share of cloudy pixels), every checkpoint is scored on the exact same `both_hidden` and `ctx_visible` masks.
4. **Controlled `--context-dropout 0.5` & Monsoon AOI Scaling (`v4_w48_ctxdrop` → `v4_w48_expanded_v3`):**
   - **Matched 340-patch dropout run (`v4_w48_ctxdrop`, 20 ep):** Improved standard test `cloud_PSNR` from `28.29 → 28.68 dB` (`+0.39 dB`) and `both_hidden` monsoon PSNR from `24.28 → 24.56 dB` (`+0.28 dB`, `SAM 14.89° → 13.45°`), though it still trailed the single-date ablation (`24.70 dB`) on `both_hidden`.
   - **Expanded monsoon training (`9 → 14` contributing Indian training AOIs, `340 → 480 → 657 → 1,027` patches):** Adding disjoint monsoon AOIs (`tripura`, `mizoram`, `nagaland`, `goa`, `konaseema`, `sikkim`, `uttarakhand`) with `--context-dropout 0.5` steadily boosted both benchmarks:
     - `v4_w48_expanded_ctxdrop` (`480` patches, `27` ep): `28.78 dB` std / `24.75 dB` `both_hidden`.
     - `v4_w48_expanded_v2` (`657` patches, `40` ep): `29.29 dB` std / `26.12 dB` `both_hidden`.
     - **`v4_w48_expanded_v3` (`1,027` patches, `50` ep, best val Ep 44 `33.12 dB`):** **`29.32 dB` std** (`5.52°` SAM, `0.0912` NDVI Err, `0.8678` cloud-interior SSIM, `0.9192` SSIM, `0.0` clear MAE) and **`26.57 dB` `both_hidden`** (`10.12°` SAM, `0.1381` NDVI Err, `26.04 dB` `ctx_visible`, `26.71 dB` `all_cloudy`) — **`+2.29 dB`** over original `v4_w48` and **`+1.87 dB`** over `v4_no_temporal`.
   - ![Persistent-Cloud Showcase](images/temporal_v4_persistent_showcase.png)

---

## 6. Operational Inference & Reproducibility Infrastructure

- **GeoTIFF export ([p5000_benchmark/temporal/predict.py](../p5000_benchmark/temporal/predict.py)):** Tiles arbitrary-sized scenes with `stride = max(1, patch * 3 // 4)` and 2D Hanning window overlap blending, preserves valid clear pixels, and writes deflate-compressed 12-band `float32` GeoTIFFs (`nodata=-9999`) + provenance JSON.
- **Unattended GPU runner ([p5000_benchmark/temporal/overnight.py](../p5000_benchmark/temporal/overnight.py)):** Enforces CUDA/free-VRAM/disk preflight, epoch-level atomic checkpoints (`last.pt` with optimizer, scheduler, and RNG states), automatic retry on interruption, and incremental Hugging Face archiving (`saurabh04/pgcp-ai-cloud-removal-results`).
- **Live single-date mapping (`live_satellite_inference.py`, `live_map_app.py`):** Queries live Sentinel-1/Sentinel-2 STAC tiles and exports 13-band `uint16` GeoTIFFs + enhanced RGB previews using `CloudGatedV5`.

---

## 7. Viva / Paper Summary & Final Project Status

- **What is unique to cite in viva:** **`CloudGatedV5`** combines a `detail_gate` SAR local-vs-residual filter, a single optical `change_logits` map coupling multi-scale SAR gating and final residual edit strength, and `2×2` pooled bottleneck attention — isolated on `1,500` held-out patches with a **`+0.77 dB`** gain over `CloudGatedV4` (`28.18 → 28.95 dB`). On the multi-temporal track, **`TemporalCloudNetV4`** (`v4_w48_expanded_v3`) reaches **`29.32 dB`** on standard test and **`26.57 dB`** on `both_hidden` monsoon pixels (`+2.29 dB` over `v4_w48`).
- **Honest limitations:** `SEN12MS-CR` runs cover `ROIs1158_spring` (not full 4-season published benchmarks); `Lite` temporal baselines are local adaptations; the `+2.29 dB` persistent-cloud gain comes from the combined expanded recipe (data + epochs + dropout) rather than dropout alone (`+0.28 dB` matched); `NDVI Err` target `< 0.05` is not yet met (`0.1201` on `V5`, `0.0912` std / `0.1381` persistent on `v4_w48_expanded_v3`); `head_unc` calibration is unverified; and the Malabar GeoTIFF demonstration (`768×768`, `EPSG:32643`, `12` `float32` bands) verifies real-cloudy export format without a paired clear reference.
- **Final Frozen Deliverables (Archived on Hugging Face & Documented in [CLOUD_REMOVAL_PAPER.md](CLOUD_REMOVAL_PAPER.md)):**
  1. **Single-Date Submission Model:** `CloudGatedV5` (`v5_edge_full41`, `28.95 dB` on 1,500 balanced `SEN12MS-CR` test patches).
  2. **Multi-Temporal Research Model:** `TemporalCloudNetV4` (`v4_w48_expanded_v3`, `29.32 dB` std / `26.57 dB` `both_hidden` monsoon test).
