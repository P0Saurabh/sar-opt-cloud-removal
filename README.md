# Multimodal SAR–Optical Cloud Removal for Sentinel-2 (`SEN12MS-CR`)

Reconstructs cloud-free **13-band Sentinel-2** surface reflectance (`[0, 1]` scaled from `0–10,000`) and a **per-pixel reconstruction-error map** from cloudy Sentinel-2 imagery plus cloud-penetrating **Sentinel-1 C-band SAR (VV/VH)**, with export to a **13-band `uint16` GeoTIFF** and a display-only **enhanced RGB PNG**. Built for single-GPU training on a **16 GB NVIDIA Quadro P5000** (`shavak`).

## Multi-temporal pilot

The [temporal pilot guide](p5000_benchmark/temporal/README.md) covers local collection, training on Shavak, and GeoTIFF export. Start with up to 16 paired observation dates in Telangana. The full pilot spans 12 locations and up to 192 paired observations. Successful offline tests cover training and export. Live collection and P5000 results are pending.

> **Strongest verified GPU results (separate splits—do not mix):**
> - **Balanced 41-scene split (`1,500` test patches, `250`/scene across 6 held-out scenes, identical `split_manifest.json`, HF commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`):**
>   - **`CloudGatedV5` (`v5_edge_full41`, `4.90 M` params, `20` ep, `--augment`, `--edge-weight 0.15`):** **`28.95 dB` PSNR**, **`0.868` SSIM**, **`8.132°` SAM**, **`0.0285` MAE**, **`0.1201` NDVI Err**, **`11.45 GB` peak VRAM**, **`21.2 ms`/patch**.
>   - **Matched `ProposedSwinCGANV2` (`v2_edge_full41`, identical manifest & training recipe):** **`27.33 dB` PSNR**, **`0.837` SSIM**, **`10.260°` SAM**, **`0.0353` MAE**, **`0.1573` NDVI Err**, **`11.29 GB` peak VRAM**, **`21.8 ms`/patch**.
>   - **`V5` beats matched `V2` on 5/5 aggregate metrics** (`+1.62 dB` PSNR, `+0.032` SSIM, `−2.128°` SAM, `−19.2%` MAE, `−23.7%` NDVI Err) and on **6/6 held-out test scenes** on PSNR/SSIM/MAE/SAM.
> - **Historical 20-scene split (`500` test patches, single test scene `119`, `outputs_phase1_20s`):** **`ProposedSwinCGANV2` (`4.90 M` params, `15` ep)** reached **`30.08 dB` PSNR**, **`0.873` SSIM**, **`6.974°` SAM**, **`0.0222` MAE**, and **`0.1118` NDVI error** (`+1.00 dB` over same-split compact `DSen2-CR`). A separate historical 41-scene run (`outputs_phase2_full41`, 3 test scenes) recorded **`27.16 dB`**. See the [evidence ledger](docs/experiments.md).

**Current experiment.** Both matched balanced 41-scene 20-epoch runs (`v5_edge_full41` and `v2_edge_full41`) are **completed and archived** on Hugging Face (`saurabh04/pgcp-ai-cloud-removal-results`, commit `66b10e0819b2f4ce8a146d944f8d15eb841f6efd`) with byte-for-byte identical `split_manifest.json`. See the [evidence ledger](docs/experiments.md#45-matched-balanced-41-scene-gpu-runs-v5_edge_full41-vs-v2_edge_full41-hugging-face-archive). An independent multi-temporal pilot (`data/temporal_pilot_v2`, 12-band L2A + 2-SAR, `≤12 GB` VRAM cap) is also verified on `shavak`: **`TemporalCloudNetV4` + `skip_res`** (`0.24 M` params, `0.696 GB` VRAM, `9.56 ms`) reached **`27.77 dB` test `cloud_PSNR`**, **`7.70°` `cloud_SAM`**, **`0.1246` `cloud_NDVI_Err`**, and **`29.91 dB` full PSNR**, beating `uncrtaints_lite` (`27.01 dB`), `dsen2_cr_lite` (`25.24 dB`), `temporal_single` (`25.85 dB`), and `nearest_clear_baseline` (`23.68 dB`) on **6/6 metrics** (see [Section 8](docs/experiments.md#8-multi-temporal-8-gb-vram-pilot-datatemporal_pilot_v2-12-band-l2a--2-sar)).

---

## Why This Project Exists

- **The problem.** Thick clouds can obscure the surface in Sentinel-2 imagery. Recovering optical reflectance in those regions requires an estimate from other observations and context.
- **Why Sentinel-1 SAR Helps:** C-band SAR (`5.405 GHz`, `VV` and `VH` polarizations) penetrates clouds and haze to capture terrain geometry, field boundaries, urban double-bounce structures, and water surfaces. However, SAR lacks spectral bands and contains multiplicative speckle noise, so injecting raw SAR indiscriminately degrades cloud-free optical pixels.
- **Our Contribution:**
  1. **Decoupled Dual-Stream + Gated Fusion (`V2`–`V5`):** Separate `GroupNorm + SiLU` residual encoders for optical (`13` ch) and SAR (`2` ch) fused at three scales (`256²`, `128²`, `64²`), combined with a global `MultiheadAttention` bottleneck at `32×32` (`1/8` scale), decoder Squeeze-and-Excitation (`SEBlock`), straight-through `[0, 1]` clamping, and FP32 composite spectral-spatial loss (`Charbonnier + cosine-angle + NDVI + SSIM + error head`).
  2. **Adaptive SAR Filtering & Correction-Strength Gating (`V4` / `V5`):** Adds a learned `3×3` local/detail SAR speckle filter (`detail_gate`), a weakly supervised optical correction-strength gate (`change_logits`, `strength ∈ [0.1, 1.0]`), and `2×2` key/value pooling in the bottleneck attention (`V5`, `1,024 × 256` attention scores vs `1,024 × 1,024` in `V2`/`V4`), plus optional synchronized triplet flips (`--augment`) and 13-band directional edge-matching loss (`--edge-weight`). `V5` is verified on the balanced 41-scene P5000 split (`28.95 dB` PSNR, `11.45 GB` peak VRAM, `21.2 ms`).
  3. **Leakage-Free Protocol & Operational Inference:** Scene-level splits (`build_scene_splits`), balanced round-robin patch sampling (`_balanced_subset`), reproducible `split_manifest.json` checks, and live Microsoft Planetary Computer STAC inference (`live_satellite_inference.py` & `live_map_app.py`) outputting georeferenced 13-band GeoTIFFs.

---

## Representative Comparison (`ProposedSwinCGANV2`)

![Light, Medium, and Heavy cloud reconstruction showcase](p5000_benchmark/outputs_phase1_20s/cloud_levels_showcase_v2.png)

*Source: [p5000_benchmark/outputs_phase1_20s/cloud_levels_showcase_v2.png](p5000_benchmark/outputs_phase1_20s/cloud_levels_showcase_v2.png). Three `256×256` patches from the 20-scene `ROIs1158_spring` test split selected to represent low (~15%), medium (~45%), and high (~87%) cloud cover. **Display note:** Optical RGB panels (`B04, B03, B02`) apply `3×` linear gain clamped to `[0, 1]`; `Abs Error Heatmap` uses `inferno` (`[0, 0.15]`); `Uncertainty Map` is min-max normalized per panel (`max` printed below each panel). Under thick (~87%) cloud cover in row 3, structural corridors are recovered (`25.22 dB`, `+18.6 dB` over cloudy input), while bright industrial/cleared features show concentrated residual error and moderate smoothing.*

| Cloud Tier | Cloud Cover (approx.) | Cloudy Input PSNR | `ProposedSwinCGANV2` PSNR | PSNR Gain | SSIM ↑ | Normalized Error-Head Max |
|---|---:|---:|---:|---:|---:|---:|
| Low / Light | ~15% | 18.92 dB | **28.69 dB** | +9.77 dB | **0.870** | `0.168` |
| Medium | ~45% | 10.55 dB | **27.79 dB** | +17.24 dB | **0.826** | `0.132` |
| High / Heavy | ~87% | 6.65 dB | **25.22 dB** | +18.57 dB | **0.728** | `0.127` |

*(Row metrics transcribed from the figure annotations in `cloud_levels_showcase_v2.png`; see [docs/experiments.md](docs/experiments.md#6-qualitative-analysis--thick-cloud-limitations) for heavy-cloud failure analysis.)*

---

## Verified Benchmark Snapshot (`SEN12MS-CR`, `ROIs1158_spring`)

All models below were trained and evaluated on the **exact same 20-scene non-leaking split** (`2,000` train / `500` val / `500` test patches, `256×256`, `base_ch=48`, NVIDIA Quadro P5000 16 GB with `14 GB` cap, recorded in [p5000_benchmark/outputs_phase1_20s/completed_models.json](p5000_benchmark/outputs_phase1_20s/completed_models.json)):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR (Epoch) | Infer (ms/patch) | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sar_opt_cgan` (local baseline) | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 30.06 dB (E10) | 59.5 | 4.53 |
| `dsen2_cr` (compact baseline, 8 ResBlocks) | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 31.33 dB (E09) | 31.0 | 1.35 |
| `proposed_swin_cgan` (V1, PatchGAN) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 31.39 dB (E10) | 72.4 | 4.89 |
| **`proposed_swin_cgan_v2` (V2, No-GAN)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 32.85 dB (E14) | 2004.2* | 4.90 |
| `proposed_swin_cgan_v3` (V3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | **33.32 dB** (E08) | **20.6** | 4.90 |

*\*Note on latency: `outputs_phase1_20s/benchmark_comparison.csv` recorded `2004.2 ms` for `v2` before CUDA warmup was added; `v3` (identical network graph) measured `20.6 ms` warmed-up on the same split, and `v2` measured `20.7 ms` warmed-up in `outputs_phase2_full41/`. Do **not** compare 20-scene results directly with 41-scene (`1,500` test patches) or published full-SEN12MS-CR numbers; see [docs/experiments.md](docs/experiments.md) for all run tables and protocol caveats.*

---

## Quick Start (Verified Commands)

### 1. Environment & Hardware Check

From `<PROJECT_ROOT>` (repository root containing `p5000_benchmark/` and `ROIs1158_spring_*`):

```bash
# Install dependencies (for GPU training, install CUDA-matched torch==2.5.1 first)
pip install -r p5000_benchmark/requirements.txt

# Verify CPU/GPU, CUDA matrix multiplication, and free dataset disk space
python p5000_benchmark/run_benchmark.py --data-dir . --check-hardware
```

### 2. Training (Balanced 41-Scene Split on Quadro P5000)

```bash
# Run from <PROJECT_ROOT> (or pass --data-dir .. from inside p5000_benchmark/)
python p5000_benchmark/run_benchmark.py \
  --data-dir . \
  --max-scenes 41 \
  --max-patches 6000 \
  --epochs 12 \
  --batch-size 4 \
  --crop-size 256 \
  --max-vram-gb 14 \
  --seed 42 \
  --augment \
  --edge-weight 0.15 \
  --models proposed_swin_cgan_v2 cloud_gated_v4 cloud_gated_v5 \
  --out-dir p5000_benchmark/outputs/v4_v5_balanced
```

**Expected training outputs** inside `--out-dir`:
- `split_manifest.json` (exact scene/patch IDs per split and CLI settings; enforces split consistency on resume)
- `<model>_best.pt` (state dict at best validation PSNR) and `<model>_last.pt` (full resumable checkpoint)
- `<model>_history.csv`, `<model>_test_scenes.csv`, `<model>_sample.png`, `training_curves.png`
- `completed_models.json`, `benchmark_comparison.csv`, `benchmark_comparison.md`

### 3. Live STAC Inference (GeoTIFF + Enhanced RGB PNG)

Run from `p5000_benchmark/` (or pass explicit paths):

```bash
cd p5000_benchmark
python live_satellite_inference.py \
  --checkpoint outputs_phase1_20s/proposed_swin_cgan_v2_best.pt \
  --model proposed_swin_cgan_v2 \
  --bbox 73.75 18.45 73.85 18.55 \
  --date-range 2024-07-01/2024-08-15 \
  --grid-size 512 \
  --out-dir outputs_live
```

**Expected inference outputs** inside `outputs_live/`:
- `live_<model>_reconstructed.tif`: Scientific **13-band `uint16` GeoTIFF** (`0–10,000` scaled reflectance, preserved UTM CRS & affine transform; no contrast stretch or sharpening).
- `live_<model>_enhanced.png`: Display-only **enhanced RGB PNG** (Rec.709 `1%–99%` contrast stretch, `0.77` gamma, `3×3` luminance detail boost).
- `live_<model>_comparison.png`: Multi-panel strip (`Sentinel-1 VV`, `Cloudy Sentinel-2`, linear-scaled `Reconstruction`, `Enhanced RGB preview`, and optional `Clear reference`).

For an interactive Leaflet web UI, run `python live_map_app.py --port 8765` from `p5000_benchmark/`.

---

## Documentation Index

| Document | Audience | Contents |
|---|---|---|
| [docs/architecture.md](docs/architecture.md) | C-DAC evaluator, ML engineer | V5 `256×256` data flow & tensor shapes, Mermaid diagram, naming audit vs implementation, V2/V4/V5 comparison, losses & weights, GeoTIFF vs enhanced RGB vs error head, engineering claims vs hypotheses. |
| [docs/experiments.md](docs/experiments.md) | C-DAC evaluator, ML engineer | Complete run-by-run evidence ledger, dataset provenance, balanced vs unbalanced split audit, metric definitions & units, per-scene CSVs, heavy-cloud failures, discrepancies, and proposed ablation plan. |
| [docs/reproduction.md](docs/reproduction.md) | ML engineer | Exact working-directory commands, dataset directory layouts, CUDA verification, P5000 training/monitoring/resumption, checkpoint resolution, and GeoTIFF/PNG export. |
| [research/README.md](research/README.md) | Researcher | Literature PDFs, [CLOUD_TAXONOMY_AND_LOSS_ANALYSIS.md](research/CLOUD_TAXONOMY_AND_LOSS_ANALYSIS.md), [LITERATURE_SYNTHESIS.md](research/LITERATURE_SYNTHESIS.md), [references.bib](research/references.bib). |

---

## Citation

> Ebel, P., Meraner, A., Schmitt, M., & Zhu, X. X. (2020). *Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery*. IEEE Transactions on Geoscience and Remote Sensing, 59(7), 5866–5878. DOI: `10.1109/TGRS.2020.3024744`.
