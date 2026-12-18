# Multimodal SAR–Optical Cloud Removal for Sentinel-2 (`PGCP-AI`)

Reconstructs cloud-free **Sentinel-2** surface reflectance and per-pixel reconstruction error estimates from cloudy optical imagery plus cloud-penetrating **Sentinel-1 C-band SAR (VV/VH)**, with scientific GeoTIFF export and live STAC inference. Engineered for single-GPU training on a **16 GB NVIDIA Quadro P5000** (`shavak`).

> **Two Complementary Model Tracks (Separate Datasets — Do Not Mix Metrics):**
> 1. **Frozen Single-Date Submission Model — `CloudGatedV5` (`13`-band `SEN12MS-CR`):** **`28.95 dB` PSNR**, `0.868` SSIM, `8.132°` SAM, `0.0285` MAE, `0.1201` NDVI Err (`4.90 M` params, `11.45 GB` VRAM, `21.2 ms`/patch). Beats matched `CloudGatedV4` (`28.18 dB`) by **`+0.77 dB`** and `ProposedSwinCGANV2` (`27.33 dB`) by **`+1.62 dB`** across all `6/6` held-out test scenes (`1,500` patches).
> 2. **Multi-Temporal Research Model — `TemporalCloudNetV4` (`12`-band Indian AOI Time Series):**
>    - **Latest Winner (`v4_w48_expanded_v3`, `1,027` train patches from `14` contributing Indian training AOIs, `--context-dropout 0.5`, `50` ep):** **`29.32 dB` `cloud_PSNR`**, **`5.52°` SAM**, `0.0912` NDVI Err, **`0.8678` cloud-interior SSIM**, **`0.9192` SSIM**, `0.0` clear-pixel MAE (`1.306 GB` VRAM).
>    - **Monsoon Persistent-Cloud Test (`n=109` patches with hidden pixels):** **`26.57 dB`** on `both_hidden` pixels (**`+2.29 dB`** over `v4_w48` `24.28 dB`, **`+1.87 dB`** over single-date `v4_no_temporal` `24.70 dB`), **`10.12°` SAM**, **`0.1381` NDVI Err**, **`26.04 dB`** `ctx_visible`.


[Read the research paper](research/CLOUD_REMOVAL_PAPER.md). The temporal benchmarks use real satellite observations with cloud pixels from a donor date inserted into a clear reference acquisition.

---

## 1. Why This Project Exists & Key Contributions

- **The Problem:** Thick clouds block optical Sentinel-2 sunlight completely, while cloud shadows mimic water. Sentinel-1 C-band SAR (`5.405 GHz`, `VV`/`VH`) penetrates clouds to reveal field borders, water, and buildings, **but** SAR lacks color and carries multiplicative speckle noise that degrades clear pixels if fused naively.
- **What We Built:**
  1. **Speckle-Filtered & Change-Gated Single-Date Fusion (`CloudGatedV4` / `V5`):** Separates SAR into a `3×3` local average and fine detail (`detail_gate`), learns a single optical `change_logits` correction map (`strength ∈ [0.1, 1.0]`) that gates both 3-scale SAR injection and the final optical residual edit, and applies `2×2` key/value pooled bottleneck attention (`V5`, `1,024 × 256` vs `1,024 × 1,024`).
  2. **Leakage-Free Protocol:** Scene-level splits (`build_scene_splits`), balanced round-robin patch sampling (`_balanced_subset`, `250` patches/test scene), immutable `split_manifest.json` / SHA-256 `freeze.py` locks, and FP32 composite spectral-spatial loss.
  3. **Multi-Temporal Fusion (`TemporalCloudNetV4`):** Automated Planetary Computer STAC collector (`collect.py`) with baseline-`04.00` calibration, target-conditioned Q-K temporal attention (`-2|delta|` time penalty), `--context-dropout` for persistent-cloud resilience, and overlap-blended GeoTIFF export (`predict.py`).

---

## 2. Track 1: Single-Date Model (`CloudGatedV5` — Frozen Submission)

### Architecture
![CloudGatedV5 Architecture](research/images/cloud_gated_v5_architecture.png)

### Visual Reconstruction Showcase (`CloudGatedV5`, Balanced 41-Scene Test Set)
![CloudGatedV5 Held-Out Test Showcase](research/images/cloud_gated_v5_showcase.png)

*Three held-out `256×256` patches across light (`Scene 8`, ~18%), medium (`Scene 109`, ~48%, `24.77 dB`), and heavy (`Scene 140`, ~85%, `23.12 dB`) cloud cover. Under thick single-date occlusion (`Row 3`), field geometry is recovered from SAR while fine colors smooth toward dark averages — motivating Track 2 (`TemporalCloudNetV4`).*

### Matched Balanced 41-Scene Results (`1,500` Test Patches, `250`/Scene)
All three models share the exact same `split_manifest.json` (`29` train / `6` val / `6` test scenes, `20` epochs, `bs=4`, `256×256`, `--augment`, `--edge-weight 0.15`, `14 GB` VRAM cap):

| Model | Test PSNR ↑ | Test SSIM ↑ | Test SAM (°) ↓ | Test MAE ↓ | Test NDVI Err ↓ | Params | Peak VRAM | Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ProposedSwinCGANV2` (`v2_edge_full41`) | 27.33 dB | 0.837 | 10.260° | 0.0353 | 0.1573 | 4.90 M | **11.29 GB** | 21.8 |
| `CloudGatedV4` (`single_date_cloud_gated_v4`) | 28.18 dB | 0.846 | 9.504° | 0.0316 | 0.1394 | 4.90 M | 11.44 GB | 21.6 |
| **`CloudGatedV5` (`v5_edge_full41`, Frozen)** | **28.95 dB** | **0.868** | **8.132°** | **0.0285** | **0.1201** | 4.90 M | 11.45 GB | **21.2** |

*(Historical 20-scene single-scene-test runs in `outputs_phase1_20s/` are archived separately in [research/experiments.md](research/experiments.md#43-matched-20-scene-p5000-benchmark-p5000_benchmarkoutputs_phase1_20s) — do not compare 20-scene or full-season published papers directly against the 41-scene balanced split.)*

---

## 3. Track 2: Multi-Temporal Model (`TemporalCloudNetV4` — Active Research)

### Architecture
![TemporalCloudNetV4 Architecture](research/images/temporal_cloud_net_v4_architecture.png)

### Visual Results (`v4_w48_extended` on Unseen `gujarat_coast_test` & `v4_w48_expanded_v3` on the Monsoon Persistent-Cloud Benchmark)
- **Medium-Heavy Urban Clouds (`58.9%` cloud cover, `Context 2` unavailable):**
  ![TemporalCloudNetV4 40-60% Cloud Showcase](research/images/temporal_v4_cloud_40_60.png)
- **Extreme Cloud Cover (`84.5%` cloud cover over agricultural plots):**
  ![TemporalCloudNetV4 80-100% Cloud Showcase](research/images/temporal_v4_cloud_80_100.png)
- **Monsoon Persistent-Cloud Stress Test (`brahmaputra_monsoon_test`, `52.7%` pixels hidden in both target & context):**
  ![TemporalCloudNetV4 Persistent-Cloud Showcase](research/images/temporal_v4_persistent_showcase.png)
  *`v4_w48_expanded_v3` (`23.23 dB` on hidden pixels) vs baseline `v4_w48` (`23.00 dB`) — trained with `14` contributing AOIs (`1,027` patches), `50` epochs, and `context-dropout=0.5`. Across all `n=109` held-out persistent-cloud test patches, `v4_w48_expanded_v3` improves `both_hidden` PSNR from `24.28 dB` to `26.57 dB` (`+2.29 dB`).*

### Completed Overnight Benchmark (`20261216_170405`, Shavak Quadro P5000)
Frozen SHA-256 snapshot (`train=340` across 9 Indian AOIs, `val=68` across 2 AOIs, `test=39` across 3 unseen test AOIs: `gujarat_coast_test`, `odisha_delta_test`, `west_bengal_fields`):

| Model | Ep | Val `cloud_PSNR` | Test `cloud_PSNR` ↑ | `cloud_SAM` (°) ↓ | `cloud_NDVI_Err` ↓ | `cloud_interior_SSIM` ↑ | `SSIM` ↑ | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nearest_clear` *(pixel copy)* | 0 | — | 25.38 dB | 10.45° | 0.2051 | 0.7654 | 0.8442 | 0 |
| `dsen2_cr_lite` *(2020-inspired)* | 20 | 27.58 dB | 26.27 dB | 8.65° | 0.1631 | 0.7647 | 0.8647 | 606k |
| `glf_cr_lite` *(2022-inspired)* | 20 | 28.39 dB | 27.26 dB | 7.57° | 0.1144 | 0.7841 | 0.8731 | 104k |
| `uncrtaints_lite` *(2023-inspired)* | 20 | 30.81 dB | 28.18 dB | 6.90° | 0.1155 | 0.8308 | 0.8914 | 91k |
| `v4_w32` (`TemporalCloudNetV4`) | 20 | 30.77 dB | 28.27 dB | 6.65° | 0.1194 | 0.8316 | 0.8916 | 431k |
| **`v4_w48` (`TemporalCloudNetV4`)** | **20** | **31.08 dB** | **28.29 dB** | **6.65°** | 0.1190 | **0.8423** | **0.8979** | 959k |
| `v4_w48_no_temporal` *(ablation)* | 20 | 27.91 dB | 26.97 dB | 7.73° | 0.1216 | 0.7802 | 0.8699 | 959k |
| `v4_w48_no_edge` *(ablation)* | 20 | 30.96 dB | 27.92 dB | 7.02° | 0.1312 | 0.8304 | 0.8897 | 959k |
| `v4_w48_no_sar` *(ablation)* | 20 | 31.44 dB | 28.48 dB | 6.58° | 0.1243 | 0.8423 | 0.9001 | 959k |
| **`v4_w48_extended` *(40-ep budget)*** | **40** | **31.54 dB** | **28.60 dB** | **6.19°** | **0.1038** | **0.8516** | **0.9056** | 959k |

---

## 4. Final temporal findings and limitations

- The standard test had 99.86% mean clear-context coverage. Expanded V3 scored 29.32 dB on its 39 patches, versus 29.29 dB for expanded V2.
- On the monsoon hidden subset, expanded V3 scored 26.57 dB across 109 patches from three AOIs. The original V4 scored 24.28 dB and the single-date temporal ablation scored 24.70 dB on the same masks.
- The matched 20-epoch dropout run improved hidden-subset PSNR by 0.28 dB. The larger 2.29 dB gain comes from a recipe that also changes the training set and epoch budget.
- Both final checkpoints are frozen. The standard and monsoon tests use constructed targets for quantitative scoring. The Malabar GeoTIFF demonstrates inference on a genuinely cloudy acquisition without a paired clear measurement. The model already includes NDVI and spectral losses, and the single-date error head has no calibration result.

---

## 5. Quick Start

### Environment & Hardware Check
```bash
pip install -r p5000_benchmark/requirements.txt
python p5000_benchmark/run_benchmark.py --data-dir . --check-hardware
```

### Single-Date Training (`SEN12MS-CR`, Balanced 41-Scene)
```bash
python p5000_benchmark/run_benchmark.py \
  --data-dir . --max-scenes 41 --max-patches 6000 \
  --epochs 20 --batch-size 4 --crop-size 256 --max-vram-gb 14 \
  --seed 42 --augment --edge-weight 0.15 \
  --models cloud_gated_v5 --out-dir p5000_benchmark/outputs/v5_edge_full41
```

### Multi-Temporal Training (`TemporalCloudNetV4` with Context Dropout)
```bash
python -m p5000_benchmark.temporal.train \
  --data data/overnight_snapshot_20261216_170405 \
  --out p5000_benchmark/outputs/v4_w48_ctxdrop \
  --model temporal_v4 --width 48 --epochs 20 --batch-size 2 \
  --augment --cosine --edge-weight 0.2 --context-dropout 0.5 --require-cuda
```

### Live STAC Inference & Model Archive
- **Interactive UI:** `cd p5000_benchmark && python live_map_app.py --port 8765`
- **CLI GeoTIFF Export:** `cd p5000_benchmark && python live_satellite_inference.py --checkpoint outputs/v5_edge_full41/cloud_gated_v5_best.pt --model cloud_gated_v5 --bbox 73.75 18.45 73.85 18.55 --date-range 2024-07-01/2024-08-15 --grid-size 512 --out-dir outputs_live`
- **Hugging Face Archive (all checkpoints, logs, and visual grids):** https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results

---

## 6. Research & Documentation Index

All technical documentation, experiment logs, and research manuscripts are unified under [research/](research/README.md):

| Document | Audience | Contents |
|---|---|---|
| [research/CLOUD_REMOVAL_PAPER.md](research/CLOUD_REMOVAL_PAPER.md) | Reviewer, researcher | Final Group 9 manuscript covering the balanced spring benchmark, matched dropout ablation, and monsoon evaluation. |
| [research/PROJECT_JOURNEY.md](research/PROJECT_JOURNEY.md) | Reviewer, student, team | Full chronological story from early baselines to `CloudGatedV5` & `TemporalCloudNetV4` (`v4_w48_expanded_v3`), formulas, tables, and debugging lessons. |
| [research/architecture.md](research/architecture.md) | Evaluator, ML engineer | Formal tensor shapes, `detail_gate` / `change_logits` / pooled attention specs, losses, and GeoTIFF export contracts. |
| [research/experiments.md](research/experiments.md) | Evaluator, ML engineer | Complete evidence ledger (`outputs/` through `20261216_170405`), split audits, per-scene CSVs, discrepancies, and final findings. |
| [research/reproduction.md](research/reproduction.md) | ML engineer | Exact working-directory commands, dataset layouts, P5000 monitoring, resumption, and GeoTIFF/PNG export. |
| [p5000_benchmark/temporal/README.md](p5000_benchmark/temporal/README.md) | ML engineer | Multi-temporal STAC collector, SHA-256 `freeze.py`, unattended Shavak runner, and `predict.py` GeoTIFF inference. |
| [research/README.md](research/README.md) | Researcher | Master research index: literature PDFs, cloud taxonomy, experimental protocol, and BibTeX references. |

---

## Citation

> Ebel, P., Meraner, A., Schmitt, M., & Zhu, X. X. (2020). *Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery*. IEEE Transactions on Geoscience and Remote Sensing, 59(7), 5866–5878. DOI: `10.1109/TGRS.2020.3024744`.
