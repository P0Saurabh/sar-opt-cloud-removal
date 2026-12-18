# P5000 Small-Data Benchmark Pipeline (`ROIs1158_spring`)

## Temporal pilot

The [temporal pilot](temporal/README.md) collects multi-date Sentinel observations, trains a context-aware model and a matched single-date ablation, and exports a GeoTIFF. The [experiment ledger](../research/experiments.md) records verified V5 results and the current temporal pilot status.

The balanced V5 GPU run started on Shavak. For the current run settings, overnight V2 queue, and historical comparison limits, see the [runbook](../research/reproduction.md#overnight-v2-after-v5) and [experiment ledger](../research/experiments.md).

Lightweight PyTorch pipeline tuned for a **16 GB NVIDIA Quadro P5000** to train, evaluate, and compare progressive cloud-removal models on a small subset of `SEN12MS-CR` (`ROIs1158_spring`) against the 13 published benchmark methods.

## Check hardware and compare v4 with v5

Run from the project root in the training environment. The first command reports available resources and tests a small CUDA matrix operation when CUDA is available. The second runs the paired experiment. Check GPU availability before training.

```bash
python p5000_benchmark/run_benchmark.py --data-dir . --check-hardware
python p5000_benchmark/run_benchmark.py --data-dir . --max-scenes 41 --max-patches 6000 --epochs 12 --batch-size 4 --crop-size 256 --max-vram-gb 14 --models cloud_gated_v4 cloud_gated_v5 --out-dir p5000_benchmark/outputs/v5_balanced
```

V5 averages the context for attention in 2×2 cells. Each bottleneck block retains 1,024 queries and uses 256 keys per 256×256 patch. Check peak VRAM, inference latency and per-scene quality on the target hardware before choosing a model.

## Compare v2 and experimental v4

From the repository root, use a fresh output directory for the balanced split.

```bash
python p5000_benchmark/run_benchmark.py --data-dir . --max-scenes 41 --max-patches 6000 --epochs 12 --batch-size 4 --crop-size 256 --base-ch 48 --seed 42 --models proposed_swin_cgan_v2 cloud_gated_v4 --out-dir p5000_benchmark/outputs/v4_balanced
```

V4 learns how much local SAR detail to retain. A second network uses the cloudy optical input to control SAR fusion at three scales and the final residual correction. Its training target is the mean absolute difference across 13 bands divided by 0.15 and clipped to [0, 1]. This proxy also responds to shadows, seasonal changes and misregistration. Interpret it as correction strength. The separate error head estimates reconstruction error.

The runner saves patch IDs in `split_manifest.json` and test metrics in `*_test_scenes.csv`. Compare both models on the same six held-out spring scenes. Earlier capped experiments took patches in file order and covered fewer scenes. Use a separate directory when changing the split or training settings.

## 1. Dataset Preparation (Manual Extraction)

Ensure you have extracted the Spring archives in the project root (`d:\projects\PGCP-AI-Main`):
- `ROIs1158_spring_s1` (already extracted)
- `ROIs1158_spring_s2` (from `ROIs1158_spring_s2.tar.gz`)
- `ROIs1158_spring_s2_cloudy` (extract the archive from the [official SEN12MS-CR dataset page](https://patricktum.github.io/cloud_removal/sen12mscr/))

Both flat (`ROIs1158_spring_s1/s1_<id>`) and nested (`ROIs1158_spring/s1_<id>`) layouts are auto-detected.

## 2. Remote SSH Training

To automatically connect to the GPU workstation, create `~/pgcpai_2026/group9` and its Python `venv`, upload the benchmark code, run training on the remote GPU, and pull results back:

```powershell
cd p5000_benchmark
.\deploy_and_run_ssh.ps1
```

Useful flags:
- `-SetupOnly`: Only create `~/pgcpai_2026/group9/venv` and install packages without starting training.
- `-UploadData`: Also `scp` local `ROIs1158_spring_*` folders to `~/pgcpai_2026/group9/`.
- `-RemoteDataDir ~/pgcpai_2026/group9/data`: Point to a different data folder already on the GPU workstation.
- `-SyntheticCloud`: Use synthetic clouds if `ROIs1158_spring_s2_cloudy` is not yet extracted.

## 3. Manual / Local Run on P5000 Machine

```bash
pip install -r requirements.txt
cd p5000_benchmark
python run_benchmark.py --data-dir .. --max-scenes 10 --max-patches 600 --epochs 10 --batch-size 8
```

If `s2_cloudy` is not extracted yet and you want an immediate smoke test using synthetic clouds over `s2`:
```bash
python run_benchmark.py --data-dir .. --max-scenes 10 --max-patches 400 --epochs 5 --batch-size 8 --synthetic-cloud
```

## 4. Outputs & Verified 20-Scene Results (`shavak`, Quadro P5000)

Generated under `p5000_benchmark/outputs_phase1_20s/` (20 scenes, non-leaking scene split: `2,000` train / `500` val / `500` test patches):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR ↑ | Infer (ms) ↓ | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sar_opt_cgan` (Baseline) | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 30.06 dB | 59.5 | 4.53 |
| `dsen2_cr` (Baseline) | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 31.33 dB | 31.0 | 1.35 |
| `proposed_swin_cgan` (Ours v1, PatchGAN) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 31.39 dB | 72.4 | 4.89 |
| **`proposed_swin_cgan_v2` (Ours v2, BEST Test)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 32.85 dB | 2,004.2 | 4.90 |
| `proposed_swin_cgan_v3` (Ours v3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | **33.32 dB** | **20.6** | 4.90 |

- **`proposed_swin_cgan_v2` beats `dsen2_cr` on all 5/5 metrics** (`+1.00 dB` PSNR, `-12.9%` MAE, `-0.189°` SAM, `+0.006` SSIM, `-6.7%` NDVI Err). *See the [latency audit](../research/experiments.md#5-audit-of-discrepancies--comparison-guardrails) for the recorded V2 timing and the separate warmed-up runs.*.
- **`proposed_swin_cgan_v3` (NDVI fine-tune):** Reached **`33.32 dB` Val PSNR / `0.913` Val SSIM / `0.0193` Val MAE** (`+0.47 dB` over `v2`), while slightly dipping on Test (`30.08 → 30.01 dB`), confirming the 20-scene split is saturated.
- **Cloud-level & heavy-cloud showcases:** `outputs_phase1_20s/cloud_levels_showcase_v2.png` (Light `+9.77 dB`, Medium `+17.24 dB`, Heavy `+18.57 dB`) and `outputs_phase1_20s/heavy_cloud_showcase_v2.png` (`72%–87%` thick clouds).
- **Scripts:**
  - `scripts/train_phase1_all3_safe.sh` & `scripts/check_phase1_progress.sh` — Phase 1 baseline 3-model runner/monitor.
  - `scripts/train_v2_safe.sh` & `scripts/check_v2_progress.sh` — `proposed_swin_cgan_v2` runner/monitor (15 epochs, No-GAN, FP32 Charbonnier/cosine/SSIM/NDVI loss).
  - `scripts/train_v3_safe.sh` — `proposed_swin_cgan_v3` NDVI fine-tune from `v2_best`.

Key artifacts in `p5000_benchmark/outputs/` (10-scene run + `v4_cpu_pilot/`, `v5_cpu_pilot/`, `v5_detail_pilot/`), `outputs_phase1_20s/` (20-scene run), `outputs_phase2_full41/` (full 41-scene run), or `outputs_top2/` (25-scene Colab Top-2 run):
- `benchmark_comparison.csv` & `benchmark_comparison.md`: Side-by-side table of same-split models vs. all 13 published SEN12MS-CR baselines (`MAE`, `SAM`, `PSNR`, `SSIM`, `NDVI_Err`).
- `split_manifest.json` & `*_test_scenes.csv`: Exact patch IDs per split and per-scene test metrics (enforced on resume).
- `*_best.pt`: Best validation PSNR checkpoints.
- `*_sample.png` & `heavy_cloud_showcase_v2.png`: Visual comparison strips (Sentinel-1 VV, Cloudy Input, AI Reconstructed, Clear Ground Truth, Abs Error Heatmap, and Uncertainty Map).
- `training_curves.png`: Side-by-side Validation PSNR / SSIM / SAM curves.

### Phase 2 Full 41-Scene Run (`outputs_phase2_full41/`)

Launched via `scripts/train_phase2_full41_safe.sh` (`41` scenes, `6,000` train / `1,500` val / `1,500` test patches, `12` epochs, `batch_size = 8`, `base_ch = 48`, `lr = 3e-4`, `14 GB` VRAM cap):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR ↑ | Peak VRAM (GB) | Infer (ms) ↓ | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed_swin_cgan_v2` | 0.0351 | 10.384 | 27.16 | 0.824 | 0.1239 | 29.33 dB (E06) | 13.46 | 20.7 | 4.90 |

> Note: Do not compare this 41-scene split (`1,500` test patches) directly with `outputs_phase1_20s/` (`500` test patches).

### CPU Pilot Runs (`v4` / `v5` Smoke Tests)

Small `12`-patch CPU sanity-check runs saved separately under `outputs/`:
- `outputs/v4_cpu_pilot/`: `v2` (`0.1001` MAE, `17.900°` SAM, `20.80` PSNR, `0.651` SSIM, `29.0 ms`) vs `v4` (`0.1010` MAE, `16.990°` SAM, `20.72` PSNR, `0.655` SSIM, `30.0 ms`).
- `outputs/v5_cpu_pilot/`: `v4` (`34.3 ms`) vs `v5` (`32.0 ms`, identical accuracy on the 12-patch pilot).
- `outputs/v5_detail_pilot/`: `v5` (`0.1017` MAE, `16.684°` SAM, `20.63` PSNR, `0.661` SSIM, `38.2 ms`).

### Additional CLI Flags (`run_benchmark.py`)
- `--check-hardware`: Prints system resources and runs a CUDA matrix sanity check when CUDA is available.
- `--seed`: Deterministic seed for scene split, balanced subset selection, and model/loader initialization.
- `--workers`: DataLoader worker count.
- `--augment`: Synchronized random horizontal/vertical flips across S1, S2 cloudy, and S2 clear during training.
- `--edge-weight`: Optional edge-preservation loss weight.

## 5. Google Colab Top-2 Run (`dsen2_cr` & `sar_opt_cgan`)

Use `run_top2_colab_drive.ipynb` (with Google Drive holding the 3 `.tar.gz` archives + `p5000_benchmark/`):
- Configured for **25 scenes** (`MAX_SCENES = 25`, `MAX_PATCHES = 25000`, `BATCH_SIZE = 16`, `EPOCHS = 10`) so the extracted dataset (`~65 GB`) fits within a standard 112.6 GB Colab T4 disk (full 41 scenes extract to `106.78 GB` and require a High-RAM runtime).
- Saves models (`saved_models/*_bundle.pt`, `*_best.pt`, `*_last.pt`) and scores (`top2_scores.csv`, `top2_scores.md`, `top2_results.json`) to `outputs_top2/`.
- See `EXPERIMENT_LOG_COLAB_TOP2.md` for full split/normalization provenance.

## 6. Live Satellite Fetch & Interactive Map App

Fetches time-matched Sentinel-1 (SAR VV/VH) + Sentinel-2 (cloudy optical) frames via Microsoft Planetary Computer STAC and runs overlap-blended cloud removal:
- **Interactive Map Web App**: `python live_map_app.py --port 8765` (open `http://127.0.0.1:8765` to draw an AOI box, preview cloudy S2 + S1 SAR, toggle **Enhance RGB contrast and detail**, and reconstruct cloud-free GeoTIFFs).
- **Notebook / CLI**: `live_satellite_pipeline.ipynb` or `python live_satellite_inference.py --checkpoint outputs/dsen2_cr_best.pt --model dsen2_cr` (handles small tiles via edge padding, strictly positive Hann overlap blending, optional clear-reference panel, and `enhanced_rgb` preview generation).
- **Local PC environment**: `pip install -r requirements_local.txt`.
