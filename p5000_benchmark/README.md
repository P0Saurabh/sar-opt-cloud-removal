# P5000 Small-Data Benchmark Pipeline (`ROIs1158_spring`)

Lightweight PyTorch pipeline tuned for a **16 GB NVIDIA Quadro P5000** to train, evaluate, and compare progressive cloud-removal models on a small subset of `SEN12MS-CR` (`ROIs1158_spring`) against the 13 published benchmark methods.

## 1. Dataset Preparation (Manual Extraction)

Ensure you have extracted the Spring archives in the project root (`d:\projects\PGCP-AI-Main`):
- `ROIs1158_spring_s1` (already extracted)
- `ROIs1158_spring_s2` (from `ROIs1158_spring_s2.tar.gz`)
- `ROIs1158_spring_s2_cloudy` (download `ROIs1158_spring_s2_cloudy.tar.gz` from `ftp://dataserv.ub.tum.de/ROIs1158_spring_s2_cloudy.tar.gz` using `m1554803:m1554803` and extract)

Both flat (`ROIs1158_spring_s1/s1_<id>`) and nested (`ROIs1158_spring/s1_<id>`) layouts are auto-detected.

## 2. One-Command Remote SSH Training (`shavak@192.168.1.203`)

To automatically connect to `shavak@192.168.1.203`, create `~/pgcpai.group10` and its Python `venv`, upload the benchmark code, run training on the remote GPU, and pull results back:

```powershell
cd p5000_benchmark
.\deploy_and_run_ssh.ps1
```

Useful flags:
- `-SetupOnly`: Only create `~/pgcpai.group10/venv` and install packages without starting training.
- `-UploadData`: Also `scp` local `ROIs1158_spring_*` folders to `~/pgcpai.group10/`.
- `-RemoteDataDir ~/pgcpai.group10/data`: Point to a different data folder already on `shavak@192.168.1.203`.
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
| **`proposed_swin_cgan_v2` (Ours v2, BEST Test)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 32.85 dB | **20.6** | 4.90 |
| `proposed_swin_cgan_v3` (Ours v3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | **33.32 dB** | **20.6** | 4.90 |

- **`proposed_swin_cgan_v2` beats `dsen2_cr` on all 5/5 metrics** (`+1.00 dB` PSNR, `-12.9%` MAE, `-0.189°` SAM, `+0.006` SSIM, `-6.7%` NDVI Err) at **`20.6 ms / 256×256 patch`** (`~48.5 FPS`, **1.5× faster than `dsen2_cr`**).
- **`proposed_swin_cgan_v3` (NDVI fine-tune):** Reached **`33.32 dB` Val PSNR / `0.913` Val SSIM / `0.0193` Val MAE** (`+0.47 dB` over `v2`), while slightly dipping on Test (`30.08 → 30.01 dB`), confirming the 20-scene split is saturated.
- **Cloud-level & heavy-cloud showcases:** `outputs_phase1_20s/cloud_levels_showcase_v2.png` (Light `+9.77 dB`, Medium `+17.24 dB`, Heavy `+18.57 dB`) and `outputs_phase1_20s/heavy_cloud_showcase_v2.png` (`72%–87%` thick clouds).
- **Scripts:**
  - `scripts/train_phase1_all3_safe.sh` & `scripts/check_phase1_progress.sh` — Phase 1 baseline 3-model runner/monitor.
  - `scripts/train_v2_safe.sh` & `scripts/check_v2_progress.sh` — `proposed_swin_cgan_v2` runner/monitor (15 epochs, No-GAN, FP32 Charbonnier/cosine/SSIM/NDVI loss).
  - `scripts/train_v3_safe.sh` — `proposed_swin_cgan_v3` NDVI fine-tune from `v2_best`.

Key artifacts in `p5000_benchmark/outputs/` (10-scene run), `outputs_phase1_20s/` (20-scene run), or `outputs_top2/` (25-scene Colab Top-2 run):
- `benchmark_comparison.csv` & `benchmark_comparison.md`: Side-by-side table of same-split models vs. all 13 published SEN12MS-CR baselines (`MAE`, `SAM`, `PSNR`, `SSIM`, `NDVI_Err`).
- `*_best.pt`: Best validation PSNR checkpoints.
- `*_sample.png` & `heavy_cloud_showcase_v2.png`: Visual comparison strips (Sentinel-1 VV, Cloudy Input, AI Reconstructed, Clear Ground Truth, Abs Error Heatmap, and Uncertainty Map).
- `training_curves.png`: Side-by-side Validation PSNR / SSIM / SAM curves.

## 5. Google Colab Top-2 Run (`dsen2_cr` & `sar_opt_cgan`)

Use `run_top2_colab_drive.ipynb` (with Google Drive holding the 3 `.tar.gz` archives + `p5000_benchmark/`):
- Configured for **25 scenes** (`MAX_SCENES = 25`, `MAX_PATCHES = 25000`, `BATCH_SIZE = 16`, `EPOCHS = 10`) so the extracted dataset (`~65 GB`) fits within a standard 112.6 GB Colab T4 disk (full 41 scenes extract to `106.78 GB` and require a High-RAM runtime).
- Saves models (`saved_models/*_bundle.pt`, `*_best.pt`, `*_last.pt`) and scores (`top2_scores.csv`, `top2_scores.md`, `top2_results.json`) to `outputs_top2/`.
- See `EXPERIMENT_LOG_COLAB_TOP2.md` for full split/normalization provenance.

## 6. Live Satellite Fetch & Interactive Map App

Fetches time-matched Sentinel-1 (SAR VV/VH) + Sentinel-2 (cloudy optical) frames via Microsoft Planetary Computer STAC and runs overlap-blended cloud removal:
- **Interactive Map Web App**: `python live_map_app.py --port 8765` (open `http://127.0.0.1:8765` to draw an AOI box, preview cloudy S2 + S1 SAR, and reconstruct cloud-free GeoTIFFs).
- **Notebook / CLI**: `live_satellite_pipeline.ipynb` or `python live_satellite_inference.py --checkpoint outputs/dsen2_cr_best.pt --model dsen2_cr`.
- **Local PC environment**: `pip install -r requirements_local.txt`.
