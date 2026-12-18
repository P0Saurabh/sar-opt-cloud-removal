# Experiment Configuration Note — Colab Top-2 Run (`ROIs1158_spring`)

This is a historical Colab configuration record. The December 15 training used a separate balanced 41-scene manifest on the P5000. See the [experiment ledger](../research/experiments.md).

This note records the exact dataset subset, preprocessing, and model settings used in `run_top2_colab_drive.ipynb` so results are never mixed up with the earlier P5000 small-data run (`outputs/benchmark_comparison.md`) or a full 41-scene run.

## 1. Dataset & Subset Used
- **Dataset**: `SEN12MS-CR` (`ROIs1158_spring`, real `s2_cloudy` frames — `SYNTHETIC_CLOUD = False`)
- **Scenes**: **First 25 sorted scenes** out of 41 (`MAX_SCENES = 25`, deterministic alphabetical sort of `s1_*` folders in `dataset.py`)
  - *Why 25 instead of 41*: Full 41 scenes extract to **106.78 GB** (`14.24 + 46.27 + 46.27 GB`), which exceeds Colab standard T4 `/content/` free disk (~77 GB free on a 112.6 GB disk). Using 25 scenes keeps extracted size around **~65 GB**.
- **Max patches**: `MAX_PATCHES = 25000` (val/test scaled automatically by `build_scene_splits`)
- **Patch size**: `256 × 256` (`CROP_SIZE = 256`)
- **Normalization (must match at inference)**:
  - Sentinel-1 (`VV`, `VH`): clipped to `[-25, 0]` dB -> `(s1 + 25) / 25` (`[0, 1]`)
  - Sentinel-2 (`13` bands: `B01..B12`): clipped to `[0, 10000]` -> `s2 / 10000` (`[0, 1]`)

## 2. Models & Training Settings
- **Models**: `dsen2_cr` (Rank #1) and `sar_opt_cgan` (Rank #2)
- **Architecture**: `BASE_CH = 48` (`DSen2CR(feature_dim=96)`, `SAROptCGAN(base_ch=48)`)
- **Optimizer / Schedule**: `AdamW`, `LR = 3e-4`, `EPOCHS = 10`, `BATCH_SIZE = 16` (GPU) / `8` (CPU)
- **Output directory**: `p5000_benchmark/outputs_top2/` (kept separate from `outputs/` so earlier P5000 scores are not overwritten)

## 3. Comparison Guardrail (Do Not Mix Splits)
| Run | Scenes | Scope | Output Folder |
|---|---|---|---|
| **Earlier P5000 Small-Data Run** | `10` scenes | 50 test patches | `p5000_benchmark/outputs/` |
| **Phase 1 P5000 Run (`v1`–`v3`, baselines)** | `20` scenes | 500 test patches | `p5000_benchmark/outputs_phase1_20s/` |
| **Phase 2 Full 41-Scene Run (`v2`)** | `41` scenes | 1,500 test patches (`6,000` train / `1,500` val) | `p5000_benchmark/outputs_phase2_full41/` |
| **CPU Pilots (`v4` / `v5` smoke tests)** | Balanced split | 12 test patches (CPU only) | `p5000_benchmark/outputs/{v4,v5}_*_pilot/` |
| **Colab Top-2 Run (This Config)** | `25` scenes | Val/Test from 25-scene split | `p5000_benchmark/outputs_top2/` |
| **Full Spring Benchmark (Planned all-model)** | `41` scenes | All 41 scenes (`~106.8 GB` extracted) | `p5000_benchmark/outputs_full/` |
