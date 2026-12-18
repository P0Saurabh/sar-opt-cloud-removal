# Reproduction & Operational Runbook

## Reproduce the final temporal evaluation

Use the archived checkpoints and the original paired acquisitions. The expanded V3 configuration records 1,027 training patches from 14 contributing AOIs and uses the original 68 validation and 39 standard-test samples. In a reconstructed data directory, compare the generated sample digests against the archived `config.json` and `sample_manifest.json` before interpreting rerun scores. The expanded run does not carry a dataset-lock SHA-256.

From the repository root, with the synchronized artifacts in their original local layout, run:

```bash
RUN=p5000_benchmark/outputs/20261216_170405
python -m p5000_benchmark.temporal.eval_persistent \
  --data data/persistent_cloud_eval --split test --min-overlap 0.10 \
  --checkpoints v4_w48_expanded_v3=$RUN/v4_w48_expanded_v3/best.pt \
    v4_w48_expanded_v2=$RUN/v4_w48_expanded_v2/best.pt \
    v4_w48_ctxdrop=$RUN/v4_w48_ctxdrop/best.pt \
    v4_w48=$RUN/v4_w48/best.pt \
    v4_no_temporal=$RUN/v4_w48_no_temporal/best.pt \
  --out p5000_benchmark/outputs/persistent_reproduction
```

The expected evaluation contains 109 patches and scores expanded V3 at 26.5726 dB on the hidden subset. The evaluator constructs the cloudy target from actual donor optical pixels and keeps the same score masks for all checkpoints. The [research manuscript](CLOUD_REMOVAL_PAPER.md) defines the protocol and describes the GeoTIFF demonstration on an actual cloudy date.


## Download the multi-temporal pilot on Windows

Run from the repository root in PowerShell. Start with Telangana to verify access and calibration.

```powershell
.\.venv\Scripts\python.exe -m p5000_benchmark.temporal.collect --area telangana_fields --out data/temporal_pilot
```

Check for `data/temporal_pilot/telangana_fields/manifest.json` and its `.npz` files. The manifest requires at least four usable paired dates. The collector reads Sentinel-2 processing-baseline metadata when band calibration is absent. Then collect and validate the full pilot:

```powershell
.\.venv\Scripts\python.exe -m p5000_benchmark.temporal.collect --out data/temporal_pilot --dates "2025-06-01/2025-09-30" --size 768 --max-dates 16
.\.venv\Scripts\python.exe -m p5000_benchmark.temporal.validate --data data/temporal_pilot
```

Completed locations with the same settings are skipped. After validation passes, copy `data/temporal_pilot` to the project on Shavak and run the same validation module there before training. The [temporal pilot guide](../p5000_benchmark/temporal/README.md#verify-and-transfer-the-dataset) covers checks, training, and output files.

This guide provides copy-paste commands verified against [p5000_benchmark/run_benchmark.py](../p5000_benchmark/run_benchmark.py), [p5000_benchmark/dataset.py](../p5000_benchmark/dataset.py), [p5000_benchmark/live_satellite_inference.py](../p5000_benchmark/live_satellite_inference.py), and [p5000_benchmark/remote_setup_and_train.sh](../p5000_benchmark/remote_setup_and_train.sh). Machine-specific paths use placeholders (`<PROJECT_ROOT>`, `<DATA_DIR>`, `<REMOTE_USER>@<P5000_HOST>`).

---

## 1. Dataset Layout (`SEN12MS-CR`, `ROIs1158_spring`)

Obtain `ROIs1158_spring_s1.tar.gz`, `ROIs1158_spring_s2.tar.gz`, and `ROIs1158_spring_s2_cloudy.tar.gz` from the official **SEN12MS-CR** repository (`https://mediatum.ub.tum.de/1554803`, Ebel et al., 2020) and extract them under `<DATA_DIR>`.

[dataset.py](../p5000_benchmark/dataset.py) auto-detects both layouts:

```text
# Option A: Flat extracted layout (used in this repository)
<DATA_DIR>/
├── ROIs1158_spring_s1/s1_<scene_id>/ROIs1158_spring_s1_<scene_id>_p<pid>.tif
├── ROIs1158_spring_s2/s2_<scene_id>/ROIs1158_spring_s2_<scene_id>_p<pid>.tif
└── ROIs1158_spring_s2_cloudy/s2_cloudy_<scene_id>/ROIs1158_spring_s2_cloudy_<scene_id>_p<pid>.tif

# Option B: Nested official layout
<DATA_DIR>/ROIs1158_spring/
├── s1_<scene_id>/...
├── s2_<scene_id>/...
└── s2_cloudy_<scene_id>/...
```

The full `ROIs1158_spring` extraction contains **41 scenes** and **29,117 matched triplets** (`~106.8 GB` extracted).

---

## 2. Environment Setup

### Local PC (CPU Pilots, Evaluation, Live Inference, Web App)

Run from `<PROJECT_ROOT>`:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install --upgrade pip
pip install -r p5000_benchmark/requirements_local.txt
```

### Quadro P5000 GPU Workstation (`sm_61`, Pascal)

On Ubuntu/Linux GPU nodes, install a **Pascal-compatible CUDA PyTorch wheel** (`torch==2.5.1` with `cu124`/`cu121`/`cu118`) **before** `requirements.txt` (which pins `numpy>=1.24.0,<2.0.0` to avoid `rasterio` ABI issues):

```bash
cd <PROJECT_ROOT>
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# Match wheel to your NVIDIA driver CUDA version (example: CUDA 12.4)
pip install --no-cache-dir "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir -r p5000_benchmark/requirements.txt
```

*(Automated option on a Linux P5000 host: run `bash p5000_benchmark/remote_setup_and_train.sh <DATA_DIR> 10 600 10 8 --setup-only`.)*

---

## 3. Check Hardware & CUDA Availability

Run from `<PROJECT_ROOT>`:

```bash
python p5000_benchmark/run_benchmark.py --data-dir <DATA_DIR> --check-hardware
```

Expected GPU output confirms logical CPUs, PyTorch/CUDA build, free disk space on `<DATA_DIR>`, GPU name/free GiB, and `"CUDA matrix test passed."`. If CUDA is unavailable, it prints `"CUDA unavailable in this Python environment."` and exits—do not launch full training on CPU.

---

## 4. Training on the Quadro P5000 (16 GB)

### Memory & Batch-Size Guardrails
- The recorded V5 run used `--max-vram-gb 14` to cap PyTorch allocator memory.
- `ProposedSwinCGANV2` reached `13.46 GB` peak VRAM at `--batch-size 8`. For paired `v2` / `v4` / `v5` runs on `256×256` crops, use **`--batch-size 4`** to avoid OOM.
- On Linux multi-GPU hosts, export `CUDA_VISIBLE_DEVICES=<P5000_GPU_INDEX>` if a smaller GPU is index `0`.

### A. Balanced 41-Scene Comparison (`V2`, `V4`, `V5`)

Run from `<PROJECT_ROOT>/p5000_benchmark` (adjust `--data-dir` to `..` if data sits in `<PROJECT_ROOT>`):

```bash
cd <PROJECT_ROOT>/p5000_benchmark
mkdir -p outputs/v4_v5_balanced

nohup python -u run_benchmark.py \
  --data-dir .. \
  --max-scenes 41 \
  --max-patches 6000 \
  --epochs 12 \
  --batch-size 4 \
  --crop-size 256 \
  --base-ch 48 \
  --lr 3e-4 \
  --max-vram-gb 14 \
  --seed 42 \
  --models proposed_swin_cgan_v2 cloud_gated_v4 cloud_gated_v5 \
  --out-dir outputs/v4_v5_balanced \
  > train_v4_v5_balanced.log 2>&1 &
```

### B. 20-epoch V5 run with flips and edge loss

```bash
cd <PROJECT_ROOT>/p5000_benchmark
mkdir -p outputs/v5_20ep_aug_edge

nohup python -u run_benchmark.py \
  --data-dir .. \
  --max-scenes 41 \
  --max-patches 6000 \
  --epochs 20 \
  --batch-size 4 \
  --crop-size 256 \
  --base-ch 48 \
  --lr 3e-4 \
  --max-vram-gb 14 \
  --seed 42 \
  --augment \
  --edge-weight 0.15 \
  --models cloud_gated_v5 \
  --out-dir outputs/v5_20ep_aug_edge \
  > train_v5_20ep.log 2>&1 &
```

### C. Quick CPU Pilot Smoke Test (Local Verification)

Run from `<PROJECT_ROOT>` (completes in a few minutes on CPU to verify data, splits, and outputs):

```bash
python p5000_benchmark/run_benchmark.py \
  --data-dir . \
  --max-scenes 41 \
  --max-patches 48 \
  --crop-size 64 \
  --batch-size 4 \
  --epochs 2 \
  --seed 42 \
  --augment \
  --edge-weight 0.15 \
  --models cloud_gated_v5 \
  --out-dir p5000_benchmark/outputs/v5_smoke_check
```

---

## 5. Monitoring Logs & GPU Status

```bash
# Stream training stdout/stderr
tail -f <PROJECT_ROOT>/p5000_benchmark/train_v5_20ep.log

# Check GPU utilization, VRAM, and temperature
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader

# Use repository monitor scripts for existing phase layouts (e.g. Phase 1 / V2 / Full41)
bash <PROJECT_ROOT>/p5000_benchmark/scripts/check_v2_progress.sh
```

Non-TTY runs (`nohup`) print batch progress every `50` batches (`loss` and `ETA`) and save `<model>_last.pt` after every epoch.

---

## 6. Resuming Safely & Manifest Guardrails

### Overnight V2 after V5 *(Active on `shavak` with HF Auto-Upload)*

On `shavak`, `run_v2_overnight.sh` (`PID 331403`) waits for `v5_pid=318691` to exit, verifies `"cloud_gated_v5"` in `completed_models.json` and `cloud_gated_v5_best.pt`, launches the matched 20-epoch `proposed_swin_cgan_v2` run (`outputs/v2_edge_full41`), and then automatically uploads both `outputs/v2_edge_full41/` and `v2_overnight.log` to the private Hugging Face repo **`saurabh04/pgcp-ai-cloud-removal-results`**.

To replicate this queue manually from the project root (set `v5_pid` to the active V5 PID and store your HF token in `~/.config/huggingface/token` with `chmod 600`):

```bash
v5_pid=318691
nohup bash -c '
  set -e
  v5_dir=p5000_benchmark/outputs/v5_edge_full41
  echo "Waiting for V5 (PID $1)"
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
  ./venv/bin/python -c "import json, pathlib, sys; p = pathlib.Path(sys.argv[1]); result = json.loads((p / \"completed_models.json\").read_text()); sys.exit(0 if \"cloud_gated_v5\" in result and (p / \"cloud_gated_v5_best.pt\").is_file() else \"V5 completion could not be verified\")" "$v5_dir"
  echo "V5 complete. Starting matched V2 run."
  exec ./venv/bin/python -u p5000_benchmark/run_benchmark.py \
    --data-dir . --models proposed_swin_cgan_v2 \
    --max-scenes 41 --max-patches 6000 --crop-size 256 \
    --epochs 20 --batch-size 4 --base-ch 48 --workers 6 \
    --lr 0.0003 --max-vram-gb 14 --seed 42 --augment --edge-weight 0.15 \
    --out-dir p5000_benchmark/outputs/v2_edge_full41
' bash "$v5_pid" > v2_overnight.log 2>&1 < /dev/null &
tail -n 10 v2_overnight.log
```

Check that the queue log records the wait or the V2 launch. The queue survives SSH logout while the workstation stays on. If the V5 completion check fails, inspect `v5_edge_full41.log` and resume V5 with its original settings before requeuing.

After the runs, check both completion records and compare the split manifests.

```bash
tail -n 20 v5_edge_full41.log
tail -n 20 v2_overnight.log
diff -u p5000_benchmark/outputs/v5_edge_full41/split_manifest.json \
        p5000_benchmark/outputs/v2_edge_full41/split_manifest.json
```

An empty diff confirms identical recorded settings and patch IDs. Collect the two `completed_models.json` files, histories, per-scene test CSVs, and benchmark reports before comparing held-out results.

### Resume an interrupted run

`run_benchmark.py` resumes automatically by default (`--no-resume` disables it):
1. **Per-epoch resume:** Loads `<out-dir>/<model>_last.pt` (restoring `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `best_psnr`, `history`, and `epoch + 1`).
2. **Completed-model skip:** Models listed in `<out-dir>/completed_models.json` are skipped and re-included in `benchmark_comparison.{csv,md}`.
3. **Strict manifest lock (`split_manifest.json`):** `run_benchmark.py` writes all CLI split/training settings (including `augment`, `edge_weight`, `crop_size`, `epochs`, `seed`) and exact `scene_id -> [patch_id]` lists into `<out-dir>/split_manifest.json`.
   - To resume an interrupted run, re-run the **exact same command** (same `--out-dir` and identical settings).
   - If a recorded split or training setting changes (e.g., `epochs` or `edge_weight`), `run_benchmark.py` raises `ValueError("Split or training settings changed. Use a new --out-dir.")`.

---

## 7. Locating Best Checkpoints

Inside `<OUT_DIR>`:
- **`<model>_best.pt`**: Raw `state_dict` from the epoch with the highest validation PSNR (`val_psnr`). Use this file for inference and evaluation.
- **`<model>_last.pt`**: Full training checkpoint dictionary (`epoch`, `best_psnr`, `history`, optimizer/scheduler states). Also accepted by `load_trained_model()` in `live_satellite_inference.py`.
- **`<model>_history.csv`**: Per-epoch `train_loss`, `val_psnr`, `val_ssim`, `val_sam`, `val_mae`, `val_ndvi_err`.
- **`<model>_test_scenes.csv`**: Per-scene held-out test metrics (`scene_id`, `patches`, `MAE`, `SAM`, `PSNR`, `SSIM`, `NDVI_Err`).

The historical V2 checkpoint is stored locally at `p5000_benchmark/outputs_phase1_20s/proposed_swin_cgan_v2_best.pt`. Git excludes the model weights.

---

## 8. Running Inference & Exporting GeoTIFF + Enhanced RGB PNG

### CLI Batch Inference (`live_satellite_inference.py`)

Fetches time-matched Sentinel-2 L2A and Sentinel-1 RTC frames from Microsoft Planetary Computer STAC (no API key required), converts S1 RTC linear power to dB (`10*log10`), normalizes both sensors identically to `dataset.py`, pads tiles `< 256` if needed, runs overlap-blended (`256×256`, `stride=192`, strictly positive Hann window) inference, and writes outputs:

```bash
cd <PROJECT_ROOT>/p5000_benchmark
python live_satellite_inference.py \
  --checkpoint outputs_phase1_20s/proposed_swin_cgan_v2_best.pt \
  --model proposed_swin_cgan_v2 \
  --bbox 73.75 18.45 73.85 18.55 \
  --date-range 2024-07-01/2024-08-15 \
  --max-gap-days 12 \
  --grid-size 512 \
  --out-dir outputs_live
```

*(Note: Live Sentinel-2 L2A products omit cirrus band `B10`, so `fetch_aligned_pair()` zero-fills index `10`.)*

### Output Files Produced by `save_outputs()`

| Output File | Format & Scale | Purpose |
|---|---|---|
| `<out-dir>/live_<model>_reconstructed.tif` | 13-band `uint16` GeoTIFF (`clip(pred * 10000, 0, 10000)`), UTM CRS & affine transform | **Scientific output** for GIS/NDVI/band math. Contains raw unstretched model reflectance; does not include enhanced contrast, sharpening, or error map. |
| `<out-dir>/live_<model>_enhanced.png` | 8-bit 3-channel PNG via `enhanced_rgb()` (`1%–99%` Rec.709 stretch, `0.77` gamma, `3×3` detail boost) | **Display-only visual preview**; never use for quantitative reflectance evaluation. |
| `<out-dir>/live_<model>_comparison.png` | 4- or 5-panel PNG (`S1 VV`, `Cloudy S2` ×3, `Reconstruction` ×3, `Enhanced RGB preview`, optional `Clear reference` ×3) | Quick visual QA strip. |

### Interactive Local Map Server (`live_map_app.py`)

```bash
cd <PROJECT_ROOT>/p5000_benchmark
python live_map_app.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in a browser to draw an AOI bounding box, preview raw cloudy S2 + S1 SAR, toggle **Enhance RGB contrast and detail**, and download the 13-band GeoTIFF (`outputs_live/`). *(Note: `live_map_app.py` searches `outputs_top2/` and `outputs/` for `dsen2_cr` and `sar_opt_cgan` checkpoints by default.)*

### Optional Remote Sync Helper (`deploy_and_run_ssh.ps1`)

On Windows PowerShell, `p5000_benchmark/deploy_and_run_ssh.ps1` automates SSH/SCP sync to a remote Linux P5000 workstation. Override `-RemoteHost <REMOTE_USER>@<P5000_HOST>` and `-RemoteBase <REMOTE_DIR>` explicitly when invoking it in your environment.
