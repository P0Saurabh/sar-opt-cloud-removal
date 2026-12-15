# Hybrid Uncertainty-Aware SAR–Optical Cloud Removal (`sar-opt-cloud-removal`)

Multimodal satellite cloud removal fusing **Sentinel-1 SAR (VV/VH)** with **cloudy Sentinel-2 optical imagery (13 bands)** to reconstruct cloud-free reflectance and **per-pixel aleatoric uncertainty maps** — designed for single-GPU deployment (`16 GB` Quadro P5000) and transfer learning to **ISRO ResourceSat LISS-IV (`5.8 m`)**.

## Cloud-Level Reconstruction Showcase (`Light` vs `Medium` vs `Heavy`)

![Light vs Medium vs Heavy cloud reconstruction showcase](p5000_benchmark/outputs_phase1_20s/cloud_levels_showcase_v2.png)

| Tier | Cloud Cover | Cloudy Input PSNR | **`Ours v2` PSNR** | Gain | SSIM ↑ | Uncertainty Max |
|---|---:|---:|---:|---:|---:|---:|
| **LOW / LIGHT** | ~14.9% | 18.92 dB | **28.69 dB** | **+9.77 dB** | **0.870** | `0.168` |
| **MEDIUM** | ~45.4% | 10.55 dB | **27.79 dB** | **+17.24 dB** | **0.826** | `0.132` |
| **HIGH / HEAVY** | ~87.1% | 6.65 dB | **25.22 dB** | **+18.57 dB** | **0.728** | `0.127` |

## Heavy-Cloud 4-Patch Showcase (`72%–87%` Thick Clouds)

![Heavy-cloud 4-patch reconstruction showcase](p5000_benchmark/outputs_phase1_20s/heavy_cloud_showcase_v2.png)

## Benchmark Results (`SEN12MS-CR`, 20-Scene Non-Leaking Split)

Evaluated on `ROIs1158_spring` (`2,000` train / `500` val / `500` test patches, Quadro P5000):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR ↑ | Infer (ms) ↓ | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAR-Opt-cGAN` (Baseline) | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 30.06 dB | 59.5 | 4.53 |
| `DSen2-CR` (Baseline) | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 31.33 dB | 31.0 | 1.35 |
| `ProposedSwinCGAN` (Ours v1, PatchGAN) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 31.39 dB | 72.4 | 4.89 |
| **`ProposedSwinCGANV2` (Ours v2, BEST Test)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 32.85 dB | **20.6*** | 4.90 |
| `ProposedSwinCGANV3` (Ours v3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | **33.32 dB** | **20.6** | 4.90 |

- **`ProposedSwinCGANV2` beats `DSen2-CR` on all 5/5 metrics** (`+1.00 dB` PSNR, `-12.9%` MAE, `-0.189°` SAM, `+0.006` SSIM, `-6.7%` NDVI Err).
- **Warmed-up inference latency:** **`20.6 ms / 256×256 patch`** (`~48.5 FPS` on Quadro P5000) — **1.5× faster than `DSen2-CR`** and **2.9× faster than `SAR-Opt-cGAN`**.
- **Saturation finding:** `v3` pushed validation PSNR to **`33.32 dB` (`+0.47 dB`)** / Val SSIM **`0.913`**, while slightly dipping on Test (`30.08 → 30.01 dB`), confirming the 20-scene split is saturated and scaling to more scenes is the right next step.

![4-model validation training curves](p5000_benchmark/outputs_phase1_20s/training_curves.png)

## Key Architectural Upgrades (`v1 → v2`)
- **Removed unstable PatchGAN adversarial loss** (eliminated the Epoch 3 **`-2.74 dB` crash** observed on `v1`).
- **Dual-stream SAR + Optical encoders** with multi-scale gated **Cross-Modal Attention Fusion**.
- **Deterministic Transformer bottleneck** with learnable positional scale (`pos_scale = 0.1`) and zero dropout.
- **`SEBlock` channel attention** in decoder stages (`dec3`, `dec2`, `dec1`) to sharpen SSIM & SAM.
- **Straight-through `[0, 1]` clamp** on residual output so bright saturated clouds keep receiving gradients.
- **FP32 numerically stable composite loss:** `Charbonnier + 2.0*(1 - cos_sim) + w_NDVI*NDVI + 0.25*(1 - SSIM) + 0.02*Uncertainty`.

## Repository Structure

```text
.
├── p5000_benchmark/
│   ├── models.py                    # OpticalUNet, SAROptUNet, DSen2CR, SAROptCGAN, SpAGAN, ProposedSwinCGAN (v1/v2/v3)
│   ├── dataset.py                   # Scene-level non-leaking SEN12MS-CR loader
│   ├── metrics.py                   # MAE, SAM, PSNR, SSIM, NDVI error
│   ├── run_benchmark.py             # Training, evaluation, reporting & resume runner
│   ├── live_map_app.py              # Interactive Sentinel-1/2 live cloud-removal web app
│   ├── live_satellite_inference.py  # STAC fetch + overlap-blended inference CLI
│   ├── scripts/                     # Safe training & monitoring scripts (Phase 1, v2, v3)
│   └── outputs_phase1_20s/          # Verified 20-scene metrics, histories & showcase plots
├── research/
│   ├── README.md                    # Research index & verified summary
│   ├── ARCHITECTURE_RATIONALE.md    # Architecture diagram, deep dive & v1->v2->v3 ablation
│   ├── EXPERIMENTAL_PROTOCOL.md     # Split rules, metrics, AMP stability & 20-scene results
│   ├── PAPER_MANUSCRIPT_TEMPLATE.md # Publication-ready manuscript draft (Tables I–III filled)
│   ├── LISS4_DOMAIN_ADAPTATION.md   # Transfer learning plan to ISRO ResourceSat LISS-IV
│   └── references.bib               # BibTeX citations (SEN12MS-CR + 13 baselines)
├── sen12ms_cr_dataLoader.py         # Reference SEN12MS-CR dataloader
├── .gitignore                       # Excludes raw dataset, archives, .venv, PDFs & .pt weights
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install -r p5000_benchmark/requirements.txt

# Run benchmark (adjust --data-dir to where ROIs1158_spring_* lives)
cd p5000_benchmark
python run_benchmark.py --data-dir .. --max-scenes 20 --max-patches 2000 --epochs 15 --batch-size 8 --models proposed_swin_cgan_v2

# Live interactive satellite map app
python live_map_app.py --port 8765
```

## Documentation
- [p5000_benchmark/README.md](p5000_benchmark/README.md)
- [research/ARCHITECTURE_RATIONALE.md](research/ARCHITECTURE_RATIONALE.md)
- [research/EXPERIMENTAL_PROTOCOL.md](research/EXPERIMENTAL_PROTOCOL.md)
- [research/PAPER_MANUSCRIPT_TEMPLATE.md](research/PAPER_MANUSCRIPT_TEMPLATE.md)

## Dataset Citation
> Ebel, P., Meraner, A., Schmitt, M., & Zhu, X. X. (2020). *Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery*. IEEE TGRS.
