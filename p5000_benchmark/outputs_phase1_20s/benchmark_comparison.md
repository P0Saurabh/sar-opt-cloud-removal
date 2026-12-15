# SEN12MS-CR Benchmark Comparison (P5000 Small-Data Run vs Published Models)

| Method | MAE (down) | SAM (down) | PSNR (up) | SSIM (up) | NDVI Err | Params (M) | Peak VRAM (GB) | Infer (ms) | Scope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| McGAN (Enomoto et al., 2017) | 0.0480 | 15.676 | 25.14 | 0.744 | - | - | - | - | Published (Full) |
| SAR-Opt-cGAN (Grohnfeldt et al., 2018) | 0.0430 | 15.494 | 25.59 | 0.764 | - | - | - | - | Published (Full) |
| SAR2OPT (Bermudez et al., 2018) | 0.0420 | 14.788 | 25.87 | 0.793 | - | - | - | - | Published (Full) |
| SpA GAN (Pan, 2020) | 0.0450 | 18.085 | 24.78 | 0.754 | - | - | - | - | Published (Full) |
| Simulation-Fusion GAN (Gao et al., 2020) | 0.0450 | 16.633 | 24.73 | 0.701 | - | - | - | - | Published (Full) |
| DSen2-CR (Meraner et al., 2020) | 0.0310 | 9.472 | 27.76 | 0.874 | - | - | - | - | Published (Full) |
| GLF-CR (Xu et al., 2022) | 0.0280 | 8.981 | 28.64 | 0.885 | - | - | - | - | Published (Full) |
| UnCRtainTS L2 (Ebel et al., 2023) | 0.0270 | 8.320 | 28.90 | 0.880 | - | - | - | - | Published (Full) |
| ACA-Net (Huang et al., 2024) | 0.0250 | 7.770 | 29.78 | 0.896 | - | - | - | - | Published (Full) |
| DiffCR (Zou et al., 2024) | 0.0190 | 5.821 | 31.77 | 0.902 | - | - | - | - | Published (Full) |
| EMRDM (Liu et al., 2025) | 0.0180 | 5.267 | 32.14 | 0.924 | - | - | - | - | Published (Full) |
| ECRformer-Light (Zhang et al., 2026) | 0.0180 | 5.026 | 32.75 | 0.920 | - | - | - | - | Published (Full) |
| ECRformer (Zhang et al., 2026) | 0.0160 | 4.693 | 33.37 | 0.932 | - | - | - | - | Published (Full) |
| Baseline (Same Split): DSen2-CR | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 1.35 | 6.21 | 31.0 | P5000 (ROIs1158_spring, 500 test patches) |
| Baseline (Same Split): SAR-Opt-cGAN | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 4.53 | 8.38 | 59.5 | P5000 (ROIs1158_spring, 500 test patches) |
| Ours: Proposed Hybrid Swin-cGAN + Uncertainty | 0.0243 | 7.344 | 28.78 | 0.847 | 0.0973 | 4.89 | 5.42 | 72.4 | P5000 (ROIs1158_spring, 500 test patches) |
| Ours v2: Improved Hybrid Swin-SE + Uncertainty (No-GAN) | 0.0222 | 6.974 | 30.08 | 0.873 | 0.1118 | 4.90 | 13.46 | 2004.2 | P5000 (ROIs1158_spring, 500 test patches) |
| Ours v3: Hybrid Swin-SE + Uncertainty (NDVI Fine-Tuned) | 0.0228 | 7.145 | 30.01 | 0.873 | 0.1161 | 4.90 | 13.46 | 20.6 | P5000 (ROIs1158_spring, 500 test patches) |
