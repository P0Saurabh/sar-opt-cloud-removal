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
| Ours v2: Improved Hybrid Swin-SE + Uncertainty (No-GAN) | 0.0351 | 10.384 | 27.16 | 0.824 | 0.1239 | 4.90 | 13.46 | 20.7 | P5000 (ROIs1158_spring, 1500 test patches) |
