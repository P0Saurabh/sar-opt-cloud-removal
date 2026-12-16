# Literature Synthesis & Benchmark Gap Analysis (SEN12MS-CR)

[SEN12MS-CR-TS](https://patricktum.github.io/cloud_removal/sen12mscrts/) provides a published multimodal time-series reference. The [custom temporal pilot](../p5000_benchmark/temporal/README.md) collects its own geographically held-out observations. Compare its temporal and single-date models on the matched pilot test set.

Treat the numerical matrix below as a legacy bibliography aid. Verify each row against its primary paper or the dataset authors’ benchmark page before citation. Published rows and the local spring experiments use different evaluation settings. See the [dataset authors’ benchmark page](https://patricktum.github.io/cloud_removal/sen12mscr/) and [local evidence ledger](../docs/experiments.md).

This document synthesizes the 13 benchmarked cloud-removal methods on **SEN12MS-CR** (Ebel et al., 2020) and identifies the key technical gaps addressed by our multimodal cloud-removal framework.

---

## 1. Evolution of Deep Learning Cloud Removal

### Era 1: Early Conditional GANs (2017–2020)
- **Methods:** `McGAN` (2017), `SAR-Opt-cGAN` (2018), `SAR2OPT` (2018), `SpA GAN` (2020), `Simulation-Fusion GAN` (2020)
- **SEN12MS-CR Range:** PSNR `24.73–25.87 dB` | SSIM `0.701–0.793` | SAM `14.788–18.085°` | MAE `0.042–0.048`
- **Mechanism:** Single-stream encoder-decoder or U-Net generators with adversarial PatchGAN/cGAN losses, mostly concatenating SAR and optical channels at the input layer.
- **Limitations:**
  1. **Severe spectral distortion (SAM ~15–18°):** Early pixel-level concatenation mixes SAR speckle noise with optical reflectance, corrupting vegetation/water spectral signatures.
  2. **Unstable training & hallucinations:** Adversarial loss without strong spectral/structural constraints invents unrealistic textures under thick clouds.

### Era 2: Deep Residual & Global-Local Fusion (2020–2023)
- **Methods:** `DSen2-CR` (2020), `GLF-CR` (2022), `UnCRtainTS` (2023)
- **SEN12MS-CR Range:** PSNR `27.76–28.90 dB` | SSIM `0.874–0.885` | SAM `8.320–9.472°` | MAE `0.027–0.031`
- **Mechanism:**
  - `DSen2-CR`: Deep residual network (16 ResBlocks) with long skip connection from cloudy optical input + cloud-adaptive loss.
  - `GLF-CR`: Separates **Global Fusion** (transformer/window context across clear regions) from **Local Fusion** (SAR-guided texture transfer with dynamic filtering).
  - `UnCRtainTS`: Introduces **aleatoric uncertainty quantification** (predicting per-pixel variance alongside reflectance) and multi-temporal attention.
- **Key Lesson:** Long residual skips preserve cloudless pixels, and decoupling global context from local SAR fusion drops SAM by nearly half (~15° → ~8.3°).

### Era 3: Cloud-Aware Attention, Diffusion & Efficient Transformers (2024–2026)
- **Methods:** `ACA-Net` (2024/2025), `DiffCR` (2024), `EMRDM` (2025), `ECRformer` (2026)
- **SEN12MS-CR Range:** PSNR `29.78–33.37 dB` | SSIM `0.896–0.932` | SAM `4.693–7.770°` | MAE `0.016–0.025`
- **Mechanism:**
  - `ACA-Net`: Frequency-domain & cloud-occlusion-ratio adaptive reconstruction.
  - `DiffCR` / `EMRDM`: Conditional denoising diffusion / mean-reverting SDEs for sharp multi-scale texture synthesis.
  - `ECRformer`: Cross-Covariance Attention (XCA) + Multi-Dilation Window Attention + Semantic-Decoupled Feature Learning (structure in encoder, texture in decoder).
- **Limitations for Practical Edge Deployment:**
  - Diffusion models (`DiffCR`, `EMRDM`) require multi-step iterative sampling at inference time and heavy VRAM during training.
  - Most SOTA models (`ECRformer`, `DiffCR`, `ACA-Net`) do **not** output pixel-wise uncertainty maps for EO operator verification.

---

## 2. Full Benchmark Comparison Matrix

| Method | Paradigm | SAR Used? | Uncertainty Map? | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---|---|---:|---:|---:|---:|
| McGAN (2017) | cGAN | Optional | No | 0.048 | 15.676 | 25.14 | 0.744 |
| SAR-Opt-cGAN (2018) | cGAN (early concat) | Yes | No | 0.043 | 15.494 | 25.59 | 0.764 |
| SAR2OPT (2018) | cGAN (SAR→Opt) | Yes | No | 0.042 | 14.788 | 25.87 | 0.793 |
| SpA GAN (2020) | Spatial-Attention GAN | No (orig) | No | 0.045 | 18.085 | 24.78 | 0.754 |
| Sim-Fusion GAN (2020) | Fusion GAN | Yes | No | 0.045 | 16.633 | 24.73 | 0.701 |
| DSen2-CR (2020) | Deep ResNet | Yes | No | 0.031 | 9.472 | 27.76 | 0.874 |
| GLF-CR (2022) | Global-Local Transformer | Yes | No | 0.028 | 8.981 | 28.64 | 0.885 |
| UnCRtainTS L2 (2023) | Attention + Uncertainty | Yes | **Yes** | 0.027 | 8.320 | 28.90 | 0.880 |
| ACA-Net (2024) | Cloud-Aware Freq Net | Yes | No | 0.025 | 7.770 | 29.78 | 0.896 |
| DiffCR (2024) | Conditional Diffusion | Yes | No | 0.019 | 5.821 | 31.77 | 0.902 |
| EMRDM (2025) | Mean-Reverting Diffusion | Yes | No | 0.018 | 5.267 | 32.14 | 0.924 |
| ECRformer-Light (2026) | Efficient Transformer | Yes | No | 0.018 | 5.026 | 32.75 | 0.920 |
| ECRformer (2026) | Efficient Transformer | Yes | No | 0.016 | 4.693 | 33.37 | 0.932 |

---

## 3. Research Gaps Addressed by Our Framework

1. **Gap 1 — Spectral Integrity vs. Sharpness Trade-off:** Early GANs sharpen textures at the cost of high SAM (~15°). Our `ProposedSwinCGAN` pairs a PatchGAN discriminator with explicit **L1 + SAM + NDVI** supervision to preserve agricultural/forest indices.
2. **Gap 2 — Operator Trust & Uncertainty:** EO operators cannot blindly trust hallucinated pixels under 100% cloud cover. Borrowing from `UnCRtainTS`, our model predicts a **Region-Wise Aleatoric Uncertainty Map** in a single forward pass.
3. **Gap 3 — Compute Efficiency on 12 GB VRAM:** Diffusion models are slow at inference and heavy to train. Our single-pass Dual-Stream Cross-Modal Attention + Transformer Bottleneck runs comfortably under **12 GB VRAM** with mixed precision (`AMP`).
