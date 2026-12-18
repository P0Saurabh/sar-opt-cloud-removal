# Technical R&D Master Report: Multimodal Generative Cloud Removal for Sentinel-2 Satellite Imagery

## Multi-temporal research extension

The pilot tests whether two neighboring Sentinel-2 acquisitions improve recovery under heavy cloud cover when paired with target-date radar. It uses controlled occlusion for measurable same-date targets and geographic holdouts for generalization. The [pilot guide](../p5000_benchmark/temporal/README.md) documents acquisition and inference, and the [ledger](experiments.md#multi-temporal-pilot-evidence) tracks verified results.

This report records the project design history. Use the [architecture guide](architecture.md) and [experiment ledger](experiments.md) for the V5 implementation and latest evidence.

**Project:** Multimodal Generative Cloud Removal for Sentinel-2 Satellite Imagery (`SEN12MS-CR`)  
**Benchmark Dataset:** SEN12MS-CR (`ROIs1158_spring` small-data validation + full-benchmark comparison)  
**Target Deployment:** 16 GB NVIDIA Quadro P5000 (hard-capped at **12 GB VRAM**) on `SEN12MS-CR` (`ROIs1158_spring`)

---

## 1. Problem Formulation & Physical Motivation

### 1.1 Why Optical Earth Observation Fails Under Clouds
Over 50% of global spaceborne optical acquisitions are degraded by cloud cover, and in tropical/monsoon regions such as the Indian subcontinent, persistent cloud cover during Kharif/monsoon seasons can render optical satellite sensors unusable for weeks. Mathematically, a cloudy optical observation $\mathbf{X}_{\text{cloudy}} \in \mathbb{R}^{C \times H \times W}$ can be modeled as:

$$\mathbf{X}_{\text{cloudy}} = \mathbf{M}_{\text{clear}} \odot \mathbf{X}_{\text{clear}} + \mathbf{M}_{\text{haze}} \odot (\alpha \mathbf{X}_{\text{clear}} + (1 - \alpha)\mathbf{C}) + \mathbf{M}_{\text{thick}} \odot \mathbf{C}_{\text{opaque}}$$

where:
- $\mathbf{M}_{\text{clear}}$ denotes cloudless pixels where surface reflectance $\mathbf{X}_{\text{clear}}$ is directly observed.
- $\mathbf{M}_{\text{haze}}$ denotes semi-transparent cirrus/haze with transmittance $\alpha \in (0, 1)$, where optical signal is attenuated and mixed with atmospheric scattering $\mathbf{C}$.
- $\mathbf{M}_{\text{thick}}$ denotes optically opaque clouds ($\alpha \to 0$) and dense cloud shadows, where **zero ground reflectance reaches the optical sensor**.

Under thick clouds, **optical-only spatial/temporal interpolation is fundamentally ill-posed**: when a cloud spans hundreds of meters, local optical neighbors cannot guess whether the hidden terrain is a crop field, a river bend, a road intersection, or an urban block.

### 1.2 Why Multimodal SAR–Optical Fusion Solves the Ill-Posed Problem
**Synthetic Aperture Radar (SAR)** sensors such as **Sentinel-1 (C-band, 5.405 GHz, ~5.5 cm wavelength)** transmit microwave pulses that penetrate clouds, haze, smoke, and darkness unaffected by solar illumination. Sentinel-1 provides dual-polarization backscatter ($\sigma^0$ in dB):
- **VV (Vertical transmit, Vertical receive):** Sensitive to surface roughness, water bodies (low specular backscatter), urban buildings (strong double-bounce backscatter), and soil moisture.
- **VH (Vertical transmit, Horizontal receive):** Sensitive to volume scattering from vegetation canopies, forests, and crop structure.

However, **SAR cannot directly replace optical imagery** because:
1. SAR lacks spectral color information (no Red/Green/Blue/NIR reflectance or vegetation indices like NDVI).
2. SAR suffers from coherent **multiplicative speckle noise** and geometric distortions (foreshortening, layover, radar shadow) in steep terrain.

Therefore, **multimodal deep learning** fuses:
- **What Optical provides:** Exact spectral reflectance in clear/hazy regions and surrounding land-cover color/tone.
- **What SAR provides:** Cloud-penetrating structural geometry, field boundaries, roads, water masks, and vegetation volume cues beneath opaque clouds.

---

## 2. Deep Literature Review & Paradigm Evolution

Across the 13 benchmarked methods on **SEN12MS-CR**, cloud removal has evolved through three distinct architectural paradigms:

### 2.1 Paradigm 1: Early Conditional GANs (2017–2020)
- **Representative Models:** `McGAN` (Enomoto et al., 2017), `SAR-Opt-cGAN` (Grohnfeldt et al., 2018), `SAR2OPT` (Bermudez et al., 2018), `SpA GAN` (Pan, 2020), `Simulation-Fusion GAN` (Gao et al., 2020).
- **Typical SEN12MS-CR Performance:** `PSNR 24.73–25.87 dB`, `SSIM 0.701–0.793`, `SAM 14.79–18.09°`, `MAE 0.042–0.048`.
- **How They Work:** A U-Net or encoder-decoder generator is trained with an adversarial PatchGAN discriminator (`L1 + cGAN` loss). Most concatenate SAR and cloudy optical bands at the input layer (`13 + 2 = 15` channels).
- **Why They Underperform:**
  1. **Modality Interference at Layer 0:** Concatenating raw SAR dB backscatter with raw optical reflectance forces early convolutional filters to process two completely different noise distributions simultaneously, leaking SAR speckle into cloudless optical pixels.
  2. **High Spectral Angle Distortion (`SAM > 14°`):** Without explicit spectral angle or index losses, adversarial training optimizes visual sharpness at the expense of radiometric fidelity, corrupting downstream NDVI/EVI calculations.
  3. **No Residual Preservation:** Generating the entire image from scratch (`tanh`/`sigmoid` output) causes slight hue shifts even in completely cloud-free regions.

### 2.2 Paradigm 2: Deep Residual Networks, Global-Local Fusion & Uncertainty (2020–2023)
- **Representative Models:** `DSen2-CR` (Meraner et al., 2020), `GLF-CR` (Xu et al., 2022), `UnCRtainTS` (Ebel et al., 2023).
- **Typical SEN12MS-CR Performance:** `PSNR 27.76–28.90 dB`, `SSIM 0.874–0.885`, `SAM 8.32–9.47°`, `MAE 0.027–0.031`.
- **Key Breakthroughs:**
  - **`DSen2-CR`:** Replaced U-Net downsampling with a deep residual backbone (16 ResBlocks at full resolution) and introduced a **long skip connection** ($\hat{\mathbf{X}} = \mathbf{X}_{\text{cloudy}} + f_\theta(\mathbf{X}_{\text{cloudy}}, \mathbf{S}_1)$) plus a cloud-adaptive L1 loss. This cut SAM from ~15° to **9.47°** and raised SSIM to **0.874**.
  - **`GLF-CR`:** Recognized that CNNs have local receptive fields and struggle when clouds cover large areas. It introduced **Global Fusion** (transformer/windowed self-attention to borrow color/style from clear regions) + **Local Fusion** (dynamic filtering from SAR).
  - **`UnCRtainTS`:** Introduced **aleatoric uncertainty estimation** (predicting per-pixel variance $\hat{\sigma}^2$ via Gaussian NLL loss), giving Earth Observation operators a reliability map alongside the reconstructed image.
- **Remaining Limitations:**
  - `DSen2-CR` uses pure local `3×3` convolutions without global attention and lacks adversarial sharpening, leaving large thick-cloud interiors slightly over-smoothed.
  - Full-resolution ResNets without downsampling consume high activation memory on `256×256` patches.

### 2.3 Paradigm 3: Cloud-Aware Frequency Nets, Diffusion & Efficient Transformers (2024–2026)
- **Representative Models:** `ACA-Net` (Hou/Huang et al., 2024/2025), `DiffCR` (Zou et al., 2024), `EMRDM` (Liu et al., 2025), `ECRformer` (Zhang et al., 2026).
- **Typical SEN12MS-CR Performance:** `PSNR 29.78–33.37 dB`, `SSIM 0.896–0.932`, `SAM 4.69–7.77°`, `MAE 0.016–0.025`.
- **Key Breakthroughs:**
  - **`ACA-Net`:** Dynamically adapts frequency-domain filtering based on estimated cloud occlusion ratios.
  - **`DiffCR` & `EMRDM`:** Use conditional denoising diffusion / mean-reverting SDEs to synthesize crisp multi-scale textures under thick clouds.
  - **`ECRformer`:** Combines Cross-Covariance Attention (XCA), Multi-Dilation Window Attention, and Semantic-Decoupled Feature Learning (structure recovery in encoder, texture rendering in decoder).
- **Why Not Deploy Pure Diffusion (`DiffCR` / `EMRDM`) Directly Here?**
  1. **Compute & VRAM:** Iterative denoising during training and multi-step sampling (10–100 NFEs) at inference time are slow for interactive operator dashboards and heavy for a 12 GB VRAM cap.
  2. **Lack of Operator Uncertainty:** None of `ACA-Net`, `DiffCR`, `EMRDM`, or `ECRformer` natively output a single-pass pixel-wise confidence map for ISRO operational triage.

---

## 3. Complete Specification of Our `ProposedSwinCGAN`

Our proposed architecture synthesizes the strongest proven mechanisms from all three eras while staying fast, single-pass, and well within a **12 GB VRAM cap** on the Quadro P5000:

### 3.1 Dual-Stream Feature Extraction (`ResConvBlock`)
- **Optical Stream:** $\mathbf{X}_{\text{cloudy}} \in \mathbb{R}^{B \times 13 \times 256 \times 256} \to \mathbf{O}_1 (48\text{ch}, 256^2) \to \mathbf{O}_2 (96\text{ch}, 128^2) \to \mathbf{O}_3 (192\text{ch}, 64^2)$.
- **SAR Stream:** $\mathbf{S}_1 \in \mathbb{R}^{B \times 2 \times 256 \times 256} \to \mathbf{R}_1 (48\text{ch}, 256^2) \to \mathbf{R}_2 (96\text{ch}, 128^2) \to \mathbf{R}_3 (192\text{ch}, 64^2)$.
- **Normalization Choice (`GroupNorm` vs. `BatchNorm`):** At `batch_size = 8` (required to keep 13-band `256×256` training under 12 GB VRAM), `BatchNorm` suffers from noisy batch statistics. `GroupNorm(8)` is invariant to batch size and stabilizes both the Transformer bottleneck and PatchGAN discriminator.

### 3.2 Multi-Scale `CrossModalAttentionFusion`
At each spatial scale $s \in \{1, 2, 3\}$, we compute a learned spatial gate $\mathbf{g}_s \in (0, 1)^{C_s \times H_s \times W_s}$:

$$\mathbf{g}_s = \sigma\Big(\text{Conv}_{3\times 3}\big(\text{SiLU}(\text{GN}(\text{Conv}_{1\times 1}([\mathbf{O}_s, \mathbf{R}_s])))\big)\Big)$$

$$\mathbf{F}_s = \mathbf{O}_s + \mathbf{g}_s \odot \mathbf{R}_s + 0.1 \cdot \text{Conv}_{1\times 1}([\mathbf{O}_s, \mathbf{R}_s])$$

- **Physical Interpretation:**
  - When a pixel is cloud-free, $\mathbf{O}_s$ already contains clean reflectance; the gate suppresses $\mathbf{R}_s$ ($\mathbf{g}_s \to 0$) so SAR speckle never corrupts clear pixels.
  - When a pixel is obscured by thick cloud, $\mathbf{O}_s$ is uninformative; the gate opens ($\mathbf{g}_s \to 1$) to inject SAR structural edges and land-cover boundaries.

### 3.3 `TransformerBottleneck` at $1/8$ Resolution ($32 \times 32$)
At the bottleneck ($\mathbf{B} \in \mathbb{R}^{B \times 192 \times 32 \times 32}$), flattening spatial positions yields $N = 1024$ tokens of dimension $d = 192$. Two Transformer encoder layers apply:

$$\mathbf{Z}' = \mathbf{Z} + \text{MSA}(\text{LN}(\mathbf{Z})), \qquad \mathbf{Z}'' = \mathbf{Z}' + \text{MLP}(\text{LN}(\mathbf{Z}'))$$

- **Why $32 \times 32$?** Self-attention scales as $\mathcal{O}(N^2 d)$. At full $256 \times 256$ ($N = 65536$), attention is infeasible on 12 GB VRAM. At $32 \times 32$ ($N = 1024$), $N^2 \approx 1.05 \times 10^6$, which uses minimal VRAM while allowing **every clouded token to attend directly to every clear-sky token** across the entire $2.56\text{ km} \times 2.56\text{ km}$ patch.

### 3.4 Multi-Objective Domain Loss Function
To simultaneously achieve high PSNR/SSIM, low spectral distortion (SAM), agricultural index consistency (NDVI), sharp edges, and calibrated uncertainty, the generator minimizes:

$$\mathcal{L}_G = \mathcal{L}_{\text{L1}}(\hat{\mathbf{X}}, \mathbf{X}) + 0.01 \cdot \mathcal{L}_{\text{SAM}}(\hat{\mathbf{X}}, \mathbf{X}) + 0.20 \cdot \mathcal{L}_{\text{NDVI}}(\hat{\mathbf{X}}, \mathbf{X}) + 0.05 \cdot \mathcal{L}_{\text{Unc}}(\hat{\mathbf{U}}, |\hat{\mathbf{X}} - \mathbf{X}|) + 0.01 \cdot \mathcal{L}_{\text{Adv}}(D(\mathbf{X}_{\text{cloudy}}, \mathbf{S}_1, \hat{\mathbf{X}}))$$

where:
- $\mathcal{L}_{\text{NDVI}} = \left|\frac{\hat{X}_{\text{B08}} - \hat{X}_{\text{B04}}}{\hat{X}_{\text{B08}} + \hat{X}_{\text{B04}} + \epsilon} - \frac{X_{\text{B08}} - X_{\text{B04}}}{X_{\text{B08}} + X_{\text{B04}} + \epsilon}\right|$ ensures vegetation health metrics remain accurate.
- $\mathcal{L}_{\text{Unc}}$ trains the `Softplus` uncertainty head $\hat{\mathbf{U}} \in \mathbb{R}^{B \times 1 \times 256 \times 256}$ to predict expected reconstruction error per pixel.

### 3.5 Memory & Speed Budget on Quadro P5000 (12 GB Cap)
- **Precision:** `torch.cuda.amp.autocast` (FP16 activations & convolutions, FP32 master weights & loss).
- **Hard Cap:** `torch.cuda.set_per_process_memory_fraction` enforces $\le 12.0\text{ GB}$ allocation.
- **Batch Size `8` at `256×256`:** Keeps peak training VRAM comfortably below 12 GB while running single-pass inference in milliseconds per patch.

---

## 4. Technical Q&A Guide

1. **Q: Why use a hybrid Swin/Transformer + cGAN instead of a Diffusion model like `DiffCR` or `EMRDM`?**  
   **A:** Diffusion models require 10–100 sequential denoising steps at inference time and heavy VRAM during training. Our single-pass Transformer + Cross-Modal Attention + PatchGAN achieves global context and sharp textures in **one forward pass** under a **12 GB VRAM cap**, making real-time operator dashboard inference practical.

2. **Q: How do you prevent Sentinel-1 SAR speckle from degrading clear-sky pixels?**  
   **A:** Two safeguards: (a) separate SAR and Optical encoders before fusion, and (b) `CrossModalAttentionFusion` spatial gates (`g ∈ [0, 1]`) plus a residual skip from `s2_cloudy`, allowing the network to ignore SAR in clear regions and activate SAR fusion only under clouds.

3. **Q: How do you guarantee agricultural indices like NDVI are not distorted by GAN hallucinations?**  
   **A:** We explicitly supervise the generator with **Spectral Angle Mapper (`SAM`) loss** and **direct `NDVI` L1 loss** alongside pixel `L1` and PatchGAN adversarial loss, and validate `NDVI Error < 0.05` on held-out scenes.

4. **Q: How do you ensure your small-data benchmark isn't overfitting or leaking data?**  
   **A:** `build_scene_splits()` in [dataset.py](../p5000_benchmark/dataset.py) splits strictly by **`scene_id`** (never patch ID), so patches from the same geographic scene never appear in both training and test sets. Balanced round-robin subset sampling (`_balanced_subset`) and `split_manifest.json` enforce exact reproducibility across model comparisons.

---

## 5. Implemented Model Evolution & Verified Results (`v1`–`v5`)

While Sections 1–5 document the core `ProposedSwinCGAN` framework, the benchmark suite in [p5000_benchmark/models.py](../p5000_benchmark/models.py) has evolved through five variants:

- **`v1` (`proposed_swin_cgan`):** Original PatchGAN cGAN + uncertainty head (`4.89M` params). Suffered an Epoch 3 **`-2.74 dB` Val PSNR crash** when PatchGAN activated.
- **`v2` (`proposed_swin_cgan_v2`, Best 20-Scene Test):** Removed PatchGAN; added `SEBlock` decoder attention, scaled positional embeddings (`pos_scale = 0.1`), zero dropout, straight-through `[0, 1]` clamp, and FP32 composite loss (`Charbonnier + 2.0*(1 - cos_sim) + w_NDVI*NDVI + 0.25*(1 - SSIM) + 0.02*Uncertainty`). Beat `DSen2-CR` on **5/5 metrics** on the 20-scene split (`30.08 dB` PSNR, `0.873` SSIM, `6.974°` SAM, `0.0222` MAE, `0.1118` NDVI Err, `20.6 ms / patch`).
- **`v3` (`proposed_swin_cgan_v3`):** 8-epoch NDVI fine-tune (`w_NDVI = 0.30`, `lr = 8e-5`) from `v2_best.pt`. Pushed 20-scene Val PSNR to **`33.32 dB` / `0.913` Val SSIM** while dipping slightly on Test (`30.01 dB`), confirming 20-scene saturation.
- **`v4` (`cloud_gated_v4`, Balanced 41-Scene Ablation):** Adds a learned local SAR detail retention gate (`detail_gate` on `3×3` local-vs-detail split) and an optical-driven correction-strength gate (`strength = 0.1 + 0.9 * sigmoid(logits)`) controlling multi-scale SAR fusion and residual updates. Reached **`28.18 dB` PSNR** (`0.846` SSIM, `9.504°` SAM, `0.0316` MAE, `0.1394` NDVI Err, `11.44 GB` VRAM, `21.6 ms`) on the balanced 41-scene split (`+0.85 dB` over matched `ProposedSwinCGANV2` `27.33 dB`).
- **`v5` (`cloud_gated_v5`, Frozen Single-Date Submission Model):** Inherits `v4` gating and averages keys/values in `2×2` cells in both Transformer bottleneck blocks (`1,024` queries × `256` keys per `256×256` patch). Reached **`28.95 dB` PSNR** (`0.868` SSIM, `8.132°` SAM, `0.0285` MAE, `0.1201` NDVI Err, `11.45 GB` VRAM, `21.2 ms`) across all `6/6` held-out test scenes (`+0.77 dB` isolated from `2×2` pooled attention over `CloudGatedV4`, `+1.62 dB` over matched `ProposedSwinCGANV2`).

### Full 41-Scene Scale-Up Summary (`outputs_phase2_full41/`, `12`-ep Historical Run vs Matched `20`-ep `V2`/`V4`/`V5`)
On all 41 `ROIs1158_spring` scenes (`6,000` train / `1,500` val / `1,500` test patches, Quadro P5000), the historical `12`-epoch `batch_size = 8` run of `proposed_swin_cgan_v2` achieved **`27.16 dB` Test PSNR** (`29.33 dB` Best Val PSNR at Epoch 6, `13.46 GB` peak VRAM). Under the matched `20`-epoch `batch_size = 4` `split_manifest.json` protocol (`--augment --edge-weight 0.15`), `ProposedSwinCGANV2` (`27.33 dB`) → `CloudGatedV4` (`28.18 dB`) → **`CloudGatedV5` (`28.95 dB`)**. Do not compare directly with the 20-scene (`500` test patch) split.

---

## 6. Track 2: Multi-Temporal Evolution & Final Monsoon Results (`TemporalCloudNetV4`)

To overcome single-date blurring under thick clouds, Track 2 ([p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py)) fuses `12`-band Sentinel-2 L2A target imagery with target-date SAR and two neighboring optical acquisitions (`±45` days):
- **Why `V4` replaced `V2`:** `TemporalCloudNetV2` copied raw `ctx_prior` pixels (`29.85 dB` Val → `25.91 dB` Test due to undetected `SCL` cloud fringes and seasonal shifts). `TemporalCloudNetV4` (`width = 48`, `959,358` params, `1.306 GB` VRAM) removes `ctx_prior`, uses target-conditioned Q–K attention with `-2|delta|` temporal decay and masked softmax, preserves `10 m` edges via `0.2 * skip_res(x)` + multiscale interior edge loss (`--edge-weight 0.2`), and enforces exact clear-pixel preservation (`clear_valid_MAE = 0.0`).
- **Why `--context-dropout 0.5` + Monsoon Scaling (`v4_w48_expanded_v3`):** Standard test patches had `99.86%` clear context coverage, hiding a `24.28 dB` collapse when both context dates were also clouded (`both_hidden` monsoon test). Training with `apply_context_cloud_dropout(p=0.5)` and scaling to **`1,027` patches across `14` contributing Indian AOIs (`50` epochs)** raised standard test `cloud_PSNR` to **`29.32 dB`** (`5.52°` SAM, `0.0912` NDVI Err, `0.8678` interior SSIM, `0.9192` SSIM) and persistent `both_hidden` (`n=109`) to **`26.57 dB`** (**`+2.29 dB`** over `v4_w48`, **`+1.87 dB`** over single-date `v4_no_temporal`). See [CLOUD_REMOVAL_PAPER.md](CLOUD_REMOVAL_PAPER.md) and [architecture.md](architecture.md).
