# Architecture Rationale, Diagrams & Part-by-Part Deep Dive

The [temporal architecture](architecture.md#multi-temporal-reconstruction) extends the input to two neighboring dates and uses per-pixel visibility and date gaps in temporal attention. The pilot tests the effect of those extra observations with a matched single-date ablation.

Sections 1–5 record the V1–V3 design history. The [current architecture guide](architecture.md) documents V4/V5, the reconstruction-error head, and the exact loss weights.
**Project:** Multimodal SAR–Optical Cloud Removal for Sentinel-2 Satellite Imagery (`SEN12MS-CR`)  
**Benchmark Dataset:** SEN12MS-CR (`ROIs1158_spring` small-data validation on NVIDIA Quadro P5000, 12 GB VRAM cap)

---

## 1. Which Model Is Ours?

In [p5000_benchmark/models.py](../p5000_benchmark/models.py), we implement **three progressive models** (plus three published baselines `SAR-Opt-cGAN`, `SpA-GAN`, and `DSen2-CR` for same-split comparison):

1. **`OpticalUNet` (Phase 2 Baseline — Optical-Only):** `13`-band cloudy Sentinel-2 → `13`-band clear Sentinel-2. Demonstrates the failure mode when thick clouds completely block ground reflectance.
2. **`SAROptUNet` (Phase 3 Multimodal Baseline — Dual-Stream CNN):** Adds `2`-band Sentinel-1 SAR (VV, VH) via gated cross-modal fusion. Quantifies the structural gain from cloud-penetrating radar.
3. **`ProposedSwinCGAN` (Our Flagship Proposed Model — Phase 3/4 Hybrid):** Combines **Dual-Stream SAR-Optical Encoders**, **Cross-Modal Attention Fusion**, a **Multi-Head Transformer Bottleneck**, **Residual Optical Skip**, **PatchGAN Adversarial Training**, and an **Aleatoric Uncertainty Head**.

---

## 2. Architecture Diagram (`ProposedSwinCGAN`)

![ProposedSwinCGAN Architecture Diagram](proposed_swin_cgan_architecture.jpg)

```mermaid
flowchart TB
    subgraph Inputs["Multimodal Inputs (256 x 256)"]
        S2C["Cloudy Optical S2<br/>(B, 13, 256, 256)"]
        S1["Sentinel-1 SAR VV/VH<br/>(B, 2, 256, 256)"]
    end

    subgraph Encoders["Dual-Stream Feature Encoders (GroupNorm + SiLU)"]
        O1["Opt Enc 1<br/>(B, 48, 256, 256)"]
        O2["Opt Enc 2<br/>(B, 96, 128, 128)"]
        O3["Opt Enc 3<br/>(B, 192, 64, 64)"]

        R1["SAR Enc 1<br/>(B, 48, 256, 256)"]
        R2["SAR Enc 2<br/>(B, 96, 128, 128)"]
        R3["SAR Enc 3<br/>(B, 192, 64, 64)"]
    end

    subgraph Fusion["Spatially-Adaptive Cross-Modal Attention"]
        F1["Fuse 1: Gate g1<br/>(B, 48, 256, 256)"]
        F2["Fuse 2: Gate g2<br/>(B, 96, 128, 128)"]
        F3["Fuse 3: Gate g3<br/>(B, 192, 64, 64)"]
    end

    subgraph Bottleneck["Global Context Transformer Bottleneck (1/8 Scale)"]
        BIN["Bottleneck Conv<br/>(B, 192, 32, 32)"]
        TX["2x Multi-Head Self-Attention + MLP<br/>(1024 Tokens, 4 Heads)"]
    end

    subgraph Decoder["Multi-Scale U-Net Decoder"]
        D3["Dec 3 + Skip F3<br/>(B, 192, 64, 64)"]
        D2["Dec 2 + Skip F2<br/>(B, 96, 128, 128)"]
        D1["Dec 1 + Skip F1<br/>(B, 48, 256, 256)"]
    end

    subgraph Heads["Dual Output Heads & Adversarial Critic"]
        RES["Residual Head<br/>(B, 13, 256, 256)"]
        ADD["+ Residual Skip<br/>clamp(S2_cloudy + Res, 0, 1)"]
        OUT["Reconstructed Clear S2<br/>(B, 13, 256, 256)"]
        UNC["Uncertainty Head (Softplus)<br/>(B, 1, 256, 256)"]
        DISC["Conditional PatchGAN Discriminator<br/>Real vs Fake (S2_cloudy, S1, S2)"]
    end

    S2C --> O1 --> O2 --> O3
    S1 --> R1 --> R2 --> R3

    O1 --> F1
    R1 --> F1
    O2 --> F2
    R2 --> F2
    O3 --> F3
    R3 --> F3

    F3 --> BIN --> TX --> D3
    F3 --> D3
    D3 --> D2
    F2 --> D2
    D2 --> D1
    F1 --> D1

    D1 --> RES --> ADD
    S2C --> ADD --> OUT
    D1 --> UNC
    OUT --> DISC
    S2C --> DISC
    S1 --> DISC
```

---

## 3. Part-by-Part Deep Dive: What, How, and Why

### Part 1: Input Normalization & Dual-Stream Separation
- **What it does:** Sentinel-1 (`VV`, `VH`) backscatter in dB is clipped to `[-25, 0]` and scaled to `[0, 1]`. Sentinel-2 (`13` bands) is clipped to `[0, 10000]` and divided by `10000.0`. Instead of concatenating them at the input (`15` channels), `ProposedSwinCGAN` feeds them into **two separate encoder branches** (`opt1..3` and `sar1..3`).
- **Why:** Early GANs (`SAR-Opt-cGAN`, `McGAN`) concatenate SAR and optical pixels directly at layer 0. SAR has multiplicative **speckle noise**, whereas optical imagery has smooth **surface reflectance**. Separating the encoders lets each branch learn modality-specific features first before fusing them.

### Part 2: `ResConvBlock` with GroupNorm + SiLU
- **What it does:** Each encoder/decoder stage uses two `3×3` convolutions with **GroupNorm** (`8` groups), **SiLU** activations, and a residual skip connection.
- **Why:** On a **12 GB VRAM cap** with `256×256` 13-band patches, batch sizes are small (`batch_size = 8`). `BatchNorm` becomes noisy at small batch sizes, whereas `GroupNorm` is batch-size-independent and stabilizes GAN + Transformer training.

### Part 3: `CrossModalAttentionFusion` (Multi-Scale Spatial Gating)
- **What it does:** At scales `256×256`, `128×128`, and `64×64`, the fusion block computes a learned spatial attention gate $g \in [0, 1]^{C \times H \times W}$ from concatenated optical and SAR features:
  $$F_{\text{fused}} = F_{\text{opt}} + g \odot F_{\text{sar}} + 0.1 \cdot \text{Conv}_{1\times 1}([F_{\text{opt}}, F_{\text{sar}}])$$
- **Why:**
  - **Under clear sky:** Optical pixels are already exact; injecting SAR speckle would degrade PSNR/SAM. The gate learns $g \to 0$ in clear regions.
  - **Under thick clouds:** Optical features carry zero ground information. The gate opens ($g \to 1$) to pull terrain edges, roads, and crop boundaries from Sentinel-1 SAR.

### Part 4: `TransformerBottleneck` (Global Context at `1/8` Scale)
- **What it does:** Downsamples to `32×32` (`1024` spatial tokens, `192` channels) and applies 2 layers of **Multi-Head Self-Attention (`4` heads) + MLP** with `LayerNorm`.
- **Why:** Pure CNNs (`DSen2-CR`, `SAR-Opt-cGAN`) only see local `3×3` neighborhoods. When a thick cloud covers a large area (e.g., `100×100` pixels), self-attention lets clouded tokens attend directly to **clear-sky regions elsewhere in the patch** to match global illumination, seasonal tone, and color balance—while keeping attention memory small enough for 12 GB VRAM.

### Part 5: Residual Skip Output (`s2_cloudy + head_res`)
- **What it does:** The decoder predicts a **residual correction** $\Delta \hat{Y}$ added to `s2_cloudy` and clamped to `[0, 1]`.
- **Why:** Predicting the residual means the network only needs to synthesize *missing* cloud-covered pixels rather than reconstructing the entire 13-band image from scratch. This prevents color drift in clear areas and converges much faster on small datasets (`ROIs1158_spring`).

### Part 6: Aleatoric Uncertainty Head (`head_unc`)
- **What it does:** A lightweight `Softplus` branch off the final decoder feature map outputs a `(B, 1, 256, 256)` **Region-Wise Uncertainty Map**, trained to match the per-pixel reconstruction error $|\hat{Y} - Y|$.
- **Why:** Provides operational confidence for EO analysis. When an EO operator inspects a reconstructed Sentinel-2 scene, high-uncertainty regions immediately flag where thick clouds + weak SAR contrast may require manual verification.

### Part 7: `PatchDiscriminator` & Composite Domain Loss
- **What it does:** Combines a conditional PatchGAN discriminator $D(S2_{\text{cloudy}}, S1, S2)$ with a multi-objective generator loss:
  $$\mathcal{L}_G = \mathcal{L}_{\text{L1}} + 0.01 \cdot \mathcal{L}_{\text{SAM}} + 0.2 \cdot \mathcal{L}_{\text{NDVI}} + 0.05 \cdot \mathcal{L}_{\text{Unc}} + 0.01 \cdot \mathcal{L}_{\text{Adv}}$$
- **Why each term matters:**
  - $\mathcal{L}_{\text{L1}}$: Accurate pixel-level reflectance (drives **MAE** & **PSNR**).
  - $\mathcal{L}_{\text{SAM}}$: Minimizes spectral angle distortion across all 13 bands (drives **SAM**).
  - $\mathcal{L}_{\text{NDVI}}$: Explicitly preserves `(NIR - Red)/(NIR + Red)` for agriculture/forestry (**NDVI Error < 0.05**).
  - $\mathcal{L}_{\text{Adv}}$: Eliminates blurry L1 averaging under thick clouds, recovering crisp field and urban edges.

---

## 4. Architectural Comparison Across Our Benchmark Suite

| Model in `models.py` | SAR Input? | Fusion Type | Global Attention? | GAN Loss? | Uncertainty Map? | Role in Benchmark |
|---|---|---|---|---|---|---|
| `OpticalUNet` | No | None | No | No | No | Phase 2 Optical-only baseline |
| `SAROptUNet` | Yes | Cross-Modal Gate | No | No | No | Phase 3 Multimodal CNN ablation |
| `SAROptCGAN` | Yes | Early Concat | No | Yes | No | Published baseline (Grohnfeldt 2018) |
| `SpAGAN` | Yes | Early Concat + Spatial Attn | No | Yes | No | Published baseline (Pan 2020) |
| `DSen2CR` | Yes | Early Concat + 8 ResBlocks | No | No | No | Published baseline (Meraner 2020) |
| `ProposedSwinCGAN` (v1) | Yes | Multi-Scale Cross-Modal Gate | Yes (Transformer) | Yes (PatchGAN) | Yes (Per-pixel) | Ablation v1 (GAN crash at E03) |
| **`ProposedSwinCGANV2` (v2 / v3)** | **Yes** | **Multi-Scale Cross-Modal Gate + SE Decoder** | **Yes (Scaled Pos, 0-Drop)** | **No (Stable FP32)** | **Yes (Per-pixel)** | **Flagship Improved Model (5/5 win vs DSen2-CR)** |
| `CloudGatedV4` (`cloud_gated_v4`) | Yes | Optical Change Gate + Local SAR Detail Gate + SE | Yes (Scaled Pos, 0-Drop) | No (Stable FP32) | Yes (Error Head) | Experimental v4 (change-gated fusion) |
| `CloudGatedV5` (`cloud_gated_v5`) | Yes | Same as v4 | Yes (2×2 Pooled K/V) | No (Stable FP32) | Yes (Error Head) | Experimental v5 (reduced attention context) |

---

## 5. `ProposedSwinCGANV2` Upgrades & Ablation Evidence (v1 → v2 → v3)

Empirical analysis of the 20-scene Phase 1 run (`outputs_phase1_20s/*_history.csv`) exposed three bottlenecks in `v1`:
1. **PatchGAN Instability at Epoch 3:** Turning on `PatchDiscriminator` at Epoch 3 caused an immediate **`-2.74 dB` Val PSNR crash** on `v1` (`27.93 → 25.19 dB`, NDVI Err spiked to `0.1818`) and a **`-1.01 dB` drop** on `SAR-Opt-cGAN` (`29.81 → 28.80 dB`).
2. **Bottleneck Variance & Unscaled Positional Embeddings:** `Dropout(0.1)` / `Dropout2d(0.1)` degraded deterministic pixel regression, and unscaled sinusoidal positional embeddings overwhelmed early-epoch tokens.
3. **Hard Clamp & AMP Numerical Stability:** Hard `torch.clamp` killed gradients on bright cloud pixels; computing `sqrt(diff² + 1e-6)` and `torch.acos(cos_sim)` inside FP16 `autocast` caused gradient overflow/NaN on clear (identity) pixels where `pred == target`.

### Key Architectural & Training Upgrades in `ProposedSwinCGANV2` (`4.90M` params)
- **No Adversarial Loss:** Removes `PatchDiscriminator` for smooth, deterministic restoration convergence (and faster epochs).
- **`SEBlock` Channel Attention in Decoder (`dec3`, `dec2`, `dec1`):** Sharpens spectral/spatial edges, lifting SSIM (`0.847 → 0.873`) and lowering SAM (`7.344° → 6.974°`).
- **Learnable Positional Scale (`pos_scale = 0.1`) & Zero Dropout:** Stabilizes `TransformerBottleneck` training on small/medium satellite splits.
- **Straight-Through `[0, 1]` Clamp:** `raw = s2_cloudy + head_res(d1); pred = raw + (clamp(raw, 0, 1) - raw).detach()` keeps outputs strictly valid while letting gradients flow on saturated cloud pixels.
- **FP32 Numerically Stable Composite Loss:** Computed strictly under `autocast(enabled=False)`:
  $$\mathcal{L}_{v2} = \text{Charbonnier}(\hat{Y}, Y) + 2.0\,(1 - \cos(\hat{Y}, Y)) + w_{\text{NDVI}}\,\mathcal{L}_{\text{NDVI}} + 0.25\,(1 - \text{SSIM}) + 0.02\,\mathcal{L}_{\text{Unc}}$$
  where smooth cosine-angle loss replaces `acos` SAM (bounded gradients everywhere under `GradScaler`). `v2` uses $w_{\text{NDVI}} = 0.15$; `v3` fine-tunes from `v2_best.pt` for 8 epochs at `lr=8e-5` with $w_{\text{NDVI}} = 0.30$.
- **Schedule:** 1-epoch linear warmup → Cosine Annealing LR (`15` epochs for `v2`).

### Verified Improvement on Exact Same 20-Scene Test Split (`500` patches)
- **PSNR:** `28.78 → 30.08 dB` (**`+1.30 dB`** vs v1; **`+1.00 dB`** vs `DSen2-CR`)
- **MAE:** `0.0243 → 0.0222` (**`-8.6%`** vs v1; **`-12.9%`** vs `DSen2-CR`)
- **SAM:** `7.344° → 6.974°` (**`-0.370°`** vs v1; **`-0.189°`** vs `DSen2-CR`)
- **SSIM:** `0.847 → 0.873` (**`+0.026`** vs v1; **`+0.006`** vs `DSen2-CR`)
- **NDVI Err:** `0.1118` (**`-6.7%`** vs `DSen2-CR` `0.1198`; `v3` fine-tune reached `0.1161` on Test and `33.32 dB` on Val).
- **Peak Validation:** **`32.85 dB` PSNR / `0.910` SSIM / `0.0201` MAE** at Epoch 14 (`v3` reached `33.32 dB` / `0.913` SSIM).

---

## 6. Experimental `CloudGatedV4` and `CloudGatedV5` Variants

Implemented in [p5000_benchmark/models.py](../p5000_benchmark/models.py) as subclasses of `ProposedSwinCGANV2` (`4.90M` params) for controlled evaluation on balanced 41-scene splits:

- **`CloudGatedV4` (`cloud_gated_v4`):**
  - **Local SAR Detail Gate (`detail_gate`):** Separates SAR into a `3×3` local mean and high-frequency detail (`s1 - local`), learning a `[0, 1]` retention gate to suppress speckle while keeping structural edges.
  - **Optical Change / Correction-Strength Gate (`change_logits`):** Predicts a per-pixel correction strength `strength = 0.1 + 0.9 * sigmoid(logits)` from optical features and raw cloudy input. This gates SAR features inside `fuse1..3` (downsampled across scales) and scales the final residual update (`s2_cloudy + strength * head_res(features)`). A minimum floor of `0.1` keeps a correction path open for missed clouds and dark shadows.
  - **Training Target Interpretation:** Supervised against the mean absolute difference across 13 bands divided by `0.15` and clipped to `[0, 1]`. Because this proxy also responds to shadows, seasonal changes, and misregistration, interpret it as **correction strength** rather than a strict cloud mask.
- **`CloudGatedV5` (`cloud_gated_v5`):**
  - Inherits all `CloudGatedV4` gating and sets `pool_context = True` on both bottleneck attention blocks (`tx1`, `tx2`). Each block preserves all `1,024` query positions while `2×2` average-pooling keys and values (`256` keys per `256×256` patch) to reduce attention cost and peak VRAM.

> **Completed Balanced 41-Scene GPU Results:** On the exact same `split_manifest.json` (`1,500` test patches across `6` held-out scenes, `20` ep, `--augment`, `--edge-weight 0.15`), **`CloudGatedV4`** reached **`28.18 dB` PSNR** (`0.846` SSIM, `9.504°` SAM, `11.44 GB` VRAM, `21.6 ms`) and **`CloudGatedV5`** reached **`28.95 dB` PSNR** (`0.868` SSIM, `8.132°` SAM, `0.0285` MAE, `0.1201` NDVI Err, `11.45 GB` VRAM, `21.2 ms`), beating matched `ProposedSwinCGANV2` (`27.33 dB`) by **`+1.62 dB`** and isolating **`+0.77 dB`** from `2×2` pooled attention. See [experiments.md](experiments.md) and [CLOUD_REMOVAL_PAPER.md](CLOUD_REMOVAL_PAPER.md).

---

## 7. Multi-Temporal Evolution (`TemporalCloudNetV1` → `V2` → `V4` → `expanded_v3`)

While `CloudGatedV5` solves single-date reconstruction, thick persistent clouds on a single date still force SAR-only hallucination of fine colors. **Track 2** (`TemporalCloudNetV4` in [p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py)) adds two neighboring Sentinel-2 L2A dates (`±45` days) alongside target-date Sentinel-1 VV/VH:

1. **Why `V1` → `V2` → `V4`:**
   - `V1` used a shallow full-res network without multi-scale U-Net context (`25.60 dB` pilot).
   - `V2` added a U-Net + raw optical shortcut (`ctx_prior`), reaching `29.85 dB` Val **but** dropping to `25.91 dB` Test because raw `ctx_prior` copied undetected `SCL` cloud fringes and seasonal crop changes.
   - `V4` (`959,358` params at `width=48`, `1.306 GB` VRAM) **removed `ctx_prior`**, added **target-conditioned Q–K temporal attention** (`(q_proj * k_proj).sum * w^-0.5 - 2*|delta|` + masked softmax), eroded context masks (`--context-erode 2`), added `0.2 * skip_res(x)` for `10 m` edge sharpness, and applied multiscale interior edge loss (`--edge-weight 0.2`).
2. **Why `--context-dropout 0.5` + Monsoon Scaling (`v4_w48_expanded_v3`):**
   - Standard test patches had `99.86%` clear context coverage (`ctx_coverage = 0.9986`), so `v4_w48` collapsed to `24.28 dB` when both contexts were clouded (`both_hidden` monsoon test).
   - Enabling `apply_context_cloud_dropout` (`p=0.5`, `45–95%` random cloud blobs or `15%` full context drop) forced `SAR` + spatial fallback (`+0.28 dB` matched at `340` patches). Scaling to **`1,027` patches across `14` contributing Indian AOIs (`50` epochs)** raised standard test `cloud_PSNR` to **`29.32 dB`** (`5.52°` SAM, `0.8678` interior SSIM) and persistent `both_hidden` (`n=109`) to **`26.57 dB`** (**`+2.29 dB`** over `v4_w48`, **`+1.87 dB`** over single-date `v4_no_temporal`). See [architecture.md#9-track-2-multi-temporal-architecture-temporalcloudnetv4-final-v4_w48_expanded_v3](architecture.md#9-track-2-multi-temporal-architecture-temporalcloudnetv4-final-v4_w48_expanded_v3).
