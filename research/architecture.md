# Architecture & Data Flow (`CloudGatedV5` & `TemporalCloudNetV4`)

## Overview (Two Final Model Tracks)

1. **Track 1 — Single-Date Submission (`CloudGatedV5`, `13`-band `SEN12MS-CR`):** Implemented in [p5000_benchmark/models.py](../p5000_benchmark/models.py), [p5000_benchmark/dataset.py](../p5000_benchmark/dataset.py), [p5000_benchmark/run_benchmark.py](../p5000_benchmark/run_benchmark.py), and [p5000_benchmark/live_satellite_inference.py](../p5000_benchmark/live_satellite_inference.py) (Sections 1–8).
2. **Track 2 — Multi-Temporal Research (`TemporalCloudNetV4`, `12`-band Sentinel-2 L2A + `2`-band SAR):** Implemented in [p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py), [p5000_benchmark/temporal/eval_persistent.py](../p5000_benchmark/temporal/eval_persistent.py), and [p5000_benchmark/temporal/predict.py](../p5000_benchmark/temporal/predict.py) (Section 9). Uses target-conditioned Q-K temporal attention (`(q * k).sum * scale - 2*|delta|`), `--context-dropout 0.5`, and an SE-attended multi-scale U-Net with `skip_res`, writing georeferenced 12-band `float32` GeoTIFFs (`predict.py`). See [../p5000_benchmark/temporal/README.md](../p5000_benchmark/temporal/README.md).

---

## 1. Architectural Naming Audit (Names vs. Actual Code)

Several class and CLI names in `models.py` reflect earlier design iterations rather than the exact PyTorch modules currently executed:

| Repository Identifier | What the Name Implies | What `models.py` Actually Implements |
|---|---|---|
| `ProposedSwinCGAN` (`proposed_swin_cgan`, V1) | Swin Transformer + Conditional GAN | **Not Swin shifted-window attention:** `TransformerBottleneck` applies global `nn.MultiheadAttention` over all `1,024` tokens at `32×32` (`1/8` scale). Uses `PatchDiscriminator` (`PatchGAN`) from epoch `gan_warmup_epochs + 1`. |
| `ProposedSwinCGANV2` (`proposed_swin_cgan_v2` / `_v3`, V2/V3) | Swin + Conditional GAN | **No GAN (`PatchDiscriminator` removed)** and **global `nn.MultiheadAttention`** (not Swin windows). Adds `SEBlock` decoder channel attention, `pos_scale_init=0.1`, `dropout=0.0`, and straight-through `[0, 1]` clamp. |
| `CrossModalAttentionFusion` | Query-Key-Value cross-attention | **Spatially adaptive convolutional gating:** `Conv1x1 → GroupNorm → SiLU → Conv3x3 → Sigmoid` multiplies `f_sar`, plus a `0.1 * Conv1x1([f_opt, f_sar])` residual projection. |
| `CloudGatedV4` / `CloudGatedV5` (`cloud_gated_v4` / `_v5`) | Cloud-mask-gated fusion | **Weakly supervised change-strength gating:** `change_logits` is trained against `clamp(mean(|s2_cloudy - s2_clear|) / 0.15, 0, 1)`, which captures clouds, shadows, haze, and acquisition changes alike. `V5` sets `pool_context=True` in both `TransformerBottleneck` blocks. |
| `DSen2CR` (`dsen2_cr`) | Full Meraner et al. (2020) model | **Compact local adaptation:** `feature_dim=min(128, base_ch*2)=96` (`base_ch=48`) and `num_res=8` blocks (`1.35 M` params), vs. `256` channels and `16` blocks with CARL loss in the original paper. |

---

## 2. Input Normalization (`dataset.py` & `live_satellite_inference.py`)

| Modality | Raw Source Units | Normalization Formula (`dataset.py`) | Output Range & Shape |
|---|---|---|---|
| **Sentinel-2 Optical** (`13` bands: `B01`–`B12` incl. `B10`) | SEN12MS-CR `uint16` reflectance `[0, 10000]` (live L2A zero-fills missing `B10`) | `nan_to_num(nan=0)` → `clip(0, 10000)` → `/ 10000.0` | `float32`, `[0, 1]`, `(B, 13, 256, 256)` |
| **Sentinel-1 SAR** (`2` bands: `VV`, `VH`) | SEN12MS-CR $\sigma^0$ in dB (live RTC linear power converted via $10\log_{10}(\max(x, 10^{-6}))$) | `nan_to_num(nan=-25)` → `clip(-25, 0)` → `(s1 + 25.0) / 25.0` | `float32`, `[0, 1]`, `(B, 2, 256, 256)` |

---

## 3. `CloudGatedV5` End-to-End Data Flow (`256×256`, `base_ch = 48`)

```mermaid
flowchart TB
    S2["s2_cloudy (B, 13, 256, 256)"]
    S1["s1 VV/VH (B, 2, 256, 256)"]

    subgraph SARFilter["Adaptive SAR Detail Filtering (V4/V5)"]
        LOC["local = AvgPool3x3(s1) (B, 2, 256, 256)"]
        DET["detail = s1 - local (B, 2, 256, 256)"]
        DG["detail_gate([local, |detail|]) -> retain (B, 2, 256, 256)"]
        RAD["radar = local + retain * detail (B, 2, 256, 256)"]
    end

    subgraph Gate["Optical Correction-Strength Gate (V4/V5)"]
        O1["opt1: ResConvBlock(13->48) (B, 48, 256, 256)"]
        CL["change_logits([opt1, s2_cloudy]) -> logits (B, 1, 256, 256)"]
        STR["strength = 0.1 + 0.9 * sigmoid(logits) (B, 1, 256, 256)"]
    end

    subgraph EncFuse["Multi-Scale Dual Encoders & Gated Fusion"]
        R1["sar1(radar) -> (B, 48, 256, 256)"]
        F1["fuse1(opt1, r1 * strength) -> (B, 48, 256, 256)"]
        F2["opt2/sar2 -> fuse2(o2, r2 * pool2(strength)) -> (B, 96, 128, 128)"]
        F3["opt3/sar3 -> fuse3(o3, r3 * pool4(strength)) -> (B, 192, 64, 64)"]
    end

    subgraph Attn["Pooled Global Attention Bottleneck (V5)"]
        BIN["pool(F3) -> bottleneck_in -> (B, 192, 32, 32)"]
        TX["tx1 -> tx2: Q=(B, 1024, 192), AvgPool2x2 K,V=(B, 256, 192)"]
    end

    subgraph Dec["SE-Attended U-Net Decoder & Dual Heads"]
        D3["up3 + cat(F3) -> dec3+SE -> (B, 192, 64, 64)"]
        D2["up2 + cat(F2) -> dec2+SE -> (B, 96, 128, 128)"]
        D1["up1 + cat(F1) -> dec1+SE -> (B, 48, 256, 256)"]
        RES["raw = s2_cloudy + strength * head_res(D1) -> ST-clamp [0,1] -> pred (B, 13, 256, 256)"]
        ERR["head_unc(D1) [Softplus] -> error (B, 1, 256, 256)"]
    end

    S1 --> LOC --> DET --> DG --> RAD --> R1
    S1 --> DET
    LOC --> RAD
    S2 --> O1 --> CL --> STR
    S2 --> CL
    O1 --> F1
    R1 --> F1
    STR --> F1
    O1 --> F2
    R1 --> F2
    STR --> F2
    F2 --> F3
    F3 --> BIN --> TX --> D3
    F3 --> D3 --> D2 --> D1
    F2 --> D2
    F1 --> D1
    D1 --> RES
    STR --> RES
    S2 --> RES
    D1 --> ERR
```

### Stage-by-Stage Tensor Shapes (`256×256` input, verified by trace on `CloudGatedV5`)

| Stage | Module / Operation | Output Tensor Shape | Notes |
|---|---|---|---|
| **Inputs** | `s2_cloudy`, `s1` | `(B, 13, 256, 256)`, `(B, 2, 256, 256)` | Normalized `[0, 1]` |
| **SAR Local/Detail** | `local = avg_pool2d(s1, 3, s=1, p=1, count_include_pad=False)`, `detail = s1 - local` | `(B, 2, 256, 256)` | High/low spatial split |
| **SAR Detail Gate** | `detail_gate(cat([local, \|detail\|]))` (`Conv 4→12→2`, Sigmoid) | `(B, 2, 256, 256)` | `radar = local + retain * detail` |
| **Optical Enc 1** | `opt1 = ResConvBlock(13, 48)` (`GroupNorm(8) + SiLU`) | `(B, 48, 256, 256)` | Modality-specific features |
| **Correction Gate** | `change_logits(cat([opt1, s2_cloudy]))` (`Conv 61→16→1`) | `(B, 1, 256, 256)` | `strength = 0.1 + 0.9 * sigmoid(logits)` |
| **SAR Enc 1 & Fuse 1** | `r1 = sar1(radar)`, `f1 = fuse1(opt1, r1 * strength)` | `(B, 48, 256, 256)` | Scale 1 fusion |
| **Scale 2** | `o2 = opt2(pool(opt1))`, `r2 = sar2(pool(r1))`, `f2 = fuse2(o2, r2 * pool2(strength))` | `(B, 96, 128, 128)` | `MaxPool2d(2)` on features, `AvgPool2d(2)` on gate |
| **Scale 3** | `o3 = opt3(pool(o2))`, `r3 = sar3(pool(r2))`, `f3 = fuse3(o3, r3 * pool4(strength))` | `(B, 192, 64, 64)` | Coarse multiscale fusion |
| **Bottleneck Input** | `bottleneck_in(pool(f3))` (`ResConvBlock(192, 192, dropout=0.0)`) | `(B, 192, 32, 32)` | `1/8` spatial resolution |
| **Pooled Attention (`tx1`, `tx2`)** | `Q`: `(B, 1024, 192)`; `K, V = avg_pool2d(n1, 2)` → `(B, 256, 192)`; `4` heads + `GELU` MLP (`192→384→192`) | `(B, 192, 32, 32)` | Learnable `pos_scale` (`init=0.1`) on 2D sincos embed |
| **Decoder Scale 3** | `dec3(cat([up3(b), f3]))`: `ResConvBlock(384→192) + SEBlock(192)` | `(B, 192, 64, 64)` | `ConvTranspose2d(192, 192, 2, s=2)` |
| **Decoder Scale 2** | `dec2(cat([up2(d3), f2]))`: `ResConvBlock(192→96) + SEBlock(96)` | `(B, 96, 128, 128)` | `ConvTranspose2d(192, 96, 2, s=2)` |
| **Decoder Scale 1** | `dec1(cat([up1(d2), f1]))`: `ResConvBlock(96→48) + SEBlock(48)` | `(B, 48, 256, 256)` | `ConvTranspose2d(96, 48, 2, s=2)` |
| **Residual Output** | `raw = s2_cloudy + strength * head_res(d1)`; straight-through `clamp(0, 1)` | `(B, 13, 256, 256)` | `head_res` (`48→13`, `1×1`) is zero-initialized |
| **Error Head** | `head_unc(d1)`: `Conv3x3(48→24) → SiLU → Conv1x1(24→1) → Softplus` | `(B, 1, 256, 256)` | Positive scalar map; returned as `error` |

---

## 4. Mechanism Deep Dive

### 4.1 Adaptive SAR Detail Filtering (`V4` / `V5`)
Rather than feeding raw speckle-contaminated SAR directly to `sar1`, `CloudGatedV4`/`V5` decomposes `s1` into a `3×3` local average (`local`) and high-frequency residual (`detail = s1 - local`). A 2-layer convolutional gate (`detail_gate`) inspects `[local, |detail|]` to predict per-pixel, per-polarization retention weights `retain ∈ (0, 1)²` and outputs `radar = local + retain * detail`. This allows suppressing isolated speckle while preserving crisp road, river, and field edges.

### 4.2 Learned Correction-Strength Map (`V4` / `V5`) & Inference Availability
- **Available inputs at inference:** `change_logits` takes **only** `[opt1(s2_cloudy), s2_cloudy]` (`48 + 13 = 61` channels). Neither `s2_clear` nor an external cloud mask is used at inference.
- **Training supervision (`run_benchmark.py` lines 240–244):** `change_logits` receives weak auxiliary supervision (`weight = 0.05`, `BCEWithLogitsLoss`) against:
  $$\text{change\_target} = \operatorname{clamp}\!\left(\frac{\frac{1}{13}\sum_{c=1}^{13} |X_{\text{cloudy}, c} - X_{\text{clear}, c}|}{0.15},\; 0,\; 1\right)$$
- **Why treat it as a weakly supervised correction signal (not a cloud mask):** Because `|s2_cloudy - s2_clear|` reacts not only to opaque clouds, but also to haze, cloud shadows, and multi-date surface changes between the cloudy and reference Sentinel-2 acquisitions, and no cloud-mask IoU/F1 validation has been performed against ground-truth cloud masks, `strength = 0.1 + 0.9 * sigmoid(logits)` must be interpreted strictly as a **learned correction-strength signal** rather than a semantic cloud detector. Its `0.1` floor guarantees a residual pathway remains open even in dark shadows or missed thin haze.

### 4.3 Pooled Attention (`V5`) — Theoretical vs. Measured Compute
In `TransformerBottleneck` at `256×256` input (`32×32` bottleneck, $N_q = 1,024$, $d = 192$, $H = 4$ heads):
- **Theoretical complexity:** `V2` and `V4` compute $Q K^\top$ over $1,024 \times 1,024 = 1,048,576$ token pairs per head per block. `V5` applies `2×2` average pooling (`ceil_mode=True`) to keys and values (`context`), yielding $N_{kv} = 256$ tokens and $1,024 \times 256 = 262,144$ token pairs per head (**a theoretical `4×` reduction in attention-score matrix size and $K, V$ projection cost**). All $1,024$ spatial query positions are preserved.
- **Hardware evidence.**
  - **`CloudGatedV5` (Quadro P5000, `v5_edge_full41`, `256×256`, `batch_size=4`, `14 GB` cap):** **`11.45 GB` peak training VRAM** and **`21.2 ms` warmed-up inference latency** per patch.
  - **`CloudGatedV4` (Quadro P5000, `single_date_cloud_gated_v4`, identical `split_manifest.json`, `batch_size=4`, `14 GB` cap):** **`11.44 GB` peak training VRAM**, **`21.6 ms` warmed-up inference latency**, **`28.18 dB` PSNR** — isolating a **`+0.77 dB`** accuracy gain from `2×2` K/V pooling in `CloudGatedV5` at virtually identical memory (`+0.01 GB`) and latency (`-0.4 ms`).

---

## 5. `V2` vs. `V4` vs. `V5` Comparison

| Feature | `ProposedSwinCGANV2` (`V2` / `V3`) | `CloudGatedV4` (`V4`) | `CloudGatedV5` (`V5`) |
|---|---|---|---|
| **Parameters (`base_ch=48`)** | `4,898,124` (`4.90 M`) | `4,899,731` (`4.90 M`, `+1,607` params) | `4,899,731` (`4.90 M`) |
| **SAR Input Filtering** | None (raw `s1` into `sar1`) | `detail_gate` on `3×3` local/detail SAR | Same as `V4` |
| **Correction-Strength Gate** | None (unweighted `CrossModalAttentionFusion` + `head_res`) | `change_logits` (`strength ∈ [0.1, 1.0]`) gates SAR at scales `1–3` & `head_res` | Same as `V4` |
| **Bottleneck Attention (`32×32`)** | Full `1024 × 1024` QKV self-attention (`tx1`, `tx2`) | Full `1024 × 1024` QKV self-attention (`tx1`, `tx2`) | `pool_context=True`: `1024` queries × `256` pooled K/V |
| **Decoder Attention** | `SEBlock(reduction=8)` after `dec3`, `dec2`, `dec1` | Inherited from `V2` | Inherited from `V2` |
| **Auxiliary Gate Loss** | None | `0.05 * BCEWithLogits(logits, change_target)` | Same as `V4` |
| **Verified GPU Status** | Verified (`20`-scene, historical `41`-scene, **and matched balanced `41`-scene `v2_edge_full41`: `27.33 dB`, `11.29 GB`, `21.8 ms`**) | Verified (`single_date_cloud_gated_v4`: **`28.18 dB`, `11.44 GB`, `21.6 ms`** — **`+0.85 dB`** vs `V2`) | Verified (`v5_edge_full41`: **`28.95 dB`, `11.45 GB`, `21.2 ms`** — **`+0.77 dB`** vs `V4`, **`+1.62 dB`** vs `V2`) |

---

## 6. Loss Functions & Exact Weighting (`run_benchmark.py`)

For `V2`, `V3`, `V4`, and `V5`, all restoration losses are computed in **FP32** (`torch.amp.autocast("cuda", enabled=False)`) to prevent FP16 underflow/NaN in `sqrt`, `cos_sim`, and `SSIM`:

$$\mathcal{L} = \mathcal{L}_{\text{Charb}} + 2.0\,\mathcal{L}_{\text{cos}} + w_{\text{NDVI}}\,\mathcal{L}_{\text{NDVI}} + 0.25\,\mathcal{L}_{\text{SSIM}} + 0.02\,\mathcal{L}_{\text{err}} + w_{\text{gate}}\,\mathcal{L}_{\text{gate}} + w_{\text{edge}}\,\mathcal{L}_{\text{edge}}$$

| Loss Term | Exact Code Implementation | Weight | Active Models |
|---|---|---|---|
| **Charbonnier (`charb`)** | $\operatorname{mean}(\sqrt{(\hat{Y} - Y)^2 + 10^{-6}})$ | `1.0` | `v2`, `v3`, `v4`, `v5` |
| **Smooth Cosine Angle (`sam_loss`)** | $\operatorname{mean}(1 - \operatorname{clamp}(\cos(\hat{Y}, Y), -1, 1))$ | `2.0` | `v2`, `v3`, `v4`, `v5` |
| **NDVI Error (`ndvi`)** | $\operatorname{mean}(\|\operatorname{NDVI}(\hat{Y}) - \operatorname{NDVI}(Y)\|)$ using `B08` (idx 7) & `B04` (idx 3) | `0.15` (`0.30` in `v3`) | `v2`, `v3`, `v4`, `v5` |
| **Structural Dissimilarity (`ssim_loss`)** | $1 - \operatorname{SSIM}(\hat{Y}, Y)$ (`window=11`, `sigma=1.5`, 13 bands) | `0.25` | `v2`, `v3`, `v4`, `v5` |
| **Error-Head L1 (`unc`)** | $\operatorname{L1}(\hat{U},\; \operatorname{mean}(\|\hat{Y}.\text{detach}() - Y\|, \text{dim}=1))$ | `0.02` | `v2`, `v3`, `v4`, `v5` |
| **Weak Change Gate (`logits`)** | $\operatorname{BCEWithLogits}(\text{logits},\; \operatorname{clamp}(\operatorname{mean}(\|X_{\text{cloudy}} - Y\|, 1) / 0.15, 0, 1))$ | `0.05` | `v4`, `v5` |
| **13-Band Edge Matching (`--edge-weight`)** | $\frac{1}{2}(\operatorname{mean}(\|\Delta_x(\hat{Y} - Y)\|) + \operatorname{mean}(\|\Delta_y(\hat{Y} - Y)\|))$ | `--edge-weight` (default `0.0`; `0.15` in `v5_detail_pilot`) | Any (optional CLI flag) |

*(Note: `v1` `proposed_swin_cgan` and local baselines `optical_unet`, `sar_opt_unet`, `dsen2_cr`, `sar_opt_cgan`, `spa_gan` use the legacy AMP branch: `L1 + 0.01*SAM_deg + 0.2*NDVI + 0.1*(1-SSIM)` + `0.05*L1(unc)` if present + `0.01*BCE(D_fake)` after `gan_warmup_epochs`.)*

---

## 7. Scientific GeoTIFF, Error Head, and Enhanced RGB Preview

| Output Artifact | Producer | Exact Contents & Purpose | Limitations & Evidence |
|---|---|---|---|
| **Scientific GeoTIFF** (`live_<model>_reconstructed.tif`) | `save_outputs()` in `live_satellite_inference.py` | `13`-band `uint16` (`clip(pred * 10000, 0, 10000)`), preserved UTM CRS & affine transform (`10 m` resolution). Hann-window overlap-blended across `256×256` tiles (`stride=192`). | **No contrast stretch, sharpening, or error band.** Suitable for GIS/NDVI/spectral analysis, subject to L2A `B10=0` mismatch when run on live STAC L2A inputs. |
| **Error / Uncertainty Head** (`error` / `head_unc`) | `ProposedSwinCGAN*`, `CloudGated*` | Single-channel `(B, 1, H, W)` non-negative (`Softplus`) map trained via `L1` (`weight=0.02`) to approximate per-pixel 13-band MAE (`mean(|\hat{Y}-Y|)`). | **Calibration unmeasured.** Visual inspection of `outputs_phase2_full41/proposed_swin_cgan_v2_sample.png` shows the error head can remain nearly flat even where actual thick-cloud `Abs Error Heatmap` spikes. Not exported by `live_satellite_inference.py`. |
| **Enhanced RGB Preview** (`live_<model>_enhanced.png`) | `enhanced_rgb()` in `live_satellite_inference.py` | Display-only `8-bit` PNG of `[B04, B03, B02]`: Rec.709 luminance `1%–99%` stretch (`black = min(p1*0.8, 0.06)`, `white = max(p99, 0.22)`), gamma `0.77`, and `0.45 * clip(intensity - avg_pool3x3(intensity), -0.06, 0.06)` detail boost. | **Strictly for visual inspection** in reports and the `live_map_app.py` toggle; distorts radiometry and must never be used for quantitative metrics. |

---

## 8. Engineering Contributions vs. Research Hypotheses

| Claim Category | Status in Current Repository |
|---|---|
| **Engineering Contribution (Verified)** | Dual-stream `GroupNorm` encoders + 3-scale gated fusion + global bottleneck + `SEBlock` decoder (`ProposedSwinCGANV2`) fits on a single 16 GB Quadro P5000 (`13.46 GB` peak VRAM at `bs=8`), eliminates V1's Epoch-3 PatchGAN crash (`-2.74 dB`), fixes FP16 gradient overflow via FP32 losses, and beats same-split compact `DSen2-CR` on 5/5 metrics on the 20-scene split (`30.08 dB` vs `29.08 dB`, `20.6 ms` warmed-up). |
| **Engineering Contribution (Verified)** | Scene-level non-leaking split + `_balanced_subset` round-robin sampling + `split_manifest.json` guardrail + Hann-blended STAC inference outputting `uint16` 13-band GeoTIFFs. |
| **Research Hypothesis (Verified)** | On the exact same balanced 41-scene `split_manifest.json` (`20` ep, `--augment`, `--edge-weight 0.15`), **`CloudGatedV4`** improves over `ProposedSwinCGANV2` (`28.18` vs `27.33 dB`, **`+0.85 dB`** from `detail_gate` + `change_logits`), and **`CloudGatedV5`** improves over `CloudGatedV4` (`28.95` vs `28.18 dB`, **`+0.77 dB`** from `2×2` pooled bottleneck attention) — winning **5/5 aggregate metrics** (`0.868` SSIM, `8.132°` SAM, `0.0285` MAE, `0.1201` NDVI Err). |
| **Research Hypothesis (Unverified)** | Whether `head_unc` provides calibrated error bounds and whether `NDVI Error < 0.05` is achievable without hurting PSNR/SAM. |

---

## 9. Track 2: Multi-Temporal Architecture (`TemporalCloudNetV4`, Final `v4_w48_expanded_v3`)

Implemented in [p5000_benchmark/temporal/train.py](../p5000_benchmark/temporal/train.py) (`959,358` parameters at `width = 48`, `dropout = 0.05`, `1.306 GB` peak training VRAM at `batch_size = 2`, `18.7 ms` per `256×256` patch).

### 9.1 `TemporalCloudNetV4` Data Flow

```mermaid
flowchart TB
    OBS["observed*(1-cloud), 1-cloud, sar -> (B, 15, H, W)"]
    CTX["context*valid, valid, sar, delta -> (B*T, 16, H, W)"]

    QE["q_enc (15 -> w) -> q_feat (B, w, H, W)"]
    KE["k_enc (16 -> w) -> k_feat (B, T, w, H, W)"]
    QK["q_proj(q_feat) * k_proj(k_feat) * w^-0.5 - 2*|delta| -> masked softmax -> weights"]
    CF["ctx_feat = sum_t(k_feat * weights) (B, w, H, W)"]

    FUSE["fuse([q_feat, ctx_feat, sar, available]) (2w+3 -> w) -> x (B, w, H, W)"]
    DN["avg_pool2d(2) -> down (w -> 2w) -> avg_pool2d(2) -> bottleneck (2w -> 3w, Dropout2d)"]
    UP["up1(+y, SEBlock) -> up2(+x, SEBlock) -> x2 (B, w, H, W)"]
    OUT["sigmoid(head(x2 + 0.2*skip_res(x))) -> pred; blend observed*(1-cloud) + pred*cloud"]

    OBS --> QE --> QK
    CTX --> KE --> QK --> CF
    QE --> FUSE
    CF --> FUSE --> DN --> UP --> OUT
    FUSE --> OUT
```

### 9.2 Stage-by-Stage Tensor Shapes (`width = 48`, `T = 2`, `256×256`)

| Stage | Exact Operation (`TemporalCloudNetV4`) | Output Shape | Notes |
|---|---|---|---|
| **Target Query (`q_enc`)** | `block(15, w)` on `cat([observed*(1-cloud), 1-cloud, sar])` | `(B, 48, 256, 256)` | `observed` is zeroed under `cloud` so cloud glare cannot leak |
| **Context Keys (`k_enc`)** | `block(16, w)` on `cat([context*valid, valid, sar, delta])` | `(B, 2, 48, 256, 256)` | Shared encoder across `T=2` dates; `delta` normalized by `/45.0` |
| **Q–K Temporal Attention** | `(q_proj(q_feat) * k_proj(k_feat)).sum(2) * w^-0.5 - 2*|delta|` | `(B, 2, 1, 256, 256)` | Masked `softmax` sets invalid (`valid==0`) context weights to `0` |
| **Context Aggregation** | `ctx_feat = (k_feat * weights).sum(1)`, `available = valid.amax(1)` | `(B, 48, 256, 256)` | Binary `available` flags whether *any* optical context saw the pixel |
| **Fusion & U-Net** | `fuse(99→48)` → `down(48→96)` at `128²` → `bottleneck(96→144, Dropout2d)` at `64²` | `(B, 144, 64, 64)` | `avg_pool2d(2)` downsampling prevents checkerboard aliasing |
| **SE Decoder & `skip_res`** | `up1(240→96)+SE` at `128²` → `up2(144→48)+SE` at `256²` → `x2 + 0.2*skip_res(x)` | `(B, 48, 256, 256)` | `skip_res` (`3×3 Conv + SiLU`) preserves crisp `10 m` unpooled edges |
| **Reflectance & Blend** | `pred = sigmoid(head(x2 + 0.2*skip_res(x)))`; `observed*(1-cloud) + pred*cloud` | `(B, 12, 256, 256)` | Guarantees `clear_valid_MAE = 0.0` outside the cloud mask |

### 9.3 How & Why `TemporalCloudNetV4` Improved (`V1` → `V2` → `V4` → `expanded_v3`)

| Iteration | What Changed | Why It Was Needed (Evidence) |
|---|---|---|
| **`V1` → `V2`** | Added U-Net + `ctx_prior` raw optical skip + `SEBlock`. | `V1` lacked multi-scale spatial context (`25.60 dB` pilot). `V2` hit `29.85 dB` Val **but** dropped to `25.91 dB` Test because copying raw `ctx_prior` pasted undetected `SCL` cloud fringes and seasonal crop shifts. |
| **`V2` → `V4`** | Removed raw `ctx_prior` shortcut; replaced scalar context weights with **target-conditioned Q–K attention**; added `0.2 * skip_res(x)` + `Dropout2d` + **`--context-erode 2`**. | Let the network fuse learned features instead of raw pixels, while `skip_res` kept `10 m` edges sharp (`28.29 dB` at 20 ep, beating `uncrtaints_lite` `28.18 dB` and `glf_cr_lite` `27.26 dB`). |
| **Multiscale Edge Loss (`--edge-weight 0.2`)** | Added `0.5 * 2×`-pooled interior edge loss alongside full-res `10 m` interior edge gradients (`edge_w > 0.1`). | Removing edge loss (`v4_w48_no_edge`) dropped Test PSNR by `-0.37 dB` (`28.29 → 27.92 dB`) and degraded `cloud_SAM` (`6.65° → 7.02°`). |
| **`--context-dropout 0.5`** | `apply_context_cloud_dropout` masks `45–95%` of each context with smooth blobs (`p=0.5`), or zeroes both contexts (`p=0.15`). | Standard test had `99.86%` clear context coverage, so `V4` collapsed to `24.28 dB` when both contexts were clouded (`both_hidden`). Dropout forces `SAR` + spatial fallback (`+0.28 dB` matched). |
| **Monsoon Scaling (`v4_w48_expanded_v3`)** | Scaled training from `340` (`9` AOIs, `20` ep) → `1,027` patches (`14` contributing Indian AOIs, `50` ep) with `--context-dropout 0.5`. | Raised standard `cloud_PSNR` to **`29.32 dB`** (`5.52°` SAM, `0.8678` intSSIM) and persistent `both_hidden` (`n=109`) to **`26.57 dB`** (**`+2.29 dB`** over `v4_w48`, **`+1.87 dB`** over `v4_no_temporal`). |

### 9.4 Track 2 Loss Function (`loss_fn` in `train.py`, FP32, Cloud-Masked)

$$\mathcal{L}_{\text{temporal}} = \mathcal{L}_{\text{Charb}}(\text{cloud}) + 0.2\,\mathcal{L}_{\text{cos}}(\text{cloud}) + 0.1\,\mathcal{L}_{\text{NDVI}}(\text{cloud}) + w_{\text{edge}}\,\mathcal{L}_{\text{edge}}^{\text{interior}}$$

where $\mathcal{L}_{\text{edge}}^{\text{interior}}$ evaluates horizontal/vertical gradient differences strictly on adjacent pixel pairs inside `eval_mask` (`10 m` full resolution, plus `0.5 ×` `2×2`-pooled `20 m` interior pairs when `edge_w > 0.1`, i.e., `edge_w = 0.2` in all `v4_w48*` runs).
