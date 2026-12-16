# Cloud Taxonomy, Loss Function Theory & Failure-Mode Analysis

The temporal pilot derives cloud and shadow regions from Sentinel-2 scene classification and preserves pixels classified as clear in the target acquisition. Controlled training supervises reconstruction on constructed occlusion using a known clear acquisition. Errors in scene classification and land changes between dates can still affect real-cloud predictions. See the [temporal pilot protocol](../p5000_benchmark/temporal/README.md).

The taxonomy describes expected signatures and model behavior. V4/V5 use a weak correction-strength target derived from paired image differences. Exact preservation of clear pixels and calibrated uncertainty require additional validation. See the [implemented objectives](../docs/architecture.md#6-loss-functions--exact-weighting-run_benchmarkpy).

This document provides the deeper physical, spectral, and mathematical analysis behind our multimodal cloud-removal framework for **SEN12MS-CR** (Sentinel-1 & Sentinel-2).

---

## 1. Physical Cloud & Shadow Taxonomy (Optical vs. SAR Signatures)

Understanding how each atmospheric and surface class behaves across **Optical VNIR/SWIR** and **Sentinel-1 C-Band SAR** explains *why* dual-stream gated fusion succeeds where optical-only models fail:

| Atmospheric / Surface Class | Optical Signature (Sentinel-2) | Sentinel-1 SAR Signature ($\sigma^0_{\text{VV}}, \sigma^0_{\text{VH}}$) | Disambiguation Strategy in `ProposedSwinCGAN` |
|---|---|---|---|
| **Clear Vegetation / Crops** | Low Red (`B04`), High NIR (`B08`), High NDVI (`0.4–0.8`) | Moderate-to-High `VH` (volume scattering from canopy) | Spatial gate $g \to 0$; residual skip preserves exact optical reflectance. |
| **Thin Cirrus / Haze** | Elevated Blue/Aerosol (`B01/B02`), attenuated contrast, `B10 > 0` (S2) | **Unaffected** (clean terrain edges & roughness) | Partial gate $g \in (0.2, 0.5)$; Transformer restores global contrast. |
| **Thick Opaque Cloud** | Saturated white reflectance (`0.6–1.0`) across all VNIR bands | **Unaffected** (full ground structure visible) | Gate opens ($g \to 1$); SAR structure + global Transformer color fill the gap. |
| **Cloud Shadow** | Very dark VNIR (`< 0.08`), false low NDVI | **Unaffected** (normal land/crop $\sigma^0$) | Optical dark + normal SAR $\implies$ identified as shadow, restored via surrounding clear context. |
| **Clear Water Body** | Very dark NIR (`< 0.05`), negative/low NDWI/NDVI | **Very low specular $\sigma^0_{\text{VV}}, \sigma^0_{\text{VH}}$** (`< -18 dB`) | Optical dark + **low SAR** $\implies$ preserved as true water (not confused with cloud shadow!). |
| **Urban / Built-Up** | High spatial frequency, mixed Red/NIR | **Strong double-bounce $\sigma^0_{\text{VV}}$** (`> -5 dB`) | High `VV` guides PatchGAN to reconstruct crisp road grids & building footprints. |

---

## 2. Mathematical Motivation for Each Loss Term

Our generator optimizes a 5-term composite loss:

$$\mathcal{L}_G = \mathcal{L}_{\text{L1}} + \lambda_{\text{SAM}}\mathcal{L}_{\text{SAM}} + \lambda_{\text{NDVI}}\mathcal{L}_{\text{NDVI}} + \lambda_{\text{Unc}}\mathcal{L}_{\text{Unc}} + \lambda_{\text{Adv}}\mathcal{L}_{\text{Adv}}$$

### Why Not Pure L2 (MSE) Loss?
MSE penalizes large errors quadratically, which forces a deterministic network to output the **conditional mean** of all plausible ground textures under a thick cloud—producing washed-out, blurry fields and roads.

### Why L1 + PatchGAN Adversarial Loss?
- **$\mathcal{L}_{\text{L1}}$** encourages median-preserving reconstruction (sharper than L2) and directly optimizes `MAE` and `PSNR`.
- **$\mathcal{L}_{\text{Adv}}$ (Conditional PatchGAN)** pushes local $N \times N$ patches onto the manifold of real clear-sky satellite textures, restoring crisp agricultural bunds, riverbanks, and urban roads.

### Why Spectral Angle Mapper ($\mathcal{L}_{\text{SAM}}$)?
Two pixels can have low `L1` error while still having distorted *ratios* between bands (e.g., slightly too much Red and slightly too little NIR), which breaks crop classification. $\mathcal{L}_{\text{SAM}}$ treats each pixel's 13-band spectrum as a vector in $\mathbb{R}^{13}$ and minimizes the angle $\theta$ between predicted $\hat{\mathbf{x}}$ and ground truth $\mathbf{x}$:

$$\theta(\hat{\mathbf{x}}, \mathbf{x}) = \arccos\left(\frac{\langle \hat{\mathbf{x}}, \mathbf{x} \rangle}{\|\hat{\mathbf{x}}\|_2 \|\mathbf{x}\|_2 + \epsilon}\right)$$

Because $\theta$ is **scale-invariant**, $\mathcal{L}_{\text{SAM}}$ directly enforces faithful spectral shape across all wavelengths.

### Why Explicit $\mathcal{L}_{\text{NDVI}}$?
In precision agriculture and forestry, NDVI is sensitive to small errors in `Red (B04)` and `NIR (B08)` when `Red + NIR` is small. Adding $\lambda_{\text{NDVI}}\mathcal{L}_{\text{NDVI}}$ directly penalizes vegetation-index drift so reconstructed scenes satisfy **`NDVI Error < 0.05`**.

### Why Aleatoric Uncertainty Loss ($\mathcal{L}_{\text{Unc}}$)?
By training `head_unc` ($\hat{\mathbf{U}} \ge 0$) to predict the pixel-wise reconstruction residual $|\hat{\mathbf{X}} - \mathbf{X}|$, the model learns **where it is likely to be uncertain** (e.g., dense clouds over rapidly changing floodwater or steep terrain) and surfaces those regions to the EO operator.

---

## 3. Known Failure Modes & Operational Mitigations

| Failure Mode | Physical Root Cause | Mitigation in Our Pipeline |
|---|---|---|
| **SAR Foreshortening / Layover (Himalayan / Western Ghats Terrain)** | Side-looking radar geometry distorts steep slopes (> 30°). | SRTM 30m DEM terrain correction during Sentinel-1 GRD preprocessing + Uncertainty Head flags high-error slopes. |
| **Temporal Change Between SAR & Optical** | Rapid flooding or crop harvesting occurs between S1 and S2 pass dates. | Keep acquisition window tight ($\le 3\text{–}5$ days); use `CrossModalAttentionFusion` to prefer optical when clouds are thin. |
| **100% Cloud Coverage Over Entire Patch** | Zero clear pixels inside a $256\times 256$ tile for Transformer global color reference. | Tile with overlapping context or run full-scene sliding-window inference with larger surrounding clear context. |
