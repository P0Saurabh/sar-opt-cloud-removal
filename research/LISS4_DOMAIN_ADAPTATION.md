# ISRO ResourceSat LISS-IV Domain Adaptation Guide

This document proposes a transfer protocol from SEN12MS-CR to ISRO ResourceSat-2/2A LISS-IV imagery. The recorded benchmark evidence covers Sentinel data. LISS-IV performance and calibration remain unverified.

---

## 1. Sensor Comparison: Sentinel-2 vs. ResourceSat LISS-IV

| Parameter | Sentinel-2 MSI (SEN12MS-CR) | ISRO ResourceSat LISS-IV | Adaptation Implication |
|---|---|---|---|
| **Spatial Resolution** | 10m (RGB+NIR), 20m (Red-Edge/SWIR), 60m | **5.8m** (all 3 VNIR bands) | Co-registered Sentinel-1 SAR (10m) must be bilinearly/bicubically upsampled to the 5.8m LISS-IV grid. |
| **Spectral Bands** | 13 bands (`B01`–`B12`) | **3 bands:** B2 Green (`0.52–0.59 µm`), B3 Red (`0.62–0.68 µm`), B4 NIR (`0.77–0.86 µm`) | Map LISS-IV `[B2, B3, B4]` directly to Sentinel-2 `[B03, B04, B08]` (indices `[2, 3, 7]`). |
| **NDVI Computation** | `(B08 - B04) / (B08 + B04)` | `(B4 - B3) / (B4 + B3)` | Identical Red/NIR physics — NDVI loss & validation transfer 1:1. |
| **Cirrus / SWIR Bands** | `B10` (Cirrus), `B11`/`B12` (SWIR) | **Not available** | Cloud & shadow masking on LISS-IV cannot rely on SWIR/Cirrus thresholds; must use learned VNIR+SAR segmentation. |
| **Swath / Revisit** | 290 km / 5 days | 70 km (Mx mode) / 5 days (combined) | Higher local detail (small Indian agricultural plots, urban parcels) benefits from PatchGAN sharpness. |

---

## 2. Multimodal Co-Registration Pipeline (Phase 1)

To pair **LISS-IV (5.8m)** with **Sentinel-1 GRD SAR (10m)** from Copernicus Data Space / Bhuvan:

1. **SAR Preprocessing (Sentinel-1 GRD):**
   - Apply orbit file → Thermal noise removal → Radiometric calibration ($\sigma^0$) → Terrain correction (SRTM 30m DEM) → Convert to dB (`10 * log10(sigma0)`).
   - Clip VV/VH backscatter to `[-25, 0] dB` and normalize to `[0, 1]`.
2. **Reprojection & Grid Alignment:**
   - Reproject Sentinel-1 VV/VH to the exact CRS (UTM zone) and **5.8m pixel grid** of the target LISS-IV GeoTIFF using `rasterio.warp.reproject` (`Resampling.bilinear`).
   - Verify sub-pixel alignment on stable landmarks (road intersections, riverbanks, urban blocks).
3. **LISS-IV Radiometric Normalization:**
   - Convert LISS-IV DN (Digital Numbers) to Top-of-Atmosphere (TOA) reflectance or percentile-clipped `[0, 1]` scaled reflectance matching Sentinel-2 `[B03, B04, B08]` statistics.

---

## 3. Transfer Learning Strategy (SEN12MS-CR → LISS-IV)

Because LISS-IV has **3 bands** (`Green, Red, NIR`) whereas SEN12MS-CR has **13 bands**, we use a **2-stage transfer protocol**:

1. **Stage A — SEN12MS-CR Pretraining (Current P5000 Benchmark):**
   - Train `ProposedSwinCGAN` on `SEN12MS-CR` (`ROIs1158_spring` / full dataset) so the SAR encoder, Cross-Modal Attention gates, and Transformer bottleneck learn general SAR-to-optical physics and cloud-gap filling.
2. **Stage B — 3-Band LISS-IV Fine-Tuning:**
   - Slice/project the input/output optical conv layers (`opt1` first conv and `head_res` final conv) to extract weights corresponding to Sentinel-2 `[B03, B04, B08]` (`Green, Red, NIR`).
   - Keep the **SAR encoder**, **Cross-Modal Attention**, and **Transformer bottleneck** weights initialized from Stage A.
   - Fine-tune on paired LISS-IV + Sentinel-1 patches (with real cloud masks or realistic cloud synthesis over clear Bhuvan LISS-IV scenes) at a lower learning rate (`1e-4`).

---

## 4. Cloud & Shadow Masking Without SWIR (Objective #1)

Since LISS-IV lacks `B10` (Cirrus) and `B11/B12` (SWIR):
- **Thick Clouds:** High reflectance across all 3 VNIR bands (`Green, Red, NIR`) combined with low local texture variance.
- **Cloud Shadows:** Very low VNIR reflectance (`< 0.08`) that **contradicts** high/normal Sentinel-1 SAR backscatter (SAR is unaffected by shadows!).
- **Multimodal Advantage:** Feeding both LISS-IV VNIR and Sentinel-1 VV/VH into the segmentation/attention module allows the network to distinguish **true dark water** (low optical + low SAR specular reflection) from **cloud shadow** (low optical + normal terrain SAR backscatter).
