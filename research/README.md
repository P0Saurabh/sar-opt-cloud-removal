# Cloud Removal & SAR-Optical Fusion Research Papers & Technical Docs

The multi-temporal extension tests whether additional optical dates improve masked-region reconstruction. See the [pilot workflow](../p5000_benchmark/temporal/README.md), [evidence ledger](experiments.md#multi-temporal-pilot-evidence), and [final manuscript](CLOUD_REMOVAL_PAPER.md).

Use the [experiment ledger](experiments.md) for current `CloudGatedV5`, `TemporalCloudNetV4` (`v4_w48_expanded_v3`), and historical run results. The [architecture guide](architecture.md) covers the latest implementation.

This directory contains open-access PDFs for the SEN12MS-CR dataset and benchmarked cloud removal architectures, plus technical R&D documentation for multimodal SAR–optical cloud removal.

## Historical results (20 candidate scenes, Quadro P5000)

From [outputs_phase1_20s/benchmark_comparison.md](../p5000_benchmark/outputs_phase1_20s/benchmark_comparison.md) (`2,000` train / `500` val / `500` test patches, `ROIs1158_spring`, non-leaking scene split):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR ↑ | Infer (ms) ↓ | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAR-Opt-cGAN` (Baseline) | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 30.06 dB | 59.5 | 4.53 |
| `DSen2-CR` (Baseline) | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 31.33 dB | 31.0 | 1.35 |
| `ProposedSwinCGAN` (Ours v1, PatchGAN) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 31.39 dB | 72.4 | 4.89 |
| **`ProposedSwinCGANV2` (Ours v2, BEST Test)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 32.85 dB | 2004.2 | 4.90 |
| `ProposedSwinCGANV3` (Ours v3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | **33.32 dB** | **20.6** | 4.90 |

- **`Ours v2` beats `DSen2-CR` on all 5/5 metrics** (`+1.00 dB` PSNR, `-12.9%` MAE, `-0.189°` SAM, `+0.006` SSIM, `-6.7%` NDVI Err) on the historical split.
- **3-tier cloud showcase (`Light` / `Medium` / `Heavy`):** [cloud_levels_showcase_v2.png](../p5000_benchmark/outputs_phase1_20s/cloud_levels_showcase_v2.png) (`+9.77` / `+17.24` / `+18.57 dB`).
- **`Ours v3` saturation finding:** Reached **`33.32 dB` Val PSNR / `0.913` Val SSIM** while dipping slightly on Test (`30.01 dB`), confirming the 20-scene split is saturated.

## Phase 2 Scale-Up (Full 41-Scene Split, Quadro P5000)

From [outputs_phase2_full41/benchmark_comparison.md](../p5000_benchmark/outputs_phase2_full41/benchmark_comparison.md) (`6,000` train / `1,500` val / `1,500` test patches across all 41 `ROIs1158_spring` scenes, `12` epochs, `batch_size = 8`):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR ↑ | Peak VRAM (GB) | Infer (ms) ↓ | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ProposedSwinCGANV2` (Ours v2, No-GAN) | 0.0351 | 10.384 | 27.16 | 0.824 | 0.1239 | 29.33 dB (E06) | 13.46 | 20.7 | 4.90 |

*(Do not compare directly with the 20-scene split above. On the matched balanced 41-scene `split_manifest.json` (`20` ep, `--augment`, `--edge-weight 0.15`), **`CloudGatedV4`** reaches **`28.18 dB` PSNR** (`0.846` SSIM, `9.504°` SAM) and **`CloudGatedV5`** reaches **`28.95 dB` PSNR** (`0.868` SSIM, `8.132°` SAM, `0.0285` MAE, `0.1201` NDVI Err), beating matched `ProposedSwinCGANV2` (`27.33 dB`) by **`+1.62 dB`**.)*

## Multi-Temporal Research (`TemporalCloudNetV4`)

- **Standard Indian AOI Time Series (`v4_w48_expanded_v3`, `1,027` train patches across `14` contributing AOIs, `--context-dropout 0.5`, `50` ep):** **`29.32 dB` `cloud_PSNR`**, `5.52°` SAM, `0.0912` NDVI Err, `0.8678` cloud-interior SSIM, `0.9192` SSIM, `0.0` clear MAE.
- **Monsoon Persistent-Cloud Test (`n=109` patches with hidden pixels):** **`26.57 dB`** on `both_hidden` pixels (`+2.29 dB` over `v4_w48` `24.28 dB`, `+1.87 dB` over single-date `v4_no_temporal` `24.70 dB`), `10.12°` SAM, `0.1381` NDVI Err.

## Technical R&D Documentation

- [CLOUD_REMOVAL_PAPER.md](CLOUD_REMOVAL_PAPER.md) — Final Group 9 manuscript covering the balanced spring benchmark, matched dropout ablation, and monsoon evaluation.
- [PROJECT_JOURNEY.md](PROJECT_JOURNEY.md) — Full chronological story from early baselines to `CloudGatedV5` and `TemporalCloudNetV4` (`v4_w48_expanded_v3`).
- [architecture.md](architecture.md) — Formal tensor shapes, `detail_gate` / `change_logits` / pooled attention specs, losses, and GeoTIFF export contracts.
- [experiments.md](experiments.md) — Complete evidence ledger (`outputs/` through `20261216_170405`), split audits, and persistent-cloud evaluations.
- [reproduction.md](reproduction.md) — Exact working-directory commands, dataset layouts, P5000 monitoring, resumption, and GeoTIFF/PNG export.

- [CLOUD_REMOVAL_PAPER.md](CLOUD_REMOVAL_PAPER.md) — Final Group 9 manuscript covering the balanced spring benchmark, matched dropout ablation, and monsoon evaluation.
- [CLOUD_TAXONOMY_AND_LOSS_ANALYSIS.md](CLOUD_TAXONOMY_AND_LOSS_ANALYSIS.md) — Optical vs. SAR signatures across cloud/shadow/water/urban classes, mathematical loss theory, and failure-mode mitigations.
- [TECHNICAL_MASTER_REPORT.md](TECHNICAL_MASTER_REPORT.md) — Complete publication-style R&D dossier: problem formulation, 3-era literature review, mathematical spec, `v1`–`v5` evolution summary, memory/VRAM budget, and technical Q&A guide.
- [ARCHITECTURE_RATIONALE.md](ARCHITECTURE_RATIONALE.md) — Mermaid architecture diagram, part-by-part deep dive (What, How, Why), and full model comparison table (`v1`–`v5` + baselines).
- [LITERATURE_SYNTHESIS.md](LITERATURE_SYNTHESIS.md) — Comparative synthesis of all 13 SEN12MS-CR methods across 3 eras and the research gaps we address.
- [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) — Scene-level balanced split rules, `split_manifest.json` reproducibility, metric definitions, Phase 1 (20-scene) & Phase 2 (41-scene) results, and CPU pilots.
- [references.bib](references.bib) — BibTeX citations for SEN12MS-CR and all 13 benchmarked papers.

## Downloaded PDFs (Open Access)

| # | Method / Paper | Authors & Year | Venue / Source | Local File |
|---|---|---|---|---|
| 01 | **SEN12MS-CR** (*Multi-Sensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery*) | Ebel et al., 2020 | IEEE TGRS / [arXiv:2009.07683](https://arxiv.org/abs/2009.07683) | [01_SEN12MS-CR_Ebel_2020.pdf](01_SEN12MS-CR_Ebel_2020.pdf) |
| 02 | **McGAN** (*Filmy Cloud Removal on Satellite Imagery with Multispectral Conditional GANs*) | Enomoto et al., 2017 | CVPRW 2017 / CVF Open Access | [02_McGAN_Enomoto_2017.pdf](02_McGAN_Enomoto_2017.pdf) |
| 03 | **SAR2OPT** (*SAR to Optical Image Synthesis for Cloud Removal with GANs*) | Bermudez et al., 2018 | ISPRS Annals 2018 | [03_SAR2OPT_Bermudez_2018.pdf](03_SAR2OPT_Bermudez_2018.pdf) |
| 04 | **SpA GAN** (*Cloud Removal for Remote Sensing Imagery via Spatial Attention GAN*) | Pan, 2020 | [arXiv:2009.13015](https://arxiv.org/abs/2009.13015) | [04_SpA-GAN_Pan_2020.pdf](04_SpA-GAN_Pan_2020.pdf) |
| 05 | **Simulation-Fusion GAN** (*Cloud Removal with Fusion of High Resolution Optical and SAR Images*) | Gao et al., 2020 | MDPI Remote Sensing 2020 | [05_Simulation-Fusion-GAN_Gao_2020.pdf](05_Simulation-Fusion-GAN_Gao_2020.pdf) |
| 06 | **DSen2-CR** (*Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion*) | Meraner et al., 2020 | ISPRS JPRS / DLR eLib | [06_DSen2-CR_Meraner_2020.pdf](06_DSen2-CR_Meraner_2020.pdf) |
| 07 | **GLF-CR** (*SAR-enhanced cloud removal with global-local fusion*) | Xu et al., 2022 | ISPRS JPRS / [arXiv:2206.02850](https://arxiv.org/abs/2206.02850) | [07_GLF-CR_Xu_2022.pdf](07_GLF-CR_Xu_2022.pdf) |
| 08 | **UnCRtainTS** (*Uncertainty Quantification for Cloud Removal in Optical Satellite Time Series*) | Ebel et al., 2023 | CVPRW / [arXiv:2304.05464](https://arxiv.org/abs/2304.05464) | [08_UnCRtainTS_Ebel_2023.pdf](08_UnCRtainTS_Ebel_2023.pdf) |
| 09 | **DiffCR** (*A Fast Conditional Diffusion Framework for Cloud Removal from Optical Satellite Images*) | Zou et al., 2024 | IEEE TGRS / [arXiv:2308.04417](https://arxiv.org/abs/2308.04417) | [09_DiffCR_Zou_2024.pdf](09_DiffCR_Zou_2024.pdf) |
| 10 | **EMRDM** (*Effective Cloud Removal for Remote Sensing Images by an Improved Mean-Reverting Denoising Model*) | Liu et al., 2025 | CVPR 2025 / [arXiv:2503.23717](https://arxiv.org/abs/2503.23717) | [10_EMRDM_Liu_2025.pdf](10_EMRDM_Liu_2025.pdf) |

## Paywalled / Institutional-Access Papers (Links & Official Code)

These three papers are behind IEEE Xplore / ScienceDirect paywalls without public arXiv PDFs:

1. **SAR-Opt-cGAN** (Grohnfeldt et al., IGARSS 2018)
   - Paper: https://ieeexplore.ieee.org/document/8519215
2. **ACA-Net** (Hou/Huang et al., Expert Systems with Applications 2025/2026)
   - Paper: https://doi.org/10.1016/j.eswa.2025.129859
   - Official Code: https://github.com/BaopuHou/ACA-Net
3. **ECRformer** (Zhang et al., ISPRS JPRS 2026)
   - Paper: https://www.sciencedirect.com/science/article/abs/pii/S0924271626001814
   - Official Code: https://github.com/zzaiyan/ECRformer
