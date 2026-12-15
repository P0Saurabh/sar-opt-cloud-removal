# Cloud Removal & SAR-Optical Fusion Research Papers & Technical Docs

This directory contains open-access PDFs for the SEN12MS-CR dataset and benchmarked cloud removal architectures, plus technical R&D documentation for multimodal SAR–optical cloud removal.

## Latest Verified Results (20-Scene Split, Quadro P5000)

From [outputs_phase1_20s/benchmark_comparison.md](../p5000_benchmark/outputs_phase1_20s/benchmark_comparison.md) (`2,000` train / `500` val / `500` test patches, `ROIs1158_spring`, non-leaking scene split):

| Model | MAE ↓ | SAM (°) ↓ | PSNR (dB) ↑ | SSIM ↑ | NDVI Err ↓ | Best Val PSNR ↑ | Infer (ms) ↓ | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAR-Opt-cGAN` (Baseline) | 0.0281 | 8.115 | 27.85 | 0.830 | 0.1093 | 30.06 dB | 59.5 | 4.53 |
| `DSen2-CR` (Baseline) | 0.0255 | 7.163 | 29.08 | 0.867 | 0.1198 | 31.33 dB | 31.0 | 1.35 |
| `ProposedSwinCGAN` (Ours v1, PatchGAN) | 0.0243 | 7.344 | 28.78 | 0.847 | **0.0973** | 31.39 dB | 72.4 | 4.89 |
| **`ProposedSwinCGANV2` (Ours v2, BEST Test)** | **0.0222** | **6.974** | **30.08** | **0.873** | 0.1118 | 32.85 dB | **20.6** | 4.90 |
| `ProposedSwinCGANV3` (Ours v3, NDVI FT) | 0.0228 | 7.145 | 30.01 | **0.873** | 0.1161 | **33.32 dB** | **20.6** | 4.90 |

- **`Ours v2` beats `DSen2-CR` on all 5/5 metrics** (`+1.00 dB` PSNR, `-12.9%` MAE, `-0.189°` SAM, `+0.006` SSIM, `-6.7%` NDVI Err) at **`20.6 ms / patch`** (`~48.5 FPS`).
- **3-tier cloud showcase (`Light` / `Medium` / `Heavy`):** [cloud_levels_showcase_v2.png](../p5000_benchmark/outputs_phase1_20s/cloud_levels_showcase_v2.png) (`+9.77` / `+17.24` / `+18.57 dB`).
- **`Ours v3` saturation finding:** Reached **`33.32 dB` Val PSNR / `0.913` Val SSIM** while dipping slightly on Test (`30.01 dB`), confirming the 20-scene split is saturated.

## Technical R&D Documentation

- [PAPER_MANUSCRIPT_TEMPLATE.md](PAPER_MANUSCRIPT_TEMPLATE.md) — Complete publication-style research paper draft (Abstract through Conclusion + `[TBD]` results/ablation/VRAM tables ready to fill after your P5000 run).
- [CLOUD_TAXONOMY_AND_LOSS_ANALYSIS.md](CLOUD_TAXONOMY_AND_LOSS_ANALYSIS.md) — Optical vs. SAR signatures across cloud/shadow/water/urban classes, mathematical loss theory, and failure-mode mitigations.
- [TECHNICAL_MASTER_REPORT.md](TECHNICAL_MASTER_REPORT.md) — Complete publication-style R&D dossier: problem formulation, 3-era literature review, full mathematical spec of `ProposedSwinCGAN`, memory/VRAM budget, LISS-IV band mapping, and technical Q&A guide.
- [ARCHITECTURE_RATIONALE.md](ARCHITECTURE_RATIONALE.md) — Mermaid architecture diagram, part-by-part deep dive (What, How, Why), and 6-model comparison table.
- [LITERATURE_SYNTHESIS.md](LITERATURE_SYNTHESIS.md) — Comparative synthesis of all 13 SEN12MS-CR methods across 3 eras and the research gaps we address.
- [LISS4_DOMAIN_ADAPTATION.md](LISS4_DOMAIN_ADAPTATION.md) — Sensor mapping, 5.8m SAR-Optical co-registration, cloud/shadow masking without SWIR, and transfer learning to ISRO LISS-IV.
- [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) — Scene-level split rules, metric definitions, 6-model ablation matrix, and 12 GB VRAM execution protocol.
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
