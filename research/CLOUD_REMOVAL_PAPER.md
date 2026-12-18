# SAR-Assisted Sentinel-2 Cloud Removal with Change-Gated Fusion and Persistent-Cloud Evaluation

PGCP-AI Group 9, Centre for Development of Advanced Computing (C-DAC)

## Abstract

Cloud removal from multispectral satellite images depends on whether a nearby optical acquisition reveals the ground hidden on the target date. We study two Sentinel-1 and Sentinel-2 reconstruction settings. For single-date reconstruction, CloudGatedV5 combines learned radar-detail filtering, optical-guided residual correction, and pooled attention. On 1,500 balanced test patches from six held-out SEN12MS-CR spring scenes, it achieves 28.95 dB PSNR, 0.868 SSIM, and 8.13° spectral angle, improving PSNR by 0.77 dB over the matched unpooled variant. For retrospective reconstruction, TemporalCloudNetV4 fuses two optical context dates with target-associated radar and uses context dropout during training. The final model achieves 29.32 dB cloud-only PSNR on 39 standard test patches and 26.57 dB on pixels without valid optical context in 109 monsoon test patches. The latter score exceeds the original temporal model by 2.29 dB and a single-date temporal-architecture ablation by 1.87 dB. The monsoon benchmark uses real donor clouds and neighboring observations with a constructed target and a known clear reference. A matched dropout experiment gives a smaller 0.28 dB gain on this hidden subset. The larger gain describes the combined training recipe, which also changes training data and budget.

**Index terms.** Cloud removal, Sentinel-1, Sentinel-2, SAR-optical fusion, temporal attention, persistent cloud.

## 1. Introduction

Optical time series support crop monitoring and land-cover analysis, but cloud and cloud shadow interrupt observations. Synthetic aperture radar (SAR) can supply structural information through clouds. Its backscatter and optical reflectance respond to different surface properties, so a plausible reconstruction can still misrepresent optical spectra and vegetation indices. Optical context from other dates supplies direct evidence where it is clear, with additional errors possible when the surface changes between acquisitions.

We investigate three questions. Does pooling attention keys and values improve an otherwise unchanged single-date model? How does a temporal model perform when neither neighboring optical image provides a clear view of the target pixel? Does partially or fully masking context during training improve performance in that setting? We address these questions with a matched single-date architecture comparison, a mask-stratified monsoon evaluation, and a same-data context-dropout comparison followed by an expanded training series.

## 2. Related work

DSen2-CR combines SAR-optical fusion, residual learning, and a cloud-adaptive objective [1]. GLF-CR combines global optical context with local SAR texture transfer and uses dynamic filtering to mitigate speckle [2]. These methods motivate our learned filter and correction gate. Our single-date implementation couples per-pixel radar-detail retention to an optical change map that controls fusion at three scales and the output correction. We evaluate the addition of pooled attention with the rest of this architecture fixed.

SEN12MS-CR-TS provides a public multimodal temporal benchmark [3], and UnCRtainTS applies temporal attention and estimates predictive uncertainty, including under persistent occlusion [4]. Our temporal evaluation focuses on pixels lacking valid clear context, with the same evaluation masks used for all checkpoints. The local Indian time series and the public benchmarks use different data and protocols.

## 3. Models

### 3.1 Single-date CloudGatedV5

The model receives 13 cloudy Sentinel-2 bands and Sentinel-1 VV/VH. A 3 × 3 local radar average is subtracted from the input to obtain a fine-detail residual. A learned sigmoid gate scales the residual separately for each polarization before adding it back to the average. This allows the network to attenuate radar detail selectively during reconstruction.

An optical branch predicts a per-pixel change logit. Its sigmoid defines correction strength in the range 0.1 to 1.0. This strength scales radar features injected at three encoder resolutions and scales the residual added to the cloudy optical input. The lower bound leaves a correction path open for missed clouds and shadows. CloudGatedV4 uses the same gates. V5 adds 2 × 2 spatial pooling to attention keys and values in both global attention blocks while retaining full query resolution, reducing the key/value sequence length by a factor of four on the evaluated grid. The auxiliary error head estimates reconstruction error. Its calibration was outside the evaluation scope.

### 3.2 TemporalCloudNetV4

The temporal model receives 12 Sentinel-2 L2A reflectance bands, excluding B10, Sentinel-1 VV/VH associated with the target date, two optical context images, their clear masks, and signed acquisition gaps. Its target encoder consumes masked optical data and radar. A shared context encoder processes each valid context alongside radar and the normalized time gap. The model computes a target-conditioned query-key similarity for each pixel and subtracts twice the absolute normalized gap before masked softmax. Invalid contexts receive zero weight. A lightweight U-Net fuses temporal features, radar, target features and context availability. The final blend copies observed clear pixels and replaces pixels inside the reconstruction mask.

With context dropout enabled, a training sample has probability 0.5 of context corruption. For selected samples, both context images are removed with probability 0.15. Otherwise, each context is masked with smooth random blobs over a sampled 45–95% of its grid. The augmentation removes optical values and updates their validity masks together. The loss combines cloud-masked Charbonnier reconstruction, spectral cosine error, NDVI absolute error, and a multiscale interior edge term, with respective weights 1, 0.2, 0.1, and 0.2. The final model uses width 48, batch size 2, AdamW, a base learning rate of 0.0003, cosine scheduling, spatial flips, and seed 42. Its best validation checkpoint occurred at epoch 44 of 50 (33.1227 dB cloud-only PSNR). The model contains 959,358 parameters and recorded 1.306 GiB peak allocated training memory.

## 4. Evaluation

### 4.1 Single-date spring benchmark

We use the spring subset of SEN12MS-CR [5], with a fixed split of 29 training, six validation, and six test scenes. Balanced sampling selects 6,000 training, 1,500 validation, and 1,500 test patches of 256 × 256 pixels, including 250 patches per test scene. Swin V2, CloudGatedV4, and CloudGatedV5 share a byte-identical split manifest and the 20-epoch protocol. We select checkpoints by validation PSNR and report whole-patch reconstruction metrics.

### 4.2 Standard and persistent-cloud temporal benchmarks

The final temporal run uses 1,027 training patches from 14 contributing areas of interest (AOIs), 68 validation patches from two AOIs, and 39 standard test patches from three other AOIs. Optical and radar observations are aligned on a common 10 m grid. To form a scored example, we transplant cloudy pixels from a real donor acquisition into a clear reference acquisition at the same location. The radar comes from the reference acquisition's radar pairing. The reference and donor dates are excluded from optical context. Eligible context observations can be up to 45 days away on either side of the reference date. The standard protocol prefers clear context, with 99.86% mean combined clear-context coverage over the scored cloudy pixels.

The monsoon stress test instead selects partially cloudy contexts and requires at least 10% of the full patch to contain valid reference pixels obscured in the constructed target with no valid clear context. Its 109 patches come from three test AOIs: Brahmaputra (22), Malabar (42), and Sundarbans (45). They represent 13 reference acquisitions and 26 reference–donor pairs. Across test patches, 89.53% of scored cloudy pixels lack a clear context on average. We score the same masks for every model, including the ablation trained and evaluated with context inputs zeroed. The hidden subset has valid pixels in all 109 patches, and the context-visible subset has valid pixels in 41.

The stress test uses the intersection of valid clear-reference pixels and target donor cloud for the all-cloudy mask. The hidden subset further excludes pixels clear in either context. A context pixel can be unavailable because of cloud, shadow, or the validity mask. Cloud-only PSNR is computed per eligible patch across the scored reflectance bands and then averaged over patches. SAM is the spectral angle in degrees and NDVI error is absolute error in the B08/B04 vegetation index. Cloud-interior SSIM is measured on standard-test windows fully inside the valid cloud mask.

## 5. Results

**Table 1.** Single-date spring test, 1,500 balanced held-out patches. Each metric is evaluated over the whole patch.

| Model | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | MAE ↓ | NDVI error ↓ |
|---|---:|---:|---:|---:|---:|
| Swin V2 | 27.33 | 0.837 | 10.26 | 0.0353 | 0.1573 |
| CloudGatedV4 | 28.18 | 0.846 | 9.50 | 0.0316 | 0.1394 |
| CloudGatedV5 | **28.95** | **0.868** | **8.13** | **0.0285** | **0.1201** |

CloudGatedV5 improves PSNR by 0.77 dB over V4 and 1.62 dB over Swin V2. V5 improves PSNR relative to Swin V2 in all six test scenes. The held-out examples illustrate the remaining spatial limitations. In the heavy-cloud example, V5 improves PSNR from 13.42 to 23.12 dB, while field boundaries remain blurred. A light-cloud example loses 0.66 dB relative to the original optical input.

**Table 2.** Temporal results on the standard and persistent-cloud protocols. Standard scores use 39 patches. Hidden scores use the same 109 monsoon patches for all checkpoints. Epochs are those completed. A dash indicates the baseline lacks a hidden-subset score in this report.

| Temporal run | Train patches / AOIs | Epochs | Standard PSNR (dB) ↑ | Hidden PSNR (dB) ↑ | Hidden SAM (°) ↓ | Hidden NDVI error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Nearest clear pixel | — | — | 25.38 | — | — | — |
| V4 without temporal context | 340 / 9 | 20 | 26.97 | 24.70 | 13.46 | 0.1638 |
| Original V4 | 340 / 9 | 20 | 28.29 | 24.28 | 14.89 | 0.2440 |
| V4 with context dropout | 340 / 9 | 20 | 28.68 | 24.56 | 13.45 | 0.1568 |
| Expanded V1 with dropout | 480 / 10 | 27 | 28.78 | 24.75 | 13.42 | 0.1796 |
| Expanded V2 with dropout | 657 / 12 | 40 | 29.29 | 26.12 | 11.48 | 0.1486 |
| Expanded V3 with dropout | 1,027 / 14 | 50 | **29.32** | **26.57** | **10.12** | **0.1381** |

The matched 340-patch dropout run improves standard PSNR by 0.39 dB and hidden PSNR by 0.28 dB relative to original V4. It remains 0.14 dB below the single-date ablation on the hidden subset. Expanded V3 improves hidden PSNR by 2.29 dB over original V4 and 1.87 dB over the single-date ablation. Relative to expanded V2, it gains 0.45 dB on the hidden subset and 0.03 dB on the standard test. On the standard test, V3 records 5.52° SAM, 0.0912 NDVI error, 0.8678 cloud-interior SSIM and zero clear-pixel MAE. Expanded V2 has lower standard NDVI error (0.0878). V3 achieves 26.71 dB over all scored monsoon cloud pixels and 26.04 dB on the context-visible subset.

![Brahmaputra monsoon reconstruction comparison](images/temporal_v4_persistent_showcase.png)

**Figure 1.** A Brahmaputra monsoon test patch with overlapping target and context occlusion. Expanded V3 scores 23.23 dB on the hidden subset against 23.00 dB for original V4. This patch illustrates an improvement smaller than the benchmark average.

## 6. Discussion and limitations

The same-data comparison supports a modest improvement from context dropout under the evaluated seed. The stronger expanded recipe changes training location coverage, sample count, and epoch budget together. Assigning the full 2.29 dB gain to any one factor would require matched runs. A standard-test run without SAR reached 28.48 dB against 28.29 dB for the original width-48 V4. With near-complete clear context, that split offers limited evidence of radar contribution. An expanded no-SAR ablation on the monsoon protocol would directly test whether radar explains the gains on hidden pixels.

The test patches share source acquisitions and therefore should not be treated as independent geographic observations. The experiments use one seed, and the standard and monsoon splits were used during development. The synthetic target composition provides an exact reference for scoring the reconstruction but simplifies changes, cloud boundaries, and radiometry in genuinely cloudy target acquisitions. Evaluation is retrospective because later context is allowed. Broader seasonal holdouts, past-only evaluation, and independent reference observations would strengthen deployment claims. The two model tracks use different band counts, test populations and metric masks, so their PSNR values answer different questions.

The saved Malabar demonstration GeoTIFF contains 12 float32 bands on a 768 × 768 grid in EPSG:32643. This verifies the export format for a genuinely cloudy observation. That demonstration has no same-acquisition clear reference for quantitative scoring.

## 7. Conclusion

CloudGatedV5 achieved 28.95 dB on the balanced SEN12MS-CR spring benchmark, with a 0.77 dB improvement in the matched pooled-attention comparison. On the temporal benchmark, the expanded V4 achieved 29.32 dB on the standard test and 26.57 dB on pixels without a valid clear view in either monsoon context. The results establish performance for the frozen project models and quantify both a modest same-data dropout effect and a larger improvement from the expanded training recipe.

## Code and artifacts

The [project repository](https://github.com/P0Saurabh/sar-opt-cloud-removal) contains the models, training and evaluation code. The [experiment ledger](experiments.md) and [reproduction guide](reproduction.md) record the settings and entry points. The project archive identifies [CloudGatedV5](https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/tree/66b10e0819b2f4ce8a146d944f8d15eb841f6efd/v5_edge_full41), [expanded V3](https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/commit/24da9d02cba3f0e11a02aaeaa9d225c7896b4cc6), and the [monsoon evaluation](https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/commit/ee39b7a3ab87549f6ad5967dc3f59e29557a1e21) by revision. Exact reruns require the original sample manifests and paired acquisitions.

## References

[1] Meraner, A., Ebel, P., Zhu, X. X., and Schmitt, M. (2020). Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion. *ISPRS Journal of Photogrammetry and Remote Sensing*, 166, 333–346. [DOI](https://doi.org/10.1016/j.isprsjprs.2020.05.013)

[2] Xu, F., Shi, Y., Ebel, P., Yu, L., Xia, G.-S., Yang, W., and Zhu, X. X. (2022). GLF-CR: SAR-enhanced cloud removal with global–local fusion. *ISPRS Journal of Photogrammetry and Remote Sensing*, 192, 268–278. [DOI](https://doi.org/10.1016/j.isprsjprs.2022.08.002)

[3] Ebel, P., Xu, Y., Schmitt, M., and Zhu, X. X. (2022). SEN12MS-CR-TS: A remote sensing data set for multimodal multitemporal cloud removal. *IEEE Transactions on Geoscience and Remote Sensing*, 60. [DOI](https://doi.org/10.1109/TGRS.2022.3146246)

[4] Ebel, P., Sainte Fare Garnot, V., Schmitt, M., Wegner, J. D., and Zhu, X. X. (2023). UnCRtainTS: Uncertainty quantification for cloud removal in optical satellite time series. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops*, 2085–2095. [Paper](https://openaccess.thecvf.com/content/CVPR2023W/EarthVision/html/Ebel_UnCRtainTS_Uncertainty_Quantification_for_Cloud_Removal_in_Optical_Satellite_Time_CVPRW_2023_paper.html)

[5] Ebel, P., Meraner, A., Schmitt, M., and Zhu, X. X. (2021). Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery. *IEEE Transactions on Geoscience and Remote Sensing*, 59(7), 5866–5878. [DOI](https://doi.org/10.1109/TGRS.2020.3024744)
