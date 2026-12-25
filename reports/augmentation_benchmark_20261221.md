# Augmentation robustness benchmark

Evaluated 3,000 inputs from 250 original images in 249 groups. The model and thresholds were frozen. No augmented input was used for training or tuning.

The historical cohort contains 128 deterministic representatives from 127 copy groups across all ten labels, selected as the first image ID per group/label. It is a sampled robustness cohort, not the full historical test set. SCIN contributes the same 122 previously evaluated cases: 21 head/neck positive proxies and 101 limb-site negatives. Every original and augmentation passed input eligibility.

[Aggregate CSV](augmentation_benchmark_20261221.csv) · [Confidence intervals CSV](augmentation_benchmark_20261221_intervals.csv) · [Vector chart](../outputs/figures/reliability/augmentation_benchmark_20261221.svg)

![Augmentation robustness chart](../outputs/figures/reliability/augmentation_benchmark_20261221.png)

Historical-test labels are publisher folder labels. SCIN positives are head/neck proxies; its 101 negatives are self-reported limb-site cases. Both evaluation sets were already exposed. These are regression/stress results, not new independent confirmation. Crops can remove relevant content and do not validate lesion ROIs.

## historical_test

| Transformation | Label agreement | Macro-F1 | Head stability | Report coverage | Non-scalp false reports |
|---|---:|---:|---:|---:|---:|
| original | 83.07% | 0.7281 | 100.00% | 44.88% | — |
| horizontal_flip | 88.58% | 0.7990 | 92.13% | 47.24% | — |
| rotate_minus_10 | 83.07% | 0.7225 | 89.76% | 45.67% | — |
| rotate_plus_10 | 82.68% | 0.7107 | 90.94% | 48.82% | — |
| brightness_090 | 83.86% | 0.7393 | 97.64% | 43.31% | — |
| brightness_110 | 84.65% | 0.7499 | 95.28% | 44.09% | — |
| contrast_090 | 85.43% | 0.7586 | 96.85% | 44.09% | — |
| contrast_110 | 84.65% | 0.7484 | 98.43% | 46.46% | — |
| gaussian_blur_sigma_1 | 80.71% | 0.6935 | 94.49% | 49.61% | — |
| gaussian_noise_sigma_5 | 83.07% | 0.7157 | 93.70% | 51.97% | — |
| center_crop_90 | 83.86% | 0.7537 | 84.65% | 40.94% | — |
| center_crop_75 | 75.59% | 0.6868 | 74.02% | 37.01% | — |

## scin_exposed_holdout

| Transformation | Label agreement | Macro-F1 | Head stability | Report coverage | Non-scalp false reports |
|---|---:|---:|---:|---:|---:|
| original | 23.81% | — | 100.00% | 14.75% | 16.83% |
| horizontal_flip | 19.05% | — | 73.77% | 19.67% | 19.80% |
| rotate_minus_10 | 28.57% | — | 75.41% | 17.21% | 19.80% |
| rotate_plus_10 | 19.05% | — | 71.31% | 18.03% | 20.79% |
| brightness_090 | 28.57% | — | 93.44% | 17.21% | 19.80% |
| brightness_110 | 19.05% | — | 86.89% | 16.39% | 18.81% |
| contrast_090 | 23.81% | — | 92.62% | 20.49% | 23.76% |
| contrast_110 | 23.81% | — | 95.90% | 14.75% | 16.83% |
| gaussian_blur_sigma_1 | 28.57% | — | 88.52% | 21.31% | 22.77% |
| gaussian_noise_sigma_5 | 23.81% | — | 74.59% | 17.21% | 19.80% |
| center_crop_90 | 23.81% | — | 73.77% | 19.67% | 20.79% |
| center_crop_75 | 23.81% | — | 53.28% | 15.57% | 16.83% |

All rates give equal total weight to each original group. Head stability compares argmax labels with the original input. Label agreement is conditional on reference labels being available. Failed variants remain in denominators. The JSON report contains paired whole-group bootstrap intervals, per-class results and Wilson intervals for non-scalp false reports.

Intervals are exploratory and unadjusted for comparing multiple transformations. Horizontal flipping increased historical representative label agreement by 5.51 percentage points (paired 95% interval +1.57 to +10.24), while SCIN positive-proxy agreement decreased from 23.81% to 19.05%. This does not demonstrate a general model improvement or justify selecting a new production transform from these exposed evaluation results. A 75% center crop changed 25.98% of historical head labels and 46.72% of SCIN head labels. Reduced contrast increased SCIN non-scalp reports from 17/101 to 24/101.

These head-argmax figures are separate from reported-condition behavior: the original historical representative report coverage was 44.88%, and the original SCIN coverage was 14.75%. Existing exposed full-test scores and earlier fixed-recipe CV results use different sampling/weighting protocols and must not be directly compared with this table.

Inference: 52.14 seconds total, 17.38 ms per eligible variant amortized over batches of 32 for feature/score generation, excluding decoding, augmentation, decision-loop overhead and initial resource loading. These are local timings under concurrent workload.

Model SHA-256: `e47ced87281f16e05a1ebac5b6cdee8f3aa3d38f7d6ddf48bbf673e7a588e417`. Private per-case artifacts: `outputs/results/reliability/augmentation/external_benchmark_20261221`.

Verification: 12 focused tests passed; Ruff and `git diff --check` passed. All 3,000 inputs were checked for complete original/transformation membership and unchanged model/source identities. The 122 SCIN identity-control predictions and class scores match the previous evaluation. The PNG chart was visually inspected. An empty-negative-cohort reporting edge case was fixed without changing the earlier SCIN results; their original evaluated source snapshot remains preserved.

Reproducible tools: [benchmark](../scripts/benchmark_augmentations.py), [exports](../scripts/plot_augmentation_benchmark.py), and [execution instructions](../docs/development_workflows.md#augmentation-robustness-benchmark). Existing artifact/report destinations are exclusive.
