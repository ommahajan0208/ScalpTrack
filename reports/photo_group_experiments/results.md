# Photo-group and framing experiments

December 23, 2026. The equal-group two-view classifier improved mean grouped development macro-F1. Neither two-view reporting policy enabled a class. The active model and publisher labels remain unchanged.

## Training comparison

Fixed MobileNetV2 embeddings, logistic regression C=0.03, five outer TRAIN folds per seed (17, 42, 73), individual held-out image predictions, equal total evaluation weight per connected group. Two views means the arithmetic mean of the separately fitted heads' ten probability outputs. Each scaler and head was fitted inside its training fold. The baseline reuses saved held-out predictions. For pooling, we averaged normalized embeddings and normalized the result, preserving both folder labels of one mixed-label component and dividing that group's fitting weight. Shrinking the sample count also changes effective regularization at fixed C.

| Training | Center | Whole photo | Two views |
|---|---:|---:|---:|
| Original class balancing | 0.7152 | 0.7308 | 0.7562 |
| Equal group weights | 0.7478 | 0.7518 | 0.7744 |
| Pooled embeddings | 0.7114 | 0.7281 | 0.7441 |

## Telogen review and sensitivity

Reviewed all 30 gallery representatives, with one per group selected to maximize repeated whole-view corrections. Across all 825 images and three seeds, 11 groups favored the whole view, 11 favored the crop, and eight tied on disagreement direction. Several full photos retain the hairline, head outline, hands or surrounding background that the crop trims. The observations cannot distinguish disease signal from framing cues. Both views consistently missed every image in one group. The review changes no labels.

Three visually similar clusters span ten nominal groups. For 14 manually flagged pairs, SIFT ratio matching and affine RANSAC produced 53 to 363 inliers covering 36% to 66% of the left image. Each pair crossed a train/evaluation fold in at least one seed. This is a targeted screen of the gallery. Other duplicates may remain across the corpus.

Refitting after excluding these ten groups from both sides left 7,690 images in 637 groups. Original-weight center, original-weight blend, and equal-weight blend scored 0.6963, 0.7368 and 0.7476. The combined gain was positive in all seeds. The incremental equal-weight gain over the original-weight blend was positive in two of three. The cleaned cohort also has a different composition, so the absolute score drop cannot be attributed solely to leakage.

## Reporting and latency

Fitted each head on all TRAIN images. Applied the existing candidate policy-development procedure on 120 SCIN development cases, retaining one ineligible case in denominators. Used the legacy center-view nearest similarity and fitted score thresholds for the probability blend, then froze them before evaluating 122 previously exposed SCIN holdout cases. The legacy comparator uses its saved match scores. Neither candidate enabled any class. Both had zero coverage on both cohorts. On holdout, the active model reported on 18/122 cases including 17/101 limb negatives and one correct match among 21 positive proxies. Before abstention, head agreement on those 21 was 5 for active, 2 for original-weight blend and 6 for equal-weight blend. Precision is undefined when there are zero accepted cases. The JSON files include per-class precision and recall.

Warm upload-decode, shared image analysis and classification through decision on 20 paired cases had median latency of 425 ms active and 412 ms equal-group blend in the latter run. Includes shared measurements; excludes loading, UI rendering and network. Runtime varied across runs and the active scorer also performs similarity-based matching. No serving speed gain is established.

## Reproduction

From the project root with offline model, data and embedding caches provisioned, set PYTHONPATH to include the repository root and src. Run scripts/photo_group_experiments.py with each of weighting, review, policy and weighted_policy. Then run scripts/check_telogen_gallery_pairs.py followed by scripts/check_group_exclusion.py. The review command writes the private side-by-side gallery to data/derived/telogen_training_views.html. Historical test images and new sealed confirmation data were not used.
