# Corpus regrouping and model comparison

## Results

The selected combined classifier scored 0.5008 group-weighted macro-F1 on the new internal holdout. The baseline scored 0.4355 on the same 47 groups (2,436 images). The paired gain was 0.0653, with a class-stratified 95% bootstrap interval of +0.0165 to +0.1239. The ordinary whole-group bootstrap lost one or more classes in 494 of 2,000 draws.

The audit checked 4,616 candidate component pairs and accepted 686 component links. Earlier grouping had 920 groups among eligible images. All 12,000 images now form 235 components. Sixty-eight span old split boundaries. The search retrieved ten of the 14 previously flagged component pairs directly; all 14 seeded pairs ended in shared components. Visual inspection of the 12 accepted links with the fewest inliers showed matching features under rotation, cropping or reflection. This targeted check does not measure corpus-wide precision or recall.

Two conflicting components were quarantined, leaving 11,585 images and 233 groups. Development included 186 groups. Mean macro-F1 over the three development seeds was 0.4878 for the original center-crop head, 0.5168 for two-view equal-group heads, 0.5041 for the kernel model and 0.5226 for their blend. The blend won on every seed. The standalone export in `models/regrouped/combined.npz` contains the fitted development-set heads, feature scaling, kernel anchors, coefficients, class order and backbone identity. Reloading this export reproduced all 2,436 recorded holdout top labels from the frozen embeddings. The active app uses its existing v3 bundle.

On holdout, psoriasis F1 rose from 0.364 to 0.642, head lice from 0.490 to 0.706, and lichen planus fell from 0.397 to 0.266. Telogen effluvium changed from 0.478 to 0.481. Each class had only two to six holdout groups. These scores evaluate ten-class top-label predictions; public report coverage and external performance remain unevaluated for this recipe.

## Audit and split

The audit indexes all 12,000 Kaggle images without using their condition labels for retrieval. It verifies image hashes, retains earlier exact, audit and frozen group links, and considers the eight nearest MobileNet center-view embeddings outside the initial component for each image. Each candidate component pair contributes at most its two highest-ranked image pairs. The 14 previously identified pairs are also seeded for verification. The verifier tries ordinary and reflected SIFT features, a 0.72 descriptor ratio, and affine RANSAC with a 2.5-pixel tolerance at a maximum 400-pixel side. Acceptance requires at least 18 inliers, 65% inlier fraction and 12% spatial coverage on both images. Accepted links merge transitively. The candidate search is bounded and a shared group does not establish patient identity.

The evaluation quarantines every component containing an earlier excluded image or mixed publisher labels. The remaining homogeneous groups are stratified by label, with 20% held out using seed 20261223. Five group-disjoint development folds are rebuilt for each seed (17, 42, 73). Embeddings use fixed ImageNet weights. The historical dataset has been explored before; the new split is an internal comparison. No SCIN or independent confirmation cases enter this experiment.

## Fixed recipes and selection

1. Center crop, original image/class-balanced logistic regression, C=0.03.
2. Equal-group weighted logistic regression, C=0.03 per view. Average the center and whole-photo probability vectors.
3. For each view, average normalized training embeddings within each group and fit an RBF kernel ridge classifier to the group centers (cosine distance scale 4, ridge 0.1). Convert its outputs with softmax scale 8 and average both views.
4. Average the outputs of recipes 2 and 3 equally.

Select the recipe with the highest mean development macro-F1 before evaluating its fixed comparison with the baseline. Every image in a held-out group is predicted independently. Each group has total weight one. The paired bootstrap in summary.json samples whole groups within each of the ten classes, preserving observed class group counts, with 2,000 draws. The unstratified bootstrap in holdout.json requires every class in every draw to report bounds.

## Reproduction

Run from the repository root with the project environment, image data and frozen embeddings provisioned. The whole-photo embeddings for the old validation/test rows are produced with scripts/embed_dataset.py's load_or_compute using LETTERBOX_VERSION and the 4,057 non-training IDs in phase3/protocol/memberships.csv as the scope. The earlier TRAIN-scoped whole-photo cache and full center cache supply the remaining features.

Run scripts/regroup_corpus.py, scripts/evaluate_regrouped_models.py, and scripts/report_regrouped_models.py in order. Memberships, disjoint role and fold assignments, accepted geometric links, development scores, holdout predictions, per-class F1 and the paired difference interval are stored beside this report.

