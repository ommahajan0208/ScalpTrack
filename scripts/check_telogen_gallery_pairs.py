"""Check visually flagged gallery representatives for shared image geometry."""

import itertools
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from photo_group_experiments import OUT, PROTOCOL, deep

gallery = Path("data/derived/telogen_training_views.html").read_text()
items = re.findall(r"<h2>([^<]+)</h2><p>([^ ]+) ", gallery)
paths = pd.read_csv(PROTOCOL / "memberships.csv").set_index("image_id").relative_path
folds = (
    pd.read_csv(PROTOCOL / "folds.csv")
    .query("role=='outer_evaluation'")
    .pivot(index="image_id", columns="seed", values="outer_fold")
)
results = []
for cluster in [[3, 23], [10, 22, 24, 29, 30], [26, 27, 28]]:
    for i, j in itertools.combinations(cluster, 2):
        ids = [items[n - 1][1] for n in (i, j)]
        images = [
            cv2.cvtColor(deep.load_rgb(Path("data/raw/kaggle_hair_diseases") / paths[k]), cv2.COLOR_RGB2GRAY)
            for k in ids
        ]
        best = (0, 0, 0.0)
        for right in (images[1], cv2.flip(images[1], 1)):
            features = [cv2.SIFT_create().detectAndCompute(im, None) for im in (images[0], right)]
            matches = [
                m
                for m, n in cv2.BFMatcher().knnMatch(features[0][1], features[1][1], k=2)
                if m.distance < 0.72 * n.distance
            ]
            if len(matches) < 6:
                continue
            xy = np.float32([features[0][0][m.queryIdx].pt for m in matches])
            uv = np.float32([features[1][0][m.trainIdx].pt for m in matches])
            transform, mask = cv2.estimateAffine2D(xy, uv, ransacReprojThreshold=3.0)
            if transform is None:
                continue
            inliers = mask.ravel().astype(bool)
            area = cv2.contourArea(cv2.convexHull(xy[inliers])) / images[0].size
            best = max(best, (int(inliers.sum()), len(matches), area))
        results.append(
            dict(
                left_group=items[i - 1][0],
                right_group=items[j - 1][0],
                left_image=ids[0],
                right_image=ids[1],
                inliers=best[0],
                matches=best[1],
                left_area_fraction=best[2],
                different_fold_seeds=",".join(
                    str(x) for x in folds.columns[folds.loc[ids[0]] != folds.loc[ids[1]]]
                ),
            )
        )
pd.DataFrame(results).to_csv(OUT / "flagged_pairs.csv", index=False)
