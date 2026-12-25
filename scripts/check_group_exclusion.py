"""Repeat the main comparison after removing all ten flagged groups from fitting and evaluation."""

import numpy as np
import pandas as pd
from photo_group_experiments import BASE, OUT, PROTOCOL, Recipe, fit_head, group_weights, inputs
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

rows, matrices = inputs()
pairs = pd.read_csv(OUT / "flagged_pairs.csv")
excluded = set(pairs.left_group) | set(pairs.right_group)
retain = ~rows.group_id.isin(excluded)
matrices = [x[retain] for x in matrices]
rows = rows[retain].reset_index(drop=True)
folds = pd.read_csv(PROTOCOL / "folds.csv")
results = []
with threadpool_limits(2):
    for seed, assignments in folds.groupby("seed"):
        for mode in (BASE, "equal_group"):
            scores = np.full((2, len(rows), 10), np.nan)
            for _, f in assignments.groupby("outer_fold"):
                fit = f.set_index("image_id").loc[rows.image_id].role.eq("outer_fit").to_numpy()
                assert set(rows[fit].group_id).isdisjoint(rows[~fit].group_id)
                for i, x in enumerate(matrices):
                    model = fit_head(Recipe("logistic_regression", 0.03, mode), x[fit], rows[fit], seed)
                    scores[i, ~fit] = model.predict_proba(x[~fit])
            assert np.isfinite(scores).all()
            for view, p in zip(["center", "whole", "blend"], [*scores, scores.mean(0)], strict=True):
                results.append(
                    dict(
                        seed=seed,
                        training=mode,
                        view=view,
                        groups=rows.group_id.nunique(),
                        images=len(rows),
                        macro_f1=f1_score(
                            rows.canonical_label,
                            model.classes_[p.argmax(1)],
                            average="macro",
                            sample_weight=group_weights(rows.group_id),
                        ),
                    )
                )
            pd.DataFrame(results).to_csv(OUT / "exclusion_sensitivity.csv", index=False)
