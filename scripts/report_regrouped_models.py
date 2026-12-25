"""Summarize corpus audit and paired, class-stratified holdout uncertainty."""

import json

import numpy as np
import pandas as pd
from regroup_corpus import OUT
from sklearn.metrics import f1_score

from scalptrack.reliability_metrics import group_weights


def report():
    all_rows = pd.read_csv(OUT / "memberships.csv")
    splits = pd.read_csv(OUT / "split.csv")
    folds = pd.read_csv(OUT / "folds.csv")
    cv = pd.read_csv(OUT / "development.csv")
    result = json.loads((OUT / "holdout.json").read_text())
    pred = pd.read_csv(OUT / "holdout_predictions.csv")
    winner = result["selected"]
    assert splits.groupby("group_id").role.nunique().max() == 1
    dev = splits[splits.role == "development"]
    held = splits[splits.role == "holdout"]
    assert pred.image_id.is_unique and set(pred.image_id) == set(held.image_id)
    assert folds.groupby(["seed", "group_id"]).size().eq(1).all()
    assert all(set(f.group_id) == set(dev.group_id) for _, f in folds.groupby("seed"))
    classes = np.sort(pred.canonical_label.unique())
    assert len(classes) == 10
    w = group_weights(pred.group_id)
    per_class = pd.DataFrame(
        {"class": classes, "groups": [pred[pred.canonical_label == c].group_id.nunique() for c in classes]}
    )
    per_class["baseline_f1"] = f1_score(
        pred.canonical_label, pred.baseline, labels=classes, sample_weight=w, average=None
    )
    per_class["candidate_f1"] = f1_score(
        pred.canonical_label, pred[winner], labels=classes, sample_weight=w, average=None
    )
    per_class.to_csv(OUT / "per_class.csv", index=False)
    group_ids, g = np.unique(pred.group_id, return_inverse=True)
    true = pd.Categorical(pred.canonical_label, categories=classes).codes
    counts = np.zeros((2, len(group_ids), 10, 10))
    for j, col in enumerate(["baseline", winner]):
        np.add.at(counts[j], (g, true, pd.Categorical(pred[col], categories=classes).codes), w)
    rng = np.random.default_rng(42)
    draws = np.zeros((2000, len(group_ids)), dtype=int)
    for c in range(10):
        ix = np.unique(g[true == c])
        draws[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), len(draws))
    cm = (draws @ counts.reshape(2, len(group_ids), 100)).reshape(2, -1, 10, 10)
    f1 = (2 * cm.diagonal(axis1=2, axis2=3) / (cm.sum(2) + cm.sum(3))).mean(2)
    lo, hi = np.quantile(f1[1] - f1[0], [0.025, 0.975])
    flagged = pd.read_csv("reports/photo_group_experiments/flagged_pairs.csv")
    by_id = all_rows.set_index("image_id").group_id
    recovered = sum(by_id[r.left_image] == by_id[r.right_image] for r in flagged.itertuples())
    stats = dict(
        images=len(all_rows),
        revised_groups=all_rows.group_id.nunique(),
        eligible_old_groups=all_rows.old_group.nunique(),
        old_split_crossings=int((all_rows.groupby("group_id").old_split.nunique() > 1).sum()),
        known_pairs_joined=int(recovered),
        retained_images=len(splits),
        retained_groups=splits.group_id.nunique(),
        development_groups=dev.group_id.nunique(),
        holdout_groups=held.group_id.nunique(),
        holdout_images=len(held),
        development_mean_macro_f1=cv.groupby("recipe").macro_f1.mean().to_dict(),
        stratified_paired_holdout_difference_95=[lo, hi],
        baseline=result["baseline"],
        candidate=result["candidate"],
        recipe=winner,
    )
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    report()
