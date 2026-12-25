"""Reproduce the three development experiments from the repository root."""

import argparse
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scalptrack import deep
from scalptrack.reliability_metrics import group_weights
from scalptrack.reliability_training import Recipe, feature_matrix, fit_head

ROOT = Path("outputs/results/reliability")
PROTOCOL = ROOT / "phase3/protocol"
FIXED = ROOT / "phase4/fixed_geometry_20261221"
OUT = Path("reports/photo_group_experiments")
LABEL = "telogen_effluvium"
VIEWS = [deep.PREPROCESSING_VERSION, deep.LETTERBOX_VERSION]
BASE = "existing_image_class_balanced"


def inputs():
    rows = (
        pd.read_csv(PROTOCOL / "memberships.csv")
        .query("split_v2 == 'train'")
        .sort_values("image_id")
        .reset_index(drop=True)
    )
    intent = json.loads((FIXED / "intent.json").read_text())
    scope = hashlib.sha256("\n".join(sorted(rows.image_id)).encode()).hexdigest()[:16]
    matrices = []
    for view in VIEWS:
        (path,) = [
            p
            for p in Path("data/derived").glob(f"*scope_{scope}.npz")
            if ("letterbox" in p.name) == (view == VIEWS[1])
        ]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == intent["cache_sha256"][view]
        with np.load(path) as cache:
            idx = pd.Index(cache["image_id"]).get_indexer(rows.image_id)
            assert min(idx) >= 0 and len(set(idx)) == len(rows)
            matrices.append(feature_matrix(cache["emb"][idx], rows.group_id))
    return rows, matrices


def predictions():
    d = pd.read_json(FIXED / "predictions.jsonl", lines=True)
    keys = ["seed", "image_id", "group_id", "expected_label", "outer_fold"]
    a, b = [d[d.geometry == v].set_index(keys).sort_index() for v in VIEWS]
    assert a.index.equals(b.index) and a.index.is_unique
    classes = np.sort(d.expected_label.unique())
    avg = (np.stack(a.probabilities) + np.stack(b.probabilities)) / 2
    return a.assign(
        center=a.reported_label, whole=b.reported_label, blend=classes[avg.argmax(1)]
    ).reset_index()


def weighting():
    rows, matrices = inputs()
    folds = pd.read_csv(PROTOCOL / "folds.csv")
    oof = predictions()
    results = []
    for seed, assignments in folds.groupby("seed"):
        baseline = oof[oof.seed == seed].set_index("image_id").loc[rows.image_id]
        weights = group_weights(rows.group_id)

        def record(mode, view, pred, seed=seed, weights=weights):
            results.append(
                dict(
                    seed=seed,
                    training=mode,
                    view=view,
                    macro_f1=f1_score(rows.canonical_label, pred, average="macro", sample_weight=weights),
                )
            )

        for view in ["center", "whole", "blend"]:
            record(BASE, view, baseline[view])
        for mode in ["equal_group", "mean_embedding"]:
            scores = np.full((2, len(rows), 10), np.nan)
            for _, f in assignments.groupby("outer_fold"):
                fit = f.set_index("image_id").loc[rows.image_id].role.eq("outer_fit").to_numpy()
                assert set(rows[fit].group_id).isdisjoint(rows[~fit].group_id)
                for i, matrix in enumerate(matrices):
                    x, r = matrix[fit], rows[fit].reset_index(drop=True)
                    if mode == "mean_embedding":
                        # Preserve conflicting publisher labels inside mixed-label components.
                        groups = r.groupby(["group_id", "canonical_label"], sort=False).indices
                        means = [x[ids, :-1].mean(axis=0) for ids in groups.values()]
                        r = pd.DataFrame(groups.keys(), columns=["group_id", "canonical_label"])
                        x = feature_matrix(means, r.group_id)
                    model = fit_head(Recipe("logistic_regression", 0.03, "equal_group"), x, r, seed)
                    scores[i, ~fit] = model.predict_proba(matrix[~fit])
            assert np.isfinite(scores).all()
            for name, p in zip(["center", "whole", "blend"], [*scores, scores.mean(0)], strict=True):
                record(mode, name, model.classes_[p.argmax(1)])
            pd.DataFrame(results).to_csv(OUT / "weighting.csv", index=False)
            print(seed, mode, flush=True)


def thumbnail(image):
    image.thumbnail((224, 224))
    stream = io.BytesIO()
    image.save(stream, format="JPEG")
    return (
        '<img alt="review view" src="data:image/jpeg;base64,'
        + base64.b64encode(stream.getvalue()).decode()
        + '">'
    )


def review():
    d = predictions().query("expected_label == @LABEL").copy()
    d["rescue"] = (d.center != LABEL) & (d.whole == LABEL)
    d["reverse"] = (d.center == LABEL) & (d.whole != LABEL)
    d["both_wrong"] = (d.center != LABEL) & (d.whole != LABEL)
    queue = pd.read_csv("data/manifests/reliability_label_review.csv")
    assert set(queue.group_id) == set(d.group_id)
    stats = (
        d.groupby("group_id")[["rescue", "reverse", "both_wrong"]]
        .mean()
        .sort_values("rescue", ascending=False)
    )
    stats.to_csv(OUT / "review_groups.csv")
    d[["group_id", "seed", "image_id", "center", "whole", "blend"]].to_csv(
        OUT / "review_predictions.csv", index=False
    )
    paths = pd.read_csv(PROTOCOL / "memberships.csv").set_index("image_id").relative_path
    html = [
        '<meta charset="utf-8"><title>Telogen training review</title><h1>30 training groups</h1><p>Full photo and exact model crop. Each example maximizes repeated whole-view corrections within its group. Predictions shown in seed order 17, 42, 73. Folder labels await qualified review.</p>'
    ]
    for group, stat in stats.iterrows():
        part = d[d.group_id == group]
        ident = part.groupby("image_id").rescue.sum().idxmax()
        rgb = deep.load_rgb(Path("data/raw/kaggle_hair_diseases") / paths[ident])
        pixels = deep.Backbone.preprocess(rgb).transpose(1, 2, 0) * deep._STD + deep._MEAN
        html += [
            f"<h2>{group}</h2><p>{ident} | whole view corrected {stat.rescue:.1%} of image-seed pairs; reverse {stat.reverse:.1%}.</p>",
            thumbnail(Image.fromarray(rgb)),
            thumbnail(Image.fromarray(np.rint(255 * pixels).clip(0, 255).astype("uint8"))),
        ]
        for view in ["center", "whole", "blend"]:
            html.append(
                f"<p>{view}: " + ", ".join(part[part.image_id == ident].sort_values("seed")[view]) + "</p>"
            )
    Path("data/derived/telogen_training_views.html").write_text("\n".join(html), encoding="utf-8")


def policy(training=BASE):
    from experimental_scin_study import decisions, develop

    from app import engine
    from scalptrack.decision_policy import decide, legacy_policy
    from scalptrack.reliability_metrics import metrics

    rows, matrices = inputs()
    heads = [fit_head(Recipe("logistic_regression", 0.03, training), x, rows, 17) for x in matrices]
    res = engine.load_resources()
    assert res.model_error is None
    backbones = [res.backbone, copy.copy(res.backbone)]
    backbones[1].preprocessing_version = VIEWS[1]
    classes = list(heads[0].classes_)
    assert list(heads[1].classes_) == classes
    scin = ROOT / "scin/external_evaluation_v1"
    active = legacy_policy(res.condition_thresholds, res.ood_threshold)

    def candidate(rgb):
        embeddings = [backbone.embed([rgb]) for backbone in backbones]
        probs = [
            head.predict_proba(feature_matrix(x, np.array(["upload"])))[0]
            for head, x in zip(heads, embeddings, strict=True)
        ]
        return dict(zip(classes, (probs[0] + probs[1]) / 2, strict=True)), float(
            res.bundle["match_scorer"].nearest_similarity(embeddings[0])[0]
        )

    results = {}
    for cohort in ["development", "holdout"]:
        data = pd.read_json(scin / f"{cohort}_scores.jsonl", lines=True)
        assert data.group_id.is_unique
        values = []
        for row in data.itertuples():
            raw = (Path("data/raw/scin") / row.relative_path).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row.file_hash
            if not row.eligible:
                values.append({})
                continue
            score, similarity = candidate(engine.decode_upload(raw))
            np.testing.assert_allclose(similarity, row.similarity, atol=1e-5)
            values.append(score)
        data["blend"] = values
        if cohort == "development":
            frozen = develop(data, classes, "blend")["policy"]
            (OUT / f"{training}_policy.json").write_text(json.dumps(frozen, indent=2))
        for name, rule, family in [("active", active, "legacy_match"), ("blend", frozen, "blend")]:
            pred = decisions(data, rule, family)
            positive = pred.expected_label.isin(classes)
            reported = pred.reported_label.notna()
            results[f"{cohort}_{name}"] = dict(
                metrics=metrics(pred, classes, weighting="equal_group", include_curve=False),
                reports=int(reported.sum()),
                negative_reports=int((~positive & reported).sum()),
                negatives=int((~positive).sum()),
                positive_reports=int((positive & reported).sum()),
                positives=int(positive.sum()),
                correct_reports=int((reported & pred.reported_label.eq(pred.expected_label)).sum()),
                head_agreement=int(
                    sum(
                        bool(v) and max(v, key=v.get) == y
                        for v, y in zip(
                            pred.loc[
                                pred.eligible, family if name == "blend" else "head_probability_uncalibrated"
                            ],
                            pred.loc[pred.eligible, "expected_label"],
                        )
                    )
                ),
            )
    # Warm, end-to-end computation from upload bytes through shared analysis and decision.
    # Leave Streamlit rendering, filesystem reads and one-time model loading outside the timer.
    durations = {"active": [], "blend": []}
    for i, row in enumerate(data.iloc[:21].itertuples()):
        raw = (Path("data/raw/scin") / row.relative_path).read_bytes()
        for name in ["active", "blend"] if i % 2 else ["blend", "active"]:
            start = perf_counter()
            rgb = engine.decode_upload(raw)
            common = engine.analyze_image(rgb, None, None, res.cfg, provenance="real", image_id=row.image_id)
            assert common["status"] != "failed"
            pixels = common["_arrays"]["roi_rgb"]
            if name == "active":
                engine.classify(pixels, res)
            else:
                scores, sim = candidate(pixels)
                decide(scores, {"similarity": sim}, {"eligible": True, "domain": "full_image"}, frozen)
            if i:
                durations[name].append(1000 * (perf_counter() - start))
    results["warm_decode_analysis_decision_ms"] = {
        k: dict(n=len(v), median=np.median(v), p95=np.percentile(v, 95)) for k, v in durations.items()
    }
    (OUT / f"{training}_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["review", "weighting", "policy", "weighted_policy"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2):
        {
            "review": review,
            "weighting": weighting,
            "policy": policy,
            "weighted_policy": lambda: policy("equal_group"),
        }[args.experiment]()
