"""Corpus-wide candidate retrieval, followed by local geometric verification."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scalptrack.audit import _UnionFind
from scalptrack.deep import normalise
from scalptrack.io_utils import file_sha256

OUT = Path("reports/corpus_regroup")
SOURCE = "kaggle_hair_diseases"
BASE = Path("data/raw") / SOURCE
FROZEN = Path("outputs/results/reliability/phase3/protocol/memberships.csv")


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    rows = pd.read_csv(f"data/manifests/{SOURCE}_manifest.csv").sort_values("image_id").reset_index(drop=True)
    old = pd.read_csv(FROZEN).set_index("image_id")
    rows["old_group"] = rows.image_id.map(old.group_id)
    rows["old_split"] = rows.image_id.map(old.split_v2)
    rows["eligible"] = rows.old_split.notna()
    uf = _UnionFind(len(rows))
    for field in ["old_group", "duplicate_group_id", "file_hash"]:
        for members in rows.groupby(field).indices.values():
            for i in members[1:]:
                uf.union(members[0], i)
    with np.load(f"data/derived/{SOURCE}_mobilenet_v2.npz") as cache:
        idx = pd.Index(cache["image_id"]).get_indexer(rows.image_id)
        assert min(idx) >= 0 and rows.file_hash.tolist() == cache["file_hash"][idx].tolist()
        emb = normalise(cache["emb"][idx].astype("float32"))
    for row in rows.itertuples():
        assert file_sha256(BASE / row.relative_path) == row.file_hash
    groups = np.array([uf.find(i) for i in range(len(rows))])
    edges = {}
    for start in range(0, len(rows), 96):
        similarity = emb[start : start + 96] @ emb.T
        for offset, vec in enumerate(similarity):
            i = start + offset
            vec[groups == groups[i]] = -2
            # Eight nearest external photos for every image, across all labels/splits.
            for j in np.argpartition(vec, -8)[-8:]:
                key = tuple(sorted((groups[i], groups[j])))
                pair = tuple(sorted((i, int(j))))
                bucket = edges.setdefault(key, {})
                bucket[pair] = float(vec[j])
    # Prior independently verified targets are included, and retrieval recall recorded.
    known = pd.read_csv("reports/photo_group_experiments/flagged_pairs.csv")
    ix = pd.Series(rows.index, index=rows.image_id)
    retrieved = set(edges)
    for row in known.itertuples():
        i, j = ix[row.left_image], ix[row.right_image]
        key = tuple(sorted((groups[i], groups[j])))
        edges.setdefault(key, {})[tuple(sorted((i, j)))] = 2.0
    sift = cv2.SIFT_create(nfeatures=450)

    @lru_cache(maxsize=800)
    def features(i, flip):
        gray = cv2.imread(str(BASE / rows.relative_path.iat[i]), cv2.IMREAD_GRAYSCALE)
        scale = min(1, 400 / max(gray.shape))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if flip:
            gray = cv2.flip(gray, 1)
        kp, desc = sift.detectAndCompute(gray, None)
        return np.float32([p.pt for p in kp]), desc, gray.size

    matcher = cv2.BFMatcher()
    evidence = []
    records = [(key, sorted(bucket, key=bucket.get, reverse=True)[:2]) for key, bucket in edges.items()]
    records.sort(key=lambda z: -max(edges[z[0]].values()))
    for key, pairs in records:
        if uf.find(key[0]) == uf.find(key[1]):
            continue
        for i, j in pairs:
            xy, di, area = features(i, False)
            accepted = False
            for flip in [False, True]:
                uv, dj, area2 = features(j, flip)
                if di is None or dj is None or len(dj) < 2:
                    continue
                matches = [a for a, b in matcher.knnMatch(di, dj, k=2) if a.distance < 0.72 * b.distance]
                if len(matches) < 18:
                    continue
                a = np.float32([xy[m.queryIdx] for m in matches])
                b = np.float32([uv[m.trainIdx] for m in matches])
                transform, mask = cv2.estimateAffine2D(a, b, ransacReprojThreshold=2.5)
                if transform is None:
                    continue
                inside = mask.ravel().astype(bool)
                spread = min(
                    cv2.contourArea(cv2.convexHull(pts[inside])) / size
                    for pts, size in [(a, area), (b, area2)]
                )
                if inside.sum() >= 18 and inside.mean() >= 0.65 and spread >= 0.12:
                    uf.union(i, j)
                    evidence.append(
                        dict(
                            left=rows.image_id[i],
                            right=rows.image_id[j],
                            inliers=int(inside.sum()),
                            matches=len(matches),
                            spread=spread,
                            flipped=flip,
                        )
                    )
                    accepted = True
                    break
            if accepted:
                break
    rows["group_id"] = [f"photo_{uf.find(i):05d}" for i in range(len(rows))]
    rows[["image_id", "canonical_label", "group_id", "old_group", "old_split", "eligible"]].to_csv(
        OUT / "memberships.csv", index=False
    )
    pd.DataFrame(evidence).to_csv(OUT / "merge_evidence.csv", index=False)
    print(
        "candidate group pairs",
        len(records),
        "accepted links",
        len(evidence),
        "retrieved flagged group pairs",
        sum(
            tuple(sorted((groups[ix[r.left_image]], groups[ix[r.right_image]]))) in retrieved
            for r in known.itertuples()
        ),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        audit()
