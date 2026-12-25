"""Print the regrouped experimental classifier's top label for a local photo."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scalptrack import deep
from scalptrack.config import load_config

BUNDLE = Path("models/regrouped/combined.npz")
VIEWS = (deep.PREPROCESSING_VERSION, deep.LETTERBOX_VERSION)


def probabilities(bundle, features):
    outputs = []
    for i, x in enumerate(features):
        scaled = (x - bundle[f"mean_{i}"]) / bundle[f"scale_{i}"]
        outputs.append(softmax(scaled @ bundle[f"coef_{i}"].T + bundle[f"bias_{i}"], axis=1))
        similarity = x @ bundle[f"anchors_{i}"].T
        kernel = np.exp(-4 * np.maximum(0, 1 - similarity))
        outputs.append(softmax(8 * (kernel @ bundle[f"dual_{i}"]), axis=1))
    return np.mean(outputs, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config()
    root = Path(cfg["root"])
    with np.load(root / BUNDLE, allow_pickle=False) as bundle:
        backbone = deep.Backbone(
            root / cfg["deep"]["weights_path"], str(bundle["weights_sha256"]), cfg["deep"]["torch_threads"]
        )
        rgb = deep.load_rgb(args.image)
        features = []
        for view in VIEWS:
            backbone.preprocessing_version = view
            emb = backbone.embed([rgb]).astype(np.float16).astype(np.float32)
            features.append(deep.normalise(emb).astype(np.float64))
        print("Experimental top label:", bundle["classes"][probabilities(bundle, features)[0].argmax()])
