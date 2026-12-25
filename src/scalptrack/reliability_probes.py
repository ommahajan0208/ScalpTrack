"""Held-group geometry/perturbation probes requiring explicit human ROI annotations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from scalptrack.deep import LETTERBOX_VERSION, PREPROCESSING_VERSION, Backbone, load_rgb
from scalptrack.io_utils import validate_roi
from scalptrack.reliability_training import feature_matrix


def perturbations(rgb):
    image = Image.fromarray(rgb)
    border = rgb.copy()
    width = max(1, round(min(rgb.shape[:2]) * .05))
    border[:width] = border[-width:] = 128
    border[:, :width] = border[:, -width:] = 128
    return {'roi': rgb, 'lighting_minus': np.asarray(ImageEnhance.Brightness(image).enhance(.9)),
            'lighting_plus': np.asarray(ImageEnhance.Brightness(image).enhance(1.1)),
            'blur': np.asarray(image.filter(ImageFilter.GaussianBlur(radius=1))), 'border_occlusion': border}


def lesion_visibility(shape, lesion_xyxy, geometry):
    """Fraction of a human lesion rectangle retained by the geometry (not clinical visibility)."""
    height, width = shape[:2]
    x0, y0, x1, y1 = validate_roi(shape, lesion_xyxy)
    if geometry == LETTERBOX_VERSION:
        return 1.0
    if geometry != PREPROCESSING_VERSION:
        raise ValueError('Unsupported geometry')
    scale = 256 / min(width, height)
    scaled_w, scaled_h = max(224, round(width * scale)), max(224, round(height * scale))
    left, top = (scaled_w - 224) // 2, (scaled_h - 224) // 2
    bounds = (left * width / scaled_w, top * height / scaled_h,
              (left + 224) * width / scaled_w, (top + 224) * height / scaled_h)
    intersection = max(0, min(x1, bounds[2]) - max(x0, bounds[0])) * max(0, min(y1, bounds[3]) - max(y0, bounds[1]))
    return float(intersection / ((x1 - x0) * (y1 - y0)))


class ReviewedROIProbes:
    """Only annotated frozen TRAIN IDs; the caller supplies their held-fold estimator."""

    def __init__(self, cfg, annotations, memberships):
        required = {'image_id', 'roi_xyxy', 'lesion_xyxy', 'review_status', 'reviewer', 'annotation_provenance'}
        if not required <= set(annotations):
            raise ValueError(f'ROI annotations require {sorted(required)}')
        if annotations.empty or annotations.image_id.duplicated().any():
            raise ValueError('Unique nonempty reviewed ROI records required')
        if set(annotations.review_status) != {'qualified_reviewed'} or annotations[['reviewer', 'annotation_provenance']].isna().any().any():
            raise ValueError('Qualified review and provenance are required')
        if any(not isinstance(value, str) or not value.strip()
               for col in ('reviewer', 'annotation_provenance') for value in annotations[col]):
            raise ValueError('Qualified reviewer and annotation provenance must be nonempty')
        train = memberships[memberships.split_v2 == 'train']
        if not set(annotations.image_id) <= set(train.image_id):
            raise ValueError('Probes may use only frozen TRAIN IDs')
        self.annotations = annotations.set_index('image_id')
        self.cfg = cfg
        self.base = Path(cfg['root']) / cfg['datasets']['sources'][cfg['datasets']['primary']]['dir']
        self.backbones = {}

    def __call__(self, model, held_rows, geometry):
        if geometry not in self.backbones:
            self.backbones[geometry] = Backbone(Path(self.cfg['root']) / self.cfg['deep']['weights_path'],
                                               self.cfg['deep']['weights_sha256'], self.cfg['deep'].get('torch_threads'),
                                               preprocessing_version=geometry)
        backbone = self.backbones[geometry]
        output = []
        for row in held_rows.itertuples():
            if row.image_id not in self.annotations.index:
                continue
            annotation = self.annotations.loc[row.image_id]
            rgb = load_rgb(self.base / row.relative_path)
            x0, y0, x1, y1 = validate_roi(rgb.shape, tuple(json.loads(annotation.roi_xyxy)))
            roi = rgb[y0:y1, x0:x1]
            if min(roi.shape[:2]) < 128:
                raise ValueError('Reviewed ROI is below the classification minimum')
            lesion = tuple(json.loads(annotation.lesion_xyxy))  # native decoded-image coordinates
            validate_roi(rgb.shape, lesion)
            if not (x0 <= lesion[0] < lesion[2] <= x1 and y0 <= lesion[1] < lesion[3] <= y1):
                raise ValueError('Lesion annotation must be wholly within the reviewed ROI')
            local_lesion = (lesion[0] - x0, lesion[1] - y0, lesion[2] - x0, lesion[3] - y0)
            images = {'full_image': rgb, **perturbations(roi)}
            features = feature_matrix(backbone.embed(list(images.values())), [row.group_id] * len(images))
            probabilities = model.predict_proba(features)
            predicted = model.classes_[probabilities.argmax(axis=1)]
            for i, name in enumerate(images):
                output.append({'image_id': row.image_id, 'group_id': row.group_id, 'expected_label': row.canonical_label,
                               'probe': name, 'geometry': geometry, 'reported_label': str(predicted[i]),
                               'agrees_with_roi': bool(predicted[i] == predicted[1]),
                               'probabilities': probabilities[i].tolist(),
                               'lesion_rectangle_fraction_retained': lesion_visibility(rgb.shape, lesion, geometry) if name == 'full_image'
                                   else lesion_visibility(roi.shape, local_lesion, geometry),
                               'annotation_provenance': annotation.annotation_provenance})
        return output
