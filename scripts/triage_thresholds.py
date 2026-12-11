"""Validation-only operating point selection (not probability calibration)."""
import numpy as np


def select_threshold(labels, scores, target_sensitivity=0.9):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or not len(labels):
        raise ValueError('Expected equally sized non-empty one-dimensional arrays')
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Expected binary labels and finite probability scores')
    if not 0 < target_sensitivity <= 1:
        raise ValueError('Target sensitivity must be in (0,1]')
    positives = scores[labels == 1]
    if not len(positives) or not (labels == 0).any():
        raise ValueError('Validation data must contain both classes')
    # Descending order gives the largest threshold satisfying recall, which
    # maximizes specificity subject to the empirical sensitivity constraint.
    for threshold in np.unique(positives)[::-1]:
        if (positives >= threshold).mean() >= target_sensitivity:
            return float(threshold)
    raise RuntimeError('No validation threshold found')
