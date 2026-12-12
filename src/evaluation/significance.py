"""
Statistics for the evaluation report: bootstrap confidence intervals and paired significance tests.

All functions work on per-image 0/1 arrays of the SAME test images, so they can be computed from the per-image
predictions that src.evaluation.evaluate saves (predictions.csv.gz). Only numpy and the standard library are used
(plus scikit-learn for the ROC-AUC interval).

    bootstrap_mean_ci(x)            mean of a 0/1 array (accuracy) with a percentile interval
    bootstrap_ratio_ci(num, den)    sum(num) / sum(den) with a percentile interval (attack success rate)
    bootstrap_diff_ci(a, b)         mean(a) - mean(b) for paired arrays (difference in accuracy of two models)
    bootstrap_auc_ci(labels, probs) ROC-AUC with a percentile interval
    mcnemar_exact(b, c)             two-sided exact McNemar test on the discordant counts
    holm_adjust(p_values)           Holm-Bonferroni adjusted p-values (family-wise error control)

Images are resampled with replacement; every call is seeded, so the same inputs always give the same interval.
"""

from math import comb

import numpy as np

N_BOOT = 2000
ALPHA = 0.05


def _indices(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _percentiles(samples, alpha):
    return float(np.nanpercentile(samples, 100 * alpha / 2)), float(np.nanpercentile(samples, 100 * (1 - alpha / 2)))


def bootstrap_mean_ci(values, n_boot=N_BOOT, seed=0, alpha=ALPHA):
    """(mean, low, high) of a 1-D array."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    samples = values[_indices(len(values), n_boot, seed)].mean(axis=1)
    return float(values.mean()), *_percentiles(samples, alpha)


def bootstrap_ratio_ci(numerator, denominator, n_boot=N_BOOT, seed=0, alpha=ALPHA):
    """(sum(num) / sum(den), low, high); resamples images, so the denominator varies too."""
    numerator, denominator = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    if len(numerator) == 0 or denominator.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = _indices(len(numerator), n_boot, seed)
    num, den = numerator[idx].sum(axis=1), denominator[idx].sum(axis=1)
    samples = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return float(numerator.sum() / denominator.sum()), *_percentiles(samples, alpha)


def bootstrap_diff_ci(a, b, n_boot=N_BOOT, seed=0, alpha=ALPHA):
    """(mean(a) - mean(b), low, high) for paired 0/1 arrays of equal length."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_mean_ci(diff, n_boot, seed, alpha)


def bootstrap_auc_ci(labels, probs, n_boot=500, seed=0, alpha=ALPHA):
    """(auc, low, high); resamples that contain a single class are skipped."""
    from sklearn.metrics import roc_auc_score

    labels, probs = np.asarray(labels), np.asarray(probs)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan"), float("nan")
    samples = []
    for idx in _indices(len(labels), n_boot, seed):
        if len(np.unique(labels[idx])) == 2:
            samples.append(roc_auc_score(labels[idx], probs[idx]))
    return float(roc_auc_score(labels, probs)), *_percentiles(samples, alpha)


def mcnemar_exact(b, c):
    """
    Two-sided exact McNemar test. b = images model A got right and model B wrong, c = the opposite.
    Under H0 the discordant images split 50/50, so the p-value is a binomial tail.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, in the order of the input."""
    p_values = list(p_values)
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
