"""
Statistical analysis of the saved per-image predictions (results/evaluation/<tag>/predictions.csv.gz).

    confidence_intervals.csv     per model and setting: accuracy and attack success rate with 95 % bootstrap intervals
    significance_vs_baseline.csv per model that has a baseline (the model whose tag is its architecture name): paired
                                 comparison with the baseline on the SAME test images, for every setting both have:
                                 accuracy difference with a bootstrap interval, exact McNemar p-value, Holm-adjusted p-value

Images are the unit of resampling; every interval is seeded, so reports are reproducible. A setting is
(relation, attack, setting, source model): relation is clean, corruption, self (white-box) or transfer.
Adversarial images of a 'self' setting differ between models (each is attacked with its own gradients), but they are
still paired through the clean test image they come from.
"""

import csv
import gzip

import numpy as np

from src.evaluation.significance import (
    bootstrap_auc_ci, bootstrap_diff_ci, bootstrap_mean_ci, bootstrap_ratio_ci, holm_adjust, mcnemar_exact,
)
from src.utils.seed import stable_seed

CI_FIELDS = ["model", "relation", "attack", "setting", "source_model", "n", "accuracy", "accuracy_ci_low",
             "accuracy_ci_high", "attack_success_rate", "asr_ci_low", "asr_ci_high"]
SIGNIFICANCE_FIELDS = ["model", "baseline", "relation", "attack", "setting", "source_model", "n_paired",
                       "model_accuracy", "baseline_accuracy", "difference", "difference_ci_low", "difference_ci_high",
                       "model_only_correct", "baseline_only_correct", "p_value", "p_value_holm", "significant"]


def load_predictions(path):
    """{(relation, attack, setting, source_model): {image: (label, clean_prob, perturbed_prob)}} of one model."""
    groups = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["relation"], row["attack"], row["setting"], row["source_model_tag"])
            groups.setdefault(key, {})[row["image"]] = (
                int(row["label"]), float(row["clean_prob_real"]), float(row["perturbed_prob_real"]))
    return groups


def _arrays(group, images=None):
    """(labels, clean_ok, ok) aligned on sorted image names (or on the given ones)."""
    images = sorted(group) if images is None else images
    labels = np.array([group[i][0] for i in images])
    clean_ok = (np.array([group[i][1] for i in images]) >= 0.5).astype(int) == labels
    ok = (np.array([group[i][2] for i in images]) >= 0.5).astype(int) == labels
    return labels, clean_ok, ok


def _f(value):
    return "" if value != value else f"{value:.6f}"


def confidence_intervals(predictions, n_boot):
    rows = []
    for model, groups in predictions.items():
        for key in sorted(groups):
            relation, attack, setting, source = key
            _, clean_ok, ok = _arrays(groups[key])
            seed = stable_seed("ci", model, *key)
            acc, lo, hi = bootstrap_mean_ci(ok, n_boot, seed)
            asr = asr_lo = asr_hi = float("nan")
            if relation in ("self", "transfer", "corruption"):
                asr, asr_lo, asr_hi = bootstrap_ratio_ci(clean_ok & ~ok, clean_ok, n_boot, seed + 1)
            rows.append({"model": model, "relation": relation, "attack": attack, "setting": setting,
                         "source_model": source, "n": len(ok), "accuracy": _f(acc), "accuracy_ci_low": _f(lo),
                         "accuracy_ci_high": _f(hi), "attack_success_rate": _f(asr), "asr_ci_low": _f(asr_lo),
                         "asr_ci_high": _f(asr_hi)})
    return rows


def clean_interval_table(predictions, models, split, n_boot):
    """Header and rows: clean accuracy and ROC-AUC with intervals per model (for the markdown report)."""
    header = ["model", "n", "accuracy", "accuracy 95 % CI", "ROC-AUC", "ROC-AUC 95 % CI"]
    rows = []
    for model in models:
        group = predictions.get(model, {}).get(("clean", "clean", split, ""))
        if not group:
            continue
        images = sorted(group)
        labels, _, ok = _arrays(group, images)
        probs = np.array([group[i][2] for i in images])
        seed = stable_seed("clean", model)
        acc, lo, hi = bootstrap_mean_ci(ok, n_boot, seed)
        auc, auc_lo, auc_hi = bootstrap_auc_ci(labels, probs, min(n_boot, 500), seed + 1)
        rows.append([model, len(ok), f"{acc:.4f}", f"[{lo:.4f}, {hi:.4f}]", f"{auc:.4f}", f"[{auc_lo:.4f}, {auc_hi:.4f}]"])
    return header, rows


def significance_vs_baseline(predictions, architectures, n_boot, alpha=0.05):
    """Paired comparison of every model with the baseline of its architecture."""
    rows = []
    for model, groups in sorted(predictions.items()):
        baseline = architectures.get(model)
        if not baseline or baseline == model or baseline not in predictions:
            continue
        model_rows = []
        for key in sorted(set(groups) & set(predictions[baseline])):
            images = sorted(set(groups[key]) & set(predictions[baseline][key]))
            if not images:
                continue
            _, _, a = _arrays(groups[key], images)
            _, _, b = _arrays(predictions[baseline][key], images)
            only_model, only_base = int((a & ~b).sum()), int((~a & b).sum())
            diff, lo, hi = bootstrap_diff_ci(a, b, n_boot, stable_seed("diff", model, baseline, *key))
            model_rows.append({
                "model": model, "baseline": baseline, "relation": key[0], "attack": key[1], "setting": key[2],
                "source_model": key[3], "n_paired": len(images), "model_accuracy": _f(a.mean()),
                "baseline_accuracy": _f(b.mean()), "difference": _f(diff), "difference_ci_low": _f(lo),
                "difference_ci_high": _f(hi), "model_only_correct": only_model, "baseline_only_correct": only_base,
                "p_value": mcnemar_exact(only_model, only_base),
            })
        adjusted = holm_adjust([r["p_value"] for r in model_rows])
        for r, p_adj in zip(model_rows, adjusted):
            r["p_value_holm"] = f"{p_adj:.6f}"
            r["significant"] = p_adj < alpha
            r["p_value"] = f"{r['p_value']:.6f}"
        rows += model_rows
    return rows


def significance_summary(rows):
    """Per model: in how many settings it is significantly better / worse than its baseline (Holm-adjusted)."""
    header = ["model", "baseline", "settings compared", "significantly better", "significantly worse", "not significant"]
    out = []
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        better = sum(1 for r in mine if r["significant"] and float(r["difference"]) > 0)
        worse = sum(1 for r in mine if r["significant"] and float(r["difference"]) < 0)
        out.append([model, mine[0]["baseline"], len(mine), better, worse, len(mine) - better - worse])
    return header, out


def analyse(eval_dir, clean, models, split, n_boot):
    """Load every predictions file and compute everything the report needs. Returns None if there are none."""
    predictions = {}
    for tag in models:
        path = eval_dir / tag / "predictions.csv.gz"
        if path.exists():
            predictions[tag] = load_predictions(path)
    if not predictions:
        return None

    architectures = {c["model_tag"]: c["architecture"] for c in clean}
    significance = significance_vs_baseline(predictions, architectures, n_boot)
    return {
        "models": list(predictions),
        "intervals": confidence_intervals(predictions, n_boot),
        "clean_intervals": clean_interval_table(predictions, list(predictions), split, n_boot),
        "significance": significance,
        "significance_summary": significance_summary(significance),
        "clean_significance": [r for r in significance if r["relation"] == "clean"],
    }


def plot_clean_intervals(clean_intervals, path, plt):
    header, rows = clean_intervals
    if not rows:
        return
    tags = [r[0] for r in rows]
    acc = [float(r[2]) for r in rows]
    low = [float(r[3].strip("[]").split(",")[0]) for r in rows]
    high = [float(r[3].strip("[]").split(",")[1]) for r in rows]
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(tags)), 4))
    ax.errorbar(range(len(tags)), acc, yerr=[[a - l for a, l in zip(acc, low)], [h - a for a, h in zip(acc, high)]],
                fmt="o", capsize=4)
    ax.set_xticks(range(len(tags)), tags, rotation=30, ha="right")
    ax.set_ylabel("clean test accuracy (95 % bootstrap CI)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
