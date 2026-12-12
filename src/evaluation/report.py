"""
Comparison tables and plots from the evaluation results of several models.

Reads  results/evaluation/<model_tag>/{clean.json, robustness.csv, blackbox.csv, backdoor.csv, efficiency.json}
       (src.evaluation.evaluate), results/training/<model_tag>/experiment_*/history.csv and
       Data/Sanitized_dat/*/*/summary.json
Writes results/evaluation/report/:
    clean_summary.csv          clean test metrics per model
    robustness_all.csv         every robustness result of every model (long format)
    corruption_table.csv       accuracy per corruption level (rows) and model (columns)
    adversarial_table.csv      accuracy per attack setting and source model (rows) and evaluated model (columns)
    blackbox_summary.csv       black-box attacks per model: success rate, queries, perturbation size, time
    confidence_intervals.csv   accuracy and attack success rate of every model and setting with 95 % bootstrap intervals
    significance_vs_baseline.csv  paired comparison of every model with its baseline (McNemar, Holm-adjusted, bootstrap CI)
    clean_accuracy_ci.png      clean accuracy with confidence intervals
    backdoor_summary.csv       backdoor attack success rate per model
    sanitization_summary.csv   detection quality of every sanitization run (suspects, precision, recall, seconds)
    sanitized_vs_poisoned.csv  each sanitized model next to the poisoned model it was cleaned from
    efficiency_table.csv       parameters, size, inference time, FLOPs, training time and overhead vs the baseline
    summary_table.csv          one row per model: clean, mean corruption, mean self/transfer adversarial accuracy,
                               attack success rates, backdoor ASR
    corruption_accuracy.png    accuracy vs corruption level, one line per model
    adversarial_accuracy.png   accuracy vs epsilon (strongest setting), one line per source -> evaluated model
    transferability_<attack>.png  source x evaluated model matrix at the strongest setting of that attack
    blackbox_success.png, blackbox_queries.png   black-box success rate and queries to success per attack and model
    backdoor_asr.png           attack success rate per model next to the clean baseline
    confusion_matrices.png     clean confusion matrix of every model
    efficiency.png             inference time and training time per epoch
    summary.png                grouped bars of summary_table.csv
    report.md                  the final experiment report: datasets and counts, training runs, results, figures

Run:
    python -m src.evaluation.report
"""

import argparse
import csv
import json
from pathlib import Path

from src.utils.paths import DATA_ROOT, RESULTS_DIR

EVAL_DIR = RESULTS_DIR / "evaluation"
TRAINING_DIR = RESULTS_DIR / "training"


def num(value, default=float("nan")):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def load_results(eval_dir):
    clean, robustness, backdoor, blackbox, efficiency = [], [], [], [], []
    for folder in sorted(p for p in eval_dir.iterdir() if p.is_dir() and p.name != "report"):
        if (folder / "clean.json").exists():
            clean.append(json.loads((folder / "clean.json").read_text(encoding="utf-8")))
        if (folder / "robustness.csv").exists():
            robustness += read_csv(folder / "robustness.csv")
        if (folder / "backdoor.csv").exists():
            backdoor += read_csv(folder / "backdoor.csv")
        if (folder / "blackbox.csv").exists():
            blackbox += read_csv(folder / "blackbox.csv")
        if (folder / "efficiency.json").exists():
            efficiency.append(json.loads((folder / "efficiency.json").read_text(encoding="utf-8")))
    return clean, robustness, backdoor, blackbox, efficiency


def fmt(value):
    return "" if value != value else f"{value:.4f}"      # NaN -> empty


def mean(values):
    values = [v for v in values if v == v]
    return sum(values) / len(values) if values else float("nan")


# =========================================================
# TABLES
# =========================================================

def clean_table(clean):
    header = ["model_tag", "architecture", "n", "accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = [[c["model_tag"], c["architecture"], c["n"], fmt(c["accuracy"]), fmt(c["precision"]),
             fmt(c["recall"]), fmt(c["f1"]), fmt(num(c.get("roc_auc")))] for c in clean]
    return header, rows


def corruption_table(clean, robustness, models):
    rows = [r for r in robustness if r["category"] == "corruption"]
    cells = {(r["attack"], num(r["level"]), r["eval_model_tag"]): num(r["perturbed_accuracy"]) for r in rows}
    keys = sorted({(r["attack"], num(r["level"])) for r in rows})
    table = [["Clean", "", *[fmt(next((c["accuracy"] for c in clean if c["model_tag"] == m), float("nan")))
                           for m in models]]]
    for attack, level in keys:
        table.append([attack, level, *[fmt(cells.get((attack, level, m), float("nan"))) for m in models]])
    return ["attack", "level", *models], table


def adversarial_rows(robustness):
    return [r for r in robustness if r["category"] == "evasion"]


def setting_key(r):
    return (r["attack"], num(r["level"]), num(r["iterations"], 0.0), num(r["decay"], 0.0), r["setting"])


def adversarial_table(robustness, models):
    rows = adversarial_rows(robustness)
    cells = {(setting_key(r), r["source_model_tag"], r["eval_model_tag"]): num(r["perturbed_accuracy"]) for r in rows}
    keys = sorted({(setting_key(r), r["source_model_tag"]) for r in rows}, key=lambda k: (k[0][0], k[0][1:4], k[1]))
    table = [[k[0][0], k[0][4], k[1], *[fmt(cells.get((k[0], k[1], m), float("nan"))) for m in models]] for k in keys]
    return ["attack", "setting", "source_model", *models], table


def strongest(rows):
    """Per attack: the rows of the strongest iterative setting (most iterations, then largest decay)."""
    best = {}
    for r in rows:
        key = r["attack"]
        score = (num(r["iterations"], 0.0), num(r["decay"], 0.0))
        best[key] = max(best.get(key, score), score)
    return [r for r in rows if (num(r["iterations"], 0.0), num(r["decay"], 0.0)) == best[r["attack"]]]


def summary_table(clean, robustness, backdoor, models, blackbox=()):
    header = ["model_tag", "clean_accuracy", "mean_corruption_accuracy", "mean_self_adversarial_accuracy",
              "mean_transfer_adversarial_accuracy", "backdoor_asr", "backdoor_clean_target_rate",
              "mean_self_attack_success_rate", "mean_blackbox_success_rate"]
    rows = []
    for m in models:
        mine = [r for r in robustness if r["eval_model_tag"] == m]
        rows.append([
            m,
            fmt(next((c["accuracy"] for c in clean if c["model_tag"] == m), float("nan"))),
            fmt(mean([num(r["perturbed_accuracy"]) for r in mine if r["relation"] == "corruption"])),
            fmt(mean([num(r["perturbed_accuracy"]) for r in mine if r["relation"] == "self"])),
            fmt(mean([num(r["perturbed_accuracy"]) for r in mine if r["relation"] == "transfer"])),
            fmt(mean([num(b["attack_success_rate"]) for b in backdoor if b["eval_model_tag"] == m])),
            fmt(mean([num(b["clean_target_rate"]) for b in backdoor if b["eval_model_tag"] == m])),
            fmt(mean([num(r.get("attack_success_rate")) for r in mine if r["relation"] == "self"])),
            fmt(mean([num(b["attack_success_rate"]) for b in blackbox if b["eval_model_tag"] == m])),
        ])
    return header, rows


BLACKBOX_COLUMNS = ["eval_model_tag", "attack", "oracle", "epsilon_255", "max_queries", "n", "n_attacked",
                    "clean_accuracy", "adversarial_accuracy", "attack_success_rate",
                    "attack_success_rate_within_eps", "mean_queries", "median_queries", "mean_queries_successful",
                    "mean_linf_255", "mean_l2", "mean_time_seconds"]

METHOD_TAGS = {"label_flipping": "labelflip", "backdoor": "backdoor"}   # naming convention of the run names


def blackbox_table(blackbox):
    return BLACKBOX_COLUMNS, [[b.get(c, "") for c in BLACKBOX_COLUMNS] for b in blackbox]


def training_seconds(training_dir, tag):
    """(mean seconds per epoch, epochs) of the latest training experiment of a run, or (nan, 0)."""
    histories = sorted(Path(training_dir).glob(f"{tag}/experiment_*/history.csv"))
    if not histories:
        return float("nan"), 0
    seconds = [num(r.get("epoch_seconds")) for r in read_csv(histories[-1])]
    return mean(seconds), len([s for s in seconds if s == s])


def load_sanitization(data_root):
    """summary.json of every sanitization run (Data/Sanitized_dat/<method>/rate_<r>/)."""
    base = Path(data_root) / "Sanitized_dat"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base.glob("*/*/summary.json"))] \
        if base.exists() else []


def sanitization_table(summaries):
    header = ["method", "rate_percent", "feature_source", "images", "suspects", "suspect_fraction", "poisoned_images",
              "precision", "recall", "detection_seconds"]
    rows = []
    for s in summaries:
        g = s.get("ground_truth") or {}
        rows.append([s["method"], s["rate_percent"], s["feature_source"], s["images"], s["suspects"],
                     fmt(s["suspect_fraction"]), g.get("poisoned_images", ""), fmt(num(g.get("precision"))),
                     fmt(num(g.get("recall"))), s["detection_seconds"]])
    return header, rows


def sanitization_seconds(summaries, tag):
    """Detection time of the sanitization run behind a model tag named <arch>_sanitized_<method>_<rate>."""
    for s in summaries:
        if tag.endswith(f"sanitized_{METHOD_TAGS[s['method']]}_{s['rate_percent']:g}"):
            return s["detection_seconds"]
    return float("nan")


def sanitized_vs_poisoned(clean, backdoor, models, summaries):
    """Each model named ..._sanitized_<x> next to the model ..._<x> it was cleaned from (same architecture and rate)."""
    def clean_of(tag, key):
        return next((c[key] for c in clean if c["model_tag"] == tag), float("nan"))

    def backdoor_of(tag, key):
        return next((num(b[key]) for b in backdoor if b["eval_model_tag"] == tag), float("nan"))

    header = ["poisoned_model", "sanitized_model", "clean_accuracy_poisoned", "clean_accuracy_sanitized",
              "clean_f1_poisoned", "clean_f1_sanitized", "backdoor_asr_poisoned", "backdoor_asr_sanitized",
              "clean_target_rate_poisoned", "clean_target_rate_sanitized", "detection_seconds"]
    rows = []
    for tag in models:
        if "_sanitized_" not in tag:
            continue
        base = tag.replace("_sanitized_", "_")
        if base not in models:
            continue
        rows.append([
            base, tag,
            fmt(clean_of(base, "accuracy")), fmt(clean_of(tag, "accuracy")),
            fmt(clean_of(base, "f1")), fmt(clean_of(tag, "f1")),
            fmt(backdoor_of(base, "attack_success_rate")), fmt(backdoor_of(tag, "attack_success_rate")),
            fmt(backdoor_of(base, "clean_target_rate")), fmt(backdoor_of(tag, "clean_target_rate")),
            fmt(sanitization_seconds(summaries, tag)),
        ])
    return header, rows


def efficiency_table(clean, efficiency, training_dir, summaries):
    """
    Size, speed and cost. Overhead = ratio to the baseline model of the same architecture (the model whose
    tag equals the architecture name); training overhead uses the mean seconds per epoch of the latest
    training experiment, plus the detection time for sanitized models.
    """
    arch = {c["model_tag"]: c["architecture"] for c in clean}
    by_tag = {e["model_tag"]: e for e in efficiency}
    header = ["model_tag", "architecture", "parameters_millions", "checkpoint_file_mb", "inference_ms_per_image_fp32",
              "latency_ms_single_image_fp32", "gflops_per_image", "peak_inference_memory_mb",
              "train_seconds_per_epoch", "train_overhead_vs_baseline", "inference_overhead_vs_baseline",
              "sanitization_detection_seconds"]
    rows = []
    for tag in sorted(by_tag):
        e = by_tag[tag]
        base = arch.get(tag)
        base_e = by_tag.get(base) if base else None
        train_s, _ = training_seconds(training_dir, tag)
        base_train_s, _ = training_seconds(training_dir, base) if base else (float("nan"), 0)
        infer, base_infer = e["inference_ms_per_image_fp32"], (base_e or {}).get("inference_ms_per_image_fp32")
        rows.append([
            tag, base or "", e["parameters_millions"], e["checkpoint_file_mb"], infer,
            e["latency_ms_single_image_fp32"], "" if e.get("gflops_per_image") is None else e["gflops_per_image"],
            e.get("peak_inference_memory_mb", ""),
            "" if train_s != train_s else f"{train_s:.1f}",
            "" if train_s != train_s or base_train_s != base_train_s else f"{train_s / base_train_s:.2f}",
            "" if not base_infer else f"{infer / base_infer:.2f}",
            fmt(sanitization_seconds(summaries, tag)),
        ])
    return header, rows


# =========================================================
# PLOTS
# =========================================================

def plot_corruptions(robustness, models, path, plt):
    rows = [r for r in robustness if r["category"] == "corruption"]
    attacks = sorted({r["attack"] for r in rows})
    if not attacks:
        return
    cols = min(3, len(attacks))
    fig, axes = plt.subplots((len(attacks) + cols - 1) // cols, cols, figsize=(4.5 * cols, 3.6 * ((len(attacks) + cols - 1) // cols)),
                             squeeze=False)
    for ax, attack in zip(axes.flat, attacks):
        for m in models:
            pts = sorted((num(r["level"]), num(r["perturbed_accuracy"])) for r in rows
                         if r["attack"] == attack and r["eval_model_tag"] == m)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=m)
        ax.set_title(attack)
        ax.set_xlabel("level")
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(attacks):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_adversarial(robustness, path, plt):
    rows = strongest(adversarial_rows(robustness))
    attacks = sorted({r["attack"] for r in rows})
    if not attacks:
        return
    cols = min(2, len(attacks))
    n_rows = (len(attacks) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(6 * cols, 4 * n_rows), squeeze=False)
    for ax, attack in zip(axes.flat, attacks):
        pairs = sorted({(r["source_model_tag"], r["eval_model_tag"]) for r in rows if r["attack"] == attack})
        for src, ev in pairs:
            pts = sorted((num(r["level"]), num(r["perturbed_accuracy"])) for r in rows
                         if r["attack"] == attack and r["source_model_tag"] == src and r["eval_model_tag"] == ev)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    linestyle="-" if src == ev else "--", label=f"{src} -> {ev}")
        ax.set_title(attack)
        ax.set_xlabel("epsilon (1/255)")
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(attacks):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_transferability(robustness, report_dir, plt):
    rows = strongest(adversarial_rows(robustness))
    for attack in sorted({r["attack"] for r in rows}):
        mine = [r for r in rows if r["attack"] == attack]
        max_eps = max(num(r["level"]) for r in mine)
        mine = [r for r in mine if num(r["level"]) == max_eps]
        sources = sorted({r["source_model_tag"] for r in mine})
        evals = sorted({r["eval_model_tag"] for r in mine})
        if len(sources) < 2 and len(evals) < 2:
            continue
        cell = {(r["source_model_tag"], r["eval_model_tag"]): num(r["perturbed_accuracy"]) for r in mine}
        grid = [[cell.get((s, e), float("nan")) for e in evals] for s in sources]

        fig, ax = plt.subplots(figsize=(1.6 * len(evals) + 2, 1.0 * len(sources) + 2))
        image = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(evals)), evals, rotation=30, ha="right")
        ax.set_yticks(range(len(sources)), sources)
        ax.set_xlabel("evaluated model")
        ax.set_ylabel("adversarial examples generated with")
        ax.set_title(f"{attack}, epsilon {max_eps:g}/255: accuracy")
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if v == v:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(report_dir / f"transferability_{attack}.png", dpi=130)
        plt.close(fig)


def plot_backdoor(backdoor, path, plt):
    if not backdoor:
        return
    tags = [b["eval_model_tag"] for b in backdoor]
    x = range(len(tags))
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(tags)), 4))
    ax.bar([i - 0.2 for i in x], [num(b["attack_success_rate"]) for b in backdoor], width=0.4, label="triggered (ASR)")
    ax.bar([i + 0.2 for i in x], [num(b["clean_target_rate"]) for b in backdoor], width=0.4, label="clean baseline")
    ax.set_xticks(list(x), tags, rotation=30, ha="right")
    ax.set_ylabel("share of non-target images predicted as target")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(rows, path, plt):
    if not rows:
        return
    labels = ["clean", "corruption (mean)", "adversarial self (mean)", "adversarial transfer (mean)"]
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(rows)), 4.5))
    width = 0.2
    for k, label in enumerate(labels):
        ax.bar([i + (k - 1.5) * width for i in range(len(rows))], [num(r[k + 1], 0.0) for r in rows],
               width=width, label=label)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=30, ha="right")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_blackbox(blackbox, report_dir, plt):
    """Success rate and mean queries to success: one group of bars per attack, one bar per model."""
    if not blackbox:
        return
    attacks = sorted({b["attack"] for b in blackbox})
    models = sorted({b["eval_model_tag"] for b in blackbox})
    for metric, ylabel, filename, ylim in (
            ("attack_success_rate", "attack success rate", "blackbox_success.png", 1.02),
            ("mean_queries_successful", "mean queries until success", "blackbox_queries.png", None)):
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(attacks) * max(1, len(models) / 3)), 4.5))
        width = 0.8 / len(models)
        for k, model in enumerate(models):
            values = [next((num(b[metric]) for b in blackbox if b["attack"] == a and b["eval_model_tag"] == model),
                           float("nan")) for a in attacks]
            ax.bar([i + (k - (len(models) - 1) / 2) * width for i in range(len(attacks))],
                   [0.0 if v != v else v for v in values], width=width, label=model)
        ax.set_xticks(range(len(attacks)), attacks)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(0, ylim)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(report_dir / filename, dpi=130)
        plt.close(fig)


def plot_confusion(clean, path, plt):
    """Clean confusion matrix of every model (rows = true class, columns = predicted class; fake, real)."""
    import numpy as np

    if not clean:
        return
    cols = min(4, len(clean))
    n_rows = (len(clean) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(3.2 * cols, 3.2 * n_rows), squeeze=False)
    for ax, c in zip(axes.flat, clean):
        cm = np.array(c["confusion_matrix"], dtype=float)
        ax.imshow(cm / cm.sum(axis=1, keepdims=True).clip(min=1), vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        color="white" if cm[i, j] / max(cm[i].sum(), 1) > 0.5 else "black")
        ax.set_xticks([0, 1], ["fake", "real"])
        ax.set_yticks([0, 1], ["fake", "real"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(c["model_tag"], fontsize=9)
    for ax in list(axes.flat)[len(clean):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_efficiency(header, rows, path, plt):
    if not rows:
        return
    tags = [r[0] for r in rows]
    columns = [("inference_ms_per_image_fp32", "inference (ms / image, fp32)"),
               ("train_seconds_per_epoch", "training (s / epoch)")]
    fig, axes = plt.subplots(1, 2, figsize=(max(8, 1.4 * len(tags)), 4.2))
    for ax, (column, title) in zip(axes, columns):
        values = [num(r[header.index(column)], 0.0) for r in rows]
        ax.bar(range(len(tags)), values)
        ax.set_xticks(range(len(tags)), tags, rotation=40, ha="right", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =========================================================
# MARKDOWN REPORT
# =========================================================
def md_table(header, rows):
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def dataset_counts(data_root):
    """Image counts per generated dataset, from every metadata.csv under Corrupted/Adversarial/Poisoned_dat."""
    rows = []
    for kind, folder in (("corruption", "Corrupted_dat"), ("adversarial", "Adversarial_dat"),
                         ("poisoned", "Poisoned_dat")):
        base = data_root / folder
        if not base.exists():
            continue
        for meta in sorted(base.rglob("metadata.csv")):
            counts, poisoned = {}, {}
            for r in read_csv(meta):
                key = (r.get("attack", ""), r.get("model_tag", ""), r["output_relative_path"].split("/")[0],
                       r.get("split", ""))
                counts[key] = counts.get(key, 0) + 1
                if r.get("poisoned") == "True":
                    poisoned[key] = poisoned.get(key, 0) + 1
            for key in sorted(counts):
                rows.append([kind, key[0], key[1] or "-", key[2], key[3], counts[key],
                             poisoned.get(key, "") if kind == "poisoned" else ""])
    return ["type", "method", "source model", "setting", "split", "images", "poisoned"], rows


def training_runs(training_dir):
    """One row per training experiment (results/training/<run>/experiment_NNN/metrics.json)."""
    rows = []
    if not training_dir.exists():
        return [], rows
    for path in sorted(training_dir.glob("*/experiment_*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        cfg = m.get("config", {})
        defense = cfg.get("defense") or {}
        defenses = [name for name, d in defense.items() if (d or {}).get("enabled")]
        rows.append([path.parent.parent.name, path.parent.name, m.get("model"), m.get("epochs_completed"),
                     m.get("best_epoch"), fmt(num(m.get("best_val_acc"))), m.get("seed"),
                     cfg.get("data", {}).get("train_root", ""), ", ".join(defenses) or "none",
                     m.get("device")])
    return ["run", "experiment", "model", "epochs", "best epoch", "best val acc", "seed", "train root",
            "defenses", "device"], rows


def write_markdown(report_dir, clean, robustness, backdoor, models, data_root, training_dir, split,
                   blackbox=(), sanitization=(), comparison_header=(), comparison_rows=(),
                   efficiency_header=(), efficiency_rows=(), stats=None):
    from datetime import datetime

    sections = ["# DeepFake Enigma - experiment report",
                f"Generated {datetime.now().isoformat(timespec='seconds')} from the results in `{report_dir.parent}` "
                f"(split: `{split}`). Models evaluated: {', '.join(f'`{m}`' for m in models)}."]

    header, rows = dataset_counts(data_root)
    sections += ["## Datasets and counts", md_table(header, rows) if rows else "_No generated datasets found._"]

    header, rows = training_runs(training_dir)
    sections += ["## Training runs", md_table(header, rows) if rows else "_No training results found._"]

    sections += ["## Clean performance", md_table(*clean_table(clean))]

    header, rows = corruption_table(clean, robustness, models)
    sections += ["## Corruption robustness (accuracy)",
                 md_table(header, rows) if len(rows) > 1 else "_No corruption results._"]

    header, rows = adversarial_table(robustness, models)
    sections += ["## Adversarial robustness and transferability (accuracy)",
                 "Rows: attack setting and the model that generated the examples; columns: evaluated model. "
                 "Equal source and evaluated model = white-box (`self`), different = transfer.",
                 md_table(header, rows) if rows else "_No adversarial results._"]

    if blackbox:
        sections += ["## Black-box attacks",
                     "Query-only attacks against each model (`score` oracle: class probabilities; `label` oracle: "
                     "predicted label only). Only images the model classifies correctly are attacked. "
                     "`attack_success_rate`: the saved 8-bit image is misclassified; `..._within_eps`: ... and its "
                     "L-infinity size is within the budget (the boundary attack does not enforce it). Perturbation sizes "
                     "are averages over the successful attacks (L-infinity in 1/255 units, L2 in [0, 1] pixel units).",
                     md_table(*blackbox_table(blackbox))]

    if backdoor:
        header = list(backdoor[0])
        sections += ["## Backdoor",
                     "`attack_success_rate`: share of non-target triggered images predicted as the target class; "
                     "`clean_target_rate` is the same share on the clean images.",
                     md_table(header, [list(b.values()) for b in backdoor])]

    if sanitization:
        sections += ["## Data sanitization",
                     "Detection quality against the poisoning metadata (precision / recall of the suspects).",
                     md_table(*sanitization_table(sanitization))]
    if comparison_rows:
        sections += ["### Sanitized model vs the poisoned model it was cleaned from",
                     md_table(comparison_header, comparison_rows)]

    if efficiency_rows:
        sections += ["## Model size, inference time and computational overhead",
                     "Overhead columns are ratios to the baseline of the same architecture (1.00 = same cost).",
                     md_table(efficiency_header, efficiency_rows)]

    header, rows = summary_table(clean, robustness, backdoor, models, blackbox)
    sections += ["## Summary", md_table(header, rows)]

    if stats:
        sections += ["## Statistical analysis",
                     "Computed from the per-image predictions on the test images. Intervals are 95 % percentile bootstrap "
                     "intervals (images resampled with replacement). Differences with the baseline are paired on the same "
                     "images; `p` is an exact McNemar test, adjusted with Holm's method over all settings of a model. "
                     "A model is only called better or worse than its baseline where the adjusted p-value is below 0.05.",
                     "### Clean accuracy and ROC-AUC", md_table(*stats["clean_intervals"])]
        if stats["clean_significance"]:
            rows = [[r["model"], r["baseline"], r["model_accuracy"], r["baseline_accuracy"],
                     f"{float(r['difference']):+.4f} [{float(r['difference_ci_low']):+.4f}, {float(r['difference_ci_high']):+.4f}]",
                     r["model_only_correct"], r["baseline_only_correct"], r["p_value_holm"],
                     "yes" if r["significant"] else "no"] for r in stats["clean_significance"]]
            sections += ["### Clean accuracy against the baseline",
                         md_table(["model", "baseline", "accuracy", "baseline accuracy", "difference [95 % CI]",
                                   "only model right", "only baseline right", "p (Holm)", "significant"], rows)]
        if stats["significance_summary"][1]:
            sections += ["### Over all settings (corruptions, attacks, clean)",
                         md_table(*stats["significance_summary"]),
                         "Full tables: `significance_vs_baseline.csv` and `confidence_intervals.csv`."]

    figures = [p.name for p in sorted(report_dir.glob("*.png"))]
    if figures:
        sections += ["## Figures"] + [f"![{name}]({name})" for name in figures]

    sections += ["## Reproducibility",
                 "Seeds, hyperparameters and defenses of every training run are stored in the `config` of its "
                 "`metrics.json` and in `Models/<run>/config.yaml`; generated datasets carry their seed and "
                 "settings in `metadata.csv`; the raw dataset integrity is checked with "
                 "`python -m src.evaluation.verify_datasets --raw-manifest check`."]
    (report_dir / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


# =========================================================
# MAIN
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Aggregate evaluation results into tables and plots.")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR,
                        help="Folder with one sub-folder per evaluated model. Default: results/evaluation.")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="Bootstrap resamples for the confidence intervals. Default: 2000.")
    parser.add_argument("--no-stats", action="store_true",
                        help="Skip the confidence intervals and significance tests.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Data folder used for the dataset counts. Default: Data.")
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR,
                        help="Training results folder. Default: results/training.")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test",
                        help="Split of the generated datasets to report. Default: test.")
    args = parser.parse_args()

    if not args.eval_dir.exists():
        raise FileNotFoundError(f"{args.eval_dir} not found; run src.evaluation.evaluate first.")
    clean, robustness, backdoor, blackbox, efficiency = load_results(args.eval_dir)
    robustness = [r for r in robustness if r.get("split") == args.split]
    blackbox = [b for b in blackbox if b.get("split") == args.split]
    if not clean:
        raise RuntimeError("No evaluation results found (expected <model_tag>/clean.json).")

    report_dir = args.eval_dir / "report"
    models = [c["model_tag"] for c in clean]
    sanitization = load_sanitization(args.data_root)

    write_csv(report_dir / "clean_summary.csv", *clean_table(clean))
    if robustness:
        write_csv(report_dir / "robustness_all.csv", list(robustness[0]), [list(r.values()) for r in robustness])
    write_csv(report_dir / "corruption_table.csv", *corruption_table(clean, robustness, models))
    write_csv(report_dir / "adversarial_table.csv", *adversarial_table(robustness, models))
    if blackbox:
        write_csv(report_dir / "blackbox_summary.csv", *blackbox_table(blackbox))
    if backdoor:
        write_csv(report_dir / "backdoor_summary.csv", list(backdoor[0]), [list(b.values()) for b in backdoor])
    if sanitization:
        write_csv(report_dir / "sanitization_summary.csv", *sanitization_table(sanitization))
    comparison_header, comparison_rows = sanitized_vs_poisoned(clean, backdoor, models, sanitization)
    if comparison_rows:
        write_csv(report_dir / "sanitized_vs_poisoned.csv", comparison_header, comparison_rows)
    efficiency_header, efficiency_rows = efficiency_table(clean, efficiency, args.training_dir, sanitization)
    if efficiency_rows:
        write_csv(report_dir / "efficiency_table.csv", efficiency_header, efficiency_rows)
    summary_header, summary_rows = summary_table(clean, robustness, backdoor, models, blackbox)
    write_csv(report_dir / "summary_table.csv", summary_header, summary_rows)

    stats = None
    if not args.no_stats:
        from src.evaluation import analysis

        stats = analysis.analyse(args.eval_dir, clean, models, args.split, args.bootstrap)
        if stats:
            analysis.write_rows(report_dir / "confidence_intervals.csv", analysis.CI_FIELDS, stats["intervals"])
            analysis.write_rows(report_dir / "significance_vs_baseline.csv", analysis.SIGNIFICANCE_FIELDS,
                                stats["significance"])
        else:
            print("No predictions.csv.gz found; confidence intervals and significance tests skipped "
                  "(evaluate the models again to create them).")

    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_corruptions(robustness, models, report_dir / "corruption_accuracy.png", plt)
        plot_adversarial(robustness, report_dir / "adversarial_accuracy.png", plt)
        plot_transferability(robustness, report_dir, plt)
        plot_blackbox(blackbox, report_dir, plt)
        plot_backdoor(backdoor, report_dir / "backdoor_asr.png", plt)
        plot_confusion(clean, report_dir / "confusion_matrices.png", plt)
        if stats:
            analysis.plot_clean_intervals(stats["clean_intervals"], report_dir / "clean_accuracy_ci.png", plt)
        plot_efficiency(efficiency_header, efficiency_rows, report_dir / "efficiency.png", plt)
        plot_summary(summary_rows, report_dir / "summary.png", plt)

    write_markdown(report_dir, clean, robustness, backdoor, models, args.data_root, args.training_dir, args.split,
                   blackbox, sanitization, comparison_header, comparison_rows, efficiency_header, efficiency_rows, stats)

    print(f"Models: {models}")
    print(f"Report written to {report_dir}")
    for row in summary_rows:
        print("  " + " | ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
