"""
Comparison tables and plots from the evaluation results of several models.

Reads  results/evaluation/<model_tag>/{clean.json, robustness.csv, backdoor.csv}   (src.evaluation.evaluate)
Writes results/evaluation/report/:
    clean_summary.csv          clean validation metrics per model
    robustness_all.csv         every robustness result of every model (long format)
    corruption_table.csv       accuracy per corruption level (rows) and model (columns)
    adversarial_table.csv      accuracy per attack setting and source model (rows) and evaluated model (columns)
    backdoor_summary.csv       backdoor attack success rate per model
    summary_table.csv          one row per model: clean, mean corruption, mean self/transfer adversarial accuracy, ASR
    corruption_accuracy.png    accuracy vs corruption level, one line per model
    adversarial_accuracy.png   accuracy vs epsilon (strongest setting), one line per source -> evaluated model
    transferability_<attack>.png  source x evaluated model matrix at the strongest setting of that attack
    backdoor_asr.png           attack success rate per model next to the clean baseline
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
    clean, robustness, backdoor = [], [], []
    for folder in sorted(p for p in eval_dir.iterdir() if p.is_dir() and p.name != "report"):
        if (folder / "clean.json").exists():
            clean.append(json.loads((folder / "clean.json").read_text(encoding="utf-8")))
        if (folder / "robustness.csv").exists():
            robustness += read_csv(folder / "robustness.csv")
        if (folder / "backdoor.csv").exists():
            backdoor += read_csv(folder / "backdoor.csv")
    return clean, robustness, backdoor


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


def summary_table(clean, robustness, backdoor, models):
    header = ["model_tag", "clean_accuracy", "mean_corruption_accuracy", "mean_self_adversarial_accuracy",
              "mean_transfer_adversarial_accuracy", "backdoor_asr", "backdoor_clean_target_rate"]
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


def write_markdown(report_dir, clean, robustness, backdoor, models, data_root, training_dir, split):
    from datetime import datetime

    sections = ["# DeepFake Enigma - experiment report",
                f"Generated {datetime.now().isoformat(timespec='seconds')} from the results in `{report_dir.parent}` "
                f"(robustness split: `{split}`). Models evaluated: {', '.join(f'`{m}`' for m in models)}."]

    header, rows = dataset_counts(data_root)
    sections += ["## Datasets and counts", md_table(header, rows) if rows else "_No generated datasets found._"]

    header, rows = training_runs(training_dir)
    sections += ["## Training runs", md_table(header, rows) if rows else "_No training results found._"]

    sections += ["## Clean validation performance", md_table(*clean_table(clean))]

    header, rows = corruption_table(clean, robustness, models)
    sections += ["## Corruption robustness (accuracy)",
                 md_table(header, rows) if len(rows) > 1 else "_No corruption results._"]

    header, rows = adversarial_table(robustness, models)
    sections += ["## Adversarial robustness and transferability (accuracy)",
                 "Rows: attack setting and the model that generated the examples; columns: evaluated model. "
                 "Equal source and evaluated model = white-box (`self`), different = transfer.",
                 md_table(header, rows) if rows else "_No adversarial results._"]

    if backdoor:
        header = list(backdoor[0])
        sections += ["## Backdoor",
                     "`attack_success_rate`: share of non-target triggered images predicted as the target class; "
                     "`clean_target_rate` is the same share on the clean images.",
                     md_table(header, [list(b.values()) for b in backdoor])]

    header, rows = summary_table(clean, robustness, backdoor, models)
    sections += ["## Summary", md_table(header, rows)]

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
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Data folder used for the dataset counts. Default: Data.")
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR,
                        help="Training results folder. Default: results/training.")
    parser.add_argument("--split", choices=["train", "valid"], default="valid",
                        help="Split of the generated datasets to report. Default: valid.")
    args = parser.parse_args()

    if not args.eval_dir.exists():
        raise FileNotFoundError(f"{args.eval_dir} not found; run src.evaluation.evaluate first.")
    clean, robustness, backdoor = load_results(args.eval_dir)
    robustness = [r for r in robustness if r.get("split") == args.split]
    if not clean:
        raise RuntimeError("No evaluation results found (expected <model_tag>/clean.json).")

    report_dir = args.eval_dir / "report"
    models = [c["model_tag"] for c in clean]

    write_csv(report_dir / "clean_summary.csv", *clean_table(clean))
    if robustness:
        write_csv(report_dir / "robustness_all.csv", list(robustness[0]), [list(r.values()) for r in robustness])
    write_csv(report_dir / "corruption_table.csv", *corruption_table(clean, robustness, models))
    write_csv(report_dir / "adversarial_table.csv", *adversarial_table(robustness, models))
    if backdoor:
        write_csv(report_dir / "backdoor_summary.csv", list(backdoor[0]), [list(b.values()) for b in backdoor])
    summary_header, summary_rows = summary_table(clean, robustness, backdoor, models)
    write_csv(report_dir / "summary_table.csv", summary_header, summary_rows)

    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_corruptions(robustness, models, report_dir / "corruption_accuracy.png", plt)
        plot_adversarial(robustness, report_dir / "adversarial_accuracy.png", plt)
        plot_transferability(robustness, report_dir, plt)
        plot_backdoor(backdoor, report_dir / "backdoor_asr.png", plt)
        plot_summary(summary_rows, report_dir / "summary.png", plt)

    write_markdown(report_dir, clean, robustness, backdoor, models, args.data_root, args.training_dir, args.split)

    print(f"Models: {models}")
    print(f"Report written to {report_dir}")
    for row in summary_rows:
        print("  " + " | ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
