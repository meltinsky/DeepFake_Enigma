"""Experiment folders, history and plots for training runs."""

import csv
import json
import os
import re

import yaml

HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc",
    "val_precision", "val_recall", "val_f1", "val_roc_auc", "epoch_seconds",
    "train_seconds", "val_seconds", "elapsed_seconds",
]

STATE_FILE = "training_state.json"

# Written only by runs with adversarial validation (defense.adversarial_training.robust_validation).
OPTIONAL_HISTORY_FIELDS = ["val_adv_loss", "val_adv_acc", "val_score", "adv_epsilon_255", "train_adv_acc"]

def read_training_state(model_dir):
    """training_state.json of a run ({} if it does not exist): status, stop_reason, epochs, elapsed seconds."""
    path = model_dir / STATE_FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_training_state(model_dir, data):
    """Atomic write, so a crash never leaves a half-written state file."""
    from datetime import datetime

    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / STATE_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({**data, "updated": datetime.now().isoformat(timespec="seconds")}, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def create_experiment_dir(results_dir):
    """results_dir/experiment_NNN with the next free number, plus a plots/ subfolder."""
    results_dir.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in results_dir.iterdir():
        match = re.fullmatch(r"experiment_(\d+)", path.name)
        if match:
            numbers.append(int(match.group(1)))
    experiment_dir = results_dir / f"experiment_{max(numbers, default=0) + 1:03d}"
    (experiment_dir / "plots").mkdir(parents=True)
    return experiment_dir


def save_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def write_history(path, history):
    """Rewrite history.csv from the in-memory list (so a resumed run never duplicates rows)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = HISTORY_FIELDS + [k for k in OPTIONAL_HISTORY_FIELDS if any(k in row for row in history)]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)


def plot_history(history, plots_dir):
    """Loss and accuracy curves (train vs validation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    for name, train_key, val_key in (
        ("loss_curve.png", "train_loss", "val_loss"),
        ("accuracy_curve.png", "train_acc", "val_acc"),
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, [row[train_key] for row in history], marker="o", label="train")
        ax.plot(epochs, [row[val_key] for row in history], marker="o", label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(train_key.replace("train_", ""))
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / name, dpi=120)
        plt.close(fig)
