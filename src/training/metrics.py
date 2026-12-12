"""Classification metrics. Computed once per epoch on the validation set, never per batch."""

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from src.utils.io import CLASS_NAMES


def classification_metrics(labels, probs, threshold=0.5):
    """
    labels: ints (0 = fake, 1 = real); probs: probability of class 1 (real).

    precision / recall / f1 refer to the positive class (real); per_class gives both classes.
    confusion_matrix rows = true class, columns = predicted class, in the order [fake, real].
    roc_auc is None when only one class is present.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    both_classes = len(np.unique(labels)) == 2

    return {
        "accuracy": float((preds == labels).mean()),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "roc_auc": float(roc_auc_score(labels, probs)) if both_classes else None,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
    }
