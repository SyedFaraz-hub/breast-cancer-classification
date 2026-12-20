"""Metrics, decision-threshold selection and plots."""

import math

import matplotlib

matplotlib.use("Agg")  # draw to files only; works on CI machines without a display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Scorers used by cross_validate. Precision has zero_division=0 because the
# majority-class baseline never predicts "malignant", so its precision is 0/0
# (undefined); we report it as 0 instead of raising a warning.
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Compute the five metrics from predicted probabilities of malignancy.

    A sample is predicted malignant when its probability >= threshold.
    ROC-AUC uses the raw probabilities, so it does not depend on the threshold.
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def confusion_counts(y_true, y_prob, threshold):
    """Return TN, FP, FN, TP as plain ints (malignant is the positive class)."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def choose_threshold(y_true, y_prob, min_recall=0.98):
    """Pick the highest threshold whose recall on malignant is >= min_recall.

    Why: missing a malignant tumour (false negative) is far more costly than a
    false alarm, which only leads to further tests. So we first guarantee a
    recall target and then, among the thresholds that meet it, take the highest
    one, because a higher threshold gives fewer false alarms (better precision).

    How: to reach the target we must catch at least k = ceil(min_recall * P)
    of the P malignant samples. Sorting the malignant probabilities from high
    to low, the k-th one is the highest threshold that still catches k of them.

    This must be called on out-of-fold probabilities from the TRAINING set,
    never on the test set, otherwise the test score would be optimistic.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pos_probs = np.sort(y_prob[y_true == 1])[::-1]  # malignant probs, high -> low
    k = math.ceil(min_recall * len(pos_probs))
    k = min(max(k, 1), len(pos_probs))
    return float(pos_probs[k - 1])


def plot_confusion_matrix(y_true, y_prob, threshold, path):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["benign", "malignant"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"Test set confusion matrix\n(threshold = {threshold:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true, y_prob, path, name="model"):
    # Drawn by hand so the legend shows AUC to 3 decimals (the default label
    # rounds to 2, which would display 0.996 as a misleading "1.00").
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="chance")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("Test set ROC curve (malignant = positive)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compute_permutation_importance(model, X, y, random_state, n_repeats=30):
    """How much does ROC-AUC drop when one feature's values are shuffled?

    A large drop means the model relies on that feature. Unlike tree-based
    "feature_importances_", this works for any model and is measured on data
    the model was not trained on.
    """
    return permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=random_state
    )


def plot_permutation_importance(result, feature_names, path, top_n=15):
    order = result.importances_mean.argsort()[::-1][:top_n][::-1]  # biggest on top
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.boxplot(
        result.importances[order].T,
        orientation="horizontal",
        tick_labels=[feature_names[i] for i in order],
    )
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title(f"Permutation importance on the test set (top {top_n})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
