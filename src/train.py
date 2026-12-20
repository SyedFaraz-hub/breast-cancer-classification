"""Full experiment: baselines -> CV comparison -> tuning -> threshold -> final test.

Run from the project root:
    python -m src.train

Order of steps (the test set is only touched in step 6):
    1. Load data, stratified train/test split.
    2. 5-fold stratified CV of four models on the training set.
    3. Tune the two best models (by CV ROC-AUC) with GridSearchCV.
    4. Pick the final model: best tuned model by CV ROC-AUC.
    5. Choose a decision threshold from out-of-fold training predictions.
    6. Refit on the full training set and evaluate ONCE on the test set.
    7. Save metrics.json and figures.
"""

import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RANDOM_STATE, get_cv, load_data, split_data
from src.evaluate import (
    SCORING,
    choose_threshold,
    compute_metrics,
    compute_permutation_importance,
    confusion_counts,
    plot_confusion_matrix,
    plot_permutation_importance,
    plot_roc_curve,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Recall target on malignant used to choose the decision threshold.
MIN_RECALL = 0.98

# Small grids: the dataset is small, so a few sensible values per
# hyperparameter are enough and keep the run to about a minute.
PARAM_GRIDS = {
    # alpha = regularisation strength (scikit-learn >= 1.10 replaced C with
    # alpha = 1/C). Larger alpha = stronger penalty = simpler model.
    "logistic_regression": {"clf__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "random_forest": {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    },
    "gradient_boosting": {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [2, 3],
    },
}


def build_models():
    """Every model is a Pipeline, so any preprocessing is fitted inside each CV
    training fold only. This is what prevents data leakage: the scaler never
    sees the validation fold or the test set when it learns mean and std.
    """
    return {
        # Always predicts the most frequent class (benign). Any real model
        # must beat this, otherwise it has learned nothing useful.
        "dummy_majority": Pipeline(
            [("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        # Linear model: needs scaled features (regularisation and the solver
        # are sensitive to feature scale), so StandardScaler goes first.
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
            ]
        ),
        # Tree ensembles split on thresholds, so scaling is not needed.
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                )
            ]
        ),
        "gradient_boosting": Pipeline(
            [("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))]
        ),
    }


def summarise_cv(cv_output):
    """Turn cross_validate output into {metric: {mean, std, folds}}."""
    summary = {}
    for metric in SCORING:
        scores = cv_output[f"test_{metric}"]
        summary[metric] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "folds": [float(s) for s in scores],
        }
    return summary


def cross_validate_models(models, X, y, cv):
    results = {}
    for name, model in models.items():
        out = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        results[name] = summarise_cv(out)
    return results


def tune_top_models(models, cv_results, X, y, cv, top_k=2, param_grids=PARAM_GRIDS):
    """Grid-search the top_k models ranked by mean CV ROC-AUC.

    ROC-AUC is used for ranking and tuning because it does not depend on a
    decision threshold; the threshold is chosen later, separately.
    Tuning uses cross-validation on the training set only.
    """
    ranking = sorted(
        (n for n in cv_results if n in param_grids),
        key=lambda n: cv_results[n]["roc_auc"]["mean"],
        reverse=True,
    )
    tuned = {}
    for name in ranking[:top_k]:
        search = GridSearchCV(
            models[name], param_grids[name], scoring="roc_auc", cv=cv, n_jobs=-1
        )
        search.fit(X, y)
        tuned[name] = {
            "estimator": search.best_estimator_,
            "best_params": search.best_params_,
            "best_cv_roc_auc": float(search.best_score_),
        }
    return tuned


def print_table(title, results):
    print(f"\n{title}")
    header = f"{'model':<26}" + "".join(f"{m:>18}" for m in SCORING)
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        cells = "".join(
            f"{res[m]['mean']:>11.3f} ± {res[m]['std']:.3f}" for m in SCORING
        )
        print(f"{name:<26}{cells}")


def main(results_dir=RESULTS_DIR, param_grids=PARAM_GRIDS, n_repeats=30):
    """Run the whole experiment and write metrics.json and figures.

    The arguments only exist so the tests can run a fast version (tiny grids,
    few permutation repeats, temporary folder). Normal use: just main().
    """
    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    cv = get_cv()

    # 1. Data
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # 2. Baselines and untuned models, CV on the training set only
    models = build_models()
    cv_results = cross_validate_models(models, X_train, y_train, cv)
    print_table("5-fold CV on training set (untuned), mean ± std", cv_results)

    # 3. Tune the two best models
    tuned = tune_top_models(
        models, cv_results, X_train, y_train, cv, top_k=2, param_grids=param_grids
    )
    tuned_cv_results = {}
    for name, info in tuned.items():
        print(f"\nBest params for {name}: {info['best_params']}")
        out = cross_validate(
            info["estimator"], X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1
        )
        tuned_cv_results[f"{name}_tuned"] = summarise_cv(out)
    print_table("5-fold CV on training set (tuned), mean ± std", tuned_cv_results)

    # 4. Final model = tuned model with the best mean CV ROC-AUC
    final_name = max(tuned, key=lambda n: tuned_cv_results[f"{n}_tuned"]["roc_auc"]["mean"])
    final_model = clone(tuned[final_name]["estimator"])
    print(f"\nChosen model: {final_name}")

    # 5. Decision threshold from out-of-fold (OOF) probabilities on the
    #    training set. Each training sample gets a probability from a model
    #    that did not see it, so this mimics unseen data without the test set.
    oof_prob = cross_val_predict(
        final_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = choose_threshold(y_train, oof_prob, min_recall=MIN_RECALL)
    print(f"Chosen threshold (OOF recall >= {MIN_RECALL}): {threshold:.4f}")

    # 6. Refit on all training data, evaluate ONCE on the test set
    final_model.fit(X_train, y_train)
    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_default = compute_metrics(y_test, test_prob, threshold=0.5)
    test_chosen = compute_metrics(y_test, test_prob, threshold=threshold)
    print("\nTest set (threshold 0.5):    ", {k: round(v, 4) for k, v in test_default.items()})
    print(f"Test set (threshold {threshold:.3f}):", {k: round(v, 4) for k, v in test_chosen.items()})

    # 7. Save results
    perm = compute_permutation_importance(
        final_model, X_test, y_test, RANDOM_STATE, n_repeats=n_repeats
    )
    feature_names = list(X.columns)
    plot_confusion_matrix(y_test, test_prob, threshold, figures_dir / "confusion_matrix.png")
    plot_roc_curve(y_test, test_prob, figures_dir / "roc_curve.png", name=final_name)
    plot_permutation_importance(perm, feature_names, figures_dir / "permutation_importance.png")

    top_features = sorted(
        zip(feature_names, perm.importances_mean, perm.importances_std),
        key=lambda t: t[1],
        reverse=True,
    )[:10]

    metrics = {
        "setup": {
            "random_state": RANDOM_STATE,
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "n_malignant": int(y.sum()),
            "n_benign": int((y == 0).sum()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "positive_class": "malignant",
        },
        "cv_untuned": cv_results,
        "tuning": {
            name: {
                "param_grid": param_grids[name],
                "best_params": info["best_params"],
                "best_cv_roc_auc": info["best_cv_roc_auc"],
            }
            for name, info in tuned.items()
        },
        "cv_tuned": tuned_cv_results,
        "final_model": final_name,
        "threshold": {
            "rule": f"highest threshold with out-of-fold training recall >= {MIN_RECALL}",
            "value": threshold,
            "oof_train_metrics_at_0.5": compute_metrics(y_train, oof_prob, 0.5),
            "oof_train_metrics_at_chosen": compute_metrics(y_train, oof_prob, threshold),
            "oof_train_confusion_at_0.5": confusion_counts(y_train, oof_prob, 0.5),
            "oof_train_confusion_at_chosen": confusion_counts(y_train, oof_prob, threshold),
        },
        "test": {
            "at_0.5": test_default,
            "at_chosen_threshold": test_chosen,
            "confusion_at_0.5": confusion_counts(y_test, test_prob, 0.5),
            "confusion_at_chosen_threshold": confusion_counts(y_test, test_prob, threshold),
        },
        "permutation_importance_top10": [
            {"feature": f, "mean_auc_drop": float(m), "std": float(s)}
            for f, m, s in top_features
        ],
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved {results_dir / 'metrics.json'} and figures in {figures_dir}")


if __name__ == "__main__":
    main()
