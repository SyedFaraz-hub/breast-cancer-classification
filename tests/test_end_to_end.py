"""End-to-end smoke test: run the whole experiment in a fast mode.

Uses tiny hyperparameter grids, few permutation repeats and a temporary
folder, so it checks that every step runs and every output file is written,
without the ~1 minute cost of the real run (and without touching results/).
"""

import json

import pytest

from src.train import main

FAST_GRIDS = {
    "logistic_regression": {"clf__alpha": [1.0]},
    "random_forest": {"clf__n_estimators": [50]},
    "gradient_boosting": {"clf__n_estimators": [50]},
}

METRIC_NAMES = {"accuracy", "precision", "recall", "f1", "roc_auc"}


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    main(results_dir=out, param_grids=FAST_GRIDS, n_repeats=2)
    return out


def test_all_output_files_are_written(results_dir):
    assert (results_dir / "metrics.json").is_file()
    for name in ("confusion_matrix.png", "roc_curve.png", "permutation_importance.png"):
        figure = results_dir / "figures" / name
        assert figure.is_file()
        assert figure.stat().st_size > 1000  # a real image, not an empty file


def test_metrics_json_has_expected_content(results_dir):
    metrics = json.loads((results_dir / "metrics.json").read_text())

    assert metrics["setup"]["n_samples"] == 569
    assert metrics["setup"]["train_size"] + metrics["setup"]["test_size"] == 569
    assert set(metrics["cv_untuned"]) == {
        "dummy_majority",
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }
    # Exactly two models are tuned, and the final model is one of them.
    assert len(metrics["tuning"]) == 2
    assert metrics["final_model"] in metrics["tuning"]

    threshold = metrics["threshold"]["value"]
    assert 0.0 <= threshold <= 1.0
    # The chosen threshold meets the recall target on the training data.
    assert metrics["threshold"]["oof_train_metrics_at_chosen"]["recall"] >= 0.98

    for key in ("at_0.5", "at_chosen_threshold"):
        test_metrics = metrics["test"][key]
        assert set(test_metrics) == METRIC_NAMES
        assert all(0.0 <= v <= 1.0 for v in test_metrics.values())

    # Confusion matrix counts add up to the test set size.
    counts = metrics["test"]["confusion_at_chosen_threshold"]
    assert sum(counts.values()) == metrics["setup"]["test_size"]
