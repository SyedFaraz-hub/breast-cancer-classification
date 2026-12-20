"""Fast sanity tests. They do not run the full experiment (no grid search)."""

import numpy as np
import pytest
from sklearn.model_selection import cross_validate

from src.data import RANDOM_STATE, get_cv, load_data, split_data
from src.evaluate import SCORING, choose_threshold, compute_metrics
from src.train import build_models


@pytest.fixture(scope="module")
def data():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    return X, y, X_train, X_test, y_train, y_test


def test_data_shape_and_no_missing_values(data):
    X, y, *_ = data
    assert X.shape == (569, 30)
    assert len(y) == 569
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0


def test_labels_are_binary_with_malignant_as_positive(data):
    _, y, *_ = data
    assert set(y.unique()) == {0, 1}
    # The dataset has 212 malignant and 357 benign tumours.
    assert int(y.sum()) == 212
    assert int((y == 0).sum()) == 357


def test_split_is_stratified(data):
    _, y, X_train, X_test, y_train, y_test = data
    assert len(X_train) + len(X_test) == len(y)
    # Class ratio stays (almost) the same in train and test.
    assert abs(y_train.mean() - y.mean()) < 0.01
    assert abs(y_test.mean() - y.mean()) < 0.01


@pytest.mark.parametrize("name", list(build_models()))
def test_every_pipeline_fits_and_predicts(data, name):
    _, _, X_train, X_test, y_train, _ = data
    model = build_models()[name].fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    assert pred.shape == (len(X_test),)
    assert set(np.unique(pred)) <= {0, 1}
    assert np.all((prob >= 0) & (prob <= 1))


def test_metrics_are_between_0_and_1(data):
    _, _, X_train, X_test, y_train, y_test = data
    model = build_models()["logistic_regression"].fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    for threshold in (0.2, 0.5, 0.8):
        metrics = compute_metrics(y_test, prob, threshold)
        assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
        assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_results_are_reproducible_with_fixed_seed():
    X, y = load_data()
    # Same seed -> identical split.
    split_a = split_data(X, y)
    split_b = split_data(X, y)
    assert split_a[0].index.equals(split_b[0].index)

    X_train, X_test, y_train, _ = split_a
    # Same seed -> identical predictions from a randomised model.
    prob_a = build_models()["random_forest"].fit(X_train, y_train).predict_proba(X_test)
    prob_b = build_models()["random_forest"].fit(X_train, y_train).predict_proba(X_test)
    np.testing.assert_array_equal(prob_a, prob_b)

    # Same seed -> identical cross-validation scores.
    model = build_models()["logistic_regression"]
    cv_a = cross_validate(model, X_train, y_train, cv=get_cv(), scoring=SCORING)
    cv_b = cross_validate(model, X_train, y_train, cv=get_cv(), scoring=SCORING)
    np.testing.assert_array_equal(cv_a["test_roc_auc"], cv_b["test_roc_auc"])
    assert RANDOM_STATE == 42


def test_choose_threshold_meets_recall_target():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    y_prob = np.clip(y_true * 0.6 + rng.normal(0.2, 0.2, size=200), 0, 1)
    for target in (0.9, 0.95, 0.98, 1.0):
        t = choose_threshold(y_true, y_prob, min_recall=target)
        assert 0.0 <= t <= 1.0
        assert compute_metrics(y_true, y_prob, t)["recall"] >= target
