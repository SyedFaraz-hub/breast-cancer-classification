"""Data loading and splitting.

The Breast Cancer Wisconsin (Diagnostic) dataset ships with scikit-learn,
so no download is needed. Each row is one tumour; the 30 numeric features
describe cell nuclei measured from a digitised image of a fine needle
aspirate (radius, texture, smoothness, ...: mean, standard error and
"worst" value of each).
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split

# One seed for everything (split, CV folds, models) so results are reproducible.
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5


def load_data():
    """Return features X (DataFrame) and labels y (Series) with malignant = 1.

    scikit-learn encodes the target as 0 = malignant, 1 = benign. We flip it so
    that the *positive* class is malignant. This matters: precision, recall and
    F1 are computed for the positive class, and the clinically important
    question is "how many malignant tumours do we catch?" (recall on malignant).
    """
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data
    y = (1 - bunch.target).rename("malignant")
    return X, y


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split.

    stratify=y keeps the malignant/benign ratio (about 37% / 63%) the same in
    both parts, which matters on a small dataset. The test set is put aside
    and only used once, at the very end, for the chosen model.
    """
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def get_cv(n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """Stratified K-fold splitter used for every cross-validation step.

    Using the same folds for all models makes their scores directly comparable.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


if __name__ == "__main__":
    X, y = load_data()
    print(f"X shape: {X.shape}")
    print(f"Malignant: {int(y.sum())}, Benign: {int((y == 0).sum())}")
    print(f"Missing values: {int(X.isna().sum().sum())}")
