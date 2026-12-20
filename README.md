# Breast Cancer Classification

![CI](https://github.com/SyedFaraz-hub/breast-cancer-classification/actions/workflows/ci.yml/badge.svg)

Predicting whether a breast tumour is malignant or benign using scikit-learn.

I built this project to practise a complete ML workflow: start with a baseline, compare models with cross-validation, tune them, pick a decision threshold, and only then test the final model once on data it has never seen.

## Problem

Each tumour is described by 30 measurements of its cell nuclei. The goal is to predict whether it is malignant.

The two kinds of mistakes are not equally bad. Calling a malignant tumour benign (a false negative) can delay treatment. Calling a benign tumour malignant (a false positive) usually just means more tests. So I care most about recall on the malignant class.

## Dataset

Breast Cancer Wisconsin (Diagnostic), loaded with `sklearn.datasets.load_breast_cancer`, so nothing needs to be downloaded.

- 569 tumours, 30 numeric features, no missing values
- 212 malignant and 357 benign
- Features describe the size, shape and texture of cell nuclei in a needle biopsy image

scikit-learn labels malignant as 0. I flipped the labels so malignant = 1. That way precision and recall are about catching malignant tumours.

## Method

1. Split the data 80/20 into train (455) and test (114), keeping the same class ratio in both (stratified, seed 42). The test set is not used until the very end.
2. Compared four models with 5-fold stratified cross-validation on the training set:
   - a dummy model that always predicts the most common class (benign)
   - logistic regression
   - random forest
   - gradient boosting
3. Put every model inside a scikit-learn `Pipeline`. For logistic regression the scaler is part of the pipeline, so it only learns from the training folds. This avoids data leakage.
4. Tuned the two best models (by ROC-AUC) with `GridSearchCV`, using cross-validation only.
5. Chose a decision threshold using out-of-fold predictions on the training set (explained below).
6. Trained the final model on the whole training set and evaluated it once on the test set.

## Results

All numbers below come from running the code. Full values are in [`results/metrics.json`](results/metrics.json).

### Cross-validation (training set, 5 folds, mean ± std)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (always benign) | 0.626 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Logistic regression | 0.974 ± 0.015 | 0.977 ± 0.028 | 0.953 ± 0.040 | 0.964 ± 0.021 | 0.996 ± 0.005 |
| Random forest | 0.960 ± 0.016 | 0.958 ± 0.022 | 0.935 ± 0.039 | 0.946 ± 0.023 | 0.988 ± 0.007 |
| Gradient boosting | 0.967 ± 0.014 | 0.965 ± 0.021 | 0.947 ± 0.034 | 0.955 ± 0.020 | 0.991 ± 0.005 |
| Logistic regression (tuned) | 0.974 ± 0.015 | 0.977 ± 0.028 | 0.953 ± 0.040 | 0.964 ± 0.021 | 0.996 ± 0.005 |
| Gradient boosting (tuned) | 0.971 ± 0.009 | 0.976 ± 0.022 | 0.947 ± 0.022 | 0.961 ± 0.012 | 0.993 ± 0.005 |

What this shows:

- The dummy model gets 62.6% accuracy without finding a single malignant tumour. That is why accuracy alone is not enough here.
- Tuning did not change logistic regression: the best setting was the default (`alpha = 1.0`). Gradient boosting improved slightly (ROC-AUC 0.991 to 0.993).
- I picked logistic regression as the final model. It had the best ROC-AUC, and it is the simplest model. The gaps between the models are smaller than the variation between folds.

### Choosing the threshold

By default a model calls a tumour malignant when the predicted probability is at least 0.5. I wanted to miss fewer malignant cases, so I looked for the highest threshold that still keeps recall at 0.98 or above on the training data (using out-of-fold predictions, not the test set).

That threshold is 0.207. On the 455 training samples:

| Threshold | Recall | Precision | Missed malignant | False alarms |
|---|---|---|---|---|
| 0.5 | 0.953 | 0.976 | 8 | 4 |
| 0.207 | 0.982 | 0.928 | 3 | 13 |

Missed cases drop from 8 to 3, and false alarms rise from 4 to 13. I think that is a good trade, because a missed cancer is much worse than an extra test.

### Test set (114 tumours, 42 malignant, evaluated once)

| Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed malignant | False alarms |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 | 3 | 1 |
| 0.207 | 0.965 | 0.932 | 0.976 | 0.953 | 0.996 | 1 | 3 |

With the chosen threshold the model misses 1 of the 42 malignant tumours. The test results are in line with the cross-validation results.

### Figures

| Confusion matrix (threshold 0.207) | ROC curve |
|---|---|
| ![Confusion matrix](results/figures/confusion_matrix.png) | ![ROC curve](results/figures/roc_curve.png) |

![Permutation importance](results/figures/permutation_importance.png)

Permutation importance shows how much the test ROC-AUC drops when one feature is shuffled. The top features are `worst symmetry`, `worst texture` and `worst concavity`. All the drops are small (about 0.01 or less). Many features carry similar information (radius, perimeter and area, for example), so the model can fall back on the others when one is shuffled.

## Limitations

- The dataset is small. The test set has only 42 malignant cases, so one mistake changes recall by about 2.4 percentage points.
- A different random split gives slightly different numbers. The cross-validation standard deviations show how much they can vary.
- The threshold was chosen on this data. New data from another hospital or another population might need a different one.
- The model uses pre-computed features, not the images themselves, and it has not been tested on any outside data.
- This is a learning project, not a medical tool, and it must not be used for diagnosis.

## How to run

Requires Python 3.14 (library versions are pinned in `requirements.txt`).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train   # trains, evaluates and saves results/ (about 1 minute)
pytest -q             # runs the tests
```

Every step uses seed 42, so running `python -m src.train` again gives the same `results/metrics.json`.

## Project structure

```
src/data.py          loading the data, train/test split, CV folds
src/train.py         the full experiment, from baselines to the final test
src/evaluate.py      metrics, threshold selection and plots
tests/               pytest tests (data, pipelines, metrics, reproducibility, end-to-end run)
results/             metrics.json and figures
.github/workflows/   CI that runs the tests on every push
```
