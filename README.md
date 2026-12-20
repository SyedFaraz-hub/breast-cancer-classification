# Breast Cancer Classification

![CI](https://github.com/SyedFaraz-hub/breast-cancer-classification/actions/workflows/ci.yml/badge.svg)

A small, end-to-end machine learning project that classifies breast tumours as **malignant** or **benign**. The focus is on the workflow, not on a high score: baselines first, cross-validation without data leakage, tuning only by cross-validation, a decision threshold chosen for recall, and a single final evaluation on a held-out test set.

## Problem

Given 30 numeric measurements of cell nuclei from a breast mass, predict whether the tumour is malignant. The two possible errors do not cost the same: a **false negative** (a malignant tumour called benign) can delay treatment, while a **false positive** usually means further tests. So recall on the malignant class matters more than raw accuracy.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), loaded with `sklearn.datasets.load_breast_cancer` (no download needed).

- 569 samples, 30 numeric features, no missing values
- 212 malignant (37.3%), 357 benign (62.7%)
- Features are the mean, standard error and "worst" (largest) value of 10 properties of the cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), computed from a digitised image of a fine needle aspirate.

scikit-learn encodes malignant as 0. This project **flips the labels so that malignant = 1** (the positive class). Precision, recall and F1 below therefore refer to malignant tumours.

## Method

1. **Split.** Stratified 80/20 train/test split (`random_state=42`): 455 training and 114 test samples. The test set is not used until the last step.
2. **Cross-validation.** Stratified 5-fold CV on the training set only (`shuffle=True, random_state=42`), with the same folds for every model. Reported as mean ± standard deviation across the 5 folds.
3. **No data leakage.** Every model is a scikit-learn `Pipeline`. For logistic regression the `StandardScaler` sits inside the pipeline, so it is fitted on the training folds only and never sees validation or test data.
4. **Baselines first.**
   - `DummyClassifier(strategy="most_frequent")`: always predicts benign. Any useful model has to beat it.
   - Logistic regression (with `StandardScaler`)
   - Random forest
   - Gradient boosting
5. **Tuning.** The two best models by mean CV ROC-AUC were tuned with `GridSearchCV` (same 5 folds, `scoring="roc_auc"`). ROC-AUC is used here because it does not depend on a decision threshold. The final model is the tuned model with the best CV ROC-AUC.
6. **Decision threshold.** Out-of-fold probabilities on the training set (`cross_val_predict`) are used to pick the **highest threshold that keeps recall on malignant at or above 0.98**. Among all thresholds that meet the recall target, the highest one gives the fewest false alarms. The threshold is chosen from training data only and then kept fixed.
7. **Final test.** The chosen model is refitted on the full training set and evaluated **once** on the test set, at both the default 0.5 threshold and the chosen threshold.

## Results

All numbers come from `python -m src.train` and are stored in full precision in [`results/metrics.json`](results/metrics.json). The tables below are rounded to 3 decimals.

### Cross-validation on the training set (5 folds, mean ± std, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority class (dummy) | 0.626 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Logistic regression | 0.974 ± 0.015 | 0.977 ± 0.028 | 0.953 ± 0.040 | 0.964 ± 0.021 | 0.996 ± 0.005 |
| Random forest | 0.960 ± 0.016 | 0.958 ± 0.022 | 0.935 ± 0.039 | 0.946 ± 0.023 | 0.988 ± 0.007 |
| Gradient boosting | 0.967 ± 0.014 | 0.965 ± 0.021 | 0.947 ± 0.034 | 0.955 ± 0.020 | 0.991 ± 0.005 |
| Logistic regression (tuned) | 0.974 ± 0.015 | 0.977 ± 0.028 | 0.953 ± 0.040 | 0.964 ± 0.021 | 0.996 ± 0.005 |
| Gradient boosting (tuned) | 0.971 ± 0.009 | 0.976 ± 0.022 | 0.947 ± 0.022 | 0.961 ± 0.012 | 0.993 ± 0.005 |

The dummy baseline reaches 62.6% accuracy just by always saying "benign", which is why accuracy alone is a weak metric here. It never predicts malignant, so its precision is undefined (0/0) and is reported as 0.

**Tuning:**
- Logistic regression and gradient boosting had the highest untuned ROC-AUC, so these two were tuned.
- For logistic regression the grid was `alpha` ∈ {0.01, 0.1, 1, 10, 100}. scikit-learn 1.10 uses `alpha` = 1/C for the regularisation strength. The best value was `alpha = 1.0`, which is the default, so tuning did not change this model.
- For gradient boosting the grid was `n_estimators` ∈ {100, 200, 300}, `learning_rate` ∈ {0.05, 0.1} and `max_depth` ∈ {2, 3}. The best setting was `n_estimators=300, learning_rate=0.1, max_depth=2`, which raised CV ROC-AUC from 0.991 to 0.993.
- Tuned logistic regression still had the best mean CV ROC-AUC (0.996), so it was chosen as the final model.

The differences between the three real models are small compared with the fold-to-fold standard deviations. A simple, well-regularised linear model is enough on this dataset.

### Choosing the decision threshold

Out-of-fold predictions on the 455 training samples (170 malignant):

| Threshold | Recall | Precision | False negatives | False positives |
|---|---|---|---|---|
| 0.5 (default) | 0.953 | 0.976 | 8 | 4 |
| **0.207 (chosen)** | **0.982** | **0.928** | **3** | **13** |

Lowering the threshold from 0.5 to 0.207 cuts missed malignant cases from 8 to 3, at the cost of 9 extra false alarms. Because a missed cancer is much worse than an extra follow-up test, this trade-off is accepted.

### Final test set evaluation (114 samples, 42 malignant, evaluated once)

| Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|
| 0.5 (default) | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 | 3 | 1 |
| **0.207 (chosen)** | **0.965** | **0.932** | **0.976** | **0.953** | **0.996** | **1** | **3** |

On the test set the chosen threshold misses 1 of 42 malignant tumours instead of 3, with 3 false alarms instead of 1. Test results fall within the range seen in cross-validation.

### Figures

| Confusion matrix (chosen threshold) | ROC curve |
|---|---|
| ![Confusion matrix](results/figures/confusion_matrix.png) | ![ROC curve](results/figures/roc_curve.png) |

![Permutation importance](results/figures/permutation_importance.png)

**Permutation importance** shuffles one feature at a time on the test set and measures how much ROC-AUC drops. The largest drops come from `worst symmetry`, `worst texture` and `worst concavity`, but all drops are small (about 0.01 or less). Many features are strongly correlated with each other (for example radius, perimeter and area), so when one is shuffled the model can still rely on the others. Small values here mean the information is shared across features, not that the features are useless.

## Limitations

- **Small dataset.** 569 samples from a single source. With 42 malignant cases in the test set, one misclassification changes recall by about 2.4 percentage points, so test metrics are noisy.
- **Results depend on the split.** A different random seed gives a different train/test split and slightly different numbers. The CV standard deviations give a better idea of the spread than the single test score.
- **Threshold transfer.** The 0.207 threshold was chosen on out-of-fold training predictions. On new data from another hospital, scanner or population, the probabilities and the right threshold could be different.
- **Pre-computed features.** The model uses features already extracted from images, not the images themselves, and has not been validated on any external data.
- **Not clinical advice.** This is an educational project. It is not a medical device and must not be used for diagnosis.

## How to reproduce

Requires Python 3.14 (versions are pinned in `requirements.txt`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train   # runs everything and writes results/ (about 1 minute)
pytest -q             # runs the tests
```

Every step uses `random_state=42`, so running `python -m src.train` again produces an identical `results/metrics.json`.

## Project structure

```
.
├── src/
│   ├── data.py        # load data (malignant = 1), stratified split, CV folds
│   ├── train.py       # full experiment: CV, tuning, threshold, final test, saving
│   └── evaluate.py    # metrics, threshold selection, plots
├── tests/
│   └── test_pipeline.py
├── results/
│   ├── metrics.json
│   └── figures/       # confusion_matrix.png, roc_curve.png, permutation_importance.png
├── .github/workflows/ci.yml   # installs requirements and runs pytest on every push
├── requirements.txt
└── README.md
```
