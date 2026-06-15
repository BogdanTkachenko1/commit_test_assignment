# Tabular Regression

Predict a continuous `target` from 53 anonymised features. The metric is RMSE.

## What I found in the data

The full walkthrough is in `eda.ipynb`. The short version:

- 90,000 rows, 53 features, no missing values. By type there are 42 continuous
  floats, 10 discrete integers (0..499) and 1 boolean. The target sits roughly
  uniformly on 0..100.
- The features are uncorrelated with each other, and none of them correlates
  linearly with the target - the correlation heatmap is basically the identity.
- The trick: feature 6 is symmetric around 0, so a squared relationship cancels
  out under plain correlation. Once I recompute correlations on the absolute
  values, `|feature_6|` jumps out at ~0.98 with the target.
- Chasing that, the target turns out to follow an exact rule:
  **`target = feature_6**2 + feature_7`** (residual ~1e-14). `feature_6**2` is
  an integer 0..99 and `feature_7` is the [0, 1] part on top. The other 51
  features are noise.

## The model

A scikit-learn pipeline: standardise the features, expand to all degree-2 terms
(`PolynomialFeatures`), then `Ridge`. I deliberately didn't hard-code "use
feature 6" - the polynomial expansion finds the structure on its own and still
recovers the target almost exactly. On a 20% held-out split:

| model | validation RMSE |
|-------|-----------------|
| poly2 + ridge (what I use) | ~0.006 |
| gradient boosting on raw features | ~0.02 |
| feature 6^2 only (baseline) | ~0.29 |

The target's standard deviation is ~29, so the error is tiny.

## Running it

Train (prints the validation RMSE, then saves `model.joblib`):

    python train.py

Predict on the hidden test set (writes `predictions.csv`):

    python predict.py

Both take optional arguments - see `--help`:

    python train.py --train data/train.csv --model-out model.joblib
    python predict.py --input data/hidden_test.csv --output predictions.csv
