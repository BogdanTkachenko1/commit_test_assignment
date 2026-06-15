"""
From my EDA (eda.ipynb) the target is basically a degree-2 polynomial of the
features: feature 6 squared does almost all of the work, plus feature 7. So I
expand the features to degree 2 and fit ridge on top, which recovers the target
almost exactly. I use the same model for training and prediction.
"""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

TARGET = "target"


def build_model(alpha: float = 1.0) -> Pipeline:
    """Build the pipeline: scale the features, add all degree-2 terms, fit ridge."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=alpha)),
    ])


def load_features(path: str) -> pd.DataFrame:
    """Load a CSV and keep only the feature columns (drop target if it's there)."""
    df = pd.read_csv(path)
    return df.drop(columns=[TARGET]) if TARGET in df.columns else df
