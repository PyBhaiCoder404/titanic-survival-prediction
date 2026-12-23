"""Reusable preprocessing and model-building code for the Titanic project."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked",
]

NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]


class FamilyFeatureAdder(BaseEstimator, TransformerMixin):
    """Create family-size features from SibSp and Parch without using the target."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FamilyFeatureAdder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=FEATURE_COLUMNS)

        missing_columns = set(FEATURE_COLUMNS) - set(X.columns)
        if missing_columns:
            raise ValueError(
                "The input is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        result = X[FEATURE_COLUMNS].copy()
        result["FamilySize"] = (
            result["SibSp"].fillna(0) + result["Parch"].fillna(0) + 1
        )
        result["IsAlone"] = (result["FamilySize"] == 1).astype(int)
        return result


def build_preprocessor() -> ColumnTransformer:
    """Build imputers, scaling and one-hot encoding as one reusable step."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(model_name: str = "random_forest") -> Pipeline:
    """Return a complete pipeline from raw passenger fields to prediction."""

    if model_name == "logistic_regression":
        estimator = LogisticRegression(max_iter=1000, random_state=42)
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        )
    else:
        raise ValueError(
            "model_name must be 'logistic_regression' or 'random_forest'"
        )

    return Pipeline(
        steps=[
            ("family_features", FamilyFeatureAdder()),
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )
