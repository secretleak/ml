from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    PolynomialFeatures,
    StandardScaler
)


def clipping_features(X):
    X = X.copy()

    bounds = {
        "Fe": (30, 60),
        "SiO2": (8, 25),
        "Al2O3": (2, 10),
        "density": (2.8, 4.5)
    }

    for feature, (low, high) in bounds.items():
        X[f"{feature}_low"] = (
            X[feature] == low
        ).astype(float)

        X[f"{feature}_high"] = (
            X[feature] == high
        ).astype(float)

    return X


def build_model(C=1.0, before=(), after=()):
    return Pipeline([
        *before,
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        *after,
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=C,
            max_iter=1000
        ))
    ])


simple = build_model(C=10)

polynomial = build_model(after=[
    ("polynomial", PolynomialFeatures(
        degree=2,
        include_bias=False
    ))
])

clipping = build_model(before=[
    ("features", FunctionTransformer(
        clipping_features
    ))
])


model = VotingClassifier(
    estimators=[
        ("simple", simple),
        ("polynomial", polynomial),
        ("clipping", clipping)
    ],
    voting="soft",
    n_jobs=1
)


root = Path(__file__).resolve().parent
path = root / "zheleznogorsk_open.csv"

if not path.is_file():
    path = root / "data" / "zheleznogorsk_open.csv"

if not path.is_file():
    path = Path("zheleznogorsk_open.csv")

open_df = pd.read_csv(path)

X_open = open_df.drop(
    columns=["quality", "noise_feature"]
)
y_open = open_df["quality"]

model.fit(X_open, y_open)


def predict_quality(X: pd.DataFrame) -> np.ndarray:
    return model.predict(
        X.drop(columns="noise_feature", errors="ignore")
    )