from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42
THRESHOLD = 0.55


def focused_masks(X, game_limit, bet_limit):
    high_games = X["n_games"] > game_limit

    missing = X[["n_games", "avg_bet"]].isna().any(axis=1)
    uncertain = ~high_games & (
        (X["avg_bet"] >= bet_limit) | missing
    )

    return high_games, uncertain


def fit_focused_model(X, y):
    normal_max = X.loc[y == 0, "n_games"].max()
    fraud_min = X.loc[
        (y == 1) & (X["n_games"] > normal_max), "n_games"
    ].min()
    game_limit = (normal_max + fraud_min) / 2

    bet_limit = np.floor(
        X.loc[
            (y == 1) & (X["n_games"] <= game_limit), "avg_bet"
        ].min() / 10
    ) * 10

    _, uncertain = focused_masks(X, game_limit, bet_limit)

    extra = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", ExtraTreesClassifier(
            n_estimators=100,
            min_samples_leaf=3,
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ])

    hist = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", HistGradientBoostingClassifier(
            max_leaf_nodes=4,
            max_iter=150,
            min_samples_leaf=15,
            l2_regularization=2,
            random_state=RANDOM_STATE,
        )),
    ])

    model = VotingClassifier(
        estimators=[("extra", extra), ("hist", hist)],
        voting="soft",
        n_jobs=1,
    )
    model.fit(X.loc[uncertain], y.loc[uncertain])

    return model, game_limit, bet_limit


def predict_focused_proba(fitted, X):
    model, game_limit, bet_limit = fitted
    high_games, uncertain = focused_masks(X, game_limit, bet_limit)

    probabilities = np.zeros(len(X))
    probabilities[high_games.to_numpy()] = 1.0

    if uncertain.any():
        probabilities[uncertain.to_numpy()] = model.predict_proba(
            X.loc[uncertain]
        )[:, 1]

    return probabilities


root = Path(__file__).resolve().parent
path = root / "las_neon_open.csv"

if not path.is_file():
    path = root / "data" / "las_neon_open.csv"

if not path.is_file():
    path = Path("las_neon_open.csv")

open_df = pd.read_csv(path)
X_open = open_df.drop(columns="is_fraud")
y_open = open_df["is_fraud"]

fitted = fit_focused_model(X_open, y_open)


def detect_fraud(X: pd.DataFrame) -> np.ndarray:
    probabilities = predict_focused_proba(fitted, X)
    return (probabilities >= THRESHOLD).astype(int)
