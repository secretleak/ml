from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer


FEATURES = ['feature_1', 'feature_2']
N_CLUSTERS = 6
TRIM_LIMIT = 3
RANDOM_STATE = 42


def fit_trimmed_kmeans(X: pd.DataFrame):
    imputer = SimpleImputer(strategy='median')
    data = imputer.fit_transform(X[FEATURES])

    mask = (np.abs(data) <= TRIM_LIMIT).all(axis=1)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=20,
        random_state=RANDOM_STATE
    )

    model.fit(data[mask])

    return imputer, model


root = Path(__file__).resolve().parent
path = root / 'oxford_hall_open.csv'

if not path.is_file():
    path = root / 'data' / 'oxford_hall_open.csv'

if not path.is_file():
    path = Path('oxford_hall_open.csv')


open_df = pd.read_csv(path)

imputer, model = fit_trimmed_kmeans(open_df)


def get_clusters(X: pd.DataFrame) -> np.ndarray:
    if len(X) == 0:
        return np.empty(0, dtype=int)

    data = imputer.transform(X[FEATURES])

    return model.predict(data).astype(int)