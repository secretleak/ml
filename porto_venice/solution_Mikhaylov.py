import numpy as np
import pandas as pd

_COEFFICIENTS = np.array([
    1.2641952222688975,
    1.6947380527542009,
    83.89394093810517,
])
_INTERCEPT = -3.078847588126504


def predict_price(X: pd.DataFrame) -> np.ndarray:
    weight = X["weight"].fillna(504.9787596899224)
    distance = X["distance"].fillna(1008.1865714285713)
    tariffs = X["tariffs"].fillna(14.778777408637875)
    insurance = X["insurance"].fillna(0)

    season = X["season"].map({
        1: 0.9,
        2: 1.0,
        3: 1.2,
        4: 1.1
    }).astype(float).fillna(1.0)

    winter_silk = (X["season"].eq(1) & X["cargo_type"].eq("silk")).fillna(False)

    season = season + 0.27 * winter_silk

    base_price = (
        distance + 0.25 * weight + 50
    ) * season

    features = np.column_stack([
        base_price,
        tariffs,
        insurance
    ]).astype(float, copy=False)

    return features @ _COEFFICIENTS + _INTERCEPT
