"""Train the XGBoost regressor on finish position.

Splits: train 2014-2023, validation 2024 (early stopping + model selection),
test 2025+ (touched only by evaluate.py).

Run:  uv run python -m f1ml.train
"""

from __future__ import annotations

import itertools

import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from .db import ARTIFACTS_DIR
from .features import FEATURE_COLUMNS

TRAIN_SEASONS = range(2014, 2024)
VAL_SEASON = 2024

GRID = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.06, 0.1],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}


def per_race_spearman(df: pd.DataFrame, pred_col: str) -> float:
    """Mean Spearman of predicted vs actual order, computed per race."""
    rhos = []
    for _, g in df.groupby(["season", "round"]):
        if len(g) >= 5:
            rho, _ = spearmanr(g[pred_col], g["actual_finish"])
            rhos.append(rho)
    return float(pd.Series(rhos).mean())


def main() -> None:
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    train = df[df["season"].isin(TRAIN_SEASONS)]
    val = df[df["season"] == VAL_SEASON].copy()

    # numpy (not DataFrame) so the booster has no pandas feature names —
    # onnxmltools requires anonymous f0..fN features
    x_train = train[FEATURE_COLUMNS].to_numpy(dtype="float32")
    y_train = train["actual_finish"].to_numpy(dtype="float32")
    x_val = val[FEATURE_COLUMNS].to_numpy(dtype="float32")
    y_val = val["actual_finish"].to_numpy(dtype="float32")

    best = None
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(GRID.keys(), combo))
        model = xgb.XGBRegressor(
            n_estimators=500,
            early_stopping_rounds=30,
            eval_metric="rmse",
            random_state=42,
            **params,
        )
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        val["pred"] = model.predict(x_val)
        rho = per_race_spearman(val, "pred")
        if best is None or rho > best[0]:
            best = (rho, params, model)
        print(f"{params} -> val Spearman {rho:.4f} "
              f"(best iter {model.best_iteration})")

    rho, params, model = best
    val["pred"] = val["grid_position"]
    baseline = per_race_spearman(val, "pred")
    print(f"\nBEST: {params} val Spearman {rho:.4f} | grid-order baseline {baseline:.4f}")
    if rho <= baseline:
        print("WARNING: model does not beat the grid baseline yet.")

    model.save_model(ARTIFACTS_DIR / "model.json")
    print(f"saved -> {ARTIFACTS_DIR / 'model.json'}")


if __name__ == "__main__":
    main()
