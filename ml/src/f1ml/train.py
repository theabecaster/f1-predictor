"""Train both XGBoost models (race + prequali) on finish position.

Methodology (research-backed, June 2026):
- Rank-weighted samples: front-of-field rows weighted up (podium 3x,
  points 1.5x) to fix regression-to-the-mean under-predicting winners.
- Monotonic constraint on grid_position / quali_gap_pct (worse grid can
  never predict a better finish), A/B-tested on the 2024 validation set.
- Splits: train 2014-2023, validation 2024 (early stopping + selection),
  test 2025+ (touched only by evaluate.py).

Run:  uv run python -m f1ml.train
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from .db import ARTIFACTS_DIR
from .features import MODELS

TRAIN_SEASONS = range(2014, 2024)
VAL_SEASON = 2024

# deliberately small: every candidate evaluated on val is a chance to
# overfit 2024 through model selection
GRID = {
    "max_depth": [3],
    "learning_rate": [0.03, 0.06, 0.1],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}

# grid/quali features must be monotonically non-decreasing vs predicted finish
MONOTONE_FEATURES = {"grid_position": 1, "quali_gap_pct": 1}


def per_race_spearman(df: pd.DataFrame, pred_col: str) -> float:
    rhos = []
    for _, g in df.groupby(["season", "round"]):
        if len(g) >= 5:
            rho, _ = spearmanr(g[pred_col], g["actual_finish"])
            rhos.append(rho)
    return float(pd.Series(rhos).mean())


def winner_hit_rate(df: pd.DataFrame, pred_col: str) -> float:
    hits = []
    for _, g in df.groupby(["season", "round"]):
        if len(g) >= 5:
            hits.append(
                g.nsmallest(1, pred_col)["driver_id"].iloc[0]
                == g.nsmallest(1, "actual_finish")["driver_id"].iloc[0]
            )
    return float(pd.Series(hits).mean())


def sample_weights(y: np.ndarray) -> np.ndarray:
    return np.where(y <= 3, 3.0, np.where(y <= 10, 1.5, 1.0)).astype("float32")


def train_variant(x_train, y_train, x_val, y_val, params, monotone=None, weighted=True):
    kwargs = dict(params)
    if monotone is not None:
        kwargs["monotone_constraints"] = monotone
    model = xgb.XGBRegressor(
        n_estimators=600,
        early_stopping_rounds=40,
        eval_metric="rmse",
        random_state=42,
        **kwargs,
    )
    w = sample_weights(y_train) if weighted else None
    model.fit(x_train, y_train, sample_weight=w, eval_set=[(x_val, y_val)], verbose=False)
    return model


def train_model(df: pd.DataFrame, name: str, columns: list[str]) -> dict:
    df_all = df
    train = df[df["season"].isin(TRAIN_SEASONS)]
    val = df[df["season"] == VAL_SEASON].copy()

    x_train = train[columns].to_numpy(dtype="float32")
    y_train = train["actual_finish"].to_numpy(dtype="float32")
    x_val = val[columns].to_numpy(dtype="float32")
    y_val = val["actual_finish"].to_numpy(dtype="float32")

    monotone = "(" + ",".join(str(MONOTONE_FEATURES.get(c, 0)) for c in columns) + ")"

    best = None
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(GRID.keys(), combo))
        for variant, (mono, weighted) in {
            "mono": (monotone, False),
            "weighted+mono": (monotone, True),
        }.items():
            model = train_variant(x_train, y_train, x_val, y_val, params, mono, weighted)
            val["pred"] = model.predict(x_val)
            rho = per_race_spearman(val, "pred")
            win = winner_hit_rate(val, "pred")
            # selection: Spearman first, winner hit-rate as tiebreak (within 0.005)
            key = (round(rho, 3), round(win, 3))
            if best is None or key > (round(best["rho"], 3), round(best["win"], 3)):
                best = {"rho": rho, "win": win, "params": params,
                        "variant": variant, "model": model}

    val["pred"] = best["model"].predict(x_val)
    print(f"[{name}] BEST {best['variant']} {best['params']}")
    print(f"[{name}]   val Spearman {best['rho']:.4f}  winner-hit {best['win']:.3f}")
    if "grid_position" in columns:
        val["pred"] = val["grid_position"]
        print(f"[{name}]   grid baseline Spearman {per_race_spearman(val, 'pred'):.4f}  "
              f"winner-hit {winner_hit_rate(val, 'pred'):.3f}")

    # Refit on train+val with the selected config so the deployed model has
    # seen the most recent completed season (standard final-refit practice;
    # test seasons stay untouched).
    refit_df = df_all[df_all["season"] <= VAL_SEASON]
    x_refit = refit_df[columns].to_numpy(dtype="float32")
    y_refit = refit_df["actual_finish"].to_numpy(dtype="float32")
    n_trees = max(50, int((best["model"].best_iteration + 1) * 1.1))
    kwargs = dict(best["params"])
    if best["variant"].endswith("mono"):
        kwargs["monotone_constraints"] = (
            "(" + ",".join(str(MONOTONE_FEATURES.get(c, 0)) for c in columns) + ")"
        )
    refit = xgb.XGBRegressor(n_estimators=n_trees, random_state=42, **kwargs)
    w = sample_weights(y_refit) if best["variant"].startswith("weighted") else None
    refit.fit(x_refit, y_refit, sample_weight=w, verbose=False)
    refit.save_model(ARTIFACTS_DIR / f"model_{name}.json")
    print(f"[{name}]   refit on 2014-{VAL_SEASON} with {n_trees} trees")
    return {"variant": best["variant"], "params": best["params"],
            "val_spearman": round(best["rho"], 4), "val_winner_hit": round(best["win"], 4)}


def main() -> None:
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    summary = {}
    for name, columns in MODELS.items():
        summary[name] = train_model(df, name, columns)
    (ARTIFACTS_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nsaved models -> {ARTIFACTS_DIR}/model_race.json, model_prequali.json")


if __name__ == "__main__":
    main()
