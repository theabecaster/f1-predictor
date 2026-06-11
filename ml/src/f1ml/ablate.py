"""Greedy forward feature selection for the race model.

Starts from the v1 base set and adds v2 candidates one at a time, keeping a
feature only if it improves validation (2024) Spearman. Fixed hyperparams to
avoid val overfitting through model-selection.

Run:  uv run python -m f1ml.ablate
"""

from __future__ import annotations

import pandas as pd
import xgboost as xgb

from .db import ARTIFACTS_DIR
from .train import TRAIN_SEASONS, VAL_SEASON, per_race_spearman, winner_hit_rate

BASE = ["grid_position", "avg_finish_last5", "constructor_points_share", "championship_position"]
CANDIDATES = [
    "quali_gap_pct",
    "avg_finish_last3",
    "constructor_form_last3",
    "track_avg_finish",
    "dnf_rate_last10",
    "teammate_quali_delta",
]
PARAMS = dict(max_depth=3, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8)
MONOTONE = {"grid_position": 1, "quali_gap_pct": 1}


def fit_score(df, train, val, columns):
    mono = "(" + ",".join(str(MONOTONE.get(c, 0)) for c in columns) + ")"
    model = xgb.XGBRegressor(
        n_estimators=600, early_stopping_rounds=40, eval_metric="rmse",
        random_state=42, monotone_constraints=mono, **PARAMS,
    )
    model.fit(
        train[columns].to_numpy(dtype="float32"),
        train["actual_finish"].to_numpy(dtype="float32"),
        eval_set=[(val[columns].to_numpy(dtype="float32"),
                   val["actual_finish"].to_numpy(dtype="float32"))],
        verbose=False,
    )
    v = val.copy()
    v["pred"] = model.predict(val[columns].to_numpy(dtype="float32"))
    return per_race_spearman(v, "pred"), winner_hit_rate(v, "pred")


def main() -> None:
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    train = df[df["season"].isin(TRAIN_SEASONS)]
    val = df[df["season"] == VAL_SEASON]

    current = list(BASE)
    best_rho, best_win = fit_score(df, train, val, current)
    print(f"base {current}\n  val rho {best_rho:.4f} win {best_win:.3f}\n")

    remaining = list(CANDIDATES)
    improved = True
    while improved and remaining:
        improved = False
        scores = []
        for cand in remaining:
            rho, win = fit_score(df, train, val, current + [cand])
            scores.append((rho, win, cand))
            print(f"  +{cand:<24} rho {rho:.4f} win {win:.3f}")
        scores.sort(reverse=True)
        rho, win, cand = scores[0]
        if rho > best_rho + 0.001:
            current.append(cand)
            remaining.remove(cand)
            best_rho, best_win = rho, win
            improved = True
            print(f"KEEP {cand} -> {current}\n")
        else:
            print("no further improvement\n")

    print(f"FINAL: {current}\n  val rho {best_rho:.4f} win {best_win:.3f}")


if __name__ == "__main__":
    main()
