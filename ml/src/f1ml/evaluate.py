"""Evaluate both trained models on held-out test seasons (2025+), write
model/metrics.json including the simulation noise parameter (residual
rank sigma) used by the Rust Monte Carlo championship forecaster.

Run:  uv run python -m f1ml.evaluate
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from .db import ARTIFACTS_DIR, MODEL_DIR
from .features import MODELS, features_sql_sha256

TEST_FROM = 2025


def race_metrics(df: pd.DataFrame, score_col: str) -> dict:
    rhos, top3, top5, winners, podiums = [], [], [], [], []
    for _, g in df.groupby(["season", "round"]):
        if len(g) < 5:
            continue
        g = g.copy()
        g["pred_rank"] = g[score_col].rank(method="first")
        rho, _ = spearmanr(g["pred_rank"], g["actual_finish"])
        rhos.append(rho)
        pred_top3 = set(g.nsmallest(3, "pred_rank")["driver_id"])
        act_top3 = set(g.nsmallest(3, "actual_finish")["driver_id"])
        pred_top5 = set(g.nsmallest(5, "pred_rank")["driver_id"])
        act_top5 = set(g.nsmallest(5, "actual_finish")["driver_id"])
        top3.append(len(pred_top3 & act_top3) / 3)
        top5.append(len(pred_top5 & act_top5) / 5)
        winners.append(
            g.nsmallest(1, "pred_rank")["driver_id"].iloc[0]
            == g.nsmallest(1, "actual_finish")["driver_id"].iloc[0]
        )
        podiums.append(pred_top3 == act_top3)
    s = pd.Series
    return {
        "races": len(rhos),
        "spearman_mean": round(float(s(rhos).mean()), 4),
        "spearman_std": round(float(s(rhos).std()), 4),
        "top3_overlap": round(float(s(top3).mean()), 4),
        "top5_overlap": round(float(s(top5).mean()), 4),
        "winner_hit_rate": round(float(s(winners).mean()), 4),
        "podium_exact": round(float(s(podiums).mean()), 4),
    }


def rank_residual_sigma(df: pd.DataFrame, score_col: str) -> float:
    """Std of (predicted rank - actual rank) — the Monte Carlo noise scale."""
    residuals = []
    for _, g in df.groupby(["season", "round"]):
        if len(g) < 5:
            continue
        g = g.copy()
        pred_rank = g[score_col].rank(method="first")
        residuals.extend((pred_rank - g["actual_finish"]).tolist())
    return float(np.std(residuals))


def main() -> None:
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    test = df[df["season"] >= TEST_FROM].copy()

    out = {
        "trained": date.today().isoformat(),
        "test_from_season": TEST_FROM,
        "features_sql_sha256": features_sql_sha256(),
    }

    for name, columns in MODELS.items():
        model = xgb.XGBRegressor()
        model.load_model(ARTIFACTS_DIR / f"model_{name}.json")
        test[f"score_{name}"] = model.predict(test[columns].to_numpy(dtype="float32"))
        out[name] = race_metrics(test, f"score_{name}")
        out[name]["rank_residual_sigma"] = round(
            rank_residual_sigma(test, f"score_{name}"), 3
        )

    out["grid_baseline"] = race_metrics(test, "grid_position")

    print(f"TEST seasons >= {TEST_FROM} ({out['race']['races']} races)")
    print(f"{'metric':<18}{'race':>9}{'prequali':>10}{'grid base':>11}")
    for k in ("spearman_mean", "top3_overlap", "top5_overlap",
              "winner_hit_rate", "podium_exact"):
        print(f"{k:<18}{out['race'][k]:>9}{out['prequali'][k]:>10}{out['grid_baseline'][k]:>11}")
    print(f"\nMC sigma: race {out['race']['rank_residual_sigma']}  "
          f"prequali {out['prequali']['rank_residual_sigma']}")

    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {MODEL_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
