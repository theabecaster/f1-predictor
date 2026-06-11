"""Evaluate the trained model on held-out test seasons (2025+) and write
model/metrics.json. Always prints the grid-order baseline alongside.

Run:  uv run python -m f1ml.evaluate
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from .db import ARTIFACTS_DIR, MODEL_DIR
from .features import FEATURE_COLUMNS, features_sql_sha256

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


def main() -> None:
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    test = df[df["season"] >= TEST_FROM].copy()
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS_DIR / "model.json")

    test["model_score"] = model.predict(test[FEATURE_COLUMNS].astype("float32"))
    model_m = race_metrics(test, "model_score")
    baseline_m = race_metrics(test, "grid_position")

    print(f"TEST seasons >= {TEST_FROM} ({model_m['races']} races)")
    print(f"{'metric':<18}{'model':>10}{'grid baseline':>16}")
    for k in ("spearman_mean", "top3_overlap", "top5_overlap",
              "winner_hit_rate", "podium_exact"):
        print(f"{k:<18}{model_m[k]:>10}{baseline_m[k]:>16}")

    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "trained": date.today().isoformat(),
        "test_from_season": TEST_FROM,
        "features_sql_sha256": features_sql_sha256(),
        "model": model_m,
        "grid_baseline": baseline_m,
    }, indent=2))
    print(f"\nwrote {MODEL_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
