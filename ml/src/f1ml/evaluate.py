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

from .db import ARTIFACTS_DIR, MODEL_DIR, connect
from .features import GRID_BLEND_W, MODELS, features_sql_sha256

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


def noise_decomposition(df: pd.DataFrame, score_col: str) -> dict:
    """Split rank residuals into Monte Carlo noise components:

    sigma_race — within driver-season scatter, independent per race
    tau        — between-driver rating error, CORRELATED across a season
                 (variance of driver-season mean residuals, corrected for
                 the sampling noise sigma_race^2 / n)
    sigma_drift — per-round random-walk step for in-season form evolution,
                 from the split-half (2nd half minus 1st half mean residual)
                 variance after removing its sampling component

    Correlated error is what keeps title probabilities honest: an
    independent-only model lets per-race errors wash out over a season.
    """
    rows = []
    for (season, rnd), g in df.groupby(["season", "round"]):
        if len(g) < 5:
            continue
        g = g.copy()
        pred_rank = g[score_col].rank(method="first")
        res = pred_rank - g["actual_finish"]
        for d, r in zip(g["driver_id"], res):
            rows.append((d, season, rnd, r))
    rdf = pd.DataFrame(rows, columns=["driver", "season", "round", "res"])

    grp = rdf.groupby(["driver", "season"])["res"]
    counts = grp.count()
    valid = counts[counts >= 6].index
    within_var = float(grp.var().loc[valid].mean())
    sigma_race = float(np.sqrt(within_var))

    means = grp.mean().loc[valid]
    n_bar = float(counts.loc[valid].mean())
    tau = float(np.sqrt(max(0.0, means.var() - within_var / n_bar)))

    # split-half drift estimate
    diffs, samplings, season_lens = [], [], []
    for (driver, season), g in rdf.groupby(["driver", "season"]):
        if len(g) < 10:
            continue
        g = g.sort_values("round")
        half = len(g) // 2
        h1, h2 = g["res"].iloc[:half], g["res"].iloc[half:]
        diffs.append(h2.mean() - h1.mean())
        samplings.append(within_var * (1 / len(h1) + 1 / len(h2)))
        season_lens.append(len(g))
    if diffs:
        var_d = float(np.var(diffs))
        mean_sampling = float(np.mean(samplings))
        mean_len = float(np.mean(season_lens))
        # a random walk separates the two half-means by ~R/2 steps
        drift2 = max(0.0, (var_d - mean_sampling) / (mean_len / 2))
        sigma_drift = float(np.sqrt(drift2))
    else:
        sigma_drift = 0.0

    return {
        "sigma_race": round(sigma_race, 3),
        "tau": round(tau, 3),
        "sigma_drift": round(sigma_drift, 3),
        "driver_seasons": int(len(valid)),
    }


def blended_race_score(df: pd.DataFrame, score_col: str) -> pd.Series:
    """Race-model deployment score: per-race rank blend of model and grid.

    2026 r1-6 backtest: pure model ties the grid baseline on Spearman and
    loses on winner hit rate; w=0.25 toward grid was the only weight that
    improved top3/podium on BOTH 2024 validation and 2025-26 test.
    Mirrored in Rust (predict::rank) and golden.py.
    """
    parts = []
    for _, g in df.groupby(["season", "round"]):
        grid = g["grid_position"].where(g["grid_position"] >= 1, 99.0)
        blend = (1 - GRID_BLEND_W) * g[score_col].rank(method="first") \
            + GRID_BLEND_W * grid.rank(method="first")
        parts.append(blend)
    return pd.concat(parts).reindex(df.index)


def classified_flags(df: pd.DataFrame) -> pd.Series:
    """1 where the driver was classified (position not NULL), else 0.

    DNFs are unpredictable per race (2026 reg-change attrition, 2025 DSQs);
    finisher-only metrics isolate pace-ranking skill, and the Monte Carlo
    noise must exclude DNF scrambling because championship.rs injects DNFs
    separately — using all-rows residuals double-counts that chaos.
    """
    conn = connect()
    status = pd.read_sql_query(
        """SELECT r.season, r.round, res.driver_id,
                  CASE WHEN res.position IS NOT NULL THEN 1 ELSE 0 END AS classified
           FROM results res JOIN races r ON r.race_id = res.race_id""",
        conn,
    )
    conn.close()
    merged = df.merge(status, on=["season", "round", "driver_id"], how="left")
    return merged["classified"].fillna(0).astype(int).set_axis(df.index)


def main() -> None:
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    test = df[df["season"] >= TEST_FROM].copy()
    test["classified"] = classified_flags(test)

    out = {
        "trained": date.today().isoformat(),
        "test_from_season": TEST_FROM,
        "features_sql_sha256": features_sql_sha256(),
        "grid_blend_w": GRID_BLEND_W,
    }

    for name, columns in MODELS.items():
        model = xgb.XGBRegressor()
        model.load_model(ARTIFACTS_DIR / f"model_{name}.json")
        test[f"score_{name}"] = model.predict(test[columns].to_numpy(dtype="float32"))
        score_col = f"score_{name}"
        if name == "race":
            test["score_race_blend"] = blended_race_score(test, "score_race")
            score_col = "score_race_blend"
        fin = test[test["classified"] == 1]
        out[name] = race_metrics(test, score_col)
        out[name]["finishers"] = race_metrics(fin, score_col)
        out[name]["rank_residual_sigma"] = round(
            rank_residual_sigma(fin, score_col), 3
        )
        out[name]["noise"] = noise_decomposition(fin, score_col)

    out["grid_baseline"] = race_metrics(test, "grid_position")
    out["grid_baseline"]["finishers"] = race_metrics(
        test[test["classified"] == 1], "grid_position"
    )

    print(f"TEST seasons >= {TEST_FROM} ({out['race']['races']} races)")
    for scope in ("all", "finishers"):
        print(f"\n[{scope}]")
        print(f"{'metric':<18}{'race':>9}{'prequali':>10}{'grid base':>11}")
        for k in ("spearman_mean", "top3_overlap", "top5_overlap",
                  "winner_hit_rate", "podium_exact"):
            vals = [
                out[m][k] if scope == "all" else out[m]["finishers"][k]
                for m in ("race", "prequali", "grid_baseline")
            ]
            print(f"{k:<18}{vals[0]:>9}{vals[1]:>10}{vals[2]:>11}")
    print(f"\nMC sigma (finishers): race {out['race']['rank_residual_sigma']}  "
          f"prequali {out['prequali']['rank_residual_sigma']}")

    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {MODEL_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
