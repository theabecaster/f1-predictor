"""Print the Python-side predicted order for a race — used to (re)generate
the GOLDEN_ORDER constant in app/tests/golden_race.rs after a retrain.

Run:  uv run python -m f1ml.golden 2025 10
"""

from __future__ import annotations

import sys

import pandas as pd
import xgboost as xgb

from .db import ARTIFACTS_DIR
from .features import GRID_BLEND_W, RACE_COLUMNS


def main() -> None:
    season, rnd = int(sys.argv[1]), int(sys.argv[2])
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    g = df[(df.season == season) & (df["round"] == rnd)].copy()
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS_DIR / "model_race.json")
    g["score"] = model.predict(g[RACE_COLUMNS].to_numpy(dtype="float32"))
    # same deployment blend as app/src/predict.rs; ranks use a driver_id
    # tiebreak so Python and Rust agree exactly (grid ties at 0 = pit lane)
    g = g.sort_values(["score", "driver_id"])
    g["mrank"] = range(1, len(g) + 1)
    g["grid_eff"] = g["grid_position"].where(g["grid_position"] >= 1, 99.0)
    g = g.sort_values(["grid_eff", "driver_id"])
    g["grank"] = range(1, len(g) + 1)
    g["blend"] = (1 - GRID_BLEND_W) * g["mrank"] + GRID_BLEND_W * g["grank"]
    g = g.sort_values(["blend", "driver_id"])
    print(f"// golden order for {season} round {rnd} (race model)")
    ids = list(g.driver_id)
    for i in range(0, len(ids), 5):
        row = ", ".join(f'"{d}"' for d in ids[i:i + 5])
        print(f"    {row},")


if __name__ == "__main__":
    main()
