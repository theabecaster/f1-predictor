"""Build the training matrix by running shared/features.sql for every
completed race, 2014-present. Writes ml/artifacts/features.parquet.

Run:  uv run python -m f1ml.build_features
"""

from __future__ import annotations

import pandas as pd

from .db import ARTIFACTS_DIR, connect
from .features import FEATURE_COLUMNS, FILL_MISSING, features_sql


def build() -> pd.DataFrame:
    conn = connect()
    sql = features_sql()
    races = pd.read_sql_query(
        """SELECT r.season, r.round, r.race_id FROM races r
           WHERE EXISTS (SELECT 1 FROM results res WHERE res.race_id = r.race_id)
             AND r.season >= 2014
           ORDER BY r.season, r.round""",
        conn,
    )
    frames = []
    for row in races.itertuples():
        df = pd.read_sql_query(
            sql, conn, params={"season": int(row.season), "round": int(row.round)}
        )
        df.insert(0, "season", row.season)
        df.insert(1, "round", row.round)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    for col, fill in FILL_MISSING.items():
        out[col] = out[col].fillna(fill)
    out = out.dropna(subset=["actual_finish"])  # only rows with a known label
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].astype("float32")
    return out


def main() -> None:
    out = build()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS_DIR / "features.parquet"
    out.to_parquet(path, index=False)
    print(f"wrote {len(out)} rows, {out['season'].nunique()} seasons -> {path}")
    print(out.groupby("season").size())


if __name__ == "__main__":
    main()
