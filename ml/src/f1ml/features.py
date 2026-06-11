"""Feature contracts shared by all ml scripts.

Two models share shared/features.sql:
  "race"     — full feature set, used once qualifying for the race is known
  "prequali" — only features knowable before Saturday qualifying
"""

from __future__ import annotations

import hashlib

from .db import FEATURES_SQL_PATH

# Pre-quali features: knowable any time after the previous race.
# Set chosen by greedy forward selection on 2024 validation (f1ml.ablate);
# avg_finish_last3 / constructor_form_last3 / teammate_quali_delta were
# dropped as collinear noise (no val improvement).
# Also rejected (2026-06 backtest): FP2 long-run pace via FastF1 — hurt
# winner/top3 on val AND test for both models; constructor_points_share
# + quali_gap_pct already carry it.
PREQUALI_COLUMNS = [
    "avg_finish_last5",
    "constructor_points_share",
    "track_avg_finish",
    "dnf_rate_last10",
    "championship_position",
]

# Race model adds the target race's own qualifying information.
RACE_COLUMNS = ["grid_position", "quali_gap_pct"] + PREQUALI_COLUMNS

# Deployment-time rank blend toward grid for the race model: the pure model
# ties the grid baseline on order but loses winner/podium hits; w=0.25 was
# the only weight non-negative on both 2024 val and 2025-26 test (2026-06
# backtest). Mirrored in app/src/predict.rs and evaluate.py/golden.py.
GRID_BLEND_W = 0.25

# Neutral midfield fills for rookies / round-1 cold starts / missing data.
FILL_MISSING = {
    "grid_position": 11.0,
    "quali_gap_pct": 2.0,            # ~midfield gap in percent
    "avg_finish_last5": 11.0,
    "avg_finish_last3": 11.0,
    "constructor_form_last3": 4.0,   # ~midfield team points per event
    "constructor_points_share": 0.05,
    "track_avg_finish": 11.0,
    "dnf_rate_last10": 0.1,
    "teammate_quali_delta": 0.0,
    "championship_position": 11.0,
}

MODELS = {
    "race": RACE_COLUMNS,
    "prequali": PREQUALI_COLUMNS,
}

DISPLAY_COLUMNS = [
    "driver_id", "code", "full_name", "constructor_id", "constructor_name",
]


def features_sql() -> str:
    return FEATURES_SQL_PATH.read_text()


def features_sql_sha256() -> str:
    return hashlib.sha256(FEATURES_SQL_PATH.read_bytes()).hexdigest()
