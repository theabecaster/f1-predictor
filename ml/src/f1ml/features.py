"""Feature contract shared by all ml scripts."""

from __future__ import annotations

import hashlib

from .db import FEATURES_SQL_PATH

# Order matters: this is the model input column order, mirrored in features.json.
FEATURE_COLUMNS = [
    "grid_position",
    "avg_finish_last5",
    "constructor_points_share",
    "championship_position",
]

# Used for rookies / round-1 cold starts; midfield-ish neutral values.
FILL_MISSING = {
    "grid_position": 11.0,
    "avg_finish_last5": 11.0,
    "constructor_points_share": 0.05,
    "championship_position": 11.0,
}

DISPLAY_COLUMNS = [
    "driver_id", "code", "full_name", "constructor_id", "constructor_name",
]


def features_sql() -> str:
    return FEATURES_SQL_PATH.read_text()


def features_sql_sha256() -> str:
    return hashlib.sha256(FEATURES_SQL_PATH.read_bytes()).hexdigest()
