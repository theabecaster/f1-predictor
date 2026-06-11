-- Raw F1 data cache. Single source of truth for both ml/ (Python) and app/ (Rust).
-- All IDs are Ergast/Jolpica string identifiers.

CREATE TABLE IF NOT EXISTS races (
    race_id     TEXT PRIMARY KEY,           -- "<season>_<round>", e.g. "2024_10"
    season      INTEGER NOT NULL,
    round       INTEGER NOT NULL,
    circuit_id  TEXT NOT NULL,
    race_name   TEXT NOT NULL,
    race_date   TEXT NOT NULL,              -- ISO date
    race_time   TEXT,                       -- ISO time (UTC), nullable for old races
    has_sprint  INTEGER NOT NULL DEFAULT 0, -- 1 if the weekend includes a sprint
    UNIQUE (season, round)
);

CREATE TABLE IF NOT EXISTS drivers (
    driver_id   TEXT PRIMARY KEY,
    code        TEXT,                       -- "VER", may be null for old drivers
    number      TEXT,
    given_name  TEXT NOT NULL,
    family_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS constructors (
    constructor_id TEXT PRIMARY KEY,
    name           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS results (
    race_id        TEXT NOT NULL REFERENCES races (race_id),
    driver_id      TEXT NOT NULL REFERENCES drivers (driver_id),
    constructor_id TEXT NOT NULL REFERENCES constructors (constructor_id),
    grid           INTEGER,                 -- 0 = pit-lane start in Ergast convention
    position       INTEGER,                 -- NULL when not classified
    position_text  TEXT,                    -- "R", "D", "W" etc. identify DNF/DSQ
    position_order INTEGER NOT NULL,        -- always-populated rank incl. DNFs
    points         REAL NOT NULL DEFAULT 0,
    laps           INTEGER,
    status         TEXT,
    PRIMARY KEY (race_id, driver_id)
);

CREATE TABLE IF NOT EXISTS qualifying (
    race_id   TEXT NOT NULL REFERENCES races (race_id),
    driver_id TEXT NOT NULL REFERENCES drivers (driver_id),
    position  INTEGER NOT NULL,
    q1_ms     INTEGER,
    q2_ms     INTEGER,
    q3_ms     INTEGER,
    PRIMARY KEY (race_id, driver_id)
);

CREATE TABLE IF NOT EXISTS sprint_results (
    race_id        TEXT NOT NULL REFERENCES races (race_id),
    driver_id      TEXT NOT NULL REFERENCES drivers (driver_id),
    position_order INTEGER NOT NULL,
    points         REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (race_id, driver_id)
);

-- Standings AFTER the given round completed.
CREATE TABLE IF NOT EXISTS driver_standings (
    season    INTEGER NOT NULL,
    round     INTEGER NOT NULL,
    driver_id TEXT NOT NULL REFERENCES drivers (driver_id),
    position  INTEGER,
    points    REAL NOT NULL DEFAULT 0,
    wins      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (season, round, driver_id)
);

CREATE TABLE IF NOT EXISTS constructor_standings (
    season         INTEGER NOT NULL,
    round          INTEGER NOT NULL,
    constructor_id TEXT NOT NULL REFERENCES constructors (constructor_id),
    position       INTEGER,
    points         REAL NOT NULL DEFAULT 0,
    wins           INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (season, round, constructor_id)
);

-- Incremental-sync bookkeeping: one row per (endpoint, season, round) fetched.
CREATE TABLE IF NOT EXISTS sync_log (
    endpoint   TEXT NOT NULL,
    season     INTEGER NOT NULL,
    round      INTEGER NOT NULL DEFAULT 0,  -- 0 = season-level endpoint
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (endpoint, season, round)
);

CREATE INDEX IF NOT EXISTS idx_results_driver ON results (driver_id);
CREATE INDEX IF NOT EXISTS idx_races_season ON races (season, round);
CREATE INDEX IF NOT EXISTS idx_races_circuit ON races (circuit_id, race_date);
CREATE INDEX IF NOT EXISTS idx_races_date ON races (race_date);
CREATE INDEX IF NOT EXISTS idx_qualifying_driver ON qualifying (driver_id);
CREATE INDEX IF NOT EXISTS idx_results_constructor ON results (constructor_id);
