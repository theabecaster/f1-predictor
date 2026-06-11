"""Backfill 2014-present F1 data from the Jolpica API into data/f1.db.

Resumable: completed (endpoint, season) pairs are recorded in sync_log and
skipped on re-run. Throttled to stay well under Jolpica's 4 req/s burst and
500 req/hr sustained limits. All writes are idempotent UPSERTs.

Run:  uv run python -m f1ml.download [--from 2014] [--to <current year>]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import date, datetime, timezone

import requests

from .db import connect

BASE = "https://api.jolpi.ca/ergast/f1"
PAGE_LIMIT = 100
THROTTLE_S = 0.35  # ~2.8 req/s burst, and a full backfill stays under 500/hr
# standings intentionally excluded: championship position is computed in
# shared/features.sql from cumulative points, saving ~540 API calls
SEASON_ENDPOINTS = ("schedule", "results", "qualifying", "sprint")

_session = requests.Session()
_session.headers["User-Agent"] = "f1-predictor (personal hobby project)"


def _get(path: str, offset: int = 0) -> dict:
    url = f"{BASE}/{path}.json?limit={PAGE_LIMIT}&offset={offset}"
    for attempt in range(6):
        time.sleep(THROTTLE_S)
        resp = _session.get(url, timeout=30)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 10))
            print(f"  429 rate-limited, sleeping {wait}s", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()["MRData"]
    raise RuntimeError(f"giving up after repeated 429s: {url}")


def _paginate(path: str, list_path: list[str]) -> list[dict]:
    """Fetch all pages of `path`; list_path walks MRData to the item list."""
    items: list[dict] = []
    offset = 0
    while True:
        data = _get(path, offset)
        node = data
        for key in list_path:
            node = node.get(key, [] if key == list_path[-1] else {})
        items.extend(node)
        total = int(data.get("total", 0))
        offset += PAGE_LIMIT
        if offset >= total:
            return items


def _ms(lap_time: str | None) -> int | None:
    """'1:23.456' -> 83456. Jolpica also emits '' for no time."""
    if not lap_time:
        return None
    try:
        if ":" in lap_time:
            m, s = lap_time.split(":")
            return int(round((int(m) * 60 + float(s)) * 1000))
        return int(round(float(lap_time) * 1000))
    except ValueError:
        return None


def _upsert_driver(conn: sqlite3.Connection, d: dict) -> None:
    conn.execute(
        """INSERT INTO drivers (driver_id, code, number, given_name, family_name)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(driver_id) DO UPDATE SET
             code=excluded.code, number=excluded.number""",
        (d["driverId"], d.get("code"), d.get("permanentNumber"),
         d["givenName"], d["familyName"]),
    )


def _upsert_constructor(conn: sqlite3.Connection, c: dict) -> None:
    conn.execute(
        """INSERT INTO constructors (constructor_id, name) VALUES (?, ?)
           ON CONFLICT(constructor_id) DO UPDATE SET name=excluded.name""",
        (c["constructorId"], c["name"]),
    )


def _upsert_race(conn: sqlite3.Connection, race: dict) -> str:
    race_id = f"{race['season']}_{race['round']}"
    # schedule payloads carry a "Sprint" session block on sprint weekends;
    # results payloads don't, so never overwrite an existing 1 with 0
    has_sprint = 1 if "Sprint" in race else 0
    conn.execute(
        """INSERT INTO races (race_id, season, round, circuit_id, race_name,
                              race_date, race_time, has_sprint)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(race_id) DO UPDATE SET
             race_name=excluded.race_name, race_date=excluded.race_date,
             race_time=excluded.race_time,
             has_sprint=MAX(races.has_sprint, excluded.has_sprint)""",
        (race_id, int(race["season"]), int(race["round"]),
         race["Circuit"]["circuitId"], race["raceName"],
         race["date"], race.get("time"), has_sprint),
    )
    return race_id


def _done(conn: sqlite3.Connection, endpoint: str, season: int) -> bool:
    return conn.execute(
        "SELECT 1 FROM sync_log WHERE endpoint=? AND season=? AND round=0",
        (endpoint, season),
    ).fetchone() is not None


def _mark_done(conn: sqlite3.Connection, endpoint: str, season: int) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO sync_log (endpoint, season, round, fetched_at)
           VALUES (?, ?, 0, ?)""",
        (endpoint, season, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()


def sync_schedule(conn: sqlite3.Connection, season: int) -> None:
    for race in _paginate(f"{season}", ["RaceTable", "Races"]):
        _upsert_race(conn, race)


def sync_results(conn: sqlite3.Connection, season: int) -> None:
    for race in _paginate(f"{season}/results", ["RaceTable", "Races"]):
        race_id = _upsert_race(conn, race)
        for r in race.get("Results", []):
            _upsert_driver(conn, r["Driver"])
            _upsert_constructor(conn, r["Constructor"])
            conn.execute(
                """INSERT INTO results (race_id, driver_id, constructor_id, grid,
                                        position, position_text, position_order,
                                        points, laps, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(race_id, driver_id) DO UPDATE SET
                     grid=excluded.grid, position=excluded.position,
                     position_text=excluded.position_text,
                     position_order=excluded.position_order,
                     points=excluded.points, laps=excluded.laps,
                     status=excluded.status""",
                (race_id, r["Driver"]["driverId"], r["Constructor"]["constructorId"],
                 int(r.get("grid", 0)),
                 int(r["position"]) if r.get("positionText", "").isdigit() else None,
                 r.get("positionText"),
                 int(r["position"]),  # Ergast "position" in Results == positionOrder rank
                 float(r.get("points", 0)), int(r.get("laps", 0)), r.get("status")),
            )


def sync_qualifying(conn: sqlite3.Connection, season: int) -> None:
    for race in _paginate(f"{season}/qualifying", ["RaceTable", "Races"]):
        race_id = _upsert_race(conn, race)
        for q in race.get("QualifyingResults", []):
            _upsert_driver(conn, q["Driver"])
            conn.execute(
                """INSERT INTO qualifying (race_id, driver_id, position, q1_ms, q2_ms, q3_ms)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(race_id, driver_id) DO UPDATE SET
                     position=excluded.position, q1_ms=excluded.q1_ms,
                     q2_ms=excluded.q2_ms, q3_ms=excluded.q3_ms""",
                (race_id, q["Driver"]["driverId"], int(q["position"]),
                 _ms(q.get("Q1")), _ms(q.get("Q2")), _ms(q.get("Q3"))),
            )


def sync_sprint(conn: sqlite3.Connection, season: int) -> None:
    if season < 2021:  # sprints introduced 2021
        return
    for race in _paginate(f"{season}/sprint", ["RaceTable", "Races"]):
        race_id = _upsert_race(conn, race)
        for r in race.get("SprintResults", []):
            _upsert_driver(conn, r["Driver"])
            _upsert_constructor(conn, r["Constructor"])
            conn.execute(
                """INSERT INTO sprint_results (race_id, driver_id, position_order, points)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(race_id, driver_id) DO UPDATE SET
                     position_order=excluded.position_order, points=excluded.points""",
                (race_id, r["Driver"]["driverId"], int(r["position"]),
                 float(r.get("points", 0))),
            )


def sync_standings(conn: sqlite3.Connection, season: int) -> None:
    """Standings after every completed round of the season."""
    rounds = [
        row[0] for row in conn.execute(
            """SELECT DISTINCT r.round FROM races r
               JOIN results res ON res.race_id = r.race_id
               WHERE r.season=? ORDER BY r.round""",
            (season,),
        )
    ]
    for rnd in rounds:
        already = conn.execute(
            "SELECT 1 FROM driver_standings WHERE season=? AND round=? LIMIT 1",
            (season, rnd),
        ).fetchone()
        if already:
            continue
        for lst in _paginate(f"{season}/{rnd}/driverstandings",
                             ["StandingsTable", "StandingsLists"]):
            for s in lst.get("DriverStandings", []):
                _upsert_driver(conn, s["Driver"])
                conn.execute(
                    """INSERT OR REPLACE INTO driver_standings
                       (season, round, driver_id, position, points, wins)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (season, rnd, s["Driver"]["driverId"],
                     int(s["position"]) if s.get("position") else None,
                     float(s.get("points", 0)), int(s.get("wins", 0))),
                )
        for lst in _paginate(f"{season}/{rnd}/constructorstandings",
                             ["StandingsTable", "StandingsLists"]):
            for s in lst.get("ConstructorStandings", []):
                _upsert_constructor(conn, s["Constructor"])
                conn.execute(
                    """INSERT OR REPLACE INTO constructor_standings
                       (season, round, constructor_id, position, points, wins)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (season, rnd, s["Constructor"]["constructorId"],
                     int(s["position"]) if s.get("position") else None,
                     float(s.get("points", 0)), int(s.get("wins", 0))),
                )
        conn.commit()
        print(f"  standings {season} round {rnd}", flush=True)


SYNCERS = {
    "schedule": sync_schedule,
    "results": sync_results,
    "qualifying": sync_qualifying,
    "sprint": sync_sprint,
    "standings": sync_standings,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", type=int, default=2014)
    parser.add_argument("--to", dest="end", type=int, default=date.today().year)
    args = parser.parse_args()

    conn = connect()
    current_year = date.today().year
    for season in range(args.start, args.end + 1):
        for name in SEASON_ENDPOINTS:
            # never mark the in-progress season done so re-runs refresh it
            skip_marking = season >= current_year
            if not skip_marking and _done(conn, name, season):
                continue
            print(f"{season} {name} ...", flush=True)
            SYNCERS[name](conn, season)
            conn.commit()
            if not skip_marking:
                _mark_done(conn, name, season)
    n_races, n_results = conn.execute(
        "SELECT (SELECT COUNT(*) FROM races), (SELECT COUNT(*) FROM results)"
    ).fetchone()
    print(f"done: {n_races} races, {n_results} results rows")


if __name__ == "__main__":
    sys.exit(main())
