//! Incremental Jolpica sync for the current season: schedule, missing race
//! results, and qualifying for the next round. Under ~10 requests per run.

use std::path::PathBuf;

use anyhow::{Context, Result};
use rusqlite::Connection;
use serde_json::Value;
use tokio::time::{Duration, sleep};

use crate::db;

const BASE: &str = "https://api.jolpi.ca/ergast/f1";
const THROTTLE: Duration = Duration::from_millis(350);

async fn get(client: &reqwest::Client, path: &str) -> Result<Value> {
    sleep(THROTTLE).await;
    let url = format!("{BASE}/{path}.json?limit=100");
    let v: Value = client
        .get(&url)
        .send()
        .await?
        .error_for_status()
        .with_context(|| url.clone())?
        .json()
        .await?;
    Ok(v["MRData"].clone())
}

fn ms(t: Option<&str>) -> Option<i64> {
    let t = t?;
    if let Some((m, s)) = t.split_once(':') {
        Some(((m.parse::<f64>().ok()? * 60.0 + s.parse::<f64>().ok()?) * 1000.0).round() as i64)
    } else {
        Some((t.parse::<f64>().ok()? * 1000.0).round() as i64)
    }
}

fn upsert_driver(conn: &Connection, d: &Value) -> Result<()> {
    conn.execute(
        "INSERT INTO drivers (driver_id, code, number, given_name, family_name)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(driver_id) DO UPDATE SET code=excluded.code",
        rusqlite::params![
            d["driverId"].as_str(),
            d["code"].as_str(),
            d["permanentNumber"].as_str(),
            d["givenName"].as_str(),
            d["familyName"].as_str()
        ],
    )?;
    Ok(())
}

fn upsert_race(conn: &Connection, race: &Value) -> Result<String> {
    let season: i64 = race["season"].as_str().context("season")?.parse()?;
    let round: i64 = race["round"].as_str().context("round")?.parse()?;
    let race_id = format!("{season}_{round}");
    // schedule payloads carry a "Sprint" block on sprint weekends; results
    // payloads don't, so never downgrade an existing 1
    let has_sprint = if race.get("Sprint").is_some() { 1i64 } else { 0 };
    conn.execute(
        "INSERT INTO races (race_id, season, round, circuit_id, race_name, race_date,
                            race_time, has_sprint)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(race_id) DO UPDATE SET race_name=excluded.race_name,
           race_date=excluded.race_date, race_time=excluded.race_time,
           has_sprint=MAX(races.has_sprint, excluded.has_sprint)",
        rusqlite::params![
            race_id,
            season,
            round,
            race["Circuit"]["circuitId"].as_str(),
            race["raceName"].as_str(),
            race["date"].as_str(),
            race["time"].as_str(),
            has_sprint
        ],
    )?;
    Ok(race_id)
}

/// Returns the number of races whose results/qualifying were newly stored.
pub async fn sync_current_season(root: PathBuf) -> Result<usize> {
    let conn = db::open(&root)?;
    let client =
        reqwest::Client::builder().user_agent("f1-predictor (personal hobby project)").build()?;
    let mut updates = 0usize;

    let season: i64 = chrono::Utc::now().format("%Y").to_string().parse()?;

    // 1. schedule (new races / date changes)
    let sched = get(&client, &season.to_string()).await?;
    if let Some(races) = sched["RaceTable"]["Races"].as_array() {
        for race in races {
            upsert_race(&conn, race)?;
        }
    }

    // 2. results for past races we don't have yet
    let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let missing: Vec<i64> = conn
        .prepare(
            // `<=` so a race is queried on its own day too — Jolpica may not
            // have results yet, but the periodic re-sync converges once it does
            "SELECT round FROM races r WHERE r.season=?1 AND r.race_date <= ?2
             AND NOT EXISTS (SELECT 1 FROM results res WHERE res.race_id=r.race_id)
             ORDER BY round",
        )?
        .query_map(rusqlite::params![season, today], |row| row.get(0))?
        .collect::<std::result::Result<_, _>>()?;

    for round in missing {
        let data = get(&client, &format!("{season}/{round}/results")).await?;
        let Some(races) = data["RaceTable"]["Races"].as_array() else { continue };
        for race in races {
            let race_id = upsert_race(&conn, race)?;
            for r in race["Results"].as_array().unwrap_or(&vec![]) {
                upsert_driver(&conn, &r["Driver"])?;
                conn.execute(
                    "INSERT INTO constructors (constructor_id, name) VALUES (?1, ?2)
                     ON CONFLICT(constructor_id) DO UPDATE SET name=excluded.name",
                    rusqlite::params![
                        r["Constructor"]["constructorId"].as_str(),
                        r["Constructor"]["name"].as_str()
                    ],
                )?;
                let pos_text = r["positionText"].as_str().unwrap_or("");
                conn.execute(
                    "INSERT INTO results (race_id, driver_id, constructor_id, grid, position,
                       position_text, position_order, points, laps, status)
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
                     ON CONFLICT(race_id, driver_id) DO UPDATE SET grid=excluded.grid,
                       position=excluded.position, position_text=excluded.position_text,
                       position_order=excluded.position_order, points=excluded.points,
                       laps=excluded.laps, status=excluded.status",
                    rusqlite::params![
                        race_id,
                        r["Driver"]["driverId"].as_str(),
                        r["Constructor"]["constructorId"].as_str(),
                        r["grid"].as_str().and_then(|s| s.parse::<i64>().ok()),
                        pos_text.parse::<i64>().ok(),
                        pos_text,
                        r["position"].as_str().and_then(|s| s.parse::<i64>().ok()),
                        r["points"].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0),
                        r["laps"].as_str().and_then(|s| s.parse::<i64>().ok()),
                        r["status"].as_str()
                    ],
                )?;
            }
            updates += 1;
        }
    }

    // 3. qualifying for rounds without it (next race weekend, typically)
    let no_quali: Vec<i64> = conn
        .prepare(
            "SELECT round FROM races r WHERE r.season=?1
             AND NOT EXISTS (SELECT 1 FROM qualifying q WHERE q.race_id=r.race_id)
             AND r.race_date <= date(?2, '+3 days')
             ORDER BY round",
        )?
        .query_map(rusqlite::params![season, today], |row| row.get(0))?
        .collect::<std::result::Result<_, _>>()?;

    for round in no_quali {
        let data = get(&client, &format!("{season}/{round}/qualifying")).await?;
        let Some(races) = data["RaceTable"]["Races"].as_array() else { continue };
        for race in races {
            let race_id = upsert_race(&conn, race)?;
            let mut any = false;
            for q in race["QualifyingResults"].as_array().unwrap_or(&vec![]) {
                upsert_driver(&conn, &q["Driver"])?;
                conn.execute(
                    "INSERT INTO qualifying (race_id, driver_id, position, q1_ms, q2_ms, q3_ms)
                     VALUES (?1,?2,?3,?4,?5,?6)
                     ON CONFLICT(race_id, driver_id) DO UPDATE SET position=excluded.position,
                       q1_ms=excluded.q1_ms, q2_ms=excluded.q2_ms, q3_ms=excluded.q3_ms",
                    rusqlite::params![
                        race_id,
                        q["Driver"]["driverId"].as_str(),
                        q["position"].as_str().and_then(|s| s.parse::<i64>().ok()),
                        ms(q["Q1"].as_str()),
                        ms(q["Q2"].as_str()),
                        ms(q["Q3"].as_str())
                    ],
                )?;
                any = true;
            }
            if any {
                updates += 1;
            }
        }
    }

    Ok(updates)
}
