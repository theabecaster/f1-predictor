use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rusqlite::Connection;

use crate::domain::{DriverStanding, Race};

/// Repo root: --root flag, $F1TUI_ROOT, or walk up from exe/cwd looking for shared/schema.sql.
pub fn find_root(cli_root: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(r) = cli_root {
        return Ok(r);
    }
    if let Ok(r) = std::env::var("F1TUI_ROOT") {
        return Ok(PathBuf::from(r));
    }
    let mut dir = std::env::current_dir()?;
    loop {
        if dir.join("shared/schema.sql").exists() {
            return Ok(dir);
        }
        if !dir.pop() {
            break;
        }
    }
    let home = dirs::home_dir().context("no home dir")?.join("f1-predictor");
    if home.join("shared/schema.sql").exists() {
        return Ok(home);
    }
    anyhow::bail!("could not locate f1-predictor root (try --root or F1TUI_ROOT)")
}

pub fn open(root: &Path) -> Result<Connection> {
    let db_path = root.join("data/f1.db");
    std::fs::create_dir_all(db_path.parent().unwrap())?;
    let conn = Connection::open(&db_path)?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.execute_batch(&std::fs::read_to_string(root.join("shared/schema.sql"))?)?;
    // additive migration for DBs created before has_sprint existed
    let _ = conn.execute("ALTER TABLE races ADD COLUMN has_sprint INTEGER NOT NULL DEFAULT 0", []);
    Ok(conn)
}

pub fn season_races(conn: &Connection, season: i64) -> Result<Vec<Race>> {
    let mut stmt = conn.prepare(
        "SELECT r.race_id, r.season, r.round, r.race_name, r.circuit_id, r.race_date,
                EXISTS(SELECT 1 FROM results res WHERE res.race_id = r.race_id),
                EXISTS(SELECT 1 FROM qualifying q WHERE q.race_id = r.race_id),
                r.has_sprint
         FROM races r WHERE r.season = ?1 ORDER BY r.round",
    )?;
    let races = stmt
        .query_map([season], |row| {
            Ok(Race {
                race_id: row.get(0)?,
                season: row.get(1)?,
                round: row.get(2)?,
                race_name: row.get(3)?,
                circuit_id: row.get(4)?,
                race_date: row.get(5)?,
                has_results: row.get(6)?,
                has_qualifying: row.get(7)?,
                has_sprint: row.get::<_, i64>(8)? != 0,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(races)
}

/// Non-finish markers (DNF/DNS/DSQ) per driver, from Ergast-style
/// position_text + status. Empty for drivers who finished.
pub fn finish_markers(
    conn: &Connection,
    season: i64,
    round: i64,
) -> Result<std::collections::HashMap<String, String>> {
    let mut stmt = conn.prepare(
        "SELECT res.driver_id, res.position_text, res.status
         FROM results res JOIN races r ON r.race_id = res.race_id
         WHERE r.season = ?1 AND r.round = ?2 AND res.position IS NULL",
    )?;
    let rows = stmt.query_map([season, round], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?.unwrap_or_default(),
            row.get::<_, Option<String>>(2)?.unwrap_or_default(),
        ))
    })?;
    let mut out = std::collections::HashMap::new();
    for row in rows {
        let (driver_id, pos_text, status) = row?;
        out.insert(driver_id, classify_marker(&pos_text, &status).to_string());
    }
    Ok(out)
}

/// Ergast-style non-finish classification from position_text + status.
fn classify_marker(pos_text: &str, status: &str) -> &'static str {
    if status.starts_with("Did not start")
        || status.starts_with("Did not qualify")
        || pos_text == "W"
    {
        "DNS"
    } else if pos_text == "D" || pos_text == "E" {
        "DSQ"
    } else {
        "DNF"
    }
}

/// Current WDC standings (race + sprint points, countback tiebreak).
/// The driver_standings table is only filled by the ml/ download path,
/// so compute from results like championship.rs does.
pub fn wdc_standings(conn: &Connection, season: i64) -> Result<Vec<DriverStanding>> {
    let mut stmt = conn.prepare(
        "WITH race_pts AS (
            SELECT res.driver_id,
                   SUM(res.points) AS pts,
                   SUM(CASE WHEN res.position_order = 1 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN res.position_order <= 3 THEN 1 ELSE 0 END) AS podiums,
                   SUM(CASE WHEN res.position_order = 2 THEN 1 ELSE 0 END) AS p2,
                   SUM(CASE WHEN res.position_order = 3 THEN 1 ELSE 0 END) AS p3
            FROM results res JOIN races r ON r.race_id = res.race_id
            WHERE r.season = ?1 GROUP BY res.driver_id
        ),
        sprint_pts AS (
            SELECT sp.driver_id, SUM(sp.points) AS pts
            FROM sprint_results sp JOIN races r ON r.race_id = sp.race_id
            WHERE r.season = ?1 GROUP BY sp.driver_id
        ),
        latest_team AS (
            SELECT res.driver_id, res.constructor_id,
                   ROW_NUMBER() OVER (PARTITION BY res.driver_id ORDER BY r.race_date DESC) AS rn
            FROM results res JOIN races r ON r.race_id = res.race_id
            WHERE r.season = ?1
        )
        SELECT d.driver_id, d.code, d.given_name || ' ' || d.family_name, c.name,
               COALESCE(rp.pts, 0) + COALESCE(spr.pts, 0) AS total,
               COALESCE(rp.wins, 0), COALESCE(rp.podiums, 0)
        FROM latest_team lt
        JOIN drivers d ON d.driver_id = lt.driver_id
        JOIN constructors c ON c.constructor_id = lt.constructor_id
        LEFT JOIN race_pts rp ON rp.driver_id = lt.driver_id
        LEFT JOIN sprint_pts spr ON spr.driver_id = lt.driver_id
        WHERE lt.rn = 1
        ORDER BY total DESC, COALESCE(rp.wins, 0) DESC,
                 COALESCE(rp.p2, 0) DESC, COALESCE(rp.p3, 0) DESC",
    )?;
    let standings = stmt
        .query_map([season], |row| {
            Ok(DriverStanding {
                driver_id: row.get(0)?,
                code: row.get(1)?,
                full_name: row.get(2)?,
                constructor_name: row.get(3)?,
                points: row.get(4)?,
                wins: row.get(5)?,
                podiums: row.get(6)?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(standings)
}

/// One completed-race line for a driver (sprint points folded in to match
/// how the standings sum them).
#[derive(Debug, Clone)]
pub struct DriverResultRow {
    pub grid: Option<i64>,
    pub position: Option<i64>,
    pub marker: Option<String>,
    pub points: f64,
}

pub fn driver_results(
    conn: &Connection,
    season: i64,
    driver_id: &str,
) -> Result<std::collections::HashMap<i64, DriverResultRow>> {
    let mut stmt = conn.prepare(
        "SELECT r.round, res.grid, res.position, res.position_text, res.status,
                res.points + COALESCE(sp.points, 0)
         FROM results res
         JOIN races r ON r.race_id = res.race_id
         LEFT JOIN sprint_results sp
           ON sp.race_id = res.race_id AND sp.driver_id = res.driver_id
         WHERE r.season = ?1 AND res.driver_id = ?2",
    )?;
    let mut rows = stmt.query(rusqlite::params![season, driver_id])?;
    let mut out = std::collections::HashMap::new();
    while let Some(row) = rows.next()? {
        let round: i64 = row.get(0)?;
        let position: Option<i64> = row.get(2)?;
        let pos_text: Option<String> = row.get(3)?;
        let status: Option<String> = row.get(4)?;
        let marker = position.is_none().then(|| {
            classify_marker(&pos_text.unwrap_or_default(), &status.unwrap_or_default()).to_string()
        });
        out.insert(
            round,
            DriverResultRow { grid: row.get(1)?, position, marker, points: row.get(5)? },
        );
    }
    Ok(out)
}

/// Qualifying position per round for a driver (for upcoming races where
/// quali has run but the race hasn't).
pub fn driver_quali(
    conn: &Connection,
    season: i64,
    driver_id: &str,
) -> Result<std::collections::HashMap<i64, i64>> {
    let mut stmt = conn.prepare(
        "SELECT r.round, q.position FROM qualifying q
         JOIN races r ON r.race_id = q.race_id
         WHERE r.season = ?1 AND q.driver_id = ?2",
    )?;
    let rows = stmt
        .query_map(rusqlite::params![season, driver_id], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<std::result::Result<std::collections::HashMap<i64, i64>, _>>()?;
    Ok(rows)
}

pub fn latest_season(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("SELECT COALESCE(MAX(season), 2014) FROM races", [], |r| r.get(0))?)
}
