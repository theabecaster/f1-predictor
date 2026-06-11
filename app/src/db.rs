use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rusqlite::Connection;

use crate::domain::Race;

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
    let _ = conn.execute(
        "ALTER TABLE races ADD COLUMN has_sprint INTEGER NOT NULL DEFAULT 0",
        [],
    );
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

pub fn latest_season(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("SELECT COALESCE(MAX(season), 2014) FROM races", [], |r| r.get(0))?)
}
