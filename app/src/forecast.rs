//! Season-forecast orchestration: assembles per-race strengths from the
//! pre-quali model, loads calibrated noise from model/metrics.json, and
//! hands off to championship::simulate. Blocking — callers run it off the
//! UI thread (see main.rs spawn_blocking).

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;

use crate::app::Models;
use crate::championship::{self, SeasonForecast};
use crate::{db, features, predict};

/// Build the Monte Carlo season forecast for the latest synced season.
pub fn run(root: &Path) -> Result<SeasonForecast> {
    let conn = db::open(root)?;
    let mut models = Models::load(root)?;
    let season = db::latest_season(&conn)?;

    let remaining = championship::remaining_races(&conn, season)?;
    anyhow::ensure!(!remaining.is_empty(), "season {season} is complete");

    // Per-race latent strengths: run the pre-quali model for EVERY remaining
    // round so circuit-specific features (track history) vary track by track.
    let (predictor, contract) = models.for_race(false);
    let mut strengths: HashMap<String, Vec<f32>> = HashMap::new();
    for (idx, &(round, _)) in remaining.iter().enumerate() {
        let drivers = features::compute(&conn, root, contract, season, round)?;
        anyhow::ensure!(!drivers.is_empty(), "no entry list for round {round}");
        let ranked = predict::rank(predictor, drivers, None)?; // pre-quali: no grid
        for d in &ranked {
            let v = strengths.entry(d.driver_id.clone()).or_default();
            // pad if a driver was absent from earlier rounds' entry lists
            while v.len() < idx {
                v.push(d.score);
            }
            v.push(d.score);
        }
    }
    // pad trailing gaps with the driver's last known score
    for v in strengths.values_mut() {
        while v.len() < remaining.len() {
            let last = v.last().copied().unwrap_or(11.0);
            v.push(last);
        }
    }

    let sim_drivers = championship::load_sim_drivers(&conn, season, &strengths)?;
    anyhow::ensure!(!sim_drivers.is_empty(), "no drivers with current-season results");

    let races_done: usize = conn.query_row(
        "SELECT COUNT(DISTINCT res.race_id) FROM results res
         JOIN races r ON r.race_id = res.race_id WHERE r.season = ?1",
        [season],
        |row| row.get::<_, i64>(0),
    )? as usize;

    let noise = load_noise(root);
    Ok(championship::simulate(season, races_done, &sim_drivers, &remaining, noise))
}

/// Hierarchical noise components calibrated by ml/evaluate.py
/// (model/metrics.json), with safe fallbacks when the file is absent.
fn load_noise(root: &Path) -> championship::NoiseParams {
    let metrics = std::fs::read_to_string(root.join("model/metrics.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .unwrap_or_default();
    let pick = |key: &str, fallback: f64| -> f64 {
        metrics["prequali"]["noise"][key].as_f64().unwrap_or(fallback)
    };
    championship::NoiseParams {
        sigma_race: pick("sigma_race", 5.0),
        tau: pick("tau", 2.0),
        sigma_drift: pick("sigma_drift", 0.0),
    }
}
