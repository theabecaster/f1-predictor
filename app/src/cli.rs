//! Headless subcommands (`f1tui predict <season> <round>`, `f1tui season`):
//! same pipeline as the TUI, printed as plain tables. Useful for scripting
//! and for sanity-checking the model without a terminal UI.

use anyhow::{Context, Result};

use crate::app::Models;
use crate::{db, features, forecast, predict};

pub fn predict(season: i64, round: i64) -> Result<()> {
    let root = db::find_root(None)?;
    let conn = db::open(&root)?;
    let mut models = Models::load(&root)?;

    let has_quali: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM qualifying q JOIN races r ON r.race_id = q.race_id
             WHERE r.season = ?1 AND r.round = ?2)",
            [season, round],
            |row| row.get(0),
        )
        .unwrap_or(false);
    let (predictor, contract) = models.for_race(has_quali);
    println!(
        "model: {} ({})",
        contract.model_name,
        if has_quali { "qualifying known" } else { "pre-qualifying forecast" }
    );

    let drivers = features::compute(&conn, &root, contract, season, round)?;
    anyhow::ensure!(
        !drivers.is_empty(),
        "no entry list for {season} round {round} — is the data synced?"
    );
    let grid_idx = contract.features.iter().position(|f| f.name == "grid_position");
    let ranked = predict::rank(predictor, drivers, grid_idx)?;

    println!(
        "{:<5}{:<6}{:<28}{:<18}{:>8}{:>8}",
        "pred", "code", "driver", "team", "score", "actual"
    );
    for d in &ranked {
        println!(
            "P{:<4}{:<6}{:<28}{:<18}{:>8.2}{:>8}",
            d.predicted_pos,
            d.code.as_deref().unwrap_or("--"),
            d.full_name,
            d.constructor_name.as_deref().unwrap_or("?"),
            d.score,
            d.actual_finish.map(|a| format!("P{a}")).unwrap_or_else(|| "-".into()),
        );
    }
    if let Some(rho) = predict::spearman(&ranked) {
        println!("\nSpearman vs actual: {rho:.3}");
    }
    Ok(())
}

pub fn season() -> Result<()> {
    let root = db::find_root(None)?;
    let fc = forecast::run(&root).context("season forecast")?;
    println!(
        "{} — {} done / {} left ({} sprints), {} sims, σ_race {:.1} τ {:.1} drift {:.2}\n",
        fc.season,
        fc.races_done,
        fc.races_left,
        fc.sprints_left,
        fc.n_sims,
        fc.noise.sigma_race,
        fc.noise.tau,
        fc.noise.sigma_drift
    );
    println!(
        "{:<4}{:<26}{:<16}{:>6}{:>7}{:>8}{:>8}",
        "#", "driver", "team", "pts", "proj", "title", "top3"
    );
    for (i, d) in fc.drivers.iter().enumerate().take(12) {
        println!(
            "{:<4}{:<26}{:<16}{:>6.0}{:>7.0}{:>7.1}%{:>7.1}%",
            i + 1,
            d.full_name,
            d.constructor_name,
            d.current_points,
            d.projected_points,
            d.p_title * 100.0,
            d.p_top3 * 100.0
        );
    }
    println!("\n{:<4}{:<22}{:>6}{:>7}{:>8}", "#", "constructor", "pts", "proj", "title");
    for (i, c) in fc.constructors.iter().enumerate() {
        println!(
            "{:<4}{:<22}{:>6.0}{:>7.0}{:>7.1}%",
            i + 1,
            c.constructor_name,
            c.current_points,
            c.projected_points,
            c.p_title * 100.0
        );
    }
    Ok(())
}
