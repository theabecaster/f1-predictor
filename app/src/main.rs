use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use f1tui::app::{App, Message, Models};
use f1tui::{championship, db, event, features, llm, predict, sync, ui};
use tokio::sync::mpsc;

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("predict") => {
            let season: i64 = args.get(2).expect("usage: predict <season> <round>").parse()?;
            let round: i64 = args.get(3).expect("usage: predict <season> <round>").parse()?;
            cli_predict(season, round)
        }
        Some("season") => cli_season(),
        _ => run_tui().await,
    }
}

async fn run_tui() -> Result<()> {
    let root = db::find_root(None)?;
    let mut app = App::new(root)?;

    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        ratatui::restore();
        default_hook(info);
    }));

    let mut terminal = ratatui::init();
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    event::spawn_input_thread(tx.clone());

    app.syncing = true;
    app.status = "syncing...".into();
    spawn_sync(tx.clone(), app.root.clone());

    loop {
        terminal.draw(|frame| ui::render(frame, &app))?;
        let Some(msg) = rx.recv().await else { break };
        app.update(msg);

        if app.want_sync {
            app.want_sync = false;
            spawn_sync(tx.clone(), app.root.clone());
        }
        if app.want_forecast {
            app.want_forecast = false;
            let tx2 = tx.clone();
            let root = app.root.clone();
            tokio::task::spawn_blocking(move || {
                let res = run_forecast(&root).map_err(|e| e.to_string());
                let _ = tx2.send(Message::Forecast(Box::new(res)));
            });
        }
        if let Some((race, driver, field, contract)) = app.want_explanation.take() {
            let tx2 = tx.clone();
            tokio::spawn(async move {
                llm::explain(tx2, race, driver, field, contract).await;
            });
        }
        if app.should_quit {
            break;
        }
    }

    ratatui::restore();
    Ok(())
}

fn spawn_sync(tx: mpsc::UnboundedSender<Message>, root: PathBuf) {
    tokio::spawn(async move {
        let res = sync::sync_current_season(root).await.map_err(|e| e.to_string());
        let _ = tx.send(Message::SyncDone(res));
    });
}

/// Build the Monte Carlo season forecast (blocking; runs off the UI thread).
fn run_forecast(root: &PathBuf) -> Result<championship::SeasonForecast> {
    let conn = db::open(root)?;
    let mut models = Models::load(root)?;
    let season = db::latest_season(&conn)?;

    let remaining = championship::remaining_races(&conn, season)?;
    anyhow::ensure!(!remaining.is_empty(), "season {season} is complete");
    let next_round = remaining[0].0;

    // latent strength per driver = pre-quali model score at the next round
    let (predictor, contract) = models.for_race(false);
    let drivers = features::compute(&conn, root, contract, season, next_round)?;
    anyhow::ensure!(!drivers.is_empty(), "no entry list for round {next_round}");
    let ranked = predict::rank(predictor, drivers)?;
    let strengths: HashMap<String, f32> =
        ranked.iter().map(|d| (d.driver_id.clone(), d.score)).collect();

    let sim_drivers = championship::load_sim_drivers(&conn, season, &strengths)?;
    anyhow::ensure!(!sim_drivers.is_empty(), "no drivers with current-season results");

    let races_done: usize = conn.query_row(
        "SELECT COUNT(DISTINCT res.race_id) FROM results res
         JOIN races r ON r.race_id = res.race_id WHERE r.season = ?1",
        [season],
        |row| row.get::<_, i64>(0),
    )? as usize;

    // sigma: pre-quali rank residual std from metrics.json (fallback 4.0)
    let sigma = std::fs::read_to_string(root.join("model/metrics.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|m| m["prequali"]["rank_residual_sigma"].as_f64())
        .unwrap_or(4.0);

    Ok(championship::simulate(season, races_done, &sim_drivers, &remaining, sigma))
}

fn cli_predict(season: i64, round: i64) -> Result<()> {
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
    anyhow::ensure!(!drivers.is_empty(), "no entry list for {season} round {round} — is the data synced?");
    let ranked = predict::rank(predictor, drivers)?;

    println!("{:<5}{:<6}{:<28}{:<18}{:>8}{:>8}", "pred", "code", "driver", "team", "score", "actual");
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

fn cli_season() -> Result<()> {
    let root = db::find_root(None)?;
    let fc = run_forecast(&root).context("season forecast")?;
    println!(
        "{} — {} done / {} left ({} sprints), {} sims, σ {:.1}\n",
        fc.season, fc.races_done, fc.races_left, fc.sprints_left, fc.n_sims, fc.sigma
    );
    println!("{:<4}{:<26}{:<16}{:>6}{:>7}{:>8}{:>8}", "#", "driver", "team", "pts", "proj", "title", "top3");
    for (i, d) in fc.drivers.iter().enumerate().take(12) {
        println!(
            "{:<4}{:<26}{:<16}{:>6.0}{:>7.0}{:>7.1}%{:>7.1}%",
            i + 1, d.full_name, d.constructor_name, d.current_points,
            d.projected_points, d.p_title * 100.0, d.p_top3 * 100.0
        );
    }
    println!("\n{:<4}{:<22}{:>6}{:>7}{:>8}", "#", "constructor", "pts", "proj", "title");
    for (i, c) in fc.constructors.iter().enumerate() {
        println!(
            "{:<4}{:<22}{:>6.0}{:>7.0}{:>7.1}%",
            i + 1, c.constructor_name, c.current_points, c.projected_points, c.p_title * 100.0
        );
    }
    Ok(())
}
