use anyhow::Result;
use f1tui::app::{App, Message};
use f1tui::{db, event, features, llm, model, predict, sync, ui};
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
        _ => run_tui().await,
    }
}

async fn run_tui() -> Result<()> {
    let root = db::find_root(None)?;
    let mut app = App::new(root)?;

    // restore the terminal even if we panic mid-draw
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        ratatui::restore();
        default_hook(info);
    }));

    let mut terminal = ratatui::init();
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    event::spawn_input_thread(tx.clone());

    // initial background sync so the season list is fresh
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
        if let Some((race, driver, field)) = app.want_explanation.take() {
            let contract = app.contract.clone();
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

fn spawn_sync(tx: mpsc::UnboundedSender<Message>, root: std::path::PathBuf) {
    tokio::spawn(async move {
        let res = sync::sync_current_season(root).await.map_err(|e| e.to_string());
        let _ = tx.send(Message::SyncDone(res));
    });
}

fn cli_predict(season: i64, round: i64) -> Result<()> {
    let root = db::find_root(None)?;
    let conn = db::open(&root)?;
    let contract = features::load_contract(&root)?;
    features::verify_contract(&root, &contract)?;

    let drivers = features::compute(&conn, &root, &contract, season, round)?;
    anyhow::ensure!(!drivers.is_empty(), "no entry list for {season} round {round} — is the data synced?");

    let mut predictor = model::Predictor::load(&root, &contract.input_name)?;
    let ranked = predict::rank(&mut predictor, drivers)?;

    println!("{season} round {round} — predicted order (model {})", contract.model_version);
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
