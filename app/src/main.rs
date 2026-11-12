//! Binary entry point: argument dispatch and the TUI runtime loop.
//! All business logic lives in the library (see src/lib.rs module map);
//! this file only wires channels, spawns background tasks, and draws.

use std::path::PathBuf;

use anyhow::Result;
use f1tui::app::{App, Message};
use f1tui::{cli, db, event, forecast, live, llm, sync, ui};
use tokio::sync::mpsc;

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("predict") => {
            let season: i64 = args.get(2).expect("usage: predict <season> <round>").parse()?;
            let round: i64 = args.get(3).expect("usage: predict <season> <round>").parse()?;
            cli::predict(season, round)
        }
        Some("season") => cli::season(),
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
    tokio::spawn(live::watch(tx.clone()));

    // Periodic re-sync so a finished race converges to results on its own —
    // without it, an app left running never leaves the post-race state until a
    // manual refresh or restart. Reports only real changes/errors (Ok(0) stays
    // silent) so it doesn't clobber the status line or fight a manual sync.
    {
        let tx = tx.clone();
        let root = app.root.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(std::time::Duration::from_secs(600));
            tick.tick().await; // consume the immediate first tick (startup already synced)
            loop {
                tick.tick().await;
                match sync::sync_current_season(root.clone()).await {
                    Ok(0) => {}
                    res => {
                        if tx.send(Message::SyncDone(res.map_err(|e| e.to_string()))).is_err() {
                            return;
                        }
                    }
                }
            }
        });
    }

    // spinner ticker, alive only while the analyst is generating
    let mut ticker: Option<tokio::task::JoinHandle<()>> = None;

    loop {
        terminal.draw(|frame| ui::render(frame, &app))?;
        let Some(msg) = rx.recv().await else { break };
        app.update(msg);

        match (&ticker, app.explaining) {
            (None, true) => {
                let tx2 = tx.clone();
                ticker = Some(tokio::spawn(async move {
                    let mut tick = tokio::time::interval(std::time::Duration::from_millis(120));
                    loop {
                        tick.tick().await;
                        if tx2.send(Message::Redraw).is_err() {
                            return;
                        }
                    }
                }));
            }
            (Some(_), false) => {
                if let Some(handle) = ticker.take() {
                    handle.abort();
                }
            }
            _ => {}
        }

        if app.want_sync {
            app.want_sync = false;
            spawn_sync(tx.clone(), app.root.clone());
        }
        if app.want_forecast {
            app.want_forecast = false;
            let tx2 = tx.clone();
            let root = app.root.clone();
            tokio::task::spawn_blocking(move || {
                let res = forecast::run(&root).map_err(|e| e.to_string());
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
