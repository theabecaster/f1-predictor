//! Debug harness: exercises the exact llm.rs path outside the TUI.
//! Run: cargo run --example llm_check

use f1tui::app::Message;
use f1tui::domain::{DriverPrediction, Race};
use f1tui::{db, features, llm};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let ep = llm::discover().await?;
    println!("endpoint: {} model: {}", ep.url, ep.model);

    let root = db::find_root(None)?;
    let contract = features::load_contract(&root, "prequali")?;
    let race = Race {
        race_id: "2026_7".into(),
        season: 2026,
        round: 7,
        race_name: "Barcelona Grand Prix".into(),
        circuit_id: "barcelona".into(),
        race_date: "2026-06-14".into(),
        has_results: false,
        has_qualifying: false,
        has_sprint: false,
    };
    let driver = DriverPrediction {
        driver_id: "antonelli".into(),
        code: Some("ANT".into()),
        full_name: "Andrea Kimi Antonelli".into(),
        constructor_name: Some("Mercedes".into()),
        actual_finish: None,
        finish_status: None,
        features: contract.features.iter().map(|f| f.fill_missing).collect(),
        score: 5.61,
        predicted_pos: 1,
    };
    let field = vec![driver.clone()];

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(llm::explain(tx, race, driver, field, contract));
    while let Some(msg) = rx.recv().await {
        match msg {
            Message::LlmChunk(c) => print!("{c}"),
            Message::LlmDone => {
                println!("\n[done]");
                break;
            }
            Message::LlmUnavailable(e) => {
                println!("[unavailable: {e}]");
                break;
            }
            Message::SyncStatus(s) => println!("[status: {s}]"),
            _ => {}
        }
    }
    Ok(())
}
