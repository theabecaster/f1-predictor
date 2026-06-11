use anyhow::Result;
use f1tui::{db, features, model, predict};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("predict") => {
            let season: i64 = args.get(2).expect("usage: predict <season> <round>").parse()?;
            let round: i64 = args.get(3).expect("usage: predict <season> <round>").parse()?;
            cli_predict(season, round)
        }
        _ => {
            eprintln!("usage: f1tui predict <season> <round>   (TUI coming in phase 4)");
            Ok(())
        }
    }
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
