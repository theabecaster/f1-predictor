//! Golden-race parity test: the Rust pipeline (features.sql via rusqlite +
//! ONNX via ort) must reproduce the exact ordering the Python pipeline
//! produced for 2025 round 10 (British GP) at export time.
//!
//! If this fails after a retrain, re-derive the golden order with:
//!   cd ml && uv run python -c "...sort by model score for 2025 r10..."

use f1tui::{db, features, model, predict};

const GOLDEN_SEASON: i64 = 2025;
const GOLDEN_ROUND: i64 = 10;
const GOLDEN_ORDER: [&str; 20] = [
    "piastri", "russell", "max_verstappen", "hamilton", "norris",
    "antonelli", "leclerc", "albon", "alonso", "hulkenberg",
    "tsunoda", "hadjar", "ocon", "sainz", "colapinto",
    "bearman", "lawson", "stroll", "bortoleto", "gasly",
];

#[test]
fn rust_matches_python_golden_race() {
    let root = db::find_root(None).expect("repo root");
    let conn = db::open(&root).expect("db");
    let contract = features::load_contract(&root).expect("contract");
    features::verify_contract(&root, &contract).expect("contract hash");

    let drivers = features::compute(&conn, &root, &contract, GOLDEN_SEASON, GOLDEN_ROUND)
        .expect("features");
    assert_eq!(drivers.len(), 20, "expected a 20-driver entry list");

    let mut predictor = model::Predictor::load(&root, &contract.input_name).expect("onnx");
    let ranked = predict::rank(&mut predictor, drivers).expect("rank");

    let got: Vec<&str> = ranked.iter().map(|d| d.driver_id.as_str()).collect();
    assert_eq!(got, GOLDEN_ORDER, "Rust prediction order diverged from Python");
}
