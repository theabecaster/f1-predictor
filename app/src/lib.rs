//! Module map (data flows roughly top to bottom):
//!
//! - [`db`]        sqlite open/migrate + read queries (data/f1.db)
//! - [`sync`]      incremental Jolpica API sync for the current season
//! - [`live`]      live-timing feed tail during race/quali weekends
//! - [`features`]  runs shared/features.sql per the model contract
//! - [`model`]     ONNX inference (the only module touching `ort`)
//! - [`predict`]   scoring -> ranked finishing order (+ grid blend)
//! - [`championship`] Monte Carlo season simulation
//! - [`forecast`]  orchestrates a full season forecast from the above
//! - [`domain`]    shared plain structs (Race, DriverPrediction, contracts)
//! - [`llm`]       optional Ollama explanations (decorative only)
//! - [`app`]       TUI state machine (Elm-style update/input)
//! - [`ui`]        ratatui rendering, one file per screen
//! - [`cli`]       headless `predict` / `season` subcommands
//! - [`event`]     terminal input thread
//!
//! See docs/ARCHITECTURE.md for the cross-language contract with ml/.

pub mod app;
pub mod championship;
pub mod cli;
pub mod db;
pub mod domain;
pub mod event;
pub mod features;
pub mod forecast;
pub mod live;
pub mod llm;
pub mod model;
pub mod predict;
pub mod sync;
pub mod ui;
