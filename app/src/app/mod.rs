//! TUI application state. Elm-shaped: one `App` struct, one `Message`
//! enum, one `update` entry point (update.rs); key handling lives in
//! input.rs. Rendering reads `App` immutably (see ui/).

mod input;
mod update;

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::Result;
use ratatui::crossterm::event::KeyEvent;
use rusqlite::Connection;

use crate::championship::SeasonForecast;
use crate::domain::{DriverPrediction, DriverStanding, FeatureContract, Race};
use crate::live::LiveState;
use crate::model::Predictor;
use crate::{db, features};

#[derive(Debug)]
pub enum Message {
    Key(KeyEvent),
    Redraw,
    SyncStatus(String),
    SyncDone(Result<usize, String>),
    Forecast(Box<Result<SeasonForecast, String>>),
    LlmChunk(String),
    LlmDone,
    LlmUnavailable(String),
    Live(Box<LiveState>),
    LiveEnded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    RaceList,
    Prediction,
    DriverDetail,
    Season,
    Drivers,
    DriverSeason,
    ModelInfo,
}

/// Top-level tabs cycled with Tab/BackTab. Each remembers its last screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Races,
    Season,
    Drivers,
}

/// One race line in the per-driver season view. Completed races carry the
/// real result; upcoming races carry the model's prediction instead.
#[derive(Debug, Clone)]
pub struct DriverRaceRow {
    pub round: i64,
    pub race_name: String,
    pub race_date: String,
    pub done: bool,
    pub grid: Option<i64>,
    pub predicted: Option<usize>,
    pub finish: Option<i64>,
    pub marker: Option<String>,
    pub points: Option<f64>,
}

pub struct DriverSeasonView {
    pub standing: DriverStanding,
    pub rows: Vec<DriverRaceRow>,
}

/// Which ordering the prediction table is displayed in (and color-coded by).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayOrder {
    /// race in progress: live track position
    Live,
    /// qualifying in progress: race prediction re-ranked on the live
    /// provisional grid as it changes
    LiveQuali,
    /// race finished: actual finishing order
    Result,
    /// quali done, race not started: grid order
    Quali,
    /// nothing happened yet: model's predicted finishing order
    Predicted,
}

/// Both prediction models with their contracts.
pub struct Models {
    pub race: (Predictor, FeatureContract),
    pub prequali: (Predictor, FeatureContract),
}

impl Models {
    pub fn load(root: &std::path::Path) -> Result<Self> {
        let race_c = features::load_contract(root, "race")?;
        let pre_c = features::load_contract(root, "prequali")?;
        features::verify_contract(root, &race_c)?;
        features::verify_contract(root, &pre_c)?;
        Ok(Self {
            race: (Predictor::load(root, "race", &race_c.input_name)?, race_c),
            prequali: (Predictor::load(root, "prequali", &pre_c.input_name)?, pre_c),
        })
    }

    /// Pick the right model for a race: quali known -> race model.
    pub fn for_race(&mut self, has_quali: bool) -> (&mut Predictor, &FeatureContract) {
        if has_quali {
            (&mut self.race.0, &self.race.1)
        } else {
            (&mut self.prequali.0, &self.prequali.1)
        }
    }
}

pub struct App {
    pub root: PathBuf,
    pub conn: Connection,
    pub models: Models,

    pub screen: Screen,
    /// last active screen per tab (indexed by Tab::idx), restored on Tab switch
    pub tab_screens: [Screen; 3],
    /// screen to return to when ModelInfo (an overlay) is dismissed
    pub info_return: Screen,
    pub season: i64,
    pub races: Vec<Race>,
    pub selected_race: usize,
    pub selected_driver: usize,
    pub standings: Vec<DriverStanding>,
    pub selected_standing: usize,
    pub driver_season: Option<DriverSeasonView>,
    pub selected_driver_race: usize,
    pub predictions: HashMap<(i64, i64), Vec<DriverPrediction>>,
    /// contract used for the cached prediction (for detail/explanation views)
    pub prediction_contract: HashMap<(i64, i64), String>,
    pub status: String,
    pub syncing: bool,

    pub forecast: Option<SeasonForecast>,
    pub forecasting: bool,

    pub live: Option<LiveState>,
    /// race-contract features for the live quali weekend, computed once;
    /// each live tick only substitutes the grid and re-runs the model
    pub(super) live_quali_base: Option<((i64, i64), Vec<DriverPrediction>)>,

    pub explanation: Option<String>,
    pub explaining: bool,
    /// advances on every Redraw tick; drives loading spinners
    pub spinner_tick: usize,
    pub llm_endpoint: Option<String>,

    pub should_quit: bool,
    pub want_explanation: Option<(Race, DriverPrediction, Vec<DriverPrediction>, FeatureContract)>,
    pub want_sync: bool,
    pub want_forecast: bool,
}

impl App {
    pub fn new(root: PathBuf) -> Result<Self> {
        let conn = db::open(&root)?;
        let models = Models::load(&root)?;
        let season = db::latest_season(&conn)?;
        let races = db::season_races(&conn, season)?;
        let selected_race =
            races.iter().position(|r| !r.has_results).unwrap_or(races.len().saturating_sub(1));
        Ok(Self {
            root,
            conn,
            models,
            screen: Screen::RaceList,
            tab_screens: [Screen::RaceList, Screen::Season, Screen::Drivers],
            info_return: Screen::RaceList,
            season,
            races,
            selected_race,
            selected_driver: 0,
            standings: Vec::new(),
            selected_standing: 0,
            driver_season: None,
            selected_driver_race: 0,
            predictions: HashMap::new(),
            prediction_contract: HashMap::new(),
            status: String::new(),
            syncing: false,
            forecast: None,
            forecasting: false,
            live: None,
            live_quali_base: None,
            explanation: None,
            explaining: false,
            spinner_tick: 0,
            llm_endpoint: None,
            should_quit: false,
            want_explanation: None,
            want_sync: false,
            want_forecast: false,
        })
    }

    pub fn current_race(&self) -> Option<&Race> {
        self.races.get(self.selected_race)
    }

    pub fn current_prediction(&self) -> Option<&Vec<DriverPrediction>> {
        let race = self.current_race()?;
        self.predictions.get(&(race.season, race.round))
    }

    pub fn current_contract(&self) -> &FeatureContract {
        let name = self
            .current_race()
            .and_then(|r| self.prediction_contract.get(&(r.season, r.round)))
            .map(String::as_str)
            .unwrap_or("race");
        if name == "prequali" { &self.models.prequali.1 } else { &self.models.race.1 }
    }

    /// Live state, but only if it belongs to this race weekend.
    pub fn live_for(&self, race: &Race) -> Option<&LiveState> {
        self.live.as_ref().filter(|ls| ls.matches(race))
    }

    pub fn display_order(&self, race: &Race) -> DisplayOrder {
        if let Some(ls) = self.live_for(race).filter(|_| !race.has_results) {
            if ls.is_quali() { DisplayOrder::LiveQuali } else { DisplayOrder::Live }
        } else if race.has_results {
            DisplayOrder::Result
        } else if race.has_qualifying {
            DisplayOrder::Quali
        } else {
            DisplayOrder::Predicted
        }
    }

    /// Index of grid_position in the contract the cached prediction was made with.
    pub fn grid_idx(&self, key: (i64, i64)) -> Option<usize> {
        let name = self.prediction_contract.get(&key).map(String::as_str).unwrap_or("race");
        let contract =
            if name == "prequali" { &self.models.prequali.1 } else { &self.models.race.1 };
        contract.features.iter().position(|f| f.name == "grid_position")
    }

    /// Blended estimate of a driver's final position during a live race:
    /// model score early, track position as the race nears the flag.
    pub fn live_estimate(ls: &LiveState, d: &DriverPrediction) -> f32 {
        let lp = d.code.as_deref().and_then(|c| ls.pos_by_code.get(c));
        match lp {
            Some(p) if p.out() => 1000.0 + d.predicted_pos as f32,
            Some(p) => match p.position {
                Some(pos) => {
                    let w = ls.progress();
                    (1.0 - w) * d.score + w * pos as f32
                }
                None => d.score,
            },
            None => d.score,
        }
    }
}
