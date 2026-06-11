use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::Result;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use rusqlite::Connection;

use crate::championship::SeasonForecast;
use crate::domain::{DriverPrediction, FeatureContract, Race};
use crate::model::Predictor;
use crate::{db, features, predict};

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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    RaceList,
    Prediction,
    DriverDetail,
    Season,
    ModelInfo,
}

/// Both prediction models with their contracts.
pub struct Models {
    pub race: (Predictor, FeatureContract),
    pub prequali: (Predictor, FeatureContract),
}

impl Models {
    pub fn load(root: &PathBuf) -> Result<Self> {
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
    pub season: i64,
    pub races: Vec<Race>,
    pub selected_race: usize,
    pub selected_driver: usize,
    pub predictions: HashMap<(i64, i64), Vec<DriverPrediction>>,
    /// contract used for the cached prediction (for detail/explanation views)
    pub prediction_contract: HashMap<(i64, i64), String>,
    pub status: String,
    pub syncing: bool,

    pub forecast: Option<SeasonForecast>,
    pub forecasting: bool,

    pub explanation: Option<String>,
    pub explaining: bool,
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
        let selected_race = races
            .iter()
            .position(|r| !r.has_results)
            .unwrap_or(races.len().saturating_sub(1));
        Ok(Self {
            root,
            conn,
            models,
            screen: Screen::RaceList,
            season,
            races,
            selected_race,
            selected_driver: 0,
            predictions: HashMap::new(),
            prediction_contract: HashMap::new(),
            status: String::new(),
            syncing: false,
            forecast: None,
            forecasting: false,
            explanation: None,
            explaining: false,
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
        if name == "prequali" {
            &self.models.prequali.1
        } else {
            &self.models.race.1
        }
    }

    fn predict_selected(&mut self) {
        let Some(race) = self.current_race().cloned() else { return };
        let key = (race.season, race.round);
        if self.predictions.contains_key(&key) {
            return;
        }
        // race already run or quali in -> race model; otherwise pre-quali model
        let use_race_model = race.has_qualifying || race.has_results;
        let (predictor, contract) = self.models.for_race(use_race_model);
        let contract_name = contract.model_name.clone();
        match features::compute(&self.conn, &self.root, contract, race.season, race.round)
            .and_then(|drivers| {
                anyhow::ensure!(!drivers.is_empty(), "no entry list yet");
                predict::rank(predictor, drivers)
            }) {
            Ok(ranked) => {
                self.predictions.insert(key, ranked);
                self.prediction_contract.insert(key, contract_name);
                self.status.clear();
            }
            Err(e) => self.status = format!("prediction failed: {e}"),
        }
    }

    pub fn reload_races(&mut self) {
        if let Ok(races) = db::season_races(&self.conn, self.season) {
            self.races = races;
        }
        self.predictions.clear();
        self.prediction_contract.clear();
        self.forecast = None;
    }

    pub fn update(&mut self, msg: Message) {
        match msg {
            Message::Key(key) => self.on_key(key),
            Message::Redraw => {}
            Message::SyncStatus(s) => self.status = s,
            Message::SyncDone(res) => {
                self.syncing = false;
                match res {
                    Ok(n) => {
                        self.status = if n > 0 { format!("sync: {n} updates") } else { "sync: up to date".into() };
                        if n > 0 {
                            self.reload_races();
                        }
                    }
                    Err(e) => self.status = format!("sync failed: {e}"),
                }
            }
            Message::Forecast(res) => {
                self.forecasting = false;
                match *res {
                    Ok(fc) => {
                        self.status = format!("{} season sims", fc.n_sims);
                        self.forecast = Some(fc);
                    }
                    Err(e) => self.status = format!("forecast failed: {e}"),
                }
            }
            Message::LlmChunk(chunk) => {
                self.explanation.get_or_insert_with(String::new).push_str(&chunk);
            }
            Message::LlmDone => self.explaining = false,
            Message::LlmUnavailable(why) => {
                self.explaining = false;
                self.explanation = Some(format!(
                    "LLM unavailable: {why}\n\nStart Ollama locally (`ollama serve`).\nPredictions are unaffected."
                ));
            }
        }
    }

    fn on_key(&mut self, key: KeyEvent) {
        match (self.screen, key.code) {
            (_, KeyCode::Char('q')) => self.should_quit = true,
            (_, KeyCode::Char('1')) => self.screen = Screen::RaceList,
            (_, KeyCode::Char('3')) => {
                self.screen = Screen::Season;
                if self.forecast.is_none() && !self.forecasting {
                    self.forecasting = true;
                    self.want_forecast = true;
                    self.status = "simulating season...".into();
                }
            }
            (_, KeyCode::Char('4')) => self.screen = Screen::ModelInfo,
            (_, KeyCode::Char('r')) => {
                if !self.syncing {
                    self.want_sync = true;
                    self.syncing = true;
                    self.status = "syncing...".into();
                }
            }

            (Screen::RaceList, KeyCode::Down | KeyCode::Char('j')) => {
                if self.selected_race + 1 < self.races.len() {
                    self.selected_race += 1;
                }
            }
            (Screen::RaceList, KeyCode::Up | KeyCode::Char('k')) => {
                self.selected_race = self.selected_race.saturating_sub(1);
            }
            (Screen::RaceList, KeyCode::Enter) => {
                self.predict_selected();
                if self.current_prediction().is_some() {
                    self.screen = Screen::Prediction;
                    self.selected_driver = 0;
                    self.explanation = None;
                }
            }

            (Screen::Prediction, KeyCode::Down | KeyCode::Char('j')) => {
                let n = self.current_prediction().map(Vec::len).unwrap_or(0);
                if self.selected_driver + 1 < n {
                    self.selected_driver += 1;
                }
            }
            (Screen::Prediction, KeyCode::Up | KeyCode::Char('k')) => {
                self.selected_driver = self.selected_driver.saturating_sub(1);
            }
            (Screen::Prediction, KeyCode::Esc) => {
                if self.explanation.is_some() {
                    self.explanation = None;
                } else {
                    self.screen = Screen::RaceList;
                }
            }
            (Screen::Prediction, KeyCode::Enter) => self.screen = Screen::DriverDetail,
            (Screen::Prediction, KeyCode::Char('e')) => {
                if !self.explaining {
                    if let (Some(race), Some(field)) =
                        (self.current_race().cloned(), self.current_prediction().cloned())
                    {
                        if let Some(driver) = field.get(self.selected_driver).cloned() {
                            let contract = self.current_contract().clone();
                            self.explanation = Some(String::new());
                            self.explaining = true;
                            self.want_explanation = Some((race, driver, field, contract));
                        }
                    }
                }
            }

            (Screen::DriverDetail, KeyCode::Esc) => self.screen = Screen::Prediction,
            (Screen::Season, KeyCode::Esc) => self.screen = Screen::RaceList,
            (Screen::ModelInfo, KeyCode::Esc) => self.screen = Screen::RaceList,
            _ => {}
        }
    }
}
