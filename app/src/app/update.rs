//! Message handling and the data mutations behind it: prediction caching,
//! live-quali re-ranking, table re-sorting, and view (re)building.

use super::{App, DisplayOrder, DriverRaceRow, DriverSeasonView, Message, Screen};
use crate::domain::Race;
use crate::{db, features, predict};

impl App {
    pub fn update(&mut self, msg: Message) {
        match msg {
            Message::Key(key) => self.on_key(key),
            Message::Redraw => self.spinner_tick = self.spinner_tick.wrapping_add(1),
            Message::SyncStatus(s) => self.status = s,
            Message::SyncDone(res) => {
                self.syncing = false;
                match res {
                    Ok(n) => {
                        self.status = if n > 0 {
                            format!("sync: {n} updates")
                        } else {
                            "sync: up to date".into()
                        };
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
            Message::Live(ls) => {
                self.live = Some(*ls);
                self.live_quali_rerank();
                self.resort_all();
            }
            Message::LiveEnded => {
                // idempotent: the watcher sends this on every idle poll to flush
                // a stale/phantom live session, so only react on a real transition
                let was_live = self.live.is_some();
                self.live = None;
                self.live_quali_base = None;
                if was_live {
                    self.resort_all();
                    // pull final results once the session is over
                    if !self.syncing {
                        self.want_sync = true;
                        self.syncing = true;
                        self.status = "session ended — syncing results...".into();
                    }
                }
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

    pub(super) fn predict_selected(&mut self) {
        let Some(race) = self.current_race().cloned() else { return };
        self.ensure_prediction(&race);
    }

    /// Compute and cache the prediction for a race if not already cached.
    pub(super) fn ensure_prediction(&mut self, race: &Race) -> bool {
        let key = (race.season, race.round);
        if self.predictions.contains_key(&key) {
            return true;
        }
        // race already run or quali in -> race model; otherwise pre-quali model
        let use_race_model = race.has_qualifying || race.has_results;
        let (predictor, contract) = self.models.for_race(use_race_model);
        let contract_name = contract.model_name.clone();
        let grid_idx = contract.features.iter().position(|f| f.name == "grid_position");
        match features::compute(&self.conn, &self.root, contract, race.season, race.round).and_then(
            |drivers| {
                anyhow::ensure!(!drivers.is_empty(), "no entry list yet");
                predict::rank(predictor, drivers, grid_idx)
            },
        ) {
            Ok(mut ranked) => {
                if race.has_results
                    && let Ok(markers) = db::finish_markers(&self.conn, race.season, race.round)
                {
                    for d in &mut ranked {
                        d.finish_status = markers.get(&d.driver_id).cloned();
                    }
                }
                self.predictions.insert(key, ranked);
                self.prediction_contract.insert(key, contract_name);
                self.resort_prediction(key);
                self.status.clear();
                true
            }
            Err(e) => {
                self.status = format!("prediction failed: {e}");
                false
            }
        }
    }

    /// While qualifying is live, keep the race prediction alive: substitute
    /// the live provisional grid into the grid_position feature and re-rank
    /// the race model. Base features are computed once per weekend; each
    /// tick only swaps grids and re-runs inference.
    fn live_quali_rerank(&mut self) {
        let Some(ls) = self.live.clone().filter(|ls| ls.is_quali()) else { return };
        let Some(race) = self.races.iter().find(|r| !r.has_results && ls.matches(r)).cloned()
        else {
            return;
        };
        let key = (race.season, race.round);
        if self.live_quali_base.as_ref().map(|(k, _)| *k) != Some(key) {
            match features::compute(&self.conn, &self.root, &self.models.race.1, key.0, key.1) {
                Ok(drivers) if !drivers.is_empty() => {
                    self.live_quali_base = Some((key, drivers));
                }
                // no entry list yet — keep whatever prediction is cached
                _ => return,
            }
        }
        let Some((_, base)) = &self.live_quali_base else { return };
        let mut drivers = base.clone();
        let (predictor, contract) = (&mut self.models.race.0, &self.models.race.1);
        let Some(grid_idx) = contract.features.iter().position(|f| f.name == "grid_position")
        else {
            return;
        };
        for d in &mut drivers {
            let live_pos =
                d.code.as_deref().and_then(|c| ls.pos_by_code.get(c)).and_then(|p| p.position);
            if let Some(pos) = live_pos {
                d.features[grid_idx] = pos as f32;
            }
        }
        if let Ok(ranked) = predict::rank(predictor, drivers, Some(grid_idx)) {
            self.predictions.insert(key, ranked);
            self.prediction_contract.insert(key, contract.model_name.clone());
        }
    }

    /// Re-sort a cached prediction into its display order. Live sorts by the
    /// continuously updated estimate of the FINAL order, not track order.
    fn resort_prediction(&mut self, key: (i64, i64)) {
        let Some(race) = self.races.iter().find(|r| (r.season, r.round) == key).cloned() else {
            return;
        };
        let order = self.display_order(&race);
        let grid_idx = self.grid_idx(key);
        let live = self.live.clone();
        let Some(field) = self.predictions.get_mut(&key) else { return };
        match order {
            DisplayOrder::Live => {
                if let Some(ls) = live {
                    field.sort_by(|a, b| {
                        Self::live_estimate(&ls, a)
                            .total_cmp(&Self::live_estimate(&ls, b))
                            .then(a.predicted_pos.cmp(&b.predicted_pos))
                    });
                }
            }
            // LiveQuali ranks already carry the provisional grid (re-ranked
            // on every live tick), so predicted order IS the live order
            DisplayOrder::Predicted | DisplayOrder::LiveQuali => {
                field.sort_by_key(|d| d.predicted_pos);
            }
            DisplayOrder::Result => {
                field.sort_by_key(|d| {
                    (d.actual_finish.is_none(), d.actual_finish.unwrap_or(99), d.predicted_pos)
                });
            }
            DisplayOrder::Quali => {
                field.sort_by_key(|d| {
                    let grid = grid_idx
                        .and_then(|i| d.features.get(i))
                        .map(|g| *g as i64)
                        .filter(|g| *g >= 1)
                        .unwrap_or(99); // 0/missing = pit-lane start -> bottom
                    (grid, d.predicted_pos)
                });
            }
        }
    }

    fn resort_all(&mut self) {
        let keys: Vec<(i64, i64)> = self.predictions.keys().copied().collect();
        for key in keys {
            self.resort_prediction(key);
        }
    }

    pub fn reload_races(&mut self) {
        if let Ok(races) = db::season_races(&self.conn, self.season) {
            self.races = races;
        }
        self.predictions.clear();
        self.prediction_contract.clear();
        self.live_quali_base = None;
        self.forecast = None;
        if !self.standings.is_empty() {
            self.reload_standings();
        }
        // keep an open driver view fresh after a sync
        if let Some(ds) = &self.driver_season {
            let id = ds.standing.driver_id.clone();
            self.build_driver_season(&id);
        }
    }

    pub(super) fn reload_standings(&mut self) {
        match db::wdc_standings(&self.conn, self.season) {
            Ok(s) => {
                self.standings = s;
                if !self.standings.is_empty() {
                    self.selected_standing = self.selected_standing.min(self.standings.len() - 1);
                }
            }
            Err(e) => self.status = format!("standings failed: {e}"),
        }
    }

    /// Assemble the per-driver season table: real results for completed
    /// races, model predictions (cached) for upcoming ones.
    fn build_driver_season(&mut self, driver_id: &str) {
        let Some(standing) = self.standings.iter().find(|s| s.driver_id == driver_id).cloned()
        else {
            self.driver_season = None;
            if self.screen == Screen::DriverSeason {
                self.screen = Screen::Drivers;
            }
            return;
        };
        let upcoming: Vec<Race> = self.races.iter().filter(|r| !r.has_results).cloned().collect();
        for race in &upcoming {
            self.ensure_prediction(race);
        }
        let results = db::driver_results(&self.conn, self.season, driver_id).unwrap_or_default();
        let quali = db::driver_quali(&self.conn, self.season, driver_id).unwrap_or_default();
        let rows: Vec<DriverRaceRow> = self
            .races
            .iter()
            .map(|r| {
                let res = results.get(&r.round);
                let predicted = self
                    .predictions
                    .get(&(r.season, r.round))
                    .and_then(|f| f.iter().find(|d| d.driver_id == driver_id))
                    .map(|d| d.predicted_pos);
                DriverRaceRow {
                    round: r.round,
                    race_name: r.race_name.clone(),
                    race_date: r.race_date.clone(),
                    done: r.has_results,
                    grid: res.and_then(|x| x.grid).or_else(|| quali.get(&r.round).copied()),
                    predicted,
                    finish: res.and_then(|x| x.position),
                    marker: res.and_then(|x| x.marker.clone()),
                    points: res.map(|x| x.points),
                }
            })
            .collect();
        self.driver_season = Some(DriverSeasonView { standing, rows });
    }

    pub(super) fn open_driver_season(&mut self) {
        let Some(st) = self.standings.get(self.selected_standing) else { return };
        let id = st.driver_id.clone();
        self.build_driver_season(&id);
        if let Some(ds) = &self.driver_season {
            // land on the next race to run, like the race list does
            self.selected_driver_race =
                ds.rows.iter().position(|r| !r.done).unwrap_or(ds.rows.len().saturating_sub(1));
            self.screen = Screen::DriverSeason;
        }
    }

    pub(super) fn maybe_start_forecast(&mut self) {
        if self.forecast.is_none() && !self.forecasting {
            self.forecasting = true;
            self.want_forecast = true;
            self.status = "simulating season...".into();
        }
    }
}
