//! Keyboard handling: the per-screen keymap and tab cycling.

use ratatui::crossterm::event::{KeyCode, KeyEvent};

use super::{App, Screen, Tab};

impl Tab {
    fn idx(self) -> usize {
        match self {
            Tab::Races => 0,
            Tab::Season => 1,
            Tab::Drivers => 2,
        }
    }

    fn next(self) -> Tab {
        match self {
            Tab::Races => Tab::Season,
            Tab::Season => Tab::Drivers,
            Tab::Drivers => Tab::Races,
        }
    }

    fn prev(self) -> Tab {
        match self {
            Tab::Races => Tab::Drivers,
            Tab::Season => Tab::Races,
            Tab::Drivers => Tab::Season,
        }
    }
}

impl App {
    /// Tab the given screen belongs to. Drill-downs map to their parent tab.
    fn tab_of(screen: Screen) -> Tab {
        match screen {
            Screen::RaceList | Screen::Prediction | Screen::DriverDetail => Tab::Races,
            Screen::Season => Tab::Season,
            Screen::Drivers | Screen::DriverSeason => Tab::Drivers,
            // overlay; callers resolve it to info_return before asking
            Screen::ModelInfo => Tab::Races,
        }
    }

    /// Cycle Races -> Season -> Drivers. Each tab keeps the screen it was
    /// last on (drill-downs included) and restores it when revisited.
    fn switch_tab(&mut self, forward: bool) {
        let current = if self.screen == Screen::ModelInfo { self.info_return } else { self.screen };
        let tab = Self::tab_of(current);
        self.tab_screens[tab.idx()] = current;
        let target = if forward { tab.next() } else { tab.prev() };
        self.screen = self.tab_screens[target.idx()];
        match target {
            Tab::Season => self.maybe_start_forecast(),
            Tab::Drivers => {
                if self.standings.is_empty() {
                    self.reload_standings();
                }
                // a sync may have invalidated the drill-down since last visit
                if self.screen == Screen::DriverSeason && self.driver_season.is_none() {
                    self.screen = Screen::Drivers;
                }
                if self.standings.is_empty() {
                    self.screen = Screen::Drivers;
                }
            }
            Tab::Races => {
                // predictions are cleared on sync; recompute or fall back
                if matches!(self.screen, Screen::Prediction | Screen::DriverDetail)
                    && self.current_prediction().is_none()
                {
                    self.predict_selected();
                    if self.current_prediction().is_none() {
                        self.screen = Screen::RaceList;
                    }
                }
                let n = self.current_prediction().map(Vec::len).unwrap_or(0);
                self.selected_driver = self.selected_driver.min(n.saturating_sub(1));
            }
        }
    }

    pub(super) fn on_key(&mut self, key: KeyEvent) {
        match (self.screen, key.code) {
            (_, KeyCode::Char('q')) => self.should_quit = true,
            (_, KeyCode::Tab) => self.switch_tab(true),
            (_, KeyCode::BackTab) => self.switch_tab(false),
            (Screen::ModelInfo, KeyCode::Char('i')) => {}
            (_, KeyCode::Char('i')) => {
                self.info_return = self.screen;
                self.screen = Screen::ModelInfo;
            }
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
                if !self.explaining
                    && let (Some(race), Some(field)) =
                        (self.current_race().cloned(), self.current_prediction().cloned())
                    && let Some(driver) = field.get(self.selected_driver).cloned()
                {
                    let contract = self.current_contract().clone();
                    self.explanation = Some(String::new());
                    self.explaining = true;
                    self.want_explanation = Some((race, driver, field, contract));
                }
            }

            (Screen::DriverDetail, KeyCode::Esc) => self.screen = Screen::Prediction,
            (Screen::ModelInfo, KeyCode::Esc) => self.screen = self.info_return,

            (Screen::Drivers, KeyCode::Down | KeyCode::Char('j')) => {
                if self.selected_standing + 1 < self.standings.len() {
                    self.selected_standing += 1;
                }
            }
            (Screen::Drivers, KeyCode::Up | KeyCode::Char('k')) => {
                self.selected_standing = self.selected_standing.saturating_sub(1);
            }
            (Screen::Drivers, KeyCode::Enter) => self.open_driver_season(),

            (Screen::DriverSeason, KeyCode::Down | KeyCode::Char('j')) => {
                let n = self.driver_season.as_ref().map(|d| d.rows.len()).unwrap_or(0);
                if self.selected_driver_race + 1 < n {
                    self.selected_driver_race += 1;
                }
            }
            (Screen::DriverSeason, KeyCode::Up | KeyCode::Char('k')) => {
                self.selected_driver_race = self.selected_driver_race.saturating_sub(1);
            }
            (Screen::DriverSeason, KeyCode::Esc) => self.screen = Screen::Drivers,
            _ => {}
        }
    }
}
