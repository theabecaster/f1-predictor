//! Tab-state persistence: each tab (Races / Season / Drivers) must restore
//! the screen and selection it was last on when cycled back to.

use f1tui::app::{App, Message, Screen};
use f1tui::{db, ui};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent};

fn press(app: &mut App, code: KeyCode) {
    app.update(Message::Key(KeyEvent::from(code)));
}

/// Draw the current screen on a headless backend; panics surface as failures.
fn draw(app: &App) {
    let mut term = Terminal::new(TestBackend::new(120, 40)).expect("terminal");
    term.draw(|frame| ui::render(frame, app)).expect("render");
}

#[test]
fn tabs_restore_their_last_screen() {
    let root = db::find_root(None).expect("repo root");
    let mut app = App::new(root).expect("app");
    assert_eq!(app.screen, Screen::RaceList);

    // drill into a completed race's prediction (round 1 always has results here)
    for _ in 0..app.races.len() {
        press(&mut app, KeyCode::Up);
    }
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.screen, Screen::Prediction, "expected prediction for round 1");
    press(&mut app, KeyCode::Down);
    let selected = app.selected_driver;
    assert_eq!(selected, 1);

    // Races -> Season -> Drivers -> back to Races: drill-down survives
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.screen, Screen::Season);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.screen, Screen::Drivers);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.screen, Screen::Prediction, "races tab lost its drill-down");
    assert_eq!(app.selected_driver, selected, "driver selection reset");

    // drivers tab keeps its drill-down too
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Tab); // -> Drivers
    assert_eq!(app.screen, Screen::Drivers);
    assert!(!app.standings.is_empty(), "standings should load on entry");
    draw(&app);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.screen, Screen::DriverSeason);
    draw(&app);
    press(&mut app, KeyCode::Tab); // -> Races
    press(&mut app, KeyCode::BackTab); // back -> Drivers
    assert_eq!(app.screen, Screen::DriverSeason, "drivers tab lost its drill-down");
    assert_eq!(app.selected_standing, 1);

    // ModelInfo overlays and returns to where it was opened from
    press(&mut app, KeyCode::Char('i'));
    assert_eq!(app.screen, Screen::ModelInfo);
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.screen, Screen::DriverSeason);
}

#[test]
fn driver_season_has_predictions_for_upcoming_races() {
    let root = db::find_root(None).expect("repo root");
    let mut app = App::new(root).expect("app");

    press(&mut app, KeyCode::Tab); // Season
    press(&mut app, KeyCode::Tab); // Drivers
    press(&mut app, KeyCode::Enter); // WDC leader
    assert_eq!(app.screen, Screen::DriverSeason);

    let ds = app.driver_season.as_ref().expect("driver season view");
    assert_eq!(ds.rows.len(), app.races.len(), "one row per race");
    assert_eq!(ds.standing.driver_id, app.standings[0].driver_id);

    let done = ds.rows.iter().filter(|r| r.done).count();
    assert!(done > 0, "season under way, expected completed races");
    // completed races carry real results; the leader has scored points
    assert!(ds.rows.iter().any(|r| r.done && r.points.unwrap_or(0.0) > 0.0));
    // upcoming races carry model predictions (entry list permitting)
    let upcoming_predicted = ds.rows.iter().filter(|r| !r.done && r.predicted.is_some()).count();
    assert!(upcoming_predicted > 0, "no predictions for upcoming races");
}
