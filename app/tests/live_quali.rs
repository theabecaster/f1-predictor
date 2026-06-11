//! Live qualifying keeps the race prediction alive: a quali session for an
//! upcoming race must switch the view to LiveQuali, re-rank the race model
//! on the provisional grid, and fall back cleanly when the session ends.

use std::collections::HashMap;

use f1tui::app::{App, DisplayOrder, Message, Screen};
use f1tui::live::{LivePos, LiveState};
use f1tui::{db, ui};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent};

#[test]
fn live_quali_reranks_race_prediction_on_provisional_grid() {
    let root = db::find_root(None).expect("repo root");
    let mut app = App::new(root).expect("app");

    let Some(idx) = app.races.iter().position(|r| !r.has_results) else {
        return; // season over: nothing upcoming to go live
    };
    app.selected_race = idx;
    let race = app.races[idx].clone();
    app.update(Message::Key(KeyEvent::from(KeyCode::Enter)));
    assert_eq!(app.screen, Screen::Prediction, "no entry list for upcoming race");
    let before: Vec<String> = app
        .current_prediction()
        .expect("cached prediction")
        .iter()
        .map(|d| d.driver_id.clone())
        .collect();

    // fake a live quali where the model's predicted order is exactly
    // reversed: P1 pick qualifies last, backmarker takes provisional pole
    let codes: Vec<String> =
        app.current_prediction().unwrap().iter().filter_map(|d| d.code.clone()).collect();
    let n = codes.len() as i64;
    let pos_by_code: HashMap<String, LivePos> = codes
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let pos = n - i as i64;
            (
                c.clone(),
                LivePos { position: Some(pos), knocked_out: pos > 15, ..Default::default() },
            )
        })
        .collect();
    app.update(Message::Live(Box::new(LiveState {
        meeting: race.race_name.clone(),
        start_date: String::new(),
        session_type: "Qualifying".into(),
        current_lap: 0,
        total_laps: 0,
        session_part: 2,
        pos_by_code,
    })));

    assert_eq!(app.display_order(&race), DisplayOrder::LiveQuali);
    let after: Vec<String> =
        app.current_prediction().unwrap().iter().map(|d| d.driver_id.clone()).collect();
    assert_ne!(before, after, "reversed provisional grid must move the prediction");

    // the live quali table renders on a headless backend
    let mut term = Terminal::new(TestBackend::new(120, 40)).expect("terminal");
    term.draw(|frame| ui::render(frame, &app)).expect("render");

    // session over: live ordering drops and a results sync is requested
    app.update(Message::LiveEnded);
    assert_ne!(app.display_order(&race), DisplayOrder::LiveQuali);
    assert!(app.want_sync, "quali end should trigger a sync");
}
