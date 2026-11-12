use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Row, Table, TableState};

use crate::app::App;
use crate::ui::{AMBER, AMBER_DIM, BG, CYAN, GREEN, base, panel};

pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let header = Row::new(["RND", "GRAND PRIX", "DATE", "STATUS"])
        .style(Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD))
        .bottom_margin(1);

    let rows: Vec<Row> = app
        .races
        .iter()
        .map(|r| {
            let live = app.live_for(r).filter(|_| !r.has_results);
            let (status, style) = if let Some(ls) = live {
                let label = if ls.is_quali() {
                    "⏺ QUALI LIVE — PRESS ENTER"
                } else {
                    "⏺ LIVE — PRESS ENTER"
                };
                (label, Style::new().fg(GREEN).add_modifier(Modifier::BOLD))
            } else if r.has_results {
                ("■ DONE", Style::new().fg(AMBER_DIM))
            } else if r.has_qualifying {
                ("▶ QUALI IN — PREDICT NOW", Style::new().fg(GREEN).add_modifier(Modifier::BOLD))
            } else {
                ("· UPCOMING", Style::new().fg(CYAN))
            };
            let name = if r.has_sprint {
                Line::from(vec![
                    Span::raw(r.race_name.clone()),
                    Span::styled(" ⚡SPR", Style::new().fg(CYAN)),
                ])
            } else {
                Line::from(r.race_name.clone())
            };
            Row::new([
                Cell::from(format!("{:>3}", r.round)),
                Cell::from(name),
                Cell::from(r.race_date.clone()),
                Cell::from(Span::styled(status, style)),
            ])
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Length(4),
            Constraint::Min(28),
            Constraint::Length(12),
            Constraint::Length(26),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD))
    .highlight_symbol("▶ ")
    .block(panel(format!("SEASON {} ── {} ROUNDS", app.season, app.races.len())))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_race));
    frame.render_stateful_widget(table, area, &mut state);
}
