use ratatui::Frame;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};

use crate::app::App;
use crate::ui::{AMBER, AMBER_DIM, BG, CYAN, GREEN, RED, base, panel, panel_line, title_style};

/// Current WDC standings; ENTER drills into a driver's season.
pub fn render_standings(frame: &mut Frame, app: &App, area: Rect) {
    if app.standings.is_empty() {
        frame.render_widget(
            Paragraph::new("no results yet — standings appear after the first race (r to sync)")
                .style(base())
                .block(panel("WDC STANDINGS")),
            area,
        );
        return;
    }

    let header = Row::new(["#", "NO", "DRIVER", "TEAM", "PTS", "WINS", "PODIUMS"])
        .style(Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD))
        .bottom_margin(1);
    let rows: Vec<Row> = app
        .standings
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let pos_style = match i {
                0 => Style::new().fg(GREEN).add_modifier(Modifier::BOLD),
                1 | 2 => Style::new().fg(AMBER),
                _ => Style::new().fg(AMBER_DIM),
            };
            Row::new([
                Cell::from(Span::styled(format!("{:>2}", i + 1), pos_style)),
                Cell::from(s.code.clone().unwrap_or_else(|| "--".into())),
                Cell::from(s.full_name.clone()),
                Cell::from(s.constructor_name.clone()),
                Cell::from(format!("{:>5.0}", s.points)),
                Cell::from(format!("{:>4}", s.wins)),
                Cell::from(format!("{:>4}", s.podiums)),
            ])
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Length(3),
            Constraint::Length(4),
            Constraint::Min(20),
            Constraint::Min(12),
            Constraint::Length(6),
            Constraint::Length(5),
            Constraint::Length(8),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD))
    .highlight_symbol("▶ ")
    .block(panel(format!("WDC STANDINGS ── SEASON {}", app.season)))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_standing));
    frame.render_stateful_widget(table, area, &mut state);
}

/// One driver's full season: real results for completed rounds, cyan model
/// predictions for upcoming ones.
pub fn render_driver_season(frame: &mut Frame, app: &App, area: Rect) {
    let Some(ds) = &app.driver_season else { return };
    let bold = Modifier::BOLD;

    let header = Row::new(["RND", "GRAND PRIX", "DATE", "GRID", "PRED", "FIN", "PTS"])
        .style(Style::new().fg(AMBER_DIM).add_modifier(bold))
        .bottom_margin(1);

    let rows: Vec<Row> = ds
        .rows
        .iter()
        .map(|r| {
            let grid = match r.grid {
                Some(0) => Span::styled("PIT".to_string(), Style::new().fg(AMBER_DIM)),
                Some(g) if r.done => Span::styled(format!("P{g}"), Style::new().fg(AMBER)),
                // quali in, race not run yet
                Some(g) => Span::styled(format!("P{g}"), Style::new().fg(CYAN)),
                None => Span::styled("—".to_string(), Style::new().fg(AMBER_DIM)),
            };
            let pred_style = if r.done {
                Style::new().fg(AMBER_DIM)
            } else {
                Style::new().fg(CYAN).add_modifier(bold)
            };
            let pred = match r.predicted {
                Some(p) => Span::styled(format!("P{p}"), pred_style),
                None => Span::styled("—".to_string(), Style::new().fg(AMBER_DIM)),
            };
            let fin = match (r.finish, &r.marker) {
                (Some(f), _) => {
                    Span::styled(format!("P{f}"), Style::new().fg(GREEN).add_modifier(bold))
                }
                (None, Some(m)) => Span::styled(m.clone(), Style::new().fg(RED).add_modifier(bold)),
                (None, None) if r.done => Span::styled("—".to_string(), Style::new().fg(AMBER_DIM)),
                _ => Span::styled("·".to_string(), Style::new().fg(AMBER_DIM)),
            };
            let pts = match r.points {
                Some(p) => Span::styled(format!("{p:>4.0}"), Style::new().fg(AMBER)),
                None => Span::styled("   —".to_string(), Style::new().fg(AMBER_DIM)),
            };
            let name_style =
                if r.done { Style::new().fg(AMBER_DIM) } else { Style::new().fg(AMBER) };
            Row::new(vec![
                Cell::from(format!("{:>3}", r.round)),
                Cell::from(Span::styled(r.race_name.clone(), name_style)),
                Cell::from(r.race_date.clone()),
                Cell::from(grid),
                Cell::from(pred),
                Cell::from(fin),
                Cell::from(pts),
            ])
        })
        .collect();

    let st = &ds.standing;
    let title = Line::from(vec![
        Span::styled(format!(" {} ", st.full_name.to_uppercase()), title_style()),
        Span::styled(format!("«{}» ", st.constructor_name), Style::new().fg(CYAN)),
        Span::styled(format!("── {:.0} PTS ── ", st.points), title_style()),
        Span::styled("CYAN = PREDICTED", Style::new().fg(CYAN).add_modifier(bold)),
        Span::styled(" ", title_style()),
    ]);

    let table = Table::new(
        rows,
        [
            Constraint::Length(4),
            Constraint::Min(28),
            Constraint::Length(12),
            Constraint::Length(5),
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Length(5),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(bold))
    .highlight_symbol("▶ ")
    .block(panel_line(title))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_driver_race));
    frame.render_stateful_widget(table, area, &mut state);
}
