use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState, Wrap};

use crate::app::{App, DisplayOrder};
use crate::predict;
use crate::ui::{
    AMBER, AMBER_DIM, BG, CYAN, GREEN, RED, base, panel, panel_line, spinner, title_style,
};

fn sprint_span() -> Span<'static> {
    Span::styled("⚡SPRINT ── ", Style::new().fg(CYAN).add_modifier(Modifier::BOLD))
}

fn delta_span(diff: i64) -> Span<'static> {
    match diff {
        0 => Span::styled("●".to_string(), Style::new().fg(AMBER_DIM)),
        d if d > 0 => Span::styled(format!("▼{d}"), Style::new().fg(RED)),
        d => Span::styled(format!("▲{}", -d), Style::new().fg(GREEN)),
    }
}

pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let area = if app.explanation.is_some() {
        let [left, right] =
            Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)])
                .areas(area);
        render_explanation(frame, app, right);
        left
    } else {
        area
    };

    let Some(race) = app.current_race() else { return };
    let Some(field) = app.current_prediction() else {
        frame.render_widget(
            Paragraph::new("no prediction — ENTER on a race first")
                .block(panel("PREDICTION"))
                .style(base()),
            area,
        );
        return;
    };

    let order = app.display_order(race);
    let grid_idx = app.grid_idx((race.season, race.round));

    if order == DisplayOrder::Live {
        render_live(frame, app, area, race, field);
        return;
    }
    if order == DisplayOrder::LiveQuali {
        render_live_quali(frame, app, area, race, field);
        return;
    }

    let bold = Modifier::BOLD;
    let pred_style = Style::new().fg(AMBER);
    let grid_style = Style::new().fg(CYAN);
    let act_style = Style::new().fg(GREEN);
    let (pred_style, grid_style, act_style, order_tag, tag_style) = match order {
        DisplayOrder::Result => {
            (pred_style, grid_style, act_style.add_modifier(bold), "ORDER: RACE RESULT", act_style)
        }
        DisplayOrder::Quali => {
            (pred_style, grid_style.add_modifier(bold), act_style, "ORDER: QUALI GRID", grid_style)
        }
        _ => (
            pred_style.add_modifier(bold),
            grid_style,
            act_style,
            "ORDER: MODEL PREDICTION",
            pred_style,
        ),
    };

    let header = Row::new(vec![
        Cell::from(Span::styled("PRED", pred_style)),
        Cell::from("NO"),
        Cell::from("DRIVER"),
        Cell::from("TEAM"),
        Cell::from(Span::styled("GRID", grid_style)),
        Cell::from("SCORE"),
        Cell::from(Span::styled("ACT", act_style)),
        Cell::from("Δ"),
    ])
    .style(Style::new().fg(AMBER_DIM).add_modifier(bold))
    .bottom_margin(1);

    let rows: Vec<Row> = field
        .iter()
        .map(|d| {
            let grid = grid_idx
                .and_then(|i| d.features.get(i))
                .map(|g| format!("{g:.0}"))
                .unwrap_or_else(|| "—".into());
            // position_order classifies non-finishers too, so a DNF/DNS/DSQ
            // keeps its position — the marker is added, nothing replaced
            let act_style =
                if d.finish_status.is_some() { Style::new().fg(RED) } else { act_style };
            let (act, delta) = match d.actual_finish {
                Some(a) => (
                    Span::styled(format!("P{a}"), act_style),
                    delta_span(a - d.predicted_pos as i64),
                ),
                None => match &d.finish_status {
                    Some(s) => (
                        Span::styled(s.clone(), Style::new().fg(RED).add_modifier(bold)),
                        Span::raw(""),
                    ),
                    None => (Span::styled("—".to_string(), act_style), Span::raw("")),
                },
            };
            let name_cell = match &d.finish_status {
                Some(s) => Line::from(vec![
                    Span::raw(d.full_name.clone()),
                    Span::styled(format!(" ✗{s}"), Style::new().fg(RED).add_modifier(bold)),
                ]),
                None => Line::from(d.full_name.clone()),
            };
            Row::new(vec![
                Cell::from(Span::styled(format!("P{:<2}", d.predicted_pos), pred_style)),
                Cell::from(d.code.clone().unwrap_or_else(|| "--".into())),
                Cell::from(name_cell),
                Cell::from(d.constructor_name.clone().unwrap_or_default()),
                Cell::from(Span::styled(grid, grid_style)),
                Cell::from(format!("{:.2}", d.score)),
                Cell::from(act),
                Cell::from(delta),
            ])
        })
        .collect();

    let mut title = vec![Span::styled(
        format!(" R{:02} {} ── ", race.round, race.race_name.to_uppercase()),
        title_style(),
    )];
    if race.has_sprint {
        title.push(sprint_span());
    }
    title.push(Span::styled(order_tag.to_string(), tag_style.add_modifier(bold)));
    if order == DisplayOrder::Result {
        if let Some(rho) = predict::spearman(field) {
            title.push(Span::styled(format!(" ── ρ {rho:.3}"), title_style()));
        }
    } else if order == DisplayOrder::Predicted && !race.has_qualifying {
        title.push(Span::styled(" ── ⚠ NO QUALI YET: FORM-BASED GRID ESTIMATE", title_style()));
    }
    title.push(Span::styled(" ", title_style()));

    let table = Table::new(
        rows,
        [
            Constraint::Length(4),
            Constraint::Length(4),
            Constraint::Min(20),
            Constraint::Min(12),
            Constraint::Length(5),
            Constraint::Length(6),
            Constraint::Length(4),
            Constraint::Length(4),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(bold))
    .highlight_symbol("▶ ")
    .block(panel_line(Line::from(title)))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_driver));
    frame.render_stateful_widget(table, area, &mut state);
}

/// Live race: rows are the continuously updated ESTIMATED FINAL ORDER
/// (model blended toward track position as laps tick down), with live
/// position, tyre changes and estimated next stop alongside.
fn render_live(
    frame: &mut Frame,
    app: &App,
    area: Rect,
    race: &crate::domain::Race,
    field: &[crate::domain::DriverPrediction],
) {
    let Some(ls) = app.live_for(race) else { return };
    let bold = Modifier::BOLD;
    let est_style = Style::new().fg(AMBER).add_modifier(bold);
    let live_style = Style::new().fg(GREEN).add_modifier(bold);

    let header = Row::new(vec![
        Cell::from(Span::styled("EST", est_style)),
        Cell::from(Span::styled("PRED", Style::new().fg(AMBER))),
        Cell::from("NO"),
        Cell::from("DRIVER"),
        Cell::from("TEAM"),
        Cell::from(Span::styled("LIVE", live_style)),
        Cell::from("Δ"),
        Cell::from(Span::styled("PITS", Style::new().fg(GREEN))),
        Cell::from(Span::styled("PIT→", Style::new().fg(AMBER))),
    ])
    .style(Style::new().fg(AMBER_DIM).add_modifier(bold))
    .bottom_margin(1);

    let rows: Vec<Row> = field
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let lp = d.code.as_deref().and_then(|c| ls.pos_by_code.get(c));
            let (live_cell, delta) = match lp {
                Some(p) if p.out() => (
                    Span::styled("OUT".to_string(), Style::new().fg(RED).add_modifier(bold)),
                    Span::raw(""),
                ),
                Some(p) => match p.position {
                    Some(pos) => (
                        Span::styled(format!("P{pos}"), live_style),
                        delta_span(pos - d.predicted_pos as i64),
                    ),
                    None => (Span::raw("—"), Span::raw("")),
                },
                None => (Span::raw("—"), Span::raw("")),
            };
            let pits =
                lp.and_then(|p| p.pit_stops).map(|n| n.to_string()).unwrap_or_else(|| "—".into());
            let next_pit = match lp {
                Some(p) if p.out() => "—".into(),
                Some(p) => match p.est_next_pit_lap {
                    Some(l) => format!("L{l}"),
                    None => "END".into(),
                },
                None => "—".into(),
            };
            Row::new(vec![
                Cell::from(Span::styled(format!("P{:<2}", i + 1), est_style)),
                Cell::from(Span::styled(
                    format!("P{:<2}", d.predicted_pos),
                    Style::new().fg(AMBER),
                )),
                Cell::from(d.code.clone().unwrap_or_else(|| "--".into())),
                Cell::from(d.full_name.clone()),
                Cell::from(d.constructor_name.clone().unwrap_or_default()),
                Cell::from(live_cell),
                Cell::from(delta),
                Cell::from(Span::styled(pits, Style::new().fg(GREEN))),
                Cell::from(Span::styled(next_pit, Style::new().fg(AMBER))),
            ])
        })
        .collect();

    let lap = if ls.total_laps > 0 {
        format!("LAP {}/{}", ls.current_lap, ls.total_laps)
    } else {
        "STARTING".into()
    };
    let mut title = vec![Span::styled(
        format!(" R{:02} {} ── ", race.round, race.race_name.to_uppercase()),
        title_style(),
    )];
    if race.has_sprint {
        title.push(sprint_span());
    }
    title.extend([
        Span::styled("⏺ LIVE", Style::new().fg(RED).add_modifier(bold)),
        Span::styled(format!(" {lap} ── "), title_style()),
        Span::styled("ORDER: EST FINAL", est_style),
        Span::styled(" ", title_style()),
    ]);
    let title = Line::from(title);

    let table = Table::new(
        rows,
        [
            Constraint::Length(4),
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Min(20),
            Constraint::Min(12),
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Length(5),
            Constraint::Length(5),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(bold))
    .highlight_symbol("▶ ")
    .block(panel_line(title))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_driver));
    frame.render_stateful_widget(table, area, &mut state);
}

/// Live qualifying: rows are the race prediction re-ranked on the live
/// provisional grid (updated every tick), with each driver's current quali
/// position alongside. Knocked-out drivers' grid slots are final.
fn render_live_quali(
    frame: &mut Frame,
    app: &App,
    area: Rect,
    race: &crate::domain::Race,
    field: &[crate::domain::DriverPrediction],
) {
    let Some(ls) = app.live_for(race) else { return };
    let bold = Modifier::BOLD;
    let pred_style = Style::new().fg(AMBER).add_modifier(bold);
    let grid_style = Style::new().fg(CYAN).add_modifier(bold);

    let header = Row::new(vec![
        Cell::from(Span::styled("PRED", pred_style)),
        Cell::from("NO"),
        Cell::from("DRIVER"),
        Cell::from("TEAM"),
        Cell::from(Span::styled("GRID", grid_style)),
        Cell::from("Δ"),
        Cell::from("SCORE"),
    ])
    .style(Style::new().fg(AMBER_DIM).add_modifier(bold))
    .bottom_margin(1);

    let rows: Vec<Row> = field
        .iter()
        .map(|d| {
            let lp = d.code.as_deref().and_then(|c| ls.pos_by_code.get(c));
            let (grid_cell, delta) = match lp.and_then(|p| p.position) {
                Some(pos) => {
                    let cell = match lp {
                        // eliminated: this grid slot is locked in
                        Some(p) if p.knocked_out => Line::from(vec![
                            Span::styled(format!("P{pos}"), Style::new().fg(CYAN)),
                            Span::styled("✗", Style::new().fg(RED)),
                        ]),
                        _ => Line::from(Span::styled(format!("P{pos}"), grid_style)),
                    };
                    // places the model expects them to gain (▲) or lose (▼)
                    // from where they currently qualify
                    (cell, delta_span(d.predicted_pos as i64 - pos))
                }
                None => (Line::from("—"), Span::raw("")),
            };
            Row::new(vec![
                Cell::from(Span::styled(format!("P{:<2}", d.predicted_pos), pred_style)),
                Cell::from(d.code.clone().unwrap_or_else(|| "--".into())),
                Cell::from(d.full_name.clone()),
                Cell::from(d.constructor_name.clone().unwrap_or_default()),
                Cell::from(grid_cell),
                Cell::from(delta),
                Cell::from(format!("{:.2}", d.score)),
            ])
        })
        .collect();

    let segment =
        if ls.session_part > 0 { format!("Q{}", ls.session_part) } else { "QUALI".into() };
    let mut title = vec![Span::styled(
        format!(" R{:02} {} ── ", race.round, race.race_name.to_uppercase()),
        title_style(),
    )];
    if race.has_sprint {
        title.push(sprint_span());
    }
    title.extend([
        Span::styled(format!("⏺ LIVE {segment}"), Style::new().fg(RED).add_modifier(bold)),
        Span::styled(" ── ".to_string(), title_style()),
        Span::styled("ORDER: PREDICTED RACE FINISH", pred_style),
        Span::styled(" ── ", title_style()),
        Span::styled("GRID: PROVISIONAL", grid_style),
        Span::styled(" ", title_style()),
    ]);
    let title = Line::from(title);

    let table = Table::new(
        rows,
        [
            Constraint::Length(4),
            Constraint::Length(4),
            Constraint::Min(20),
            Constraint::Min(12),
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Length(6),
        ],
    )
    .header(header)
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(bold))
    .highlight_symbol("▶ ")
    .block(panel_line(title))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_driver));
    frame.render_stateful_widget(table, area, &mut state);
}

fn render_explanation(frame: &mut Frame, app: &App, area: Rect) {
    let mut text = app.explanation.clone().unwrap_or_default();
    let title = if app.explaining {
        let spin = spinner(app.spinner_tick);
        if text.is_empty() {
            text = format!("{spin} thinking…");
        } else {
            text.push_str(&format!(" {spin}"));
        }
        match &app.llm_endpoint {
            Some(ep) => format!("ANALYST ── {ep} ── {spin}"),
            None => format!("ANALYST ── {spin}"),
        }
    } else {
        "ANALYST".into()
    };
    frame.render_widget(
        Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .style(Style::new().fg(CYAN).bg(BG))
            .block(panel(&title)),
        area,
    );
}
