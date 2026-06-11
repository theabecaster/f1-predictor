use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState, Wrap};

use crate::app::App;
use crate::predict;
use crate::ui::{AMBER, AMBER_DIM, BG, CYAN, GREEN, RED, base, panel};

pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let area = if app.explanation.is_some() {
        let [left, right] =
            Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)]).areas(area);
        render_explanation(frame, app, right);
        left
    } else {
        area
    };

    let Some(race) = app.current_race() else { return };
    let Some(field) = app.current_prediction() else {
        frame.render_widget(
            Paragraph::new("no prediction — ENTER on a race first").block(panel("PREDICTION")).style(base()),
            area,
        );
        return;
    };

    let is_past = race.has_results;
    let pre_quali = !race.has_qualifying && !is_past;

    let header = Row::new(["PRED", "NO", "DRIVER", "TEAM", "GRID", "SCORE", "ACT", "Δ"])
        .style(Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD))
        .bottom_margin(1);

    let grid_idx = app
        .current_contract()
        .features
        .iter()
        .position(|f| f.name == "grid_position");
    let rows: Vec<Row> = field
        .iter()
        .map(|d| {
            let grid = grid_idx
                .and_then(|i| d.features.get(i))
                .map(|g| format!("{g:.0}"))
                .unwrap_or_else(|| "—".into());
            let (act, delta) = match d.actual_finish {
                Some(a) => {
                    let diff = a - d.predicted_pos as i64;
                    let (sym, style) = match diff {
                        0 => ("●".to_string(), Style::new().fg(AMBER_DIM)),
                        d if d > 0 => (format!("▼{d}"), Style::new().fg(RED)),
                        d => (format!("▲{}", -d), Style::new().fg(GREEN)),
                    };
                    (format!("P{a}"), Span::styled(sym, style))
                }
                None => ("—".into(), Span::styled("", Style::new())),
            };
            Row::new([
                Cell::from(format!("P{:<2}", d.predicted_pos)),
                Cell::from(d.code.clone().unwrap_or_else(|| "--".into())),
                Cell::from(d.full_name.clone()),
                Cell::from(d.constructor_name.clone().unwrap_or_default()),
                Cell::from(grid),
                Cell::from(format!("{:.2}", d.score)),
                Cell::from(act),
                Cell::from(delta),
            ])
        })
        .collect();

    let mut title = format!("R{:02} {} ── PREDICTED ORDER", race.round, race.race_name.to_uppercase());
    if is_past {
        if let Some(rho) = predict::spearman(field) {
            title.push_str(&format!(" ── ρ {rho:.3}"));
        }
    } else if pre_quali {
        title.push_str(" ── ⚠ NO QUALI YET: FORM-BASED GRID ESTIMATE");
    }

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
    .row_highlight_style(Style::new().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD))
    .highlight_symbol("▶ ")
    .block(panel(&title))
    .style(base());

    let mut state = TableState::default().with_selected(Some(app.selected_driver));
    frame.render_stateful_widget(table, area, &mut state);
}

fn render_explanation(frame: &mut Frame, app: &App, area: Rect) {
    let text = app.explanation.clone().unwrap_or_default();
    let title = if app.explaining {
        match &app.llm_endpoint {
            Some(ep) => format!("ANALYST ── {ep} ── ⟳"),
            None => "ANALYST ── ⟳".into(),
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
