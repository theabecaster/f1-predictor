use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::Span;
use ratatui::widgets::{Cell, Paragraph, Row, Table};

use crate::app::App;
use crate::ui::{AMBER, AMBER_DIM, CYAN, GREEN, base, panel};

pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let Some(fc) = &app.forecast else {
        let msg = if app.forecasting {
            "⟳ simulating remaining season (10,000 runs)..."
        } else {
            "press 3 to run the season simulation"
        };
        frame
            .render_widget(Paragraph::new(msg).style(base()).block(panel("SEASON FORECAST")), area);
        return;
    };

    let [left, right] =
        Layout::horizontal([Constraint::Percentage(62), Constraint::Percentage(38)]).areas(area);

    // ── WDC table ──────────────────────────────────────────────────────
    let header = Row::new(["#", "DRIVER", "TEAM", "PTS", "PROJ", "TITLE", "TOP3"])
        .style(Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD))
        .bottom_margin(1);
    let rows: Vec<Row> = fc
        .drivers
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let p = d.p_title;
            let title_style = if p >= 0.5 {
                Style::new().fg(GREEN).add_modifier(Modifier::BOLD)
            } else if p >= 0.05 {
                Style::new().fg(AMBER)
            } else {
                Style::new().fg(AMBER_DIM)
            };
            Row::new([
                Cell::from(format!("{:>2}", i + 1)),
                Cell::from(d.full_name.clone()),
                Cell::from(d.constructor_name.clone()),
                Cell::from(format!("{:>5.0}", d.current_points)),
                Cell::from(format!("{:>5.0}", d.projected_points)),
                Cell::from(Span::styled(pct(p), title_style)),
                Cell::from(Span::styled(pct(d.p_top3), Style::new().fg(CYAN))),
            ])
        })
        .collect();
    let wdc = Table::new(
        rows,
        [
            Constraint::Length(3),
            Constraint::Min(20),
            Constraint::Min(10),
            Constraint::Length(6),
            Constraint::Length(6),
            Constraint::Length(7),
            Constraint::Length(7),
        ],
    )
    .header(header)
    .block(panel(format!(
        "WDC ── {} LEFT ({} SPRINTS) ── {} SIMS ── σr {:.1} τ {:.1}",
        fc.races_left, fc.sprints_left, fc.n_sims, fc.noise.sigma_race, fc.noise.tau
    )))
    .style(base());
    frame.render_widget(wdc, left);

    // ── WCC table ──────────────────────────────────────────────────────
    let header = Row::new(["#", "CONSTRUCTOR", "PTS", "PROJ", "TITLE"])
        .style(Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD))
        .bottom_margin(1);
    let rows: Vec<Row> = fc
        .constructors
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let style = if c.p_title >= 0.5 {
                Style::new().fg(GREEN).add_modifier(Modifier::BOLD)
            } else if c.p_title >= 0.05 {
                Style::new().fg(AMBER)
            } else {
                Style::new().fg(AMBER_DIM)
            };
            Row::new([
                Cell::from(format!("{:>2}", i + 1)),
                Cell::from(c.constructor_name.clone()),
                Cell::from(format!("{:>5.0}", c.current_points)),
                Cell::from(format!("{:>5.0}", c.projected_points)),
                Cell::from(Span::styled(pct(c.p_title), style)),
            ])
        })
        .collect();
    let wcc = Table::new(
        rows,
        [
            Constraint::Length(3),
            Constraint::Min(14),
            Constraint::Length(6),
            Constraint::Length(6),
            Constraint::Length(7),
        ],
    )
    .header(header)
    .block(panel("WCC"))
    .style(base());
    frame.render_widget(wcc, right);
}

fn pct(p: f64) -> String {
    if p == 0.0 {
        "  —  ".into()
    } else if p < 0.001 {
        " <0.1%".into()
    } else {
        format!("{:>5.1}%", p * 100.0)
    }
}
