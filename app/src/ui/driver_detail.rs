use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::app::App;
use crate::ui::{AMBER, AMBER_DIM, CYAN, GREEN, RED, base, panel};

/// The exact feature vector fed to the model — doubles as a debugging tool.
pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let Some(field) = app.current_prediction() else { return };
    let Some(d) = field.get(app.selected_driver) else { return };

    let mut lines = vec![
        Line::from(vec![
            Span::styled(d.full_name.clone(), Style::new().fg(AMBER).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!("  «{}»", d.constructor_name.clone().unwrap_or_default()),
                Style::new().fg(CYAN),
            ),
        ]),
        Line::raw(""),
        Line::styled(
            format!("predicted P{}   model score {:.3}", d.predicted_pos, d.score),
            Style::new().fg(GREEN),
        ),
    ];
    match (d.actual_finish, &d.finish_status) {
        (Some(a), Some(s)) => lines.push(Line::from(vec![
            Span::styled(format!("actual    P{a} "), Style::new().fg(AMBER_DIM)),
            Span::styled(format!("✗{s}"), Style::new().fg(RED).add_modifier(Modifier::BOLD)),
        ])),
        (Some(a), None) => {
            lines.push(Line::styled(format!("actual    P{a}"), Style::new().fg(AMBER_DIM)));
        }
        (None, Some(s)) => {
            lines.push(Line::styled(format!("actual    ✗{s}"), Style::new().fg(RED)));
        }
        (None, None) => {}
    }
    lines.push(Line::raw(""));
    lines.push(Line::styled(
        "MODEL INPUTS",
        Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD),
    ));

    let contract = app.current_contract();
    let max_name = contract.features.iter().map(|f| f.name.len()).max().unwrap_or(0);
    for (spec, val) in contract.features.iter().zip(&d.features) {
        // crude phosphor bar: scale assumes most features live in 0..20
        let scaled = (val / 20.0 * 24.0).clamp(0.0, 24.0) as usize;
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:>width$}  ", spec.name, width = max_name),
                Style::new().fg(AMBER_DIM),
            ),
            Span::styled(format!("{val:>7.2}  "), Style::new().fg(AMBER)),
            Span::styled("▰".repeat(scaled), Style::new().fg(AMBER_DIM)),
        ]));
    }

    let code = d.code.clone().unwrap_or_default();
    frame.render_widget(
        Paragraph::new(lines).style(base()).block(panel(format!("DRIVER ── {code}"))),
        area,
    );
}
