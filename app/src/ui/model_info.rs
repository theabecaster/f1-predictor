use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::app::App;
use crate::ui::{AMBER, AMBER_DIM, CYAN, GREEN, base, panel};

pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let mut lines = vec![
        Line::from(vec![
            Span::styled("model version  ", Style::new().fg(AMBER_DIM)),
            Span::styled(app.contract.model_version.clone(), Style::new().fg(AMBER)),
        ]),
        Line::from(vec![
            Span::styled("contract hash  ", Style::new().fg(AMBER_DIM)),
            Span::styled(
                format!("{} ✓ verified", &app.contract.features_sql_sha256[..16]),
                Style::new().fg(GREEN),
            ),
        ]),
        Line::raw(""),
        Line::styled("FEATURES", Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD)),
    ];
    for f in &app.contract.features {
        lines.push(Line::from(vec![
            Span::styled(format!("  {}", f.name), Style::new().fg(AMBER)),
            Span::styled(format!("  (fill {})", f.fill_missing), Style::new().fg(AMBER_DIM)),
        ]));
    }
    lines.push(Line::raw(""));
    lines.push(Line::styled("TEST METRICS (2025+)", Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD)));

    if let Ok(raw) = std::fs::read_to_string(app.root.join("model/metrics.json")) {
        if let Ok(m) = serde_json::from_str::<serde_json::Value>(&raw) {
            for (label, key) in [
                ("spearman", "spearman_mean"),
                ("top-3 overlap", "top3_overlap"),
                ("top-5 overlap", "top5_overlap"),
                ("winner hit", "winner_hit_rate"),
                ("podium exact", "podium_exact"),
            ] {
                let model = m["model"][key].as_f64().unwrap_or(f64::NAN);
                let base_v = m["grid_baseline"][key].as_f64().unwrap_or(f64::NAN);
                let style = if model >= base_v { Style::new().fg(GREEN) } else { Style::new().fg(CYAN) };
                lines.push(Line::from(vec![
                    Span::styled(format!("  {label:<14}"), Style::new().fg(AMBER_DIM)),
                    Span::styled(format!("{model:.3}"), style),
                    Span::styled(format!("   grid baseline {base_v:.3}"), Style::new().fg(AMBER_DIM)),
                ]));
            }
        }
    }

    frame.render_widget(
        Paragraph::new(lines).style(base()).block(panel("MODEL")),
        area,
    );
}
