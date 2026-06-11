use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::app::App;
use crate::ui::{AMBER, AMBER_DIM, CYAN, GREEN, base, panel};

pub fn render(frame: &mut Frame, app: &App, area: Rect) {
    let race_c = &app.models.race.1;
    let pre_c = &app.models.prequali.1;
    let mut lines = vec![
        Line::from(vec![
            Span::styled("model version  ", Style::new().fg(AMBER_DIM)),
            Span::styled(race_c.model_version.clone(), Style::new().fg(AMBER)),
        ]),
        Line::from(vec![
            Span::styled("contract hash  ", Style::new().fg(AMBER_DIM)),
            Span::styled(
                format!("{} ✓ verified", &race_c.features_sql_sha256[..16]),
                Style::new().fg(GREEN),
            ),
        ]),
        Line::raw(""),
        Line::styled(
            "FEATURES (× = race model only, used once qualifying is in)",
            Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD),
        ),
    ];
    for f in &race_c.features {
        let race_only = !pre_c.features.iter().any(|p| p.name == f.name);
        lines.push(Line::from(vec![
            Span::styled(format!("  {}", f.name), Style::new().fg(AMBER)),
            Span::styled(
                if race_only { "  ×quali" } else { "" }.to_string(),
                Style::new().fg(CYAN),
            ),
            Span::styled(format!("  (fill {})", f.fill_missing), Style::new().fg(AMBER_DIM)),
        ]));
    }
    lines.push(Line::raw(""));
    lines.push(Line::styled("TEST METRICS (2025+)", Style::new().fg(AMBER_DIM).add_modifier(Modifier::BOLD)));

    if let Ok(raw) = std::fs::read_to_string(app.root.join("model/metrics.json")) {
        if let Ok(m) = serde_json::from_str::<serde_json::Value>(&raw) {
            lines.push(Line::styled(
                format!("  {:<14}{:>8}{:>10}{:>11}", "", "race", "prequali", "grid base"),
                Style::new().fg(AMBER_DIM),
            ));
            for (label, key) in [
                ("spearman", "spearman_mean"),
                ("top-3 overlap", "top3_overlap"),
                ("top-5 overlap", "top5_overlap"),
                ("winner hit", "winner_hit_rate"),
                ("podium exact", "podium_exact"),
            ] {
                let race_v = m["race"][key].as_f64().unwrap_or(f64::NAN);
                let pre_v = m["prequali"][key].as_f64().unwrap_or(f64::NAN);
                let base_v = m["grid_baseline"][key].as_f64().unwrap_or(f64::NAN);
                let style = if race_v >= base_v { Style::new().fg(GREEN) } else { Style::new().fg(CYAN) };
                lines.push(Line::from(vec![
                    Span::styled(format!("  {label:<14}"), Style::new().fg(AMBER_DIM)),
                    Span::styled(format!("{race_v:>8.3}"), style),
                    Span::styled(format!("{pre_v:>10.3}"), Style::new().fg(AMBER)),
                    Span::styled(format!("{base_v:>11.3}"), Style::new().fg(AMBER_DIM)),
                ]));
            }
        }
    }

    frame.render_widget(
        Paragraph::new(lines).style(base()).block(panel("MODEL")),
        area,
    );
}
