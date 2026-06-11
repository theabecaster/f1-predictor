mod driver_detail;
mod drivers;
mod model_info;
mod prediction;
mod race_list;
mod season;

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph};

use crate::app::{App, Screen};

// ── retro phosphor palette ──────────────────────────────────────────────
pub const AMBER: Color = Color::Rgb(0xff, 0xb0, 0x00);
pub const AMBER_DIM: Color = Color::Rgb(0x80, 0x58, 0x00);
pub const GREEN: Color = Color::Rgb(0x33, 0xff, 0x33);
pub const RED: Color = Color::Rgb(0xff, 0x45, 0x45);
pub const CYAN: Color = Color::Rgb(0x00, 0xe5, 0xff);
pub const BG: Color = Color::Rgb(0x0a, 0x08, 0x00);

pub fn base() -> Style {
    Style::new().fg(AMBER).bg(BG)
}

/// Braille loading spinner; advance by passing app.spinner_tick.
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub fn spinner(tick: usize) -> &'static str {
    SPINNER[tick % SPINNER.len()]
}

pub fn title_style() -> Style {
    Style::new().fg(AMBER).add_modifier(Modifier::BOLD)
}

pub fn panel(title: impl std::fmt::Display) -> Block<'static> {
    Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Double)
        .border_style(Style::new().fg(AMBER_DIM))
        .title(Line::styled(format!(" {title} "), title_style()))
        .style(base())
}

/// Like `panel` but with a pre-styled title line (multi-color titles).
pub fn panel_line(title: Line<'static>) -> Block<'static> {
    Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Double)
        .border_style(Style::new().fg(AMBER_DIM))
        .title(title)
        .style(base())
}

pub fn render(frame: &mut Frame, app: &App) {
    let [header, body, footer] =
        Layout::vertical([Constraint::Length(1), Constraint::Min(5), Constraint::Length(1)])
            .areas(frame.area());

    render_header(frame, app, header);
    match app.screen {
        Screen::RaceList => race_list::render(frame, app, body),
        Screen::Prediction => prediction::render(frame, app, body),
        Screen::DriverDetail => driver_detail::render(frame, app, body),
        Screen::Season => season::render(frame, app, body),
        Screen::Drivers => drivers::render_standings(frame, app, body),
        Screen::DriverSeason => drivers::render_driver_season(frame, app, body),
        Screen::ModelInfo => model_info::render(frame, app, body),
    }
    render_footer(frame, app, footer);
}

fn render_header(frame: &mut Frame, app: &App, area: Rect) {
    let tab = |label: &str, active: bool| {
        Span::styled(
            format!(" {label} "),
            if active {
                Style::new().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD)
            } else {
                Style::new().fg(AMBER_DIM)
            },
        )
    };
    let line = Line::from(vec![
        Span::styled("▐▛ F1 PREDICTOR ▜▌ ", title_style()),
        tab(
            "RACES",
            matches!(app.screen, Screen::RaceList | Screen::Prediction | Screen::DriverDetail),
        ),
        tab("SEASON", app.screen == Screen::Season),
        tab("DRIVERS", matches!(app.screen, Screen::Drivers | Screen::DriverSeason)),
        Span::styled(format!("  «{}»", app.season), Style::new().fg(CYAN)),
    ]);
    frame.render_widget(Paragraph::new(line).style(base()), area);
}

fn render_footer(frame: &mut Frame, app: &App, area: Rect) {
    let keys = match app.screen {
        Screen::RaceList => "↑↓ select · ENTER predict · TAB next tab · i model · r sync · q quit",
        Screen::Prediction => {
            "↑↓ driver · e explain · ENTER detail · TAB next tab · ESC back · q quit"
        }
        Screen::DriverDetail => "ESC back · q quit",
        Screen::Season => "TAB next tab · i model · r sync · q quit",
        Screen::Drivers => "↑↓ select · ENTER driver season · TAB next tab · r sync · q quit",
        Screen::DriverSeason => "↑↓ scroll · ESC standings · TAB next tab · q quit",
        Screen::ModelInfo => "ESC back · q quit",
    };
    let status = if app.syncing { format!("⟳ {}", app.status) } else { app.status.clone() };
    let line = Line::from(vec![
        Span::styled(format!(" {keys} "), Style::new().fg(BG).bg(AMBER_DIM)),
        Span::raw(" "),
        Span::styled(status, Style::new().fg(CYAN)),
    ]);
    frame.render_widget(Paragraph::new(line).style(base()), area);
}
