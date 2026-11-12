//! Live race data from the F1 live timing static feed
//! (livetiming.formula1.com). Free and unauthenticated, but unofficial:
//! payload shapes can change between seasons, so parsing is defensive and
//! any failure just means "no live data" — predictions are unaffected.
//!
//! Flow: poll StreamingStatus.json until a session is live, confirm via
//! SessionInfo.json that it's a Race/Sprint/Qualifying, then tail the
//! session's TimingDataF1 (positions, pit counts), TimingAppData (tyre
//! stints) and LapCount jsonStreams with HTTP Range requests, applying
//! JSON patches to a per-driver state map. Qualifying sessions only need
//! TimingDataF1: position there IS the provisional grid.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::{Duration, sleep};

use crate::app::Message;
use crate::domain::Race;

const BASE: &str = "https://livetiming.formula1.com/static";
const IDLE_POLL: Duration = Duration::from_secs(60);
const LIVE_POLL: Duration = Duration::from_secs(5);
/// Ticks of LIVE_POLL with no genuine data change before we declare a followed
/// session dead. The static feed keeps a concluded session "Available" with
/// frozen data; without this, follow_session would tail it forever. 10 min is
/// far longer than any real lull (even a long red flag still patches status).
const STALE_TICKS: u32 = 120;

#[derive(Debug, Clone, Copy, Default)]
pub struct LivePos {
    pub position: Option<i64>,
    /// tyre changes so far
    pub pit_stops: Option<i64>,
    /// heuristic next tyre-change lap; None = expected to run to the flag
    pub est_next_pit_lap: Option<i64>,
    pub retired: bool,
    pub stopped: bool,
    /// quali only: eliminated in an earlier segment, position is final
    pub knocked_out: bool,
}

impl LivePos {
    pub fn out(&self) -> bool {
        self.retired || self.stopped
    }
}

#[derive(Debug, Clone, Default)]
pub struct LiveState {
    pub meeting: String,
    /// session StartDate, e.g. "2026-06-07T15:00:00"
    pub start_date: String,
    pub session_type: String,
    pub current_lap: i64,
    pub total_laps: i64,
    /// quali segment 1..3 (Q1/Q2/Q3); 0 = unknown / not started
    pub session_part: i64,
    /// keyed by driver three-letter code (Tla)
    pub pos_by_code: HashMap<String, LivePos>,
}

impl LiveState {
    pub fn is_quali(&self) -> bool {
        self.session_type == "Qualifying"
    }

    pub fn matches(&self, race: &Race) -> bool {
        self.meeting.eq_ignore_ascii_case(&race.race_name)
            || self.start_date.starts_with(&race.race_date)
            // quali runs days before race_date (the Sunday) — accept the
            // session if it starts within the same race weekend
            || same_weekend(&self.start_date, &race.race_date)
    }

    /// Race progress 0..1 — how much to trust track position over the model.
    pub fn progress(&self) -> f32 {
        if self.total_laps <= 0 {
            return 0.0;
        }
        (self.current_lap as f32 / self.total_laps as f32).clamp(0.0, 1.0)
    }
}

/// Days since civil epoch for a "YYYY-MM-DD..." prefix (Howard Hinnant's
/// days-from-civil), None if it doesn't parse.
fn civil_days(date: &str) -> Option<i64> {
    let b = date.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y: i64 = date.get(0..4)?.parse().ok()?;
    let m: i64 = date.get(5..7)?.parse().ok()?;
    let d: i64 = date.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146097 + doe - 719468)
}

/// Session start within the 3 days leading up to (and including) race day —
/// covers Fri/Sat qualifying and sprint sessions of the same weekend.
fn same_weekend(session_start: &str, race_date: &str) -> bool {
    match (civil_days(session_start), civil_days(race_date)) {
        (Some(s), Some(r)) => (0..=3).contains(&(r - s)),
        _ => false,
    }
}

/// True if a session whose StartDate is `start` should be treated as live
/// *now* (today, ±1 day for UTC-offset sessions crossing midnight). Guards
/// against the static feed re-serving a concluded weekend's SessionInfo as
/// "Available", which would otherwise pin the app to a phantom live session.
/// Permissive when StartDate is missing/unparseable: fall back to the feed's
/// own status and let follow_session's staleness watchdog catch it.
fn session_is_current(start: &str, today: &str) -> bool {
    match (civil_days(start), civil_days(today)) {
        (Some(s), Some(t)) => (-1..=1).contains(&(t - s)),
        _ => true,
    }
}

#[derive(Debug, Clone, Default)]
struct Stint {
    compound: String,
    total_laps: i64,
}

/// Pre-race expectation of stint length, refined with completed stints.
fn default_stint_len(compound: &str) -> i64 {
    match compound {
        "SOFT" => 18,
        "MEDIUM" => 28,
        "HARD" => 40,
        "INTERMEDIATE" => 30,
        "WET" => 25,
        _ => 28,
    }
}

async fn get_text(client: &reqwest::Client, url: &str) -> Result<String> {
    let body = client
        .get(url)
        .send()
        .await?
        .error_for_status()
        .with_context(|| url.to_string())?
        .text()
        .await?;
    Ok(body.trim_start_matches('\u{feff}').to_string())
}

async fn get_json(client: &reqwest::Client, url: &str) -> Result<Value> {
    Ok(serde_json::from_str(&get_text(client, url).await?)?)
}

/// Background watcher: runs for the lifetime of the app.
pub async fn watch(tx: UnboundedSender<Message>) {
    let Ok(client) = reqwest::Client::builder()
        .user_agent("f1-predictor (personal hobby project)")
        .timeout(Duration::from_secs(20))
        .build()
    else {
        return;
    };

    loop {
        if let Ok(status) = get_json(&client, &format!("{BASE}/StreamingStatus.json")).await
            && status["Status"].as_str() == Some("Available")
            && let Ok(info) = get_json(&client, &format!("{BASE}/SessionInfo.json")).await
        {
            let stype = info["Type"].as_str().unwrap_or_default().to_string();
            let start = info["StartDate"].as_str().unwrap_or_default();
            let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
            // "Qualifying" covers GP quali and sprint shootouts alike; the date
            // check rejects a stale weekend's SessionInfo the feed never cleared
            if (stype == "Race" || stype == "Sprint" || stype == "Qualifying")
                && session_is_current(start, &today)
            {
                let _ = follow_session(&client, &tx, &info, stype).await;
            }
        }
        // Idempotent (App ignores it when nothing was live): sent every idle
        // poll so a phantom live session left over from a concluded weekend
        // gets flushed even if we never re-entered follow_session for it.
        let _ = tx.send(Message::LiveEnded);
        if tx.is_closed() {
            return;
        }
        sleep(IDLE_POLL).await;
    }
}

/// Racing number -> three-letter code, from the session's DriverList stream.
async fn driver_codes(client: &reqwest::Client, path: &str) -> Result<HashMap<String, String>> {
    let body = get_text(client, &format!("{BASE}/{path}DriverList.jsonStream")).await?;
    let mut codes = HashMap::new();
    for line in body.lines() {
        let Some(json) = line.find('{').map(|i| &line[i..]) else { continue };
        let Ok(v) = serde_json::from_str::<Value>(json) else { continue };
        let Some(obj) = v.as_object() else { continue };
        for (num, d) in obj {
            if let Some(tla) = d["Tla"].as_str() {
                codes.insert(num.clone(), tla.to_string());
            }
        }
    }
    Ok(codes)
}

/// Incrementally tails one jsonStream file, yielding complete patch lines.
struct StreamTail {
    url: String,
    offset: usize,
    carry: String,
}

impl StreamTail {
    fn new(path: &str, file: &str) -> Self {
        Self { url: format!("{BASE}/{path}{file}.jsonStream"), offset: 0, carry: String::new() }
    }

    /// Fetch whatever is new and return the JSON part of each complete line.
    async fn poll(&mut self, client: &reqwest::Client) -> Vec<String> {
        let mut out = Vec::new();
        let resp =
            client.get(&self.url).header("Range", format!("bytes={}-", self.offset)).send().await;
        let Ok(resp) = resp else { return out };
        let status = resp.status();
        // 416 = nothing new yet; other errors just mean retry next tick
        if !status.is_success() {
            return out;
        }
        let full = status.as_u16() == 200;
        let Ok(bytes) = resp.bytes().await else { return out };
        let text = String::from_utf8_lossy(&bytes);
        // server ignored Range: keep only what we haven't seen
        let new = if full { text.get(self.offset..).unwrap_or("") } else { &text };
        self.offset += new.len();
        self.carry.push_str(new);
        while let Some(nl) = self.carry.find('\n') {
            let line: String = self.carry.drain(..=nl).collect();
            if let Some(i) = line.find('{') {
                out.push(line[i..].trim_end().to_string());
            }
        }
        out
    }
}

/// Apply one TimingDataF1 patch line (positions, pit counts, retirements,
/// quali knockouts). `session_part` picks up Q1/Q2/Q3 transitions.
fn apply_timing(state: &mut HashMap<String, LivePos>, session_part: &mut i64, json: &str) {
    let Ok(v) = serde_json::from_str::<Value>(json) else { return };
    if let Some(p) = v["SessionPart"].as_i64()
        && p > 0
    {
        *session_part = p;
    }
    let Some(lines) = v["Lines"].as_object() else { return };
    for (num, d) in lines {
        let entry = state.entry(num.clone()).or_default();
        if let Some(p) = d["Position"].as_str().and_then(|s| s.parse::<i64>().ok()) {
            entry.position = Some(p);
        }
        if let Some(n) = d["NumberOfPitStops"].as_i64() {
            entry.pit_stops = Some(n);
        }
        if let Some(r) = d["Retired"].as_bool() {
            entry.retired = r;
        }
        if let Some(s) = d["Stopped"].as_bool() {
            entry.stopped = s;
        }
        if let Some(k) = d["KnockedOut"].as_bool() {
            entry.knocked_out = k;
        }
    }
}

/// Apply one TimingAppData patch line (tyre stints). Stints arrive either as
/// a full array or as an object patch keyed by stint index.
fn apply_stints(stints: &mut HashMap<String, Vec<Stint>>, json: &str) {
    let Ok(v) = serde_json::from_str::<Value>(json) else { return };
    let Some(lines) = v["Lines"].as_object() else { return };
    for (num, d) in lines {
        let driver = stints.entry(num.clone()).or_default();
        let patch_one = |driver: &mut Vec<Stint>, idx: usize, s: &Value| {
            while driver.len() <= idx {
                driver.push(Stint::default());
            }
            if let Some(c) = s["Compound"].as_str() {
                driver[idx].compound = c.to_string();
            }
            if let Some(t) = s["TotalLaps"].as_i64() {
                driver[idx].total_laps = t;
            }
        };
        match &d["Stints"] {
            Value::Array(arr) => {
                driver.clear();
                for (i, s) in arr.iter().enumerate() {
                    patch_one(driver, i, s);
                }
            }
            Value::Object(obj) => {
                for (idx, s) in obj {
                    if let Ok(i) = idx.parse::<usize>() {
                        patch_one(driver, i, s);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Apply one LapCount patch line. Returns (current, total) updates.
fn apply_lapcount(current: &mut i64, total: &mut i64, json: &str) {
    let Ok(v) = serde_json::from_str::<Value>(json) else { return };
    if let Some(c) = v["CurrentLap"].as_i64()
        && c > 0
    {
        *current = c;
    }
    if let Some(t) = v["TotalLaps"].as_i64()
        && t > 0
    {
        *total = t;
    }
}

/// Average completed-stint length per compound this race (>=2 samples),
/// falling back to per-compound defaults.
fn expected_stint_len(all: &HashMap<String, Vec<Stint>>, compound: &str) -> i64 {
    let done: Vec<i64> = all
        .values()
        .flat_map(|v| v.iter().take(v.len().saturating_sub(1))) // completed stints only
        .filter(|s| s.compound == compound && s.total_laps > 5)
        .map(|s| s.total_laps)
        .collect();
    if done.len() >= 2 {
        done.iter().sum::<i64>() / done.len() as i64
    } else {
        default_stint_len(compound)
    }
}

/// Heuristic next tyre-change lap for one driver.
fn est_next_pit(
    stints: &[Stint],
    all: &HashMap<String, Vec<Stint>>,
    current_lap: i64,
    total_laps: i64,
) -> Option<i64> {
    let last = stints.last()?;
    let start_lap: i64 = stints.iter().take(stints.len() - 1).map(|s| s.total_laps).sum();
    let est = start_lap + expected_stint_len(all, &last.compound);
    // within a couple of laps of the flag (or past it): expect no more stops
    if total_laps > 0 && est >= total_laps - 2 {
        return None;
    }
    // overdue estimate: the stop is imminent, show next lap
    Some(est.max(current_lap + 1))
}

/// Tail the session's streams until the feed goes offline.
async fn follow_session(
    client: &reqwest::Client,
    tx: &UnboundedSender<Message>,
    info: &Value,
    session_type: String,
) -> Result<()> {
    let path = info["Path"].as_str().context("no session path")?.to_string();
    let meeting = info["Meeting"]["Name"].as_str().unwrap_or_default().to_string();
    let start_date = info["StartDate"].as_str().unwrap_or_default().to_string();

    let is_quali = session_type == "Qualifying";
    let codes = driver_codes(client, &path).await.unwrap_or_default();
    let mut timing = StreamTail::new(&path, "TimingDataF1");
    // tyre stints and lap counts only exist meaningfully for race sessions
    let mut app_data = StreamTail::new(&path, "TimingAppData");
    let mut lap_count = StreamTail::new(&path, "LapCount");

    let mut by_num: HashMap<String, LivePos> = HashMap::new();
    let mut stints: HashMap<String, Vec<Stint>> = HashMap::new();
    let mut current_lap = 0i64;
    let mut total_laps = 0i64;
    let mut session_part = 0i64;
    let mut ticks: u32 = 0;
    // consecutive polls with no data change; once a session has produced data
    // and then goes quiet for STALE_TICKS, the feed is serving frozen final
    // results — treat it as ended rather than tailing it indefinitely
    let mut idle_ticks: u32 = 0;
    let mut seen_data = false;

    loop {
        let mut changed = false;
        for json in timing.poll(client).await {
            apply_timing(&mut by_num, &mut session_part, &json);
            changed = true;
        }
        if !is_quali {
            for json in app_data.poll(client).await {
                apply_stints(&mut stints, &json);
                changed = true;
            }
            for json in lap_count.poll(client).await {
                apply_lapcount(&mut current_lap, &mut total_laps, &json);
                changed = true;
            }
        }

        if changed && !tx.is_closed() {
            let pos_by_code = by_num
                .iter()
                .filter_map(|(num, p)| {
                    let mut p = *p;
                    if !is_quali {
                        if p.pit_stops.is_none() {
                            p.pit_stops = stints.get(num).map(|v| v.len().saturating_sub(1) as i64);
                        }
                        p.est_next_pit_lap = if p.out() {
                            None
                        } else {
                            stints
                                .get(num)
                                .and_then(|v| est_next_pit(v, &stints, current_lap, total_laps))
                        };
                    }
                    Some((codes.get(num)?.clone(), p))
                })
                .collect();
            let _ = tx.send(Message::Live(Box::new(LiveState {
                meeting: meeting.clone(),
                start_date: start_date.clone(),
                session_type: session_type.clone(),
                current_lap,
                total_laps,
                session_part,
                pos_by_code,
            })));
        }
        if tx.is_closed() {
            return Ok(());
        }

        // staleness watchdog: only arms once real data has flowed, so a session
        // that hasn't started yet isn't killed while waiting for cars on track
        if changed {
            seen_data = true;
            idle_ticks = 0;
        } else if seen_data {
            idle_ticks += 1;
            if idle_ticks >= STALE_TICKS {
                return Ok(());
            }
        }

        ticks += 1;
        if ticks.is_multiple_of(6) {
            let still_live = get_json(client, &format!("{BASE}/StreamingStatus.json"))
                .await
                .map(|s| s["Status"].as_str() == Some("Available"))
                .unwrap_or(true); // network blip: assume still live
            if !still_live {
                return Ok(());
            }
        }
        sleep(LIVE_POLL).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_patch_updates_position_pits_and_retirement() {
        let mut state = HashMap::new();
        let mut part = 0;
        apply_timing(
            &mut state,
            &mut part,
            r#"{"Lines":{"4":{"Position":"3","NumberOfPitStops":2},"81":{"Retired":true}}}"#,
        );
        assert_eq!(state["4"].position, Some(3));
        assert_eq!(state["4"].pit_stops, Some(2));
        assert!(state["81"].retired);
        assert_eq!(part, 0);
    }

    #[test]
    fn timing_patch_tracks_quali_knockouts_and_session_part() {
        let mut state = HashMap::new();
        let mut part = 0;
        apply_timing(
            &mut state,
            &mut part,
            r#"{"SessionPart":2,"Lines":{"22":{"Position":"16","KnockedOut":true}}}"#,
        );
        assert_eq!(part, 2);
        assert_eq!(state["22"].position, Some(16));
        assert!(state["22"].knocked_out);
        assert!(!state["22"].out()); // knocked out of quali != out of the race
    }

    #[test]
    fn weekend_match_accepts_saturday_quali_for_sunday_race() {
        // race 2026-06-14 (Sun): quali Sat 13th and sprint-quali Fri 12th match
        assert!(same_weekend("2026-06-13T15:00:00", "2026-06-14"));
        assert!(same_weekend("2026-06-12T19:30:00", "2026-06-14"));
        assert!(same_weekend("2026-06-14T14:00:00", "2026-06-14"));
        // the week before, the day after, and across a month boundary don't
        assert!(!same_weekend("2026-06-07T15:00:00", "2026-06-14"));
        assert!(!same_weekend("2026-06-15T15:00:00", "2026-06-14"));
        assert!(same_weekend("2026-05-30T15:00:00", "2026-06-01"));
        assert!(!same_weekend("garbage", "2026-06-14"));
    }

    #[test]
    fn session_is_current_rejects_stale_weekend_feed() {
        // today's session, and ±1 day for UTC-offset crossings, are live
        assert!(session_is_current("2026-06-14T14:00:00", "2026-06-14"));
        assert!(session_is_current("2026-06-13T22:00:00", "2026-06-14"));
        assert!(session_is_current("2026-06-15T01:00:00", "2026-06-14"));
        // a concluded weekend's SessionInfo still served as "Available" is not
        assert!(!session_is_current("2026-06-07T15:00:00", "2026-06-14"));
        assert!(!session_is_current("2026-06-10T13:00:00", "2026-06-14"));
        // unparseable StartDate: stay permissive, let the watchdog decide
        assert!(session_is_current("", "2026-06-14"));
    }

    #[test]
    fn stint_patches_handle_array_and_object_forms() {
        let mut stints = HashMap::new();
        apply_stints(
            &mut stints,
            r#"{"Lines":{"4":{"Stints":[{"Compound":"MEDIUM","TotalLaps":12}]}}}"#,
        );
        apply_stints(
            &mut stints,
            r#"{"Lines":{"4":{"Stints":{"1":{"Compound":"HARD","TotalLaps":0}}}}}"#,
        );
        apply_stints(&mut stints, r#"{"Lines":{"4":{"Stints":{"1":{"TotalLaps":7}}}}}"#);
        let v = &stints["4"];
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].compound.as_str(), v[0].total_laps), ("MEDIUM", 12));
        assert_eq!((v[1].compound.as_str(), v[1].total_laps), ("HARD", 7));
    }

    #[test]
    fn next_pit_estimate_uses_stint_start_and_caps_at_flag() {
        let mut all = HashMap::new();
        // one prior stint of 20 laps, now on HARD (default 40)
        let stints = vec![
            Stint { compound: "MEDIUM".into(), total_laps: 20 },
            Stint { compound: "HARD".into(), total_laps: 5 },
        ];
        all.insert("4".to_string(), stints.clone());
        // 20 + 40 = 60 < 70-2 -> estimate L60
        assert_eq!(est_next_pit(&stints, &all, 25, 70), Some(60));
        // near the flag -> no more stops expected
        assert_eq!(est_next_pit(&stints, &all, 25, 55), None);
        // overdue estimate clamps to next lap
        assert_eq!(est_next_pit(&stints, &all, 64, 100), Some(65));
    }

    /// Replays a real downloaded race stream end-to-end when present
    /// (curl the TimingDataF1.jsonStream of any finished race to /tmp).
    #[test]
    fn replay_real_stream_if_available() {
        let Ok(body) = std::fs::read_to_string("/tmp/td.jsonstream") else { return };
        let mut state = HashMap::new();
        let mut part = 0;
        for line in body.lines() {
            if let Some(i) = line.find('{') {
                apply_timing(&mut state, &mut part, &line[i..]);
            }
        }
        let mut positions: Vec<i64> = state.values().filter_map(|p| p.position).collect();
        positions.sort_unstable();
        assert!(state.len() >= 18, "expected a full grid, got {}", state.len());
        // final classification must be a permutation of 1..=n
        assert_eq!(positions, (1..=positions.len() as i64).collect::<Vec<_>>());
        assert!(state.values().any(|p| p.pit_stops.unwrap_or(0) >= 1));
    }
}
