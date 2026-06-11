//! Monte Carlo season simulation -> WDC / WCC probabilities.
//!
//! Methodology (standard across F1 forecast sites, see README):
//! - Each driver gets a PER-RACE latent strength: the pre-quali model is
//!   run for every remaining round, so circuit history (track_avg_finish)
//!   varies the strength track by track.
//! - Hierarchical noise calibrated from held-out residuals (metrics.json):
//!   - `bias ~ N(0, tau)` — drawn once per simulation per driver: correlated
//!     rating error that does NOT wash out over a season (keeps title odds
//!     honest)
//!   - `walk += N(0, sigma_drift)` per round — in-season form random walk
//!     (mechanism active; current calibration 0.0)
//!   - `race ~ N(0, sigma_race)` — fresh every race: ordinary race chaos
//! - DNFs injected per driver: 50/50 blend of the constructor's
//!   current-season rate (reliability lives in the car — 2026 reg-change
//!   attrition is team-specific) and the driver's 3-season rate scaled by
//!   the field's current-vs-trailing attrition ratio (shrunk over the
//!   first ~6 rounds), clamped 2%..40%; a DNF scores no points that race.
//!   sigma_race/tau are calibrated on FINISHERS ONLY in evaluate.py, so
//!   DNF chaos enters the sim exactly once (via this injection).
//! - 2026 points: race 25-18-15-12-10-8-6-4-2-1, sprint 8..1 on sprint
//!   weekends (races.has_sprint), no fastest-lap point.
//! - Tie-break: countback (wins, then P2s, then P3s).

use std::collections::HashMap;

use anyhow::Result;
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand_distr::{Distribution, Normal};
use rusqlite::Connection;

pub const RACE_POINTS: [f64; 10] = [25.0, 18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0];
pub const SPRINT_POINTS: [f64; 8] = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
pub const N_SIMS: usize = 10_000;

pub struct SimDriver {
    pub driver_id: String,
    pub code: Option<String>,
    pub full_name: String,
    pub constructor_id: String,
    pub constructor_name: String,
    /// model score per remaining race (same order/length as `remaining`)
    pub strengths: Vec<f32>,
    pub dnf_rate: f64,
    pub current_points: f64,
    /// countback snapshot from completed races: [wins, p2s, p3s]
    pub countback: [u32; 3],
}

/// Noise components calibrated by ml/evaluate.py (model/metrics.json).
#[derive(Debug, Clone, Copy)]
pub struct NoiseParams {
    /// independent per-race scatter
    pub sigma_race: f64,
    /// per-driver rating error, drawn once per simulation
    pub tau: f64,
    /// per-round random-walk step (in-season form evolution)
    pub sigma_drift: f64,
}

#[derive(Debug, Clone)]
pub struct DriverForecast {
    pub driver_id: String,
    pub code: Option<String>,
    pub full_name: String,
    pub constructor_name: String,
    pub current_points: f64,
    pub projected_points: f64,
    pub p_title: f64,
    pub p_top3: f64,
}

#[derive(Debug, Clone)]
pub struct ConstructorForecast {
    pub constructor_name: String,
    pub current_points: f64,
    pub projected_points: f64,
    pub p_title: f64,
}

#[derive(Debug, Clone)]
pub struct SeasonForecast {
    pub season: i64,
    pub races_done: usize,
    pub races_left: usize,
    pub sprints_left: usize,
    pub noise: NoiseParams,
    pub n_sims: usize,
    pub drivers: Vec<DriverForecast>,
    pub constructors: Vec<ConstructorForecast>,
}

/// Current-season standing + countback + DNF rate per driver.
/// `strengths` maps driver_id -> per-remaining-race model scores.
pub fn load_sim_drivers(
    conn: &Connection,
    season: i64,
    strengths: &HashMap<String, Vec<f32>>,
) -> Result<Vec<SimDriver>> {
    let mut stmt = conn.prepare(
        "WITH season_pts AS (
            SELECT res.driver_id,
                   SUM(res.points) AS pts,
                   SUM(CASE WHEN res.position_order = 1 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN res.position_order = 2 THEN 1 ELSE 0 END) AS p2,
                   SUM(CASE WHEN res.position_order = 3 THEN 1 ELSE 0 END) AS p3
            FROM results res JOIN races r ON r.race_id = res.race_id
            WHERE r.season = ?1 GROUP BY res.driver_id
        ),
        sprint_pts AS (
            SELECT sp.driver_id, SUM(sp.points) AS pts
            FROM sprint_results sp JOIN races r ON r.race_id = sp.race_id
            WHERE r.season = ?1 GROUP BY sp.driver_id
        ),
        dnf_drv AS (
            SELECT res.driver_id,
                   AVG(CASE WHEN res.position IS NULL THEN 1.0 ELSE 0.0 END) AS rate
            FROM results res JOIN races r ON r.race_id = res.race_id
            WHERE r.season >= ?1 - 2 GROUP BY res.driver_id
        ),
        dnf_cons AS (
            SELECT res.constructor_id,
                   AVG(CASE WHEN res.position IS NULL THEN 1.0 ELSE 0.0 END) AS rate,
                   COUNT(*) AS n
            FROM results res JOIN races r ON r.race_id = res.race_id
            WHERE r.season = ?1 GROUP BY res.constructor_id
        ),
        era AS (
            -- field attrition: current season-to-date vs trailing 2 seasons,
            -- shrunk toward 1.0 over the first ~6 rounds of the season
            SELECT
              (SELECT COUNT(DISTINCT r.round) FROM results res
               JOIN races r ON r.race_id = res.race_id WHERE r.season = ?1) AS n_rounds,
              (SELECT AVG(CASE WHEN res.position IS NULL THEN 1.0 ELSE 0.0 END)
               FROM results res JOIN races r ON r.race_id = res.race_id
               WHERE r.season = ?1) AS cur_rate,
              (SELECT AVG(CASE WHEN res.position IS NULL THEN 1.0 ELSE 0.0 END)
               FROM results res JOIN races r ON r.race_id = res.race_id
               WHERE r.season BETWEEN ?1 - 2 AND ?1 - 1) AS base_rate
        ),
        latest_team AS (
            SELECT res.driver_id, res.constructor_id,
                   ROW_NUMBER() OVER (PARTITION BY res.driver_id ORDER BY r.race_date DESC) AS rn
            FROM results res JOIN races r ON r.race_id = res.race_id
            WHERE r.season = ?1
        )
        SELECT d.driver_id, d.code, d.given_name || ' ' || d.family_name,
               lt.constructor_id, c.name,
               COALESCE(sp2.pts, 0) + COALESCE(spr.pts, 0),
               COALESCE(sp2.wins, 0), COALESCE(sp2.p2, 0), COALESCE(sp2.p3, 0),
               COALESCE(dnf_drv.rate, 0.1),
               dnf_cons.rate, COALESCE(dnf_cons.n, 0),
               era.n_rounds, era.cur_rate, era.base_rate
        FROM latest_team lt
        JOIN drivers d ON d.driver_id = lt.driver_id
        JOIN constructors c ON c.constructor_id = lt.constructor_id
        CROSS JOIN era
        LEFT JOIN season_pts sp2 ON sp2.driver_id = lt.driver_id
        LEFT JOIN sprint_pts spr ON spr.driver_id = lt.driver_id
        LEFT JOIN dnf_drv ON dnf_drv.driver_id = lt.driver_id
        LEFT JOIN dnf_cons ON dnf_cons.constructor_id = lt.constructor_id
        WHERE lt.rn = 1",
    )?;
    let mut out = Vec::new();
    let mut rows = stmt.query([season])?;
    while let Some(row) = rows.next()? {
        let driver_id: String = row.get(0)?;
        let Some(strength_vec) = strengths.get(&driver_id) else { continue };

        let drv_rate: f64 = row.get(9)?;
        let cons_rate: Option<f64> = row.get(10)?;
        let cons_n: i64 = row.get(11)?;
        let n_rounds: i64 = row.get(12)?;
        let cur_rate: Option<f64> = row.get(13)?;
        let base_rate: Option<f64> = row.get(14)?;

        // era scale: how much more attrition this season runs vs the
        // trailing baseline, shrunk toward 1.0 early in the season (k=6)
        let era_scale = match (cur_rate, base_rate) {
            (Some(cur), Some(base)) if base > 0.0 && n_rounds > 0 => {
                let n = n_rounds as f64;
                ((cur * n + base * 6.0) / (n + 6.0)) / base
            }
            _ => 1.0,
        };
        let drv_scaled = drv_rate * era_scale;
        // reliability lives in the car: blend with the constructor's
        // current-season rate once it has a usable sample (>= 4 entries)
        let dnf_rate = match cons_rate {
            Some(c) if cons_n >= 4 => 0.5 * c + 0.5 * drv_scaled,
            _ => drv_scaled,
        };

        out.push(SimDriver {
            driver_id,
            code: row.get(1)?,
            full_name: row.get(2)?,
            constructor_id: row.get(3)?,
            constructor_name: row.get(4)?,
            strengths: strength_vec.clone(),
            dnf_rate: dnf_rate.clamp(0.02, 0.40),
            current_points: row.get(5)?,
            countback: [row.get(6)?, row.get(7)?, row.get(8)?],
        });
    }
    Ok(out)
}

/// Remaining races of the season as (round, has_sprint).
pub fn remaining_races(conn: &Connection, season: i64) -> Result<Vec<(i64, bool)>> {
    let mut stmt = conn.prepare(
        "SELECT r.round, r.has_sprint FROM races r
         WHERE r.season = ?1
           AND NOT EXISTS (SELECT 1 FROM results res WHERE res.race_id = r.race_id)
         ORDER BY r.round",
    )?;
    let v = stmt
        .query_map([season], |row| Ok((row.get(0)?, row.get::<_, i64>(1)? != 0)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(v)
}

pub fn simulate(
    season: i64,
    races_done: usize,
    drivers: &[SimDriver],
    remaining: &[(i64, bool)],
    noise: NoiseParams,
) -> SeasonForecast {
    let n = drivers.len();
    let mut rng = SmallRng::seed_from_u64(0xF1F1_F1F1);
    let race_noise = Normal::new(0.0, noise.sigma_race.max(0.5)).unwrap();
    let bias_noise = Normal::new(0.0, noise.tau.max(1e-6)).unwrap();
    let drift_noise = Normal::new(0.0, noise.sigma_drift.max(1e-9)).unwrap();
    let has_drift = noise.sigma_drift > 0.0;

    let mut title_wins = vec![0u32; n];
    let mut top3 = vec![0u32; n];
    let mut points_sum = vec![0f64; n];
    let mut team_title: HashMap<&str, u32> = HashMap::new();
    let mut team_points_sum: HashMap<&str, f64> = HashMap::new();

    // scratch buffers reused across sims
    let mut pts = vec![0f64; n];
    let mut cb = vec![[0u32; 3]; n];
    let mut order: Vec<usize> = (0..n).collect();
    let mut noisy = vec![0f64; n];
    let mut bias = vec![0f64; n];
    let mut walk = vec![0f64; n];

    for _ in 0..N_SIMS {
        for i in 0..n {
            pts[i] = drivers[i].current_points;
            cb[i] = drivers[i].countback;
            // correlated rating error: one draw per driver per simulation
            bias[i] = if noise.tau > 0.0 { bias_noise.sample(&mut rng) } else { 0.0 };
            walk[i] = 0.0;
        }

        for (race_idx, &(_, has_sprint)) in remaining.iter().enumerate() {
            // in-season form evolution: random-walk step per round
            if has_drift {
                for w in walk.iter_mut() {
                    *w += drift_noise.sample(&mut rng);
                }
            }
            let base = |i: usize, d: &SimDriver| {
                d.strengths
                    .get(race_idx)
                    .copied()
                    .unwrap_or_else(|| d.strengths.last().copied().unwrap_or(11.0))
                    as f64
                    + bias[i]
                    + walk[i]
            };

            if has_sprint {
                for (i, d) in drivers.iter().enumerate() {
                    noisy[i] = base(i, d) + race_noise.sample(&mut rng);
                }
                order.sort_by(|&a, &b| noisy[a].total_cmp(&noisy[b]));
                let mut pos = 0;
                for &i in &order {
                    if rand::Rng::random_bool(&mut rng, drivers[i].dnf_rate * 0.5) {
                        continue; // sprint DNF (sprints are shorter -> halved rate)
                    }
                    if pos < SPRINT_POINTS.len() {
                        pts[i] += SPRINT_POINTS[pos];
                    }
                    pos += 1;
                }
            }

            for (i, d) in drivers.iter().enumerate() {
                noisy[i] = base(i, d) + race_noise.sample(&mut rng);
            }
            order.sort_by(|&a, &b| noisy[a].total_cmp(&noisy[b]));
            let mut pos = 0;
            for &i in &order {
                if rand::Rng::random_bool(&mut rng, drivers[i].dnf_rate) {
                    continue; // DNF: no points, no classification
                }
                if pos < RACE_POINTS.len() {
                    pts[i] += RACE_POINTS[pos];
                }
                if pos < 3 {
                    cb[i][pos] += 1;
                }
                pos += 1;
            }
        }

        // final standings with countback tiebreak
        order.sort_by(|&a, &b| {
            pts[b]
                .total_cmp(&pts[a])
                .then(cb[b][0].cmp(&cb[a][0]))
                .then(cb[b][1].cmp(&cb[a][1]))
                .then(cb[b][2].cmp(&cb[a][2]))
        });
        title_wins[order[0]] += 1;
        for &i in order.iter().take(3) {
            top3[i] += 1;
        }
        for i in 0..n {
            points_sum[i] += pts[i];
        }

        let mut team_pts: HashMap<&str, f64> = HashMap::new();
        for (i, d) in drivers.iter().enumerate() {
            *team_pts.entry(d.constructor_id.as_str()).or_default() += pts[i];
        }
        if let Some((champ, _)) =
            team_pts.iter().max_by(|a, b| a.1.total_cmp(b.1)).map(|(k, v)| (*k, *v))
        {
            *team_title.entry(champ).or_default() += 1;
        }
        for (team, p) in team_pts {
            *team_points_sum.entry(team).or_default() += p;
        }
    }

    let mut driver_fc: Vec<DriverForecast> = drivers
        .iter()
        .enumerate()
        .map(|(i, d)| DriverForecast {
            driver_id: d.driver_id.clone(),
            code: d.code.clone(),
            full_name: d.full_name.clone(),
            constructor_name: d.constructor_name.clone(),
            current_points: d.current_points,
            projected_points: points_sum[i] / N_SIMS as f64,
            p_title: title_wins[i] as f64 / N_SIMS as f64,
            p_top3: top3[i] as f64 / N_SIMS as f64,
        })
        .collect();
    driver_fc.sort_by(|a, b| b.projected_points.total_cmp(&a.projected_points));

    let mut teams: HashMap<&str, &SimDriver> = HashMap::new();
    for d in drivers {
        teams.entry(d.constructor_id.as_str()).or_insert(d);
    }
    let mut team_fc: Vec<ConstructorForecast> = teams
        .iter()
        .map(|(team_id, d)| ConstructorForecast {
            constructor_name: d.constructor_name.clone(),
            current_points: drivers
                .iter()
                .filter(|x| x.constructor_id == *team_id)
                .map(|x| x.current_points)
                .sum(),
            projected_points: team_points_sum.get(team_id).copied().unwrap_or(0.0) / N_SIMS as f64,
            p_title: team_title.get(team_id).copied().unwrap_or(0) as f64 / N_SIMS as f64,
        })
        .collect();
    team_fc.sort_by(|a, b| b.projected_points.total_cmp(&a.projected_points));

    SeasonForecast {
        season,
        races_done,
        races_left: remaining.len(),
        sprints_left: remaining.iter().filter(|(_, s)| *s).count(),
        noise,
        n_sims: N_SIMS,
        drivers: driver_fc,
        constructors: team_fc,
    }
}
