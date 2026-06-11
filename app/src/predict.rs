use anyhow::Result;
use ndarray::Array2;

use crate::domain::DriverPrediction;
use crate::model::Predictor;

/// Race-model rank blend toward grid (mirrors GRID_BLEND_W in ml
/// features.py / golden.py / evaluate.py): the pure model ties the grid
/// baseline on order but loses winner/podium hits; w=0.25 was the only
/// weight non-negative on both 2024 validation and the 2025-26 backtest.
const GRID_BLEND_W: f32 = 0.25;

/// Score every driver and assign predicted positions (1 = best).
///
/// `grid_idx` locates grid_position in the feature contract (Some only
/// for the race model); when present the final order blends model rank
/// with grid rank by GRID_BLEND_W. Scores stay raw model output.
pub fn rank(
    predictor: &mut Predictor,
    mut drivers: Vec<DriverPrediction>,
    grid_idx: Option<usize>,
) -> Result<Vec<DriverPrediction>> {
    if drivers.is_empty() {
        return Ok(drivers);
    }
    let n_feat = drivers[0].features.len();
    let flat: Vec<f32> = drivers.iter().flat_map(|d| d.features.iter().copied()).collect();
    let x = Array2::from_shape_vec((drivers.len(), n_feat), flat)?;
    let scores = predictor.predict(x)?;
    for (d, s) in drivers.iter_mut().zip(&scores) {
        d.score = *s;
    }
    // driver_id tiebreak keeps ordering deterministic across Python and Rust
    drivers.sort_by(|a, b| a.score.total_cmp(&b.score).then(a.driver_id.cmp(&b.driver_id)));
    if let Some(gi) = grid_idx {
        let n = drivers.len();
        // grid rank: 0/missing = pit-lane start, sorts to the back
        let grid_of = |d: &DriverPrediction| {
            let g = d.features.get(gi).copied().unwrap_or(99.0);
            if g >= 1.0 { g } else { 99.0 }
        };
        let mut by_grid: Vec<usize> = (0..n).collect();
        by_grid.sort_by(|&a, &b| {
            grid_of(&drivers[a])
                .total_cmp(&grid_of(&drivers[b]))
                .then(drivers[a].driver_id.cmp(&drivers[b].driver_id))
        });
        let mut grank = vec![0.0f32; n];
        for (r, &i) in by_grid.iter().enumerate() {
            grank[i] = (r + 1) as f32;
        }
        // model rank is the current position after the sort above
        let blend: Vec<f32> = (0..n)
            .map(|i| (1.0 - GRID_BLEND_W) * (i + 1) as f32 + GRID_BLEND_W * grank[i])
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            blend[a].total_cmp(&blend[b]).then(drivers[a].driver_id.cmp(&drivers[b].driver_id))
        });
        let mut reordered = Vec::with_capacity(n);
        for &i in &order {
            reordered.push(drivers[i].clone());
        }
        drivers = reordered;
    }
    for (i, d) in drivers.iter_mut().enumerate() {
        d.predicted_pos = i + 1;
    }
    Ok(drivers)
}

/// Spearman rank correlation between predicted order and actual finish.
/// Only defined when every driver has an actual result.
pub fn spearman(drivers: &[DriverPrediction]) -> Option<f64> {
    let pairs: Vec<(f64, f64)> = drivers
        .iter()
        .filter_map(|d| d.actual_finish.map(|a| (d.predicted_pos as f64, a as f64)))
        .collect();
    let n = pairs.len() as f64;
    if n < 5.0 {
        return None;
    }
    // ranks of actual_finish are already 1..n (position_order), predicted_pos likewise
    let d2: f64 = pairs.iter().map(|(p, a)| (p - a) * (p - a)).sum();
    Some(1.0 - 6.0 * d2 / (n * (n * n - 1.0)))
}
