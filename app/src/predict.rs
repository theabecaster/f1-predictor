use anyhow::Result;
use ndarray::Array2;

use crate::domain::DriverPrediction;
use crate::model::Predictor;

/// Score every driver and assign predicted positions (1 = best).
pub fn rank(predictor: &mut Predictor, mut drivers: Vec<DriverPrediction>) -> Result<Vec<DriverPrediction>> {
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
