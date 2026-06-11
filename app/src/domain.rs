use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct Race {
    pub race_id: String,
    pub season: i64,
    pub round: i64,
    pub race_name: String,
    pub circuit_id: String,
    pub race_date: String,
    pub has_results: bool,
    pub has_qualifying: bool,
    pub has_sprint: bool,
}

/// One row of the current WDC standings, computed from race + sprint results.
#[derive(Debug, Clone)]
pub struct DriverStanding {
    pub driver_id: String,
    pub code: Option<String>,
    pub full_name: String,
    pub constructor_name: String,
    pub points: f64,
    pub wins: i64,
    pub podiums: i64,
}

/// One driver's row out of shared/features.sql, plus the model score.
#[derive(Debug, Clone)]
pub struct DriverPrediction {
    pub driver_id: String,
    pub code: Option<String>,
    pub full_name: String,
    pub constructor_name: Option<String>,
    pub actual_finish: Option<i64>,
    /// non-finish marker when known: "DNF", "DNS" or "DSQ"
    pub finish_status: Option<String>,
    /// Feature values in contract order (already fill_missing-applied).
    pub features: Vec<f32>,
    pub score: f32,
    pub predicted_pos: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FeatureSpec {
    pub name: String,
    pub fill_missing: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FeatureContract {
    pub model_version: String,
    #[serde(default)]
    pub model_name: String,
    pub input_name: String,
    pub features: Vec<FeatureSpec>,
    pub features_sql_sha256: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Metrics {
    #[serde(default)]
    pub trained: String,
    #[serde(default)]
    pub model: serde_json::Value,
    #[serde(default)]
    pub grid_baseline: serde_json::Value,
}
