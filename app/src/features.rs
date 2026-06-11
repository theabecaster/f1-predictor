use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::Connection;
use sha2::{Digest, Sha256};

use crate::domain::{DriverPrediction, FeatureContract};

/// Load a model contract by name: "race" or "prequali".
pub fn load_contract(root: &Path, name: &str) -> Result<FeatureContract> {
    let path = root.join(format!("model/{name}.features.json"));
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("{} missing — run the ml export first", path.display()))?;
    Ok(serde_json::from_str(&raw)?)
}

/// Hard gate: the features.sql on disk must be the one the model was trained with.
pub fn verify_contract(root: &Path, contract: &FeatureContract) -> Result<String> {
    let sql = std::fs::read(root.join("shared/features.sql"))?;
    let hash = format!("{:x}", Sha256::digest(&sql));
    if hash != contract.features_sql_sha256 {
        anyhow::bail!(
            "shared/features.sql (sha {}) does not match the model contract (sha {}).\n\
             Retrain + re-export the model, or restore the matching features.sql.",
            &hash[..12],
            &contract.features_sql_sha256[..12]
        );
    }
    Ok(hash)
}

/// Run shared/features.sql for one race; map columns BY NAME per the contract.
pub fn compute(
    conn: &Connection,
    root: &Path,
    contract: &FeatureContract,
    season: i64,
    round: i64,
) -> Result<Vec<DriverPrediction>> {
    let sql = std::fs::read_to_string(root.join("shared/features.sql"))?;
    let mut stmt = conn.prepare(&sql)?;

    let col_idx = |name: &str| -> Result<usize> {
        stmt.column_index(name)
            .with_context(|| format!("features.sql output missing column '{name}'"))
    };
    let idx_driver = col_idx("driver_id")?;
    let idx_code = col_idx("code")?;
    let idx_name = col_idx("full_name")?;
    let idx_team = col_idx("constructor_name")?;
    let idx_actual = col_idx("actual_finish")?;
    let feat_idx: Vec<(usize, f32)> = contract
        .features
        .iter()
        .map(|f| Ok((col_idx(&f.name)?, f.fill_missing)))
        .collect::<Result<_>>()?;

    let mut rows = stmt.query(rusqlite::named_params! {":season": season, ":round": round})?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let features = feat_idx
            .iter()
            .map(|&(i, fill)| {
                row.get::<_, Option<f64>>(i).map(|v| v.map(|x| x as f32).unwrap_or(fill))
            })
            .collect::<std::result::Result<Vec<f32>, _>>()?;
        out.push(DriverPrediction {
            driver_id: row.get(idx_driver)?,
            code: row.get(idx_code)?,
            full_name: row.get(idx_name)?,
            constructor_name: row.get(idx_team)?,
            actual_finish: row.get(idx_actual)?,
            finish_status: None, // enriched later from results.status
            features,
            score: 0.0,
            predicted_pos: 0,
        });
    }
    Ok(out)
}
