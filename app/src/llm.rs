//! Ollama client with an endpoint fallback chain:
//!   `$F1TUI_LLM_URL` -> localhost -> unavailable.
//! Explanations are decoration; predictions never depend on this module.

use anyhow::{Context, Result, anyhow};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tokio::time::Duration;

use crate::app::Message;
use crate::domain::{DriverPrediction, FeatureContract, Race};

const ENDPOINTS: &[&str] = &["http://localhost:11434"];
/// Preference order when picking from the server's installed models.
const PREFERRED: &[&str] = &["qwen3.5:27b-mlx", "qwen3.5", "gemma4", "llama3.2"];

pub struct Endpoint {
    pub url: String,
    pub model: String,
}

/// Find the first reachable Ollama server and pick a model on it.
pub async fn discover() -> Result<Endpoint> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(700))
        .timeout(Duration::from_secs(3))
        .build()?;
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(url) = std::env::var("F1TUI_LLM_URL") {
        candidates.push(url);
    }
    candidates.extend(ENDPOINTS.iter().map(|s| s.to_string()));

    for url in candidates {
        let Ok(resp) = client.get(format!("{url}/api/tags")).send().await else { continue };
        let Ok(tags): std::result::Result<Value, _> = resp.json().await else { continue };
        let installed: Vec<String> = tags["models"]
            .as_array()
            .map(|ms| ms.iter().filter_map(|m| m["name"].as_str().map(String::from)).collect())
            .unwrap_or_default();
        if installed.is_empty() {
            continue;
        }
        let model = std::env::var("F1TUI_OLLAMA_MODEL")
            .ok()
            .or_else(|| {
                PREFERRED
                    .iter()
                    .find(|p| installed.iter().any(|i| i.starts_with(**p)))
                    .map(|p| p.to_string())
            })
            .unwrap_or_else(|| installed[0].clone());
        return Ok(Endpoint { url, model });
    }
    Err(anyhow!("no local Ollama reachable — start it with `ollama serve`"))
}

fn build_prompt(
    race: &Race,
    driver: &DriverPrediction,
    field: &[DriverPrediction],
    contract: &FeatureContract,
) -> String {
    let mut inputs = String::new();
    for (spec, val) in contract.features.iter().zip(&driver.features) {
        inputs.push_str(&format!("{}: {:.2} | ", spec.name, val));
    }
    let grid_idx = contract.features.iter().position(|f| f.name == "grid_position");
    let context: Vec<String> = field
        .iter()
        .take(3)
        .map(|d| match grid_idx.and_then(|i| d.features.get(i)) {
            Some(g) => format!("predicted P{} {} (grid {:.0})", d.predicted_pos, d.full_name, g),
            None => format!("predicted P{} {}", d.predicted_pos, d.full_name),
        })
        .collect();
    let mode = if grid_idx.is_some() {
        "post-qualifying"
    } else {
        "PRE-qualifying (grid not yet known; prediction is from form/strength only)"
    };
    format!(
        "Race: {} {} (round {}). This is a {} forecast. Model predicts {} to finish P{} \
         (raw score {:.2}, lower = better).\n\
         Model inputs for this driver: {}\n\
         Field context: {}.\n\
         Why is {} predicted P{}? Answer in 3-4 sentences.",
        race.season,
        race.race_name,
        race.round,
        mode,
        driver.full_name,
        driver.predicted_pos,
        driver.score,
        inputs,
        context.join("; "),
        driver.full_name,
        driver.predicted_pos,
    )
}

/// Stream an explanation; sends LlmChunk/LlmDone/LlmUnavailable messages.
pub async fn explain(
    tx: UnboundedSender<Message>,
    race: Race,
    driver: DriverPrediction,
    field: Vec<DriverPrediction>,
    contract: FeatureContract,
) {
    let result = explain_inner(&tx, &race, &driver, &field, &contract).await;
    match result {
        Ok(()) => {
            let _ = tx.send(Message::LlmDone);
        }
        Err(e) => {
            let _ = tx.send(Message::LlmUnavailable(e.to_string()));
        }
    }
}

async fn explain_inner(
    tx: &UnboundedSender<Message>,
    race: &Race,
    driver: &DriverPrediction,
    field: &[DriverPrediction],
    contract: &FeatureContract,
) -> Result<()> {
    let ep = discover().await?;
    let _ = tx.send(Message::SyncStatus(format!("analyst: {} @ {}", ep.model, ep.url)));

    let client = reqwest::Client::new();
    let body = json!({
        "model": ep.model,
        "stream": true,
        "think": false,
        "messages": [
            {"role": "system",
             "content": "You are an F1 timing-screen analyst. Explain a model's race prediction in 3-4 short sentences using ONLY the numeric data provided. The model is a gradient-boosted tree over the listed inputs. Do not invent results, incidents, injuries, or news. Plain text only."},
            {"role": "user", "content": build_prompt(race, driver, field, contract)}
        ]
    });

    let resp = client
        .post(format!("{}/api/chat", ep.url))
        .json(&body)
        .timeout(Duration::from_secs(120))
        .send()
        .await?
        .error_for_status()
        .context("ollama /api/chat")?;

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    while let Some(chunk) = stream.next().await {
        buf.push_str(&String::from_utf8_lossy(&chunk?));
        // NDJSON: parse complete lines, keep the remainder
        while let Some(pos) = buf.find('\n') {
            let line: String = buf.drain(..=pos).collect();
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(line).unwrap_or(Value::Null);
            if let Some(text) = v["message"]["content"].as_str()
                && !text.is_empty()
            {
                let _ = tx.send(Message::LlmChunk(text.to_string()));
            }
            if v["done"].as_bool() == Some(true) {
                return Ok(());
            }
        }
    }
    Ok(())
}
