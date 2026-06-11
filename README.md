# f1-predictor

Personal F1 race-finish-order predictor. Rust TUI (ratatui) + on-device ML.

- **Data:** [Jolpica F1 API](https://api.jolpi.ca/ergast/f1/) (Ergast successor), 2014–present, cached in `data/f1.db` (SQLite).
- **Model:** XGBoost regressor on finish position, trained in Python (`ml/`), exported to ONNX, inference in Rust via `ort`.
- **Feature consistency:** `shared/features.sql` is executed by *both* Python (training) and Rust (inference) against the same SQLite database. `model/features.json` carries a SHA-256 of that file; the app refuses to run a stale model.
- **Explanations:** optional local LLM via Ollama. Endpoint chain: `F1TUI_LLM_URL` → `http://<lan-host>:11434` (LAN GPU host, `qwen3.5:9b-q8_0`) → `http://localhost:11434` → offline. Predictions never depend on the LLM.

## Layout

```
shared/   schema.sql + features.sql (single source of truth)
model/    model.onnx, features.json, metrics.json (committed artifacts)
data/     f1.db SQLite cache (gitignored)
ml/       Python training pipeline (uv, Python 3.12)
app/      Rust TUI crate "f1tui"
```

## Usage

```sh
# 1. backfill data (one-time, ~15 min, rate-limit friendly)
cd ml && uv run python -m f1ml.download

# 2. train + export
uv run python -m f1ml.build_features
uv run python -m f1ml.train
uv run python -m f1ml.evaluate
uv run python -m f1ml.export_onnx

# 3. run the TUI
cd ../app && cargo run --release

# CLI sanity check for a single race
cargo run --release -- predict 2025 10
```

## Remote LLM (LAN host)

One-time on the Linux box: expose Ollama to LAN.

```sh
sudo systemctl edit ollama   # add: [Service] Environment="OLLAMA_HOST=0.0.0.0"
sudo systemctl restart ollama
```

Weather features deferred to v2 (OpenF1 only covers 2023+).
