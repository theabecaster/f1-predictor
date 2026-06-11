# f1ml — training pipeline

Python side of the predictor. Downloads history from the Jolpica API,
builds features via `shared/features.sql`, trains the two XGBoost models
(race + prequali), calibrates the Monte Carlo noise parameters, and exports
ONNX models + feature contracts that the Rust app consumes.

## Modules

| module | role |
|---|---|
| `download` | backfill 2014-present into `data/f1.db` (resumable, throttled) |
| `build_features` | run `shared/features.sql` per race → `artifacts/features.parquet` |
| `features` | feature contracts: column lists per model, SQL hash |
| `train` | train both XGBoost models (train 2014-23, val 2024) |
| `evaluate` | test-set metrics (2025+) + noise calibration → `model/metrics.json` |
| `export_onnx` | ONNX export + contract JSON → `model/` |
| `golden` | print a golden race ordering for the Rust parity test |
| `ablate` | greedy forward feature selection on validation |
| `db` | sqlite helpers + shared paths |

## Retrain workflow

```sh
make train          # from repo root: build_features → train → evaluate → export_onnx
cd ml && uv run python -m f1ml.golden 2025 10   # then update GOLDEN_ORDER in app/tests/golden_race.rs
```

The exported contract embeds a SHA-256 of `shared/features.sql`; the Rust
app refuses to run if the SQL on disk doesn't match the model it loaded.
See `docs/ARCHITECTURE.md` at the repo root for the full contract story.
