# Architecture

Two programs, one contract. Python trains; Rust predicts. They never import
each other — they agree only on files, and the agreement is enforced by a
hash.

```
              shared/schema.sql + shared/features.sql
                  (both sides execute the same SQL)
                      │                    │
        ┌─────────────┴────────┐  ┌────────┴─────────────────┐
        │ ml/ (Python, uv)     │  │ app/ (Rust, crate f1tui) │
        │ download → data/f1.db│  │ sync → data/f1.db        │
        │ build_features       │  │ features → model →       │
        │ train → evaluate     │  │ predict → championship   │
        │ export_onnx          │  │ → forecast → TUI / CLI   │
        └──────────┬───────────┘  └────────────▲─────────────┘
                   │ writes                    │ reads (hash-verified)
                   ▼                           │
        model/{race,prequali}.onnx             │
        model/{race,prequali}.features.json ───┘
        model/metrics.json
```

## The contract (the part you must not break casually)

- `shared/schema.sql` — sqlite schema. Both `ml/.../download.py` and
  `app/src/db.rs` execute it; it must stay idempotent (CREATE IF NOT EXISTS,
  additive migrations only).
- `shared/features.sql` — single SQL file that computes every feature for one
  race (`:season`, `:round` params). Used at train time (build_features) and
  at inference time (app/src/features.rs), so train/serve skew is impossible
  by construction.
- `model/<name>.features.json` — exported per model ("race", "prequali"):
  ordered feature list, fill-missing defaults, ONNX input name, and a
  **SHA-256 of features.sql**. `app` verifies this hash at startup and
  refuses to run on mismatch.
- `model/metrics.json` — test metrics plus the calibrated Monte Carlo noise
  (`prequali.noise.{sigma_race,tau,sigma_drift}`) read by
  `app/src/forecast.rs`.

So: **any edit to `shared/features.sql` requires a retrain**
(`make train`), which re-exports the models, contracts, and metrics. Then
regenerate the golden ordering and update `GOLDEN_ORDER` in
`app/tests/golden_race.rs`:

```sh
cd ml && uv run python -m f1ml.golden 2025 10
```

The golden test pins Rust inference (rusqlite + ort) to the exact ordering
Python produced at export time — it is what catches silent drift between the
two pipelines.

## Two models, honestly separated

- `race` — full feature set including grid position / quali gap. Used once
  Saturday qualifying exists.
- `prequali` — trained WITHOUT quali features. Used before qualifying and
  for every remaining round in the season simulation. Feature lists live in
  `ml/src/f1ml/features.py`; chosen by ablation (`f1ml.ablate`), so don't
  add features there by hand without re-running selection.

## Rust app layout (`app/src/`)

| module | role |
|---|---|
| `db` | sqlite open/migrate + read queries |
| `sync` | incremental Jolpica sync for the current season (~10 req/run) |
| `live` | live-timing feed tail (livetiming.formula1.com), defensive parsing |
| `features` | runs shared/features.sql per the contract, maps columns by name |
| `model` | ONNX via `ort` — the ONLY module touching `ort` APIs |
| `predict` | scores → ranked order; race model blends rank toward grid (w=0.25) |
| `championship` | Monte Carlo season sim (hierarchical noise, DNF injection) |
| `forecast` | assembles a full season forecast (strengths + noise + sim) |
| `domain` | plain shared structs (Race, DriverPrediction, FeatureContract) |
| `llm` | optional Ollama explanations; decorative, never load-bearing |
| `app/` | Elm-style TUI state: `mod.rs` state, `update.rs` messages, `input.rs` keys |
| `ui/` | ratatui rendering, one file per screen, read-only over `App` |
| `cli` | headless `predict` / `season` subcommands |
| `event` | terminal input thread |

Threading model: single state loop in `main.rs`; everything async (sync,
live feed, LLM, forecast) runs in tokio tasks and reports back via one
`mpsc` channel of `Message`s. UI renders `&App` immutably. Keep it that
way — no locks, no shared mutable state.

## Where to add things

- **New feature for the model** → `shared/features.sql` (one column), add to
  the column lists in `ml/src/f1ml/features.py`, `make train`, regenerate
  golden. Rust needs no changes — contracts are data.
- **New TUI screen** → variant in `Screen` (`app/mod.rs`), keymap arm in
  `app/input.rs`, render file in `ui/` + dispatch in `ui/mod.rs`.
- **New background data source** → new module producing a `Message` variant,
  spawned from `main.rs`, handled in `app/update.rs`. Follow `live.rs` as
  the template (defensive parsing, failure = feature absent, never crash).
- **New CLI subcommand** → `cli.rs` + the match in `main.rs`.

## Testing

- `cargo test --lib` — pure unit tests (live-feed parsing etc.), no DB
  needed; runs in CI.
- `cargo test --release` (`make test`) — integration tests need `data/f1.db`
  (run `make data` first): golden-race parity, tab-state, live-quali rerank.
- CI (`.github/workflows/ci.yml`): fmt, clippy `-D warnings`, build, lib
  tests. Formatting is pinned by `app/rustfmt.toml`.
