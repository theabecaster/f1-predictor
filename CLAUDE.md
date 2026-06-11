# f1-predictor

F1 race/championship predictor. Python (`ml/`) trains XGBoost → ONNX;
Rust (`app/`, crate `f1tui`) runs inference in a ratatui TUI. They share
only files: `shared/*.sql` + `model/*` artifacts, hash-verified at startup.

**Read `docs/ARCHITECTURE.md` before structural changes.** It covers the
ml↔app contract, module map, threading model, and "where to add things".

## Commands

```sh
make setup / data / run / train / test    # see Makefile
cd app && cargo test --lib                # db-free unit tests (what CI runs)
cd app && cargo test --release            # full suite, needs data/f1.db (make data)
cd app && cargo clippy --all-targets -- -D warnings && cargo fmt --check
cd app && cargo run -- predict 2025 10    # headless CLI, no TUI
```

## Invariants — do not break

- Editing `shared/features.sql` REQUIRES `make train` (re-export) and
  regenerating `GOLDEN_ORDER` in `app/tests/golden_race.rs` via
  `cd ml && uv run python -m f1ml.golden 2025 10`. The app refuses to start
  on a features.sql/contract hash mismatch — that's intentional.
- `shared/schema.sql` must stay idempotent; migrations are additive only
  (both Python download and Rust db.rs execute it on open).
- `app/src/model.rs` is the only Rust file allowed to touch `ort` APIs.
- TUI is Elm-shaped: one `Message` channel, `App::update` is the only state
  mutator, `ui/` renders `&App` immutably. No locks or shared mutable state.
- `llm.rs` (Ollama explanations) is decorative — predictions must never
  depend on it, and its failure must never crash anything.
- Feature lists in `ml/src/f1ml/features.py` were chosen by ablation; don't
  add/remove features without re-running `f1ml.ablate` on validation.
- Model selection: quali known → `race` model; otherwise `prequali`.
  Never feed the race model a placeholder grid.

## Style

- Rust: rustfmt per `app/rustfmt.toml` (compact, 100 cols); clippy clean.
- Module docs (`//!`) explain methodology and WHY, not just what — keep
  that standard when adding modules.
