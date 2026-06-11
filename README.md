# f1-predictor

A retro terminal app that predicts Formula 1 race finishing order and championship
outcomes, with all ML running on your machine. Rust + ratatui TUI, XGBoost → ONNX
models, optional local-LLM explanations via Ollama.

```
▐▛ F1 PREDICTOR ▜▌  1·RACES  2·PREDICTION  3·SEASON  4·MODEL   «2026»
╔ R09 BRITISH GRAND PRIX ── PREDICTED ORDER ═══════════════════════════╗
║ PRED  NO   DRIVER                 TEAM        GRID  SCORE  ACT   Δ   ║
║ P1    NOR  Lando Norris           McLaren      1    3.12   P1    ●   ║
║ P2    VER  Max Verstappen         Red Bull     3    4.81   P2    ●   ║
...
```

## Quick start

```sh
git clone https://github.com/<you>/f1-predictor && cd f1-predictor
make setup     # installs rust + uv + libomp if missing, syncs python deps
make data      # downloads 2014-present history from the Jolpica API (~5 min)
make run       # launches the TUI (trained models ship with the repo)
```

Optional — natural-language explanations (press `e` on any driver):

```sh
# install Ollama from https://ollama.com/download, then:
make ollama    # pulls a local model (qwen3.5:27b-mlx / gemma4 / llama3.2)
```

No API keys, no accounts. Data comes from the free [Jolpica F1 API](https://github.com/jolpica/jolpica-f1)
(the Ergast successor); inference is local ONNX; the LLM is local Ollama and
purely decorative — predictions never depend on it.

## What it does

- **Race predictions** — full finishing-order forecast for any race, past or
  upcoming. Past races show predicted-vs-actual with per-race Spearman ρ.
- **Two models, honestly separated:**
  - *race model* — used once Saturday qualifying exists (grid position +
    quali-pace gap are the strongest predictors in the literature)
  - *pre-quali model* — used before qualifying; trained WITHOUT grid/quali
    features, so early-week forecasts are real form-based predictions, not
    a model fed placeholder grids
- **Championship forecasts** (`3` key) — Monte Carlo simulation of the rest of
  the season (10,000 runs): WDC and WCC title probabilities, top-3 odds, and
  projected final points. The pre-quali model is re-run for **every remaining
  round**, so circuit history varies driver strength track by track. Noise is
  hierarchical, calibrated from held-out residuals: a per-driver rating error
  τ drawn once per simulation (correlated across the season — this is what
  keeps title odds honest instead of inflating leaders to ~100%), an
  independent per-race σ, and a per-round form random-walk term (mechanism in
  place; current calibration finds ≈0 residual drift because rolling-form
  features already absorb car development). DNFs injected from each driver's
  2-season retirement rate; 2026 points rules (sprint weekends included,
  countback tiebreaks).
- **Driver detail** — the exact feature vector behind any prediction.
- **LLM analyst** (`e` key) — a local model explains a prediction using only
  the feature values it was given; it is instructed not to invent facts.

## Methodology

Features are engineered in a single SQL file ([shared/features.sql](shared/features.sql))
executed by *both* the Python training pipeline and the Rust app against the
same SQLite database — training/inference feature drift is structurally
impossible. The app verifies a SHA-256 contract hash at startup and refuses
to run with a stale model.

Feature set (research-backed; see sources in the file header):
grid position, qualifying-lap % gap to session best, rolling driver form
(last 3 / last 5), constructor rolling form (last 3 events), constructor
season share, driver's 4-year history at the circuit, DNF rate (last 10),
teammate qualifying delta, championship position.

Training: XGBoost regression on finishing position with rank-weighted samples
(podium 3×, points 1.5×) to counter regression-to-the-mean on winners, and
monotonic constraints on grid/quali-gap features. Time-based splits: train
2014–2023, validate 2024 (model selection), test 2025+ (reported metrics).
Exported to ONNX with a parity gate (ONNX vs XGBoost must agree to 1e-4 and
produce identical orderings); inference in Rust via `ort`.

Current held-out test metrics live in [model/metrics.json](model/metrics.json)
and on the TUI's model screen, always next to the honest baseline
(predict-the-grid-order), which any model must beat to earn its keep.

## Repo layout

```
shared/   schema.sql + features.sql — single source of truth for data + features
model/    *.onnx + *.features.json + metrics.json (committed; retrain optional)
data/     f1.db SQLite cache (gitignored; built by `make data`)
ml/       Python training pipeline (uv, Python 3.12)
app/      Rust TUI, crate `f1tui`
```

## Commands

| command | what |
|---|---|
| `make run` | launch the TUI |
| `make data` | download / refresh historical data |
| `make train` | full retrain (features → train → evaluate → ONNX export) |
| `make test` | golden-race parity test (Rust must match Python exactly) |
| `cargo run --release -- predict 2025 10` | one-off CLI prediction |
| `cargo run --release -- season` | championship forecast in the terminal |

## Keys

`↑↓/jk` navigate · `ENTER` predict / driver detail · `e` LLM explanation ·
`3` season forecast · `4` model info · `r` resync · `ESC` back · `q` quit

## Requirements

macOS or Linux, ~2 GB disk (Rust toolchain + deps), terminal with truecolor.
Windows: untested, but nothing is platform-specific beyond the setup script.

## License

MIT
