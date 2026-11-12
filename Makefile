# f1-predictor — one-command setup
#
#   make setup    install toolchain deps (rust via rustup, uv, libomp)
#   make data     download historical F1 data (2014-present, ~5 min)
#   make run      build + launch the TUI (uses the committed model)
#   make train    retrain the models from scratch (optional)
#   make test     golden-race parity test
#   make ollama   pull the local LLM used for explanations (optional)
#   make dist     build a shareable zip for non-technical friends (macOS)

SHELL := /bin/bash
ML := cd ml && uv run python -m

.PHONY: setup data run train test ollama dist clean

setup:
	@command -v cargo >/dev/null || { echo "installing rust..."; curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y; }
	@command -v uv >/dev/null || { echo "installing uv..."; curl -LsSf https://astral.sh/uv/install.sh | sh; }
	@if [[ "$$(uname)" == "Darwin" ]]; then \
		command -v brew >/dev/null && brew list libomp >/dev/null 2>&1 || brew install libomp; \
	fi
	cd ml && uv sync
	@echo "✓ setup complete — next: make data && make run"

data:
	$(ML) f1ml.download

run:
	cd app && cargo run --release

train:
	$(ML) f1ml.build_features
	$(ML) f1ml.train
	$(ML) f1ml.evaluate
	$(ML) f1ml.export_onnx
	@echo "→ regenerate the golden test: cd ml && uv run python -m f1ml.golden 2025 10"

test:
	cd app && cargo test --release

ollama:
	@command -v ollama >/dev/null || { echo "install Ollama first: https://ollama.com/download"; exit 1; }
	ollama pull qwen3.5:27b-mlx || ollama pull gemma4 || ollama pull llama3.2:3b
	@echo "✓ LLM ready — explanations will work in the TUI (press e on a driver)"

dist:
	bash scripts/package.sh

clean:
	rm -rf app/target ml/.venv ml/artifacts data/f1.db dist
