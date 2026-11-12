#!/bin/bash
# Build a self-contained, double-clickable bundle for non-technical friends.
# Output: dist/F1 Predictor.zip — unzip, right-click "F1 Predictor.command",
# Open. No rust, no terminal commands, no setup.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
DIST="$ROOT/dist"
BUNDLE="$DIST/F1 Predictor"

echo "→ building release binary"
(cd app && cargo build --release)

echo "→ assembling bundle"
rm -rf "$BUNDLE" "$DIST/F1 Predictor.zip"
mkdir -p "$BUNDLE/bin" "$BUNDLE/data"
cp app/target/release/f1tui "$BUNDLE/bin/"
cp -R model shared "$BUNDLE/"

if [[ -f data/f1.db ]]; then
    # .backup folds in the WAL and gives a clean single-file snapshot
    sqlite3 data/f1.db ".backup '$BUNDLE/data/f1.db'"
else
    echo "!! data/f1.db missing — run 'make data' first" >&2
    exit 1
fi

cat > "$BUNDLE/F1 Predictor.command" <<'EOF'
#!/bin/bash
cd "$(dirname "$0")"
export F1TUI_ROOT="$PWD"
# clear the quarantine flag macOS puts on downloaded files
xattr -dr com.apple.quarantine bin shared model data 2>/dev/null
clear
exec ./bin/f1tui
EOF
chmod +x "$BUNDLE/F1 Predictor.command"

cat > "$BUNDLE/READ ME FIRST.txt" <<'EOF'
F1 PREDICTOR
============

How to start:

  1. Double-click "F1 Predictor.command".
  2. THE FIRST TIME ONLY, your Mac may say it can't be opened.
     If so: right-click (or hold Control and click) the file,
     choose "Open", then click "Open" in the dialog.
  3. A terminal window opens with the app inside. That's normal —
     it's a keyboard-driven app. Arrow keys to move, q to quit.

Race data updates itself over the internet when the app starts.

Optional: if Ollama is installed on this Mac, press "e" on a driver
to get a plain-English explanation of the prediction.
EOF

echo "→ zipping"
(cd "$DIST" && zip -qry "F1 Predictor.zip" "F1 Predictor")
echo "✓ done: $DIST/F1 Predictor.zip ($(du -h "$DIST/F1 Predictor.zip" | cut -f1 | xargs))"
echo "  send the zip; friend unzips and double-clicks 'F1 Predictor.command'"
