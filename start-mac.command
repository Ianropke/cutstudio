#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR=".venv"
STAMP="$VENV_DIR/.cutstudio_deps_v1"

echo "=================================================="
echo "  CutStudio — Agent-Først Lokalt Videoværksted"
echo "=================================================="

if ! command -v python3 >/dev/null 2>&1; then
  echo "❌ python3 blev ikke fundet. Installér Python 3 (fx: brew install python)."
  read -r -p "Tryk Enter for at lukke..."
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg" ]; then
  echo "⚠️  FFmpeg blev ikke fundet. Installér fx: brew install ffmpeg-full"
fi

if [ ! -d "$VENV_DIR" ]; then
  echo "→ Opretter lokalt Python-miljø ($VENV_DIR)..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

if [ ! -f "$STAMP" ]; then
  echo "→ Installerer kernemotor (pillow + numpy + pydantic)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" --quiet pillow numpy pydantic
  else
    "$VENV_DIR/bin/python" -m pip install --upgrade --quiet pip
    "$VENV_DIR/bin/python" -m pip install --quiet pillow numpy pydantic
  fi
  touch "$STAMP"
  echo "✓ Miljø klar!"
fi

echo "→ Starter CutStudio på http://127.0.0.1:8780 ..."
(sleep 1.2 && open "http://127.0.0.1:8780") &
exec "$VENV_DIR/bin/python" server.py
