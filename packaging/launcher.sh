#!/bin/bash
# CutStudio.app launcher: kører lokal Studio-server mens appen er åben. Cmd+Q i Dock lukker alt.
set -u

APP_RES="$(cd "$(dirname "$0")/../Resources" && pwd)"
HOME_DIR="$HOME/CutStudio"
LOG="$HOME/Library/Logs/CutStudio.log"
PORT=8780
VERSION="$(cat "$APP_RES/cutstudio/.appversion" 2>/dev/null || echo 0)"
mkdir -p "$HOME_DIR/projects" "$(dirname "$LOG")"

dialog() { osascript -e "display dialog \"$1\" buttons {\"OK\"} default button 1 with icon caution with title \"CutStudio\"" >/dev/null 2>&1 || true; }
notify() { osascript -e "display notification \"$1\" with title \"CutStudio\"" >/dev/null 2>&1 || true; }

# Allerede kørende? Åbn bare browseren.
if curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/api/health"; then
  open "http://127.0.0.1:$PORT"
  exit 0
fi

# Find Python 3.11+ eller uv
UV_BIN=""
for u in /opt/homebrew/bin/uv "$HOME/.local/bin/uv" "$(command -v uv 2>/dev/null || true)"; do
  [ -n "$u" ] && [ -x "$u" ] && { UV_BIN="$u"; break; }
done

PY=""
for c in /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
  [ -x "$c" ] && "$c" -c "import sys,venv;sys.exit(0 if sys.version_info>=(3,11) else 1)" 2>/dev/null && { PY="$c"; break; }
done

if [ -z "$PY" ] && [ -z "$UV_BIN" ]; then
  dialog "Python 3.11+ eller uv mangler. Installér Python via Homebrew (brew install python) eller uv, og start CutStudio igen."
  exit 1
fi

# Synk programkode, men rør ALDRIG brugerdata (projects, projects.json, .venv, caches)
INSTALLED="$(cat "$HOME_DIR/.appversion" 2>/dev/null || echo 0)"
NEWEST="$(printf '%s\n%s\n' "$INSTALLED" "$VERSION" | sort -V | tail -1)"
if { [ "$INSTALLED" != "$VERSION" ] && [ "$NEWEST" = "$VERSION" ]; } || [ ! -f "$HOME_DIR/server.py" ]; then
  notify "Opdaterer CutStudio…"
  rsync -a \
    --exclude 'projects/' \
    --exclude 'projects.json' \
    --exclude '.venv' \
    --exclude '.segment_cache' \
    --exclude '.audio_cache' \
    --exclude 'bin/' \
    "$APP_RES/cutstudio/" "$HOME_DIR/"
fi

# Python-miljø ved første opstart
STAMP="$HOME_DIR/.venv/.cutstudio_deps_v1"
if [ ! -f "$STAMP" ]; then
  notify "Første opstart: installerer CutStudio videomotor..."
  {
    if [ -n "$UV_BIN" ]; then
      "$UV_BIN" venv --python ">=3.11" "$HOME_DIR/.venv" && \
      "$UV_BIN" pip install --python "$HOME_DIR/.venv/bin/python" --quiet pillow numpy pydantic
    else
      "$PY" -m venv "$HOME_DIR/.venv" && \
      "$HOME_DIR/.venv/bin/python" -m pip install --quiet --upgrade pip && \
      "$HOME_DIR/.venv/bin/python" -m pip install --quiet pillow numpy pydantic
    fi
  } >>"$LOG" 2>&1
  if [ $? -eq 0 ]; then
    touch "$STAMP"
  else
    dialog "Kunne ikke installere CutStudio-miljøet (kræver internet første gang). Se log: ~/Library/Logs/CutStudio.log"
    exit 1
  fi
fi

# Valgfri lokal Swift Apple Vision-kompilering til depth/forgrundsmaske
if [ ! -x "$HOME_DIR/bin/foreground_matte" ] && [ -f "$HOME_DIR/swift/foreground_matte.swift" ] && command -v swiftc >/dev/null 2>&1; then
  mkdir -p "$HOME_DIR/bin"
  swiftc -O "$HOME_DIR/swift/foreground_matte.swift" -o "$HOME_DIR/bin/foreground_matte" >>"$LOG" 2>&1 || true
fi

cd "$HOME_DIR"
export CUTSTUDIO_ROOT="$HOME_DIR"
export CUTSTUDIO_WORKSPACE="$HOME_DIR"
"$HOME_DIR/.venv/bin/python" server.py --host 127.0.0.1 --port "$PORT" --workspace "$HOME_DIR" >>"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; exit 0' TERM INT HUP

for _ in $(seq 1 40); do
  if curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/api/health"; then
    break
  fi
  sleep 0.25
done

open "http://127.0.0.1:$PORT"
wait "$SRV"
