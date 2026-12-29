#!/usr/bin/env bash
# Sikker dev -> live sync for CutStudio med paritets-/rent-træ-check, rollback-arkiv,
# live-tests og AUTOMATISK fuld rollback (inkl. sletning af nye filer) ved fejl.
# Rører aldrig projects/, projects.json, .venv/, .thumb_cache/, bin/ eller exports/.
#
# Brug:  scripts/sync_live.sh [--dry-run] [--update-app]
# Env:   LIVE_DIR (default ~/CutStudio), SIBLING (default ~/dev/celstudio), PY (live python)
set -euo pipefail

DEV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="${LIVE_DIR:-$HOME/CutStudio}"
SIBLING="${SIBLING:-$HOME/dev/celstudio}"
DEV_PY="${DEV_PY:-$DEV/.venv/bin/python}"
LIVE_PY="${PY:-$LIVE/.venv/bin/python}"
DRY=0
UPDATE_APP=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --update-app) UPDATE_APP=1 ;;
    *) echo "Ukendt flag: $arg (brug --dry-run og/eller --update-app)"; exit 2 ;;
  esac
done
export PATH="/opt/homebrew/bin:$PATH"

step() { echo "==> $*"; }

step "[1/6] Paritet studio_fabric.py"
if [ -f "$SIBLING/engine/studio_fabric.py" ]; then
  cmp -s "$DEV/cutstudio/studio_fabric.py" "$SIBLING/engine/studio_fabric.py" \
    || { echo "FEJL: studio_fabric.py er ikke byte-identisk med $SIBLING"; exit 1; }
  echo "    PARITY_OK"
else
  echo "    (sibling ikke fundet — springer over)"
fi

step "[2/6] Rent git-træ"
if [ "$DRY" = 0 ] && [ -n "$(git -C "$DEV" status --porcelain)" ]; then
  echo "FEJL: dev-repo har uncommittede ændringer. Commit først."; exit 1
fi

step "[3/6] Dev-tests & live-afhængighedstjek"
if [ -x "$LIVE_PY" ]; then
  "$LIVE_PY" -c "
import importlib.metadata, re, sys, tomllib
from pathlib import Path

def _ver_tuple(v: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r'\d+', v)[:3]]
    return tuple(nums + [0] * (3 - len(nums)))

data = tomllib.loads(Path('$DEV/pyproject.toml').read_text(encoding='utf-8'))
deps = data.get('project', {}).get('dependencies', [])
problems = []
for raw in deps:
    m = re.match(r'^\s*([A-Za-z0-9_.-]+)(?:\s*>=\s*([0-9][0-9A-Za-z._-]*))?', raw)
    if not m:
        continue
    pkg, min_ver = m.group(1), m.group(2)
    try:
        installed = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        problems.append(f'MISSING: {raw}')
        continue
    if min_ver and _ver_tuple(installed) < _ver_tuple(min_ver):
        problems.append(f'OUTDATED: {pkg}=={installed} (< {min_ver})')
if problems:
    print('FEJL: LIVE_PY mangler afhængigheder fra pyproject.toml:', file=sys.stderr)
    for p in problems:
        print('  -', p, file=sys.stderr)
    sys.exit(1)
print('    LIVE_DEPS_OK', len(deps))
" || exit 1
else
  echo "    (LIVE_PY ikke fundet endnu: $LIVE_PY — springer afhængighedstjek over)"
fi
(cd "$DEV" && "$DEV/.venv/bin/pytest" -q)

TS="$(date +%Y%m%d_%H%M%S)"
RB="$LIVE/.rollback/pre_sync_${TS}.tar.gz"
step "[4/6] Rollback-arkiv -> $RB"
if [ "$DRY" = 0 ]; then
  mkdir -p "$LIVE/.rollback"
  tar -czf "$RB" -C "$LIVE" \
    --exclude='.venv' --exclude='.segment_cache' --exclude='.audio_cache' --exclude='.thumb_cache' \
    --exclude='.rollback' --exclude='projects' --exclude='projects.json' --exclude='exports' \
    --exclude='bin' --exclude='dist' --exclude='packaging/pkg' --exclude='__pycache__' \
    --exclude='*.pyc' --exclude='.pytest_cache' .
  ls -lh "$RB"
else
  echo "    (dry-run: springer over)"
fi

RSYNC_FLAGS=(-a --delete --exclude '__pycache__' --exclude '*.pyc')
[ "$DRY" = 1 ] && RSYNC_FLAGS+=(-n -i)

step "[5/6] Synkroniserer kode (dry-run=$DRY)"
rsync "${RSYNC_FLAGS[@]}" "$DEV/cutstudio/" "$LIVE/cutstudio/"
rsync "${RSYNC_FLAGS[@]}" "$DEV/tests/" "$LIVE/tests/"
rsync "${RSYNC_FLAGS[@]}" --exclude 'pkg' "$DEV/packaging/" "$LIVE/packaging/"
rsync "${RSYNC_FLAGS[@]}" "$DEV/scripts/" "$LIVE/scripts/"
rsync "${RSYNC_FLAGS[@]}" "$DEV/static/" "$LIVE/static/"
rsync "${RSYNC_FLAGS[@]}" "$DEV/swift/" "$LIVE/swift/"
if [ "$DRY" = 0 ]; then
  cp -f "$DEV/server.py" "$DEV/mcp_server.py" "$DEV/pyproject.toml" "$LIVE/"
  chmod +x "$LIVE/server.py" "$LIVE/mcp_server.py"
  VER="$("$DEV_PY" -c "import sys; sys.path.insert(0,'$DEV'); import cutstudio; print(cutstudio.__version__)")"
  echo "$VER" > "$LIVE/.appversion"
else
  echo "    (dry-run: filer ikke kopieret)"
  [ "$UPDATE_APP" = 1 ] && echo "    (dry-run: ville bygge og opdatere /Applications/CutStudio.app)"
  echo "DRY_RUN_OK"; exit 0
fi

step "[6/6] Live-verifikation (auto-rollback ved fejl)"
rollback() {
  echo "!! Fejl — ruller fuldt tilbage fra $RB (inkl. sletning af nye kodefiler)"
  local tmp_rb
  tmp_rb="$(mktemp -d)"
  tar -xzf "$RB" -C "$tmp_rb"
  for sub in cutstudio tests scripts static swift; do
    if [ -d "$tmp_rb/$sub" ]; then
      rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "$tmp_rb/$sub/" "$LIVE/$sub/"
    fi
  done
  if [ -d "$tmp_rb/packaging" ]; then
    rsync -a --delete --exclude 'pkg' --exclude '__pycache__' --exclude '*.pyc' "$tmp_rb/packaging/" "$LIVE/packaging/"
  fi
  for f in server.py mcp_server.py pyproject.toml .appversion; do
    [ -f "$tmp_rb/$f" ] && cp -f "$tmp_rb/$f" "$LIVE/$f"
  done
  rm -rf "$tmp_rb"
  echo "ROLLED_BACK"; exit 1
}
(cd "$LIVE" && PYTHONPATH="$LIVE" "$LIVE_PY" -m pytest -q "$LIVE/tests") || rollback
EXPECT="$(cat "$LIVE/.appversion")"
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n' \
  | "$LIVE_PY" "$LIVE/mcp_server.py" \
  | "$LIVE_PY" -c "
import json,sys
r={x['id']:x for x in map(json.loads,filter(None,sys.stdin.read().splitlines()))}
v=r[1]['result']['serverInfo']['version']; n=len(r[2]['result']['tools'])
print('MCP',v,n,'tools'); assert v=='$EXPECT', (v,'$EXPECT')
" || rollback

if [ "$UPDATE_APP" = 1 ]; then
  step "[app] Bygger og opdaterer /Applications/CutStudio.app ($EXPECT)"
  "$DEV/packaging/build.sh" "$EXPECT"
  rsync -a --delete "$DEV/packaging/pkg/CutStudio/CutStudio.app/" "/Applications/CutStudio.app/"
  codesign --force --deep --sign - "/Applications/CutStudio.app"
  codesign --verify --deep --strict "/Applications/CutStudio.app"
  echo "    APP_UPDATED_OK"
else
  echo "    (Tip: kør med --update-app for også at opdatere /Applications/CutStudio.app)"
fi
echo "SYNC_LIVE_OK ($EXPECT)"
