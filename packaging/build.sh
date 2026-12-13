#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VER="${1:-$(date +%Y.%m.%d-%H%M)}"

OUT_APP="$HERE/pkg/CutStudio.app"
CONTENTS="$OUT_APP/Contents"
RES="$CONTENTS/Resources"
APP_CODE="$RES/cutstudio"

rm -rf "$HERE/pkg"
mkdir -p "$CONTENTS/MacOS" "$APP_CODE"

"$ROOT/.venv/bin/python" "$HERE/icon.py"
cp "$HERE/Info.plist" "$CONTENTS/Info.plist"
cp "$HERE/CutStudio.icns" "$RES/CutStudio.icns"

cat > "$CONTENTS/MacOS/CutStudio" <<'LAUNCHER'
#!/bin/bash
set -euo pipefail
RES_DIR="$(cd "$(dirname "$0")/../Resources/cutstudio" && pwd)"
export CUTSTUDIO_WORKSPACE="${CUTSTUDIO_WORKSPACE:-$HOME/CutStudio}"
mkdir -p "$CUTSTUDIO_WORKSPACE/projects"
cd "$RES_DIR"
exec "$RES_DIR/start-mac.command"
LAUNCHER
chmod +x "$CONTENTS/MacOS/CutStudio"

rsync -a --delete \
  --exclude .git \
  --exclude __pycache__ \
  --exclude .venv \
  --exclude .pytest_cache \
  --exclude .segment_cache \
  --exclude .audio_cache \
  --exclude projects \
  --exclude exports \
  --exclude packaging/pkg \
  "$ROOT/" "$APP_CODE/"

echo "$VER" > "$APP_CODE/.appversion"
sed -i "" "s#<key>CFBundleVersion</key><string>[^<]*#<key>CFBundleVersion</key><string>$VER#" "$CONTENTS/Info.plist"

echo "✓ Bygget CutStudio.app ($VER) i $OUT_APP"
