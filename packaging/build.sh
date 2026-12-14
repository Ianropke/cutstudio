#!/bin/bash
# Bygger CutStudio.app, CutStudio-Installer.zip og cutstudio-update.zip i dist/
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VER="${1:-$(date +%Y.%m.%d-%H%M)}"

PKG_DIR="$HERE/pkg/CutStudio"
OUT_APP="$PKG_DIR/CutStudio.app"
CONTENTS="$OUT_APP/Contents"
RES="$CONTENTS/Resources"
APP_CODE="$RES/cutstudio"
DIST_DIR="$ROOT/dist"

rm -rf "$HERE/pkg"
mkdir -p "$CONTENTS/MacOS" "$APP_CODE" "$DIST_DIR"

"$ROOT/.venv/bin/python" "$HERE/icon.py"
cp "$HERE/Info.plist" "$CONTENTS/Info.plist"
cp "$HERE/CutStudio.icns" "$RES/CutStudio.icns"
cp "$HERE/launcher.sh" "$CONTENTS/MacOS/CutStudio"
chmod +x "$CONTENTS/MacOS/CutStudio"

rsync -a --delete \
  --exclude .git \
  --exclude __pycache__ \
  --exclude .venv \
  --exclude .pytest_cache \
  --exclude .segment_cache \
  --exclude .audio_cache \
  --exclude .thumb_cache \
  --exclude .rollback \
  --exclude .scouting \
  --exclude .DS_Store \
  --exclude bin \
  --exclude dist \
  --exclude projects \
  --exclude projects.json \
  --exclude exports \
  --exclude packaging/pkg \
  "$ROOT/" "$APP_CODE/"

echo "$VER" > "$APP_CODE/.appversion"
sed -i "" "s#<key>CFBundleVersion</key><string>[^<]*#<key>CFBundleVersion</key><string>$VER#" "$CONTENTS/Info.plist"

chmod +x "$APP_CODE/server.py" "$APP_CODE/mcp_server.py" "$APP_CODE/start-mac.command"
cp "$HERE/Installér CutStudio.command" "$PKG_DIR/Installér CutStudio.command"
chmod +x "$PKG_DIR/Installér CutStudio.command"
cp "$HERE/LÆS MIG.txt" "$PKG_DIR/LÆS MIG.txt"

codesign --force --deep -s - "$OUT_APP" >/dev/null 2>&1 || true

# 1. Fuld Mac-installer zip (samme format som CelStudio-Installer.zip)
"$ROOT/.venv/bin/python" - <<PY
import os, zipfile

pkg_root = os.path.join("$HERE", "pkg")
out_zip = os.path.join("$DIST_DIR", "CutStudio-Installer.zip")
tmp_zip = out_zip + ".tmp"
with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for d, ds, fs in os.walk(pkg_root):
        ds[:] = [x for x in ds if x != "__pycache__"]
        for f in fs:
            if f.endswith(".pyc") or f == ".DS_Store":
                continue
            p = os.path.join(d, f)
            arc = os.path.relpath(p, pkg_root)
            zi = zipfile.ZipInfo.from_file(p, arc)
            zi.flag_bits |= 0x800
            zi.compress_type = zipfile.ZIP_DEFLATED
            is_exec = f.endswith(".command") or f in ("CutStudio", "server.py", "mcp_server.py") or os.access(p, os.X_OK)
            zi.external_attr = ((0o100755 if is_exec else 0o100644) << 16)
            with open(p, "rb") as fh:
                z.writestr(zi, fh.read())
os.replace(tmp_zip, out_zip)
print("✓ Pakket:", out_zip)
PY

# 2. Ren kode-opdateringspakke (rører aldrig projects/ eller .venv)
"$ROOT/.venv/bin/python" - <<PY
import os, zipfile

src_root = "$APP_CODE"
out_zip = os.path.join("$DIST_DIR", "cutstudio-update.zip")
tmp_zip = out_zip + ".tmp"
with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for d, ds, fs in os.walk(src_root):
        ds[:] = [x for x in ds if x != "__pycache__"]
        for f in fs:
            if f.endswith(".pyc"):
                continue
            p = os.path.join(d, f)
            arc = os.path.relpath(p, src_root)
            zi = zipfile.ZipInfo.from_file(p, arc)
            zi.flag_bits |= 0x800
            zi.compress_type = zipfile.ZIP_DEFLATED
            is_exec = f.endswith(".command") or f in ("server.py", "mcp_server.py")
            zi.external_attr = ((0o100755 if is_exec else 0o100644) << 16)
            with open(p, "rb") as fh:
                z.writestr(zi, fh.read())
os.replace(tmp_zip, out_zip)
print("✓ Opdateringspakke:", out_zip)
PY

echo "✓ Bygget CutStudio ($VER) -> $OUT_APP + $DIST_DIR/CutStudio-Installer.zip"
