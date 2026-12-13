#!/bin/bash
# Dobbeltklik: lægger CutStudio i Programmer, fjerner Apples karantæne og starter første gang.
set -u
cd "$(dirname "$0")"

echo "=================================================="
echo "  CutStudio — installation til Mac"
echo "=================================================="

DEST="/Applications/CutStudio.app"
if [ ! -d "CutStudio.app" ]; then
  echo "❌ Kan ikke finde CutStudio.app ved siden af dette script."
  read -r -p "Tryk Enter for at lukke..."
  exit 1
fi

pkill -f "CutStudio.app/Contents/MacOS/CutStudio" 2>/dev/null || true
sleep 0.5
rm -rf "$DEST" 2>/dev/null || sudo rm -rf "$DEST"
cp -R "CutStudio.app" "/Applications/" 2>/dev/null || sudo cp -R "CutStudio.app" "/Applications/"
xattr -dr com.apple.quarantine "$DEST" 2>/dev/null || true
chmod +x "$DEST/Contents/MacOS/CutStudio"
codesign --force --deep -s - "$DEST" >/dev/null 2>&1 && echo "✓ Signeret lokalt"
touch "$DEST"

echo "✓ CutStudio ligger nu i Programmer (find den i Launchpad / Spotlight)"
echo "→ Starter appen på http://127.0.0.1:8780 ..."
open "$DEST"
sleep 2
echo "✓ Færdig! Dine projekter bor sikkert i ~/CutStudio"
echo "  Tip: Træk CutStudio fra Programmer ned i din Dock."
echo "  Du kan lukke dette vindue."
