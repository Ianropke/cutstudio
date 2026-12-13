#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d "pkg/CutStudio.app" ]; then
  bash ./build.sh
fi
rm -rf /Applications/CutStudio.app
cp -R pkg/CutStudio.app /Applications/CutStudio.app
echo "✓ CutStudio.app er installeret i /Applications/CutStudio.app"
