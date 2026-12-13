# CutStudio · Arkitektur- & Udviklingskontrakt

## Formål
Lokal-first, agent-first videoredigeringsmotor, HTTP Review-UI, macOS `.app`-pakker og MCP-server (`31` tools) bygget til 8 GB Apple Silicon.

## Hårde Regler & Invarianter
1. **100 % Skema-bagudkompatibilitet (`cutstudio/schema.py`):** Alle ændringer i `Timeline`, `Segment`, `TitleCard` og `AudioTrack` SKAL fortsat kunne parse og rendere eksisterende `bryllupsvideo`-tidslinjer uden migreringstabs.
2. **Read-only `raw/` & Isolerede UI-caches:** `raw/` i ethvert monteret projekt må aldrig ændres eller slettes. UI-thumbnails og runtime-caches skal skrives i `workspace_root/.thumb_cache/<project_slug>/`, aldrig i eksterne monterede git-repos.
3. **Relativ, vedvarende musik-onset (`cutstudio/beats.py`):** Stilhedsdetektion (`detect_leading_silence`) må aldrig trigge på analog tape-hiss (f.eks. `-35 dB`); brug relativ tærskel (`max(threshold_db, p90 - 18 dB)`) over et vedvarende vindue (`>= 4 af 7` frames).
4. **8 GB Apple Silicon-budget:** Standard-rendering kører med `workers=2` og `h264_videotoolbox`. Tilføj ikke tunge PyTorch-/VRAM-afhængigheder til kerneinstallationen; optisk/AI-matting holdes letvægts (f.eks. Apple Vision via Swift).
5. **Release- & MCP-synkronisering:** Når ændringer skal i drift, kør `bash packaging/build.sh` og opdatér `/Applications/CutStudio.app` + `/Users/ianropke/CutStudio`. `~/.gemini/config/mcp_config.json` skal altid pege på `/Users/ianropke/CutStudio/.venv/bin/python` og `/Users/ianropke/CutStudio/mcp_server.py` (aldrig direkte mod dev-repoet).
6. **Obligatorisk Verifikation før Afslutning:** Kør `.venv/bin/pytest -v` i `/Users/ianropke/dev/cutstudio` og ved UI-ændringer Playwright-inspektion af live-serveren på både Desktop (`1440×900`) og Mobil (`390×844`) med 0 konsolfejl og 0 netværksfejl.
