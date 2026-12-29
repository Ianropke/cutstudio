# CutStudio · Arkitektur- & Udviklingskontrakt

## Formål
Lokal-first, agent-first videoredigeringsmotor, HTTP Review-UI, macOS `.app`-pakker og MCP-server (`14` production / `48` full tools) bygget til 8 GB Apple Silicon.

## Hårde Regler & Invarianter
1. **100 % Skema-bagudkompatibilitet (`cutstudio/schema.py`):** Alle ændringer i `Timeline`, `Segment`, `TitleCard` og `AudioTrack` SKAL fortsat kunne parse og rendere eksisterende `bryllupsvideo`-tidslinjer uden migreringstabs.
2. **Read-only `raw/` & Isolerede UI-caches:** `raw/` i ethvert monteret projekt må aldrig ændres eller slettes. UI-thumbnails og runtime-caches skal skrives i `workspace_root/.thumb_cache/<project_slug>/`, aldrig i eksterne monterede git-repos.
3. **Relativ, vedvarende musik-onset (`cutstudio/beats.py`):** Stilhedsdetektion (`detect_leading_silence`) må aldrig trigge på analog tape-hiss (f.eks. `-35 dB`); brug relativ tærskel (`max(threshold_db, p90 - 18 dB)`) over et vedvarende vindue (`>= 4 af 7` frames).
4. **8 GB Apple Silicon-budget:** Standard-rendering kører med `workers=2` og `h264_videotoolbox`. Tilføj ikke tunge PyTorch-/VRAM-afhængigheder til kerneinstallationen; optisk/AI-matting holdes letvægts (f.eks. Apple Vision via Swift).
5. **Release- & MCP-synkronisering:** Når ændringer skal i drift, kør `bash scripts/sync_live.sh --update-app` (eller `bash packaging/build.sh`) og opdatér `/Applications/CutStudio.app` + `/Users/ianropke/CutStudio`. `~/.gemini/config/mcp_config.json` skal altid pege på `/Users/ianropke/CutStudio/.venv/bin/python` og `/Users/ianropke/CutStudio/mcp_server.py` (aldrig direkte mod dev-repoet).
6. **Split-CI & Obligatorisk Lokal Verifikation før Merge:**
   - GitHub PR-gaten kører hurtigt på `ubuntu-latest` via `ci-fast` (`ruff check .`, shell-syntax og `pytest -n auto -m "not macos_only"`, mål `< 90 s`; rene `docs/**`/`*.md`-ændringer kører kun hurtigt lint/syntaks-tjek).
   - Native Apple Silicon-verifikation (`-m macos_only`: `h264_videotoolbox`, Apple Vision Swift-helper) kører ikke-blokerende i `.github/workflows/ci-macos.yml` (`push` på `main`, natlig `schedule` og `workflow_dispatch` med `cancel-in-progress: true`).
   - **Lokal standard før merge:** Kør altid fuld lokal Apple Silicon-verifikation `.venv/bin/pytest -v` (inkl. `macos_only`) i `/Users/ianropke/dev/cutstudio`, og ved UI-ændringer Playwright-inspektion af live-serveren på både Desktop (`1440×900`) og Mobil (`390×844`) med 0 konsolfejl og 0 netværksfejl.
7. **Headless-Only Policy:**
   - Alle automatiserede agent-kørsler, MCP tool-kald, CLI-pipelines og testsuites SKAL køre strengt headless: start aldrig GUI-apps (`/Applications/CutStudio.app`, Finder via `open`, QuickTime eller synlige desktop-browsere).
   - Visuel verifikation bruger headless Playwright (`headless=True`) og inline MCP PNG-inspektionsværktøjer (`inspect_cut_strip`, `compare_cut_transition`, `render_timeline_storyboard`, `diff_timelines`).
   - `server.py` (HTTP Review-UI) er strengt opt-in / on-demand (brugerstartet eller efemær localhost-server under Playwright QA) og må aldrig auto-startes af MCP-tools eller baggrundsagenter.
