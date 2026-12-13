# CutStudio v1.0 — Lokal-Først & Agent-Først Videoværksted (Apple Silicon)

CutStudio er en selvstændig, lokal videoredigeringsapp designet fra bunden til **agent-first medklipning via MCP (`mcp_server.py`, 31 værktøjer)** kombineret med et **hybrid browser-studie (`server.py` på `127.0.0.1:8780`)**.

## Arkitektur
- **Multi-projektlager (`cutstudio/project_store.py`):** Lokale projekter i `projects/` eller eksternt monterede mapper via `projects.json`, med streng `raw/` read-only beskyttelse, atomisk JSON-skrivning og automatisk snapshot/undo-historik.
- **MCP Server (`mcp_server.py`):** Zero-dependency JSON-RPC 2.0 over `stdio` med 31 typede værktøjer inkl. multimodal søgning (`search_clips`), atomisk tidslinje-CRUD, `build_interview_cut`, `track_video_point`, `build_freeze_sketch`, beat-/stilheds-analyse, auto-ducking og inline PNG-inspektion (`inspect_cut_strip`, `compare_cut_transition`, `render_timeline_storyboard`, `extract_frame_anchor`).
- **Pre-Render QA-Gate (`cutstudio/qa.py`):** Tjekker automatisk manglende filer, jump-cuts, flash frames, titellæsehastighed, 9:16 Safe Zones, indledende musikstilhed, manglende ducking og 16:9 ↔ 9:16 paritet.
- **Content-Addressed Segment-Cache & Multi-Worker Render (`cutstudio/cache.py`, `cutstudio/renderer.py`):** SHA-256 segment-hash med LRU-oprydning (max 4 GB) + parallel VideoToolbox H.264 rendering (`workers=2` som sikker default på 8 GB Mac).
- **Interchange-eksport (`cutstudio/exporters.py`):** FCPXML 1.10 med `<adjust-volume>` `<keyframeAnimation>` + `<marker>` til DaVinci Resolve Free samt OpenTimelineIO (`.otio`).

## Hurtig start
```bash
uv sync --dev
uv run python server.py
```
Eller dobbeltklik på **`start-mac.command`**.

## Registrering af MCP-server (Antigravity / Claude)
```bash
# Se foreslået konfiguration uden at ændre noget:
uv run python scripts/install_mcp.py

# Gem til ~/.gemini/config/mcp_config.json (tilføj --workspace hvis ønsket):
uv run python scripts/install_mcp.py --apply
```

## Tests
```bash
uv run pytest -v
```
