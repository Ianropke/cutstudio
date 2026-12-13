---
name: cutstudio-director
description: >-
  Use this skill when directing, editing, inspecting, QA-checking, or exporting
  video timelines across any workspace via the live CutStudio MCP tools or Python engine.
---

# CutStudio Agent-First Director Runbook

Arbejd altid efter løkken: **Søg → Redigér → Inspicér visuelt (inline PNG) → QA-gate → Cached Render → Eksport**.

## 1. Projekt, Isolation & Råmateriale
1. Kald `list_projects` og `get_project_state` først. Rør **aldrig** `raw/`.
2. Brug `search_clips` til at finde klip via tekst, Gemini-analyse, orientering, varighed eller Whisper-transskription.
3. Ved nye klip: kør `ingest_media` (danner 720p CFR-proxies, lydtoppe og FFmpeg shot-cuts).
4. Gem aldrig midlertidige UI-thumbnails eller segment-caches i eksterne monterede git-repos; UI-thumbnails isoleres i `~/CutStudio/.thumb_cache/<project_slug>/`.

## 2. Redigering, Rytme & Live-Sync
1. Kald altid `analyze_music_track` *før* `a3_music` låses. AI-genererede spor kan have både indledende stilhed og svag analog båndstøj (`-35 dB`), så brug den målte vedvarende onset (`recommended_in_sec`) og beat-grid.
2. Brug atomiske MCP-værktøjer (`upsert_segment`, `trim_segment`, `split_segment`, `reorder_segments`, `apply_edit_preset`, `build_interview_cut`) så alle ændringer Pydantic-valideres og gemmer snapshot til `undo_or_diff_timeline`.
3. Kører CutStudio-appen (`http://127.0.0.1:8780/`), opdaterer browseren automatisk inden for ~2,5 s via `/api/fingerprint` ved enhver MCP-mutation.
4. Brug `auto_duck_music` når A1-voiceover eller fremhævet reallyd kræver plads i mixet.

## 3. Ingen Blinde Klip & Kryds-MCP Billedbro
Før endelig render:
- Kald `inspect_cut_strip` omkring kritiske ansigtsreaktioner (returnerer inline PNG).
- Kald `compare_cut_transition` ved match cuts (OUT vs IN).
- Kald `render_timeline_storyboard` for samlet tidslinjeoversigt.
- Ved AI-match-cuts eller 2D-overlejring: kald `extract_frame_anchor` og send anker-framen videre til `flow` (Google Flow) eller `celstudio` før genimport på V1.

## 4. Pre-Render QA, Render & Eksport
1. Kald altid `validate_timeline_qa` før render — tjek manglende filer, jump-cuts, Safe Zones, læsehastighed, musikstilhed og 16:9/9:16-paritet.
2. Render med `render_timeline` (`useCache: true`, `workers: 2` til 8 GB Apple Silicon). Uændrede V1-klip genbruges fra `.segment_cache/`.
3. Eksportér med `export_interchange` (`format: "both"`) for at få både FCPXML 1.10 (med `<keyframeAnimation>` og markers) til DaVinci Resolve og OpenTimelineIO (`.otio`).
