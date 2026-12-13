---
name: cutstudio-director
description: >-
  Use this skill when directing, editing, inspecting, QA-checking, or exporting
  video timelines in CutStudio via MCP tools or the CutStudio Python engine.
---

# CutStudio Agent-First Director Runbook

Arbejd altid efter løkken: **Søg → Redigér → Inspicér visuelt (inline PNG) → QA-gate → Cached Render → Eksport**.

## 1. Projekt & Råmateriale
1. Kald `list_projects` og `get_project_state` først. Rør **aldrig** `raw/`.
2. Brug `search_clips` til at finde klip via tekst, Gemini-analyse, orientering, varighed eller Whisper-transskription.
3. Ved nye klip: kør `ingest_media` (danner 720p CFR-proxies, lydtoppe og FFmpeg shot-cuts).

## 2. Redigering & Rytme
1. Brug `analyze_music_track` *før* du sætter `a3_music` — AI-musik starter ofte med flere sekunders stilhed (`recommended_in_sec`).
2. Brug atomiske MCP-værktøjer (`upsert_segment`, `trim_segment`, `split_segment`, `reorder_segments`, `apply_edit_preset`, `build_interview_cut`) så alle ændringer Pydantic-valideres og gemmer snapshot til `undo_or_diff_timeline`.
3. Brug `auto_duck_music` når A1-voiceover eller fremhævet reallyd kræver plads i mixet.

## 3. Ingen Blinde Klip (Visuel Kontrol)
Før endelig render:
- Kald `inspect_cut_strip` omkring kritiske ansigtsreaktioner.
- Kald `compare_cut_transition` ved match cuts (OUT vs IN).
- Kald `render_timeline_storyboard` for at se hele tidslinjen samlet.

## 4. Pre-Render QA, Render & Eksport
1. Kald altid `validate_timeline_qa` før render — tjek manglende filer, jump-cuts, Safe Zones, læsehastighed, musikstilhed og 16:9/9:16-paritet.
2. Render med `render_timeline` (`useCache: true`, `workers: 2` til 8 GB Apple Silicon). Uændrede V1-klip genbruges fra `.segment_cache/`.
3. Eksportér med `export_interchange` (`format: "both"`) for at få både FCPXML 1.10 (med `<keyframeAnimation>` og markers) til DaVinci Resolve og OpenTimelineIO (`.otio`).
