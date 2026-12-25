---
name: cutstudio-director
description: >-
  Use this skill when directing, editing, inspecting, QA-checking, or exporting
  video timelines across any workspace via the live CutStudio MCP tools or Python engine.
---

# CutStudio Agent-First Director Runbook

Arbejd altid efter løkken: **Søg → Redigér → Inspicér visuelt (inline PNG) → QA-gate → Cached Render → Eksport**.

## 1. Projekt, Isolation & Råmateriale
1. Kald `list_projects` og `get_project_state` først (37 MCP tools i `mcp_server.py`). Rør **aldrig** `raw/`.
2. Brug `search_clips` til at finde klip via tekst, Gemini-analyse, orientering, varighed eller Whisper-transskription.
3. Ved nye klip: kør `ingest_media` (danner 720p CFR-proxies, lydtoppe og FFmpeg shot-cuts).
4. Gem aldrig midlertidige UI-thumbnails eller segment-caches i eksterne monterede git-repos; UI-thumbnails isoleres i `~/CutStudio/.thumb_cache/<project_slug>/`.
5. Når rå- eller aktklip i `raw/` erstattes med ny varighed, kør `ingest_media(..., forceProxy: true)`, opdatér `out_sec` via `upsert_segment` på alle berørte tidslinjer, og kør `validate_timeline_qa` igen før render.

## 2. Redigering, Rytme & Live-Sync
1. Kald altid `analyze_music_track` *før* `a3_music` låses. AI-genererede spor kan have både indledende stilhed og svag analog båndstøj (`-35 dB`), så brug den målte vedvarende onset (`recommended_in_sec`) og beat-grid.
2. Brug atomiske MCP-værktøjer (`upsert_segment`, `trim_segment`, `split_segment`, `reorder_segments`, `apply_edit_preset`, `build_interview_cut`, `add_web_overlay`) så alle ændringer Pydantic-valideres og gemmer snapshot til ikke-destruktiv `undo_or_diff_timeline` (`history`, `undo`, `rollback`, `diff`, `visual_diff`, `prune_history`). Rollback gemmer altid et `preRollbackSnapshotId`, så fortrydelser selv kan rulles tilbage uden at miste historik.
3. Deterministiske V2 web overlays (`v2_overlays` via `add_web_overlay`): bruger samme spejlede `cutstudio/web_overlay.py` CDP-motor som CelStudio, lagres i `~/StudioLibrary/overlay_templates/<id>/` (`studio://overlay_template/<id>`, starter: `editorial_callout`), bruger JS-kontrakten `window.__STUDIO_RENDER_FRAME__(ctx)` (alias `__CEL_RENDER_FRAME__`) med deterministisk virtuel clock + `rAF`-flush, caches content-addressed i `.overlay_cache/`, og kompositeres post-LUT i BT.709 `yuva444p`.
4. Kører CutStudio-appen (`http://127.0.0.1:8780/`), opdaterer browseren automatisk inden for ~2,5 s via `/api/fingerprint` ved enhver MCP-mutation.
5. Brug `auto_duck_music` når A1-voiceover eller fremhævet reallyd kræver plads i mixet.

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
4. Ved `clone_aspect_variant` fra `9:16` til `16:9`: inspicér altid segmenternes `layout_mode` i den klonede tidslinje (kloning kan arve `"fill"` fra `9:16`); sæt eksplicit `layout_mode: "postcard"` (`bg_color: "#F4EFE6"`), brug `useOriginals: true` ved `render_timeline`, og inspicér én ekstraheret `16:9`-frame visuelt med `read_file`.

## 5. Beat-Synced Reels, Sub-Pixel Zoom & 1970'er-Titler (v2.3.1)
1. **Sub-pixel zoom (nul dirren):** Brug aldrig FFmpeg's integer-trunkerende `zoompan` på langsomme zooms (`±1 px` 15–30 Hz dirren). CutStudio `v2.3.1` bruger automatisk `_render_subpixel_zoom_pipe` (64-bit float `Image.resize(..., box=...)`, cache-skema `cutstudio_seg_v3_subpixel`) + eksakt `-frames:v` pr. segment (0,0000 s tidsdrift over 60 s). Ved mistanke om rysten: mål `mean(|ddx|)` / `mean(|ddy|)` via FFT fasekorrelation (mål `< 0,30 px/f²`).
2. **Høj BPM & 60s+ Reels:** Ved tempo `>= 140 BPM`, brug `build_beat_map(..., max_duration_sec=65.0, pacing="auto", min_peak_clip_sec=0.75, allowed_transitions=["cut", "dip_black", "smooth_left"])` (behold `30.0` som default) så højenergi-klip lander på hvert 2. slag (`~0,80 s`) uden `flash_white`/`hblur`.
3. **Pre-render crop & Crash Zoom sigtekorn:** Før eksport på 3:4/4:3-fotos i 9:16, generér et 1-sekunds preflight-ark med faktiske 9:16-crops og røde sigtekorn på alle Crash Zoom-ankre (`zoom_anchor_x/y`) og inspicér med `read_file`. For motiver i kanten af allerede-9:16-kildefotos, brug eksplicit `CropBox` på segmentet (da `fitCenter` kun rykker ved skift i aspect ratio).
4. **70'er-titelkort (`style="cinema_70s"`):** Brug bred organisk gradient-scrim (`scrim_opacity: 0.44–0.55`) over lyse himle/vinduer, lad hvert titelkort leve på **ét enkelt skud** (aldrig på tværs af et klip), og fade ud til `opacity: 0` mindst `300 ms` før næste klip/transition.
5. **Ren lyd-afslutning & `dualExport`:** Sæt `0,8–1,0 s` `fade_out_sec` på `a3_music` synkroniseret med slut-`dip_black` på `preview_med_lyd.mp4` (verificér RMS `< 0,005` på sidste `0,3 s`), og eksportér med `dualExport=True` så `instagram_lydloes.mp4` remuxes med verificeret `0` lydspor. Kør derefter altid `film-review` + uafhængig `film-critic`-audit før endelig levering.
