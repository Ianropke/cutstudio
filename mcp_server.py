#!/usr/bin/env python3
"""CutStudio MCP Server v2.1 — lokal agent-first narrativ videoredigeringsmotor (JSON-RPC 2.0 over stdio).

Nul eksterne MCP-afhængigheder: ren Python stdlib + CutStudios lokale Pillow/NumPy/FFmpeg-motor.
Returnerer strukturerede diffs og inline PNG-kontaktark/striber så AI-agenter aldrig klipper i blinde.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CUTSTUDIO_ROOT") or Path(__file__).resolve().parent).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cutstudio import __version__
from cutstudio.audio_mix import generate_auto_duck_keyframes
from cutstudio.beat_reel import build_beat_synced_timeline, export_dual_reel
from cutstudio.beats import analyze_music_profile, build_beat_map
from cutstudio.direction import normalize_render_profile
from cutstudio.song_resolver import parse_timecode_or_sec, resolve_song_guide
from cutstudio.bridge import (
    bridge_batch_status,
    export_bridge_batch,
    export_bridge_span,
    import_bridge_batch,
    import_bridge_span,
)
from cutstudio.cache import SegmentCache
from cutstudio.exporters import export_fcpxml, export_otio, export_srt
from cutstudio.headless_history import timeline_history as hh_timeline_history
from cutstudio.headless_optical_titles import mcp_optical_title
from cutstudio.ingest import ingest_directory
from cutstudio.inspect import (
    extract_frame_anchor,
    render_compare_image,
    render_strip_image,
    render_timeline_storyboard_image,
    render_timeline_visual_diff,
    resolve_project_path,
    to_png_bytes,
)
from cutstudio.mixed_media import build_freeze_sketch_clip, track_video_point
from cutstudio.mcp_envelope import StudioToolError, err_envelope, ok_envelope
from cutstudio.motion_anchor import mcp_motion_anchor as run_mcp_motion_anchor
from cutstudio.character_bridge import mcp_character_studio as run_mcp_character_studio
from cutstudio.motion_pack import mcp_motion_pack as run_mcp_motion_pack
from cutstudio.story_memory import mcp_story_memory as run_mcp_story_memory
from cutstudio.flow_bridge import mcp_flow_bridge as run_mcp_flow_bridge
from cutstudio.design_critic import mcp_design_critic as run_mcp_design_critic
from cutstudio.style_packs import mcp_style_pack as run_mcp_style_pack
from cutstudio.color_match import mcp_media_sync_color as run_mcp_media_sync_color
from cutstudio.narrative import (
    NarrativePlan,
    compile_narrative_timeline,
    list_narrative_plans,
    load_narrative_plan,
    save_narrative_plan,
    upsert_narrative_beat,
)
from cutstudio.narrative_qa import auto_fix_narrative_qa, validate_narrative_qa
from cutstudio.pipeline import pipeline_status, run_pipeline
from cutstudio.visual_critic import critique_timeline
from cutstudio.portal_chain import (
    render_portal_preflight_sheet,
    render_portal_transition_strip,
)
from cutstudio.presets import EDIT_PRESETS, apply_edit_preset, assemble_timelines, clone_aspect_variant
from cutstudio.project_store import ProjectStore, next_split_segment_id, safe_subpath, slugify
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import render_timeline
from cutstudio.seam_qa import mcp_audit_timeline_seams
from cutstudio.schema import (
    AudioClip,
    CropBox,
    PortalChainConfig,
    Timeline,
    TitleCard,
    VideoSegment,
    WebOverlay,
    aspect_dimensions,
    quantize_to_fps,
)
from cutstudio.search import search_clips
from cutstudio.studio_fabric import (
    ALLOWED_FPS,
    ASSET_TYPES,
    BridgeSpanStore,
    OverlayTemplateStore,
    StudioLibrary,
    evict_lru_dir_cache,
    validate_fps,
)
from cutstudio.transcript_edit import (
    assemble_dialogue_timeline,
    build_interview_segments,
    cover_segment_with_broll,
    search_soundbites,
)


def _get_store() -> ProjectStore:
    ws = Path(os.environ.get("CUTSTUDIO_WORKSPACE") or ROOT).resolve()
    return ProjectStore(ws)


def _text_res(obj: object) -> dict:
    txt = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=2)
    return {"content": [{"type": "text", "text": txt}]}


def _img_res(im, summary: str) -> dict:
    b64 = base64.b64encode(to_png_bytes(im)).decode("ascii")
    return {
        "content": [
            {"type": "text", "text": summary},
            {"type": "image", "data": b64, "mimeType": "image/png"},
        ]
    }


def _save_and_summarize(store: ProjectStore, pid: str, tid: str, new_tl: Timeline, prev_tl: Timeline | None = None) -> dict:
    store.save_timeline(pid, tid, new_tl, snapshot=(prev_tl is not None))
    diff = store.diff_timelines(prev_tl, new_tl, prev_tl.version, new_tl.version).model_dump() if prev_tl else None
    return {
        "ok": True,
        "projectId": pid,
        "timelineId": tid,
        "duration_sec": round(new_tl.total_duration_sec, 3),
        "segments": len(new_tl.v1_segments),
        "diff": diff,
    }


# ---------- Værktøjs-implementationer ----------

def tool_list_projects(_args: dict) -> dict:
    store = _get_store()
    return _text_res({"workspace": str(store.workspace_root), "projects": store.list_projects()})


def tool_create_project(args: dict) -> dict:
    store = _get_store()
    overwrite = bool(args.get("overwrite", False))
    if args.get("externalPath"):
        cfg = store.register_external_project(
            project_id=args.get("projectId") or args["name"],
            root_path=Path(args["externalPath"]),
            name=args["name"],
            description=args.get("description", ""),
            read_only_edits=bool(args.get("readOnlyEdits", False)),
            overwrite=overwrite,
        )
    else:
        cfg = store.create_project(
            name=args["name"],
            project_id=args.get("projectId"),
            description=args.get("description", ""),
            default_fps=float(validate_fps(args.get("fps"), default=25)),
            default_aspect=args.get("aspect", "16:9"),
            overwrite=overwrite,
        )
    return _text_res({"ok": True, "project": cfg.model_dump(), "root": str(store.resolve_project_root(cfg.id))})


def tool_get_project_state(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    cfg = store.get_config(pid)
    root = store.resolve_project_root(pid)
    idx = store.load_index(pid)
    tls = store.list_timelines(pid)
    return _text_res({
        "project": cfg.model_dump(),
        "root": str(root),
        "indexed_clips": len(idx.clips),
        "timelines": tls,
        "segment_cache": SegmentCache(store.project_cache_dir(pid, "segments")).stats(),
        "studio_library": StudioLibrary().status(cutstudio_workspace=store.workspace_root),
    })


def tool_ingest_media(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    cfg = store.get_config(pid)
    if cfg.read_only_edits:
        raise PermissionError(f"Projekt '{pid}' er read-only.")
    idx = ingest_directory(
        input_dir=root / "raw",
        proxy_dir=root / "proxies",
        output_index=root / "index" / "clips_index.json",
        processed_dir=root / "processed",
        only_subdir=args.get("subdir"),
        merge=bool(args.get("merge", True)),
        skip_whisper=bool(args.get("skipWhisper", False)),
        skip_gemini=bool(args.get("skipGemini", True)),
        detect_shots=bool(args.get("detectShots", True)),
        force_proxy=bool(args.get("forceProxy", False)),
    )
    return _text_res({"ok": True, "projectId": pid, "total_clips": len(idx.clips)})


def tool_search_clips(args: dict) -> dict:
    store = _get_store()
    idx = store.load_index(args["projectId"])
    hits = search_clips(
        idx,
        query=args.get("query"),
        orientation=args.get("orientation"),
        media_type=args.get("mediaType"),
        min_duration=args.get("minDuration"),
        max_duration=args.get("maxDuration"),
        has_audio=args.get("hasAudio"),
        min_peaks=args.get("minPeaks"),
        limit=int(args.get("limit", 25)),
    )
    return _text_res({"count": len(hits), "clips": hits})


def tool_list_timelines(args: dict) -> dict:
    store = _get_store()
    return _text_res({"projectId": args["projectId"], "timelines": store.list_timelines(args["projectId"])})


def tool_get_timeline(args: dict) -> dict:
    store = _get_store()
    tl = store.load_timeline(args["projectId"], args["timelineId"])
    return _text_res({
        "timeline": tl.model_dump(),
        "total_duration_sec": round(tl.total_duration_sec, 3),
        "layout": [
            {
                "id": it["segment"].id,
                "clip_id": it["segment"].clip_id,
                "start": it["timeline_start"],
                "end": it["timeline_end"],
                "dur": it["timeline_duration"],
            }
            for it in tl.computed_v1_layout()
        ],
    })


def tool_create_timeline(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    tid = slugify(args["timelineId"])
    overwrite = bool(args.get("overwrite", False))
    cfg = store.get_config(pid)
    aspect = args.get("aspect", cfg.default_aspect)
    w, h = aspect_dimensions(aspect)
    tl = Timeline(
        name=args.get("name") or tid,
        version=args.get("version", "v01"),
        description=args.get("description", ""),
        fps=float(validate_fps(args.get("fps"), default=int(round(cfg.default_fps or 25)))),
        aspect_ratio=aspect,
        width=w,
        height=h,
        look_lut=args.get("lookLut", cfg.default_lut),
        film_grain=float(args.get("filmGrain", 0.0)),
        audio_start_offset_ms=int(args.get("audioStartOffsetMs", 0)),
        mute_music_track_on_export=bool(args.get("muteMusicOnExport", False)),
        planned_silent_tail_sec=float(args.get("silentTailMs", 0)) / 1000.0 if args.get("silentTailMs") is not None else float(args.get("plannedSilentTailSec", 0.0)),
    )
    with store.timeline_lock(pid, tid):
        tl_path = store.timeline_path(pid, tid)
        prev = None
        if tl_path.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Tidslinje '{tid}' findes allerede i projekt '{pid}'. Brug overwrite=true for at overskrive (gemmer snapshot)."
                )
            try:
                prev = store.load_timeline(pid, tid)
            except Exception:
                prev = None
            store.save_timeline(pid, tid, tl, snapshot=True, reason="create_timeline_overwrite")
            diff = store.diff_timelines(prev, tl, prev.version, tl.version).model_dump() if prev else None
            return _text_res({
                "ok": True,
                "projectId": pid,
                "timelineId": tid,
                "duration_sec": round(tl.total_duration_sec, 3),
                "segments": len(tl.v1_segments),
                "diff": diff,
            })
        return _text_res(_save_and_summarize(store, pid, tid, tl))


def tool_upsert_segment(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    idx = store.load_index(pid)
    seg_payload = dict(args["segment"])
    if seg_payload["clip_id"] not in idx.by_id():
        raise KeyError(f"Ukendt clip_id: '{seg_payload['clip_id']}'")
    new_seg = VideoSegment.model_validate(seg_payload).model_dump()
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        data = prev.model_dump()
        segs = data["v1_segments"]

        existing_i = next((i for i, s in enumerate(segs) if s["id"] == new_seg["id"]), None)
        if existing_i is not None:
            segs[existing_i] = new_seg
        elif args.get("insertAt") is not None:
            pos = max(0, min(len(segs), int(args["insertAt"])))
            segs.insert(pos, new_seg)
        else:
            segs.append(new_seg)

        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_trim_segment(args: dict) -> dict:
    store = _get_store()
    pid, tid, sid = args["projectId"], args["timelineId"], args["segmentId"]
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        data = prev.model_dump()
        seg = next((s for s in data["v1_segments"] if s["id"] == sid), None)
        if seg is None:
            raise KeyError(f"Segment '{sid}' ikke fundet i '{tid}'.")
        for k_arg, k_fld in (
            ("inSec", "in_sec"),
            ("outSec", "out_sec"),
            ("speed", "speed"),
            ("layoutMode", "layout_mode"),
            ("audioGainDb", "audio_gain_db"),
            ("audioInOffset", "audio_in_offset"),
            ("audioOutOffset", "audio_out_offset"),
            ("transitionIn", "transition_in"),
            ("gamma", "gamma"),
            ("brightness", "brightness"),
            ("stabilize", "stabilize"),
            ("zoomStart", "zoom_start"),
            ("zoomEnd", "zoom_end"),
            ("zoomEase", "zoom_ease"),
            ("zoomAnchorX", "zoom_anchor_x"),
            ("zoomAnchorY", "zoom_anchor_y"),
            ("speedRamp", "speed_ramp"),
            ("speedRampStrength", "speed_ramp_strength"),
            ("transitionDurationSec", "transition_duration_sec"),
            ("videoOverride", "video_override"),
            ("videoOverrideOffsetSec", "video_override_offset_sec"),
            ("videoOverrideIsTimelineSpeed", "video_override_is_timeline_speed"),
            ("libraryRefs", "library_refs"),
            ("note", "note"),
        ):
            if k_arg in args and args[k_arg] is not None:
                seg[k_fld] = args[k_arg]
        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_split_segment(args: dict) -> dict:
    store = _get_store()
    pid, tid, sid = args["projectId"], args["timelineId"], args["segmentId"]
    at_tl_sec = float(args["atTimelineSec"])
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        layout = prev.computed_v1_layout()
        target_item = next((it for it in layout if it["segment"].id == sid), None)
        if target_item is None:
            raise KeyError(f"Segment '{sid}' ikke fundet.")
        t_start = float(target_item["timeline_start"])
        t_end = float(target_item["timeline_end"])
        if not (t_start + 0.08 < at_tl_sec < t_end - 0.08):
            raise ValueError(f"atTimelineSec={at_tl_sec:.2f}s skal ligge inden for [{t_start:.2f}, {t_end:.2f}]s.")

        seg: VideoSegment = target_item["segment"]
        split_src = quantize_to_fps(seg.in_sec + (at_tl_sec - t_start) * seg.speed, prev.fps)
        new_seg_id = next_split_segment_id(seg.id, {s.id for s in prev.v1_segments})
        part_a = seg.model_copy(update={"out_sec": split_src})
        part_b = seg.model_copy(update={"id": new_seg_id, "in_sec": split_src, "transition_in": "cut"})

        data = prev.model_dump()
        pos = next(i for i, s in enumerate(data["v1_segments"]) if s["id"] == sid)
        data["v1_segments"][pos : pos + 1] = [part_a.model_dump(), part_b.model_dump()]
        new_tl = Timeline.model_validate(data)
        res = _save_and_summarize(store, pid, tid, new_tl, prev)
        res["new_segment_id"] = new_seg_id
        return _text_res(res)


def tool_reorder_segments(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    order = list(args["segmentIds"])
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        by_id = {s.id: s for s in prev.v1_segments}
        if set(order) != set(by_id.keys()) or len(order) != len(by_id):
            raise ValueError("segmentIds skal indeholde præcis alle eksisterende V1-segmenters ID'er én gang.")
        data = prev.model_dump()
        data["v1_segments"] = [by_id[sid].model_dump() for sid in order]
        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_delete_segment(args: dict) -> dict:
    store = _get_store()
    pid, tid, sid = args["projectId"], args["timelineId"], args["segmentId"]
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        data = prev.model_dump()
        before = len(data["v1_segments"])
        data["v1_segments"] = [s for s in data["v1_segments"] if s["id"] != sid]
        if len(data["v1_segments"]) == before:
            raise KeyError(f"Segment '{sid}' ikke fundet.")
        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_apply_edit_preset(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        new_tl, touched = apply_edit_preset(prev, args["preset"], segment_ids=args.get("segmentIds"))
        res = _save_and_summarize(store, pid, tid, new_tl, prev)
        res["updated_segments"] = touched
        return _text_res(res)


def tool_assemble_timelines(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    out_id = slugify(args["outTimelineId"])
    music_clip = AudioClip.model_validate(args["musicClip"]) if args.get("musicClip") else None
    new_tl = assemble_timelines(
        project_store=store,
        project_id=pid,
        scene_specs=args["scenes"],
        name=args.get("name") or out_id,
        version=args.get("version", "v01"),
        description=args.get("description", ""),
        aspect_ratio=args.get("aspect", "16:9"),
        look_lut=args.get("lookLut"),
        film_grain=float(args.get("filmGrain", 0.0)),
        music_clip=music_clip,
        fps=float(validate_fps(args["fps"])) if args.get("fps") is not None else None,
    )
    with store.timeline_lock(pid, out_id):
        prev = None
        try:
            prev = store.load_timeline(pid, out_id)
        except FileNotFoundError:
            pass
        return _text_res(_save_and_summarize(store, pid, out_id, new_tl, prev))


def tool_clone_aspect_variant(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    src_tl = store.load_timeline(pid, args["sourceTimelineId"])
    out_id = slugify(args["outTimelineId"])
    variant = clone_aspect_variant(src_tl, target_aspect=args["targetAspect"], new_version=args.get("version"))
    with store.timeline_lock(pid, out_id):
        return _text_res(_save_and_summarize(store, pid, out_id, variant))


def tool_resolve_song_guide(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    cache_dir = store.project_cache_dir(pid, "audio") / "guides"
    local_dirs = [root / "raw", Path.home() / "Music"]
    out_bm: Path | None = None
    if args.get("outBeatMapPath"):
        p_bm = Path(args["outBeatMapPath"])
        out_bm = p_bm if p_bm.is_absolute() else safe_subpath(root, str(p_bm))
        store.assert_writable(pid, out_bm, is_edit=False)
    res = resolve_song_guide(
        args["query"],
        cache_dir=cache_dir,
        local_search_dirs=local_dirs,
        scout_sections=bool(args.get("scoutSections", True)),
        prefer_full_track=bool(args.get("preferFullTrack", True)),
        section_hint=args.get("sectionHint"),
        start_sec=args.get("startSec"),
        end_sec=args.get("endSec"),
        max_duration_sec=float(args.get("maxDurationSec", 30.0)),
        pacing=str(args.get("pacing", "auto")),
        min_peak_clip_sec=(float(args["minPeakClipSec"]) if args.get("minPeakClipSec") is not None else None),
        build_map=bool(args.get("buildBeatMap", False)),
        out_beat_map_path=out_bm,
        fps=int(args.get("fps", 30)),
    )
    return _text_res(res)


def tool_analyze_music_track(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    song_query = args.get("songQuery")
    audio_path_arg = args.get("audioPath")
    if not audio_path_arg and not song_query:
        raise ValueError("Angiv enten 'audioPath' eller 'songQuery'.")

    start_val = parse_timecode_or_sec(args.get("startSec"))
    end_val = parse_timecode_or_sec(args.get("endSec"))

    out_bm: Path | None = None
    if args.get("outBeatMapPath"):
        p_bm = Path(args["outBeatMapPath"])
        out_bm = p_bm if p_bm.is_absolute() else safe_subpath(root, str(p_bm))
        store.assert_writable(pid, out_bm, is_edit=False)
    exp_aud: Path | None = None
    if args.get("exportAudioPath"):
        p_ea = Path(args["exportAudioPath"])
        exp_aud = p_ea if p_ea.is_absolute() else safe_subpath(root, str(p_ea))
        store.assert_writable(pid, exp_aud, is_edit=False)

    if song_query and not audio_path_arg:
        resolved = resolve_song_guide(
            str(song_query),
            cache_dir=store.project_cache_dir(pid, "audio") / "guides",
            local_search_dirs=[root / "raw", Path.home() / "Music"],
            scout_sections=True,
            prefer_full_track=bool(args.get("preferFullTrack", True)),
            section_hint=args.get("sectionHint"),
            start_sec=start_val,
            end_sec=end_val,
            max_duration_sec=float(args.get("maxDurationSec", 30.0)),
            pacing=str(args.get("pacing", "auto")),
            min_peak_clip_sec=(float(args["minPeakClipSec"]) if args.get("minPeakClipSec") is not None else None),
            build_map=True,
            out_beat_map_path=out_bm,
            fps=int(args.get("fps", 30)),
        )
        if not resolved.get("ok"):
            return _text_res(resolved)
        bmap = resolved["beat_map"]
        if exp_aud is not None:
            from cutstudio.beats import export_audio_excerpt
            export_audio_excerpt(resolved["audio_path"], exp_aud, bmap["original_start_sec"], bmap["duration_sec"])
            bmap["excerpt_audio_path"] = str(exp_aud.resolve())
        bmap["song_resolution"] = {k: v for k, v in resolved.items() if k not in ("beat_map", "structure")}
        return _text_res(bmap)

    ap = resolve_project_path(root, str(audio_path_arg))
    use_beat_map = any(
        args.get(k) is not None
        for k in ("startSec", "endSec", "maxDurationSec", "autoBpm", "outBeatMapPath", "exportAudioPath", "sectionHint")
    )
    if use_beat_map:
        raw_bpm = args.get("targetBpm")
        t_bpm = None if (args.get("autoBpm") or raw_bpm is None) else float(raw_bpm)
        bmap = build_beat_map(
            ap,
            start_sec=float(start_val or 0.0),
            end_sec=end_val,
            max_duration_sec=float(args.get("maxDurationSec", 30.0)),
            target_bpm=t_bpm,
            auto_anchor=bool(args.get("autoAnchor", True)),
            fps=int(args.get("fps", 30)),
            pacing=str(args.get("pacing", "auto")),
            min_peak_clip_sec=(float(args["minPeakClipSec"]) if args.get("minPeakClipSec") is not None else None),
            out_path=out_bm,
            export_excerpt_path=exp_aud,
        )
        return _text_res(bmap)
    profile = analyze_music_profile(
        ap,
        target_bpm=(None if args.get("targetBpm") is None else float(args.get("targetBpm", 112.0))),
        auto_skip_silence=bool(args.get("autoSkipSilence", True)),
    )
    return _text_res(profile)


def tool_build_beat_synced_reel(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    tid = slugify(args["timelineId"])
    res = build_beat_synced_timeline(
        store,
        pid,
        tid,
        beat_map=args.get("beatMap"),
        beat_map_path=args.get("beatMapPath"),
        cel_manifest_path=args.get("celManifestPath"),
        direction=args.get("direction"),
        direction_path=args.get("directionPath"),
        clip_ids=args.get("clipIds"),
        audio_path=args.get("audioPath"),
        fps=int(args.get("fps", 30)),
        aspect=args.get("aspect", "9:16"),
        layout_mode=args.get("layoutMode", "fill"),
        handle_pre_sec=float(args.get("handlePreSec", 0.25)),
        auto_ingest_cel_clips=bool(args.get("autoIngestCelClips", True)),
        render_profile=args.get("renderProfile"),
    )
    if args.get("dualExport"):
        out_dir_raw = args.get("outDir")
        root = store.resolve_project_root(pid)
        out_d = None
        if out_dir_raw:
            p_od = Path(out_dir_raw)
            out_d = p_od if p_od.is_absolute() else safe_subpath(root, str(p_od))
        exp = export_dual_reel(
            store,
            pid,
            tid,
            out_dir=out_d,
            preview_name=str(args.get("previewName") or "preview_med_lyd.mp4"),
            silent_name=str(args.get("silentName") or "instagram_lydloes.mp4"),
            use_originals=bool(args.get("useOriginals", True)),
            use_cache=bool(args.get("useCache", True)),
            workers=int(args.get("workers", 2)),
            beat_map=args.get("beatMap"),
            render_profile=normalize_render_profile(args.get("renderProfile")),
        )
        res["export"] = exp
    return _text_res(res)


def tool_set_audio_track(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    track_key = {"vo": "a1_voiceover", "sfx": "a2_sfx", "music": "a3_music"}.get(args["track"])
    if not track_key:
        raise ValueError("track skal være 'vo', 'sfx' eller 'music'.")
    aclip = AudioClip.model_validate(args["clip"]).model_dump()
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        data = prev.model_dump()
        items = data[track_key]
        idx_pos = next((i for i, x in enumerate(items) if x["id"] == aclip["id"]), None)
        if idx_pos is not None:
            items[idx_pos] = aclip
        else:
            items.append(aclip)
        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_auto_duck_music(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        if not prev.a3_music:
            raise ValueError(f"Tidslinje '{tid}' har ingen A3-musikspor at ducke.")
        windows = [tuple(w) for w in args["windows"]] if args.get("windows") else None
        kfs = generate_auto_duck_keyframes(
            prev,
            duck_db=float(args.get("duckDb", -5.5)),
            ramp_sec=float(args.get("rampSec", 0.35)),
            windows=windows,
        )
        data = prev.model_dump()
        target_id = args.get("musicId")
        for m in data["a3_music"]:
            if target_id is None or m["id"] == target_id:
                m["volume_keyframes"] = [k.model_dump() for k in kfs]
        new_tl = Timeline.model_validate(data)
        res = _save_and_summarize(store, pid, tid, new_tl, prev)
        res["keyframes_count"] = len(kfs)
        return _text_res(res)


def tool_add_title_card(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    card = TitleCard.model_validate(args["card"]).model_dump()
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        data = prev.model_dump()
        pos = next((i for i, c in enumerate(data["v2_titles"]) if c["id"] == card["id"]), None)
        if pos is not None:
            data["v2_titles"][pos] = card
        else:
            data["v2_titles"].append(card)
        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_add_web_overlay(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    ov = WebOverlay.model_validate(args["overlay"]).model_dump()
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        data = prev.model_dump()
        pos = next((i for i, o in enumerate(data["v2_overlays"]) if o["id"] == ov["id"]), None)
        if pos is not None:
            data["v2_overlays"][pos] = ov
        else:
            data["v2_overlays"].append(ov)
        new_tl = Timeline.model_validate(data)
        return _text_res(_save_and_summarize(store, pid, tid, new_tl, prev))


def tool_inspect_cut_strip(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    cfg = store.get_config(pid)
    idx = store.load_index(pid)
    clip = idx.by_id().get(args["clipId"])
    if clip is None:
        raise KeyError(f"Ukendt clip_id: '{args['clipId']}'")
    crop = CropBox.model_validate(args["crop"]) if args.get("crop") else None
    center = float(args["centerSec"])
    step = float(args.get("stepSec", 0.16))
    count = min(16, max(1, int(args.get("count", 12))))
    fps = float(validate_fps(args.get("fps"), default=int(round(cfg.default_fps or 25))))
    im = render_strip_image(clip, root, center_sec=center, step_sec=step, count=count, fps=fps, crop=crop)
    return _img_res(im, f"Cut-stribe for '{clip.clip_id}' omkring {center:.2f}s (step {step:.2f}s, {int(fps)} fps)")


def tool_compare_cut_transition(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    cfg = store.get_config(pid)
    clips_map = store.load_index(pid).by_id()
    ca = clips_map.get(args["clipA"])
    cb = clips_map.get(args["clipB"])
    if ca is None or cb is None:
        raise KeyError("clipA eller clipB ikke fundet i clips_index.")
    fps = float(validate_fps(args.get("fps"), default=int(round(cfg.default_fps or 25))))
    im = render_compare_image(
        ca, float(args["timeA"]), cb, float(args["timeB"]), root,
        fps=fps,
        crop_a=CropBox.model_validate(args["cropA"]) if args.get("cropA") else None,
        crop_b=CropBox.model_validate(args["cropB"]) if args.get("cropB") else None,
    )
    return _img_res(im, f"Overgang OUT {ca.clip_id}@{args['timeA']:.2f}s -> IN {cb.clip_id}@{args['timeB']:.2f}s")


def tool_render_timeline_storyboard(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    im = render_timeline_storyboard_image(
        tl, idx, root,
        max_thumbs=int(args.get("maxThumbs", 24)),
        cols=int(args.get("cols", 4)),
    )
    return _img_res(im, f"Storyboard for '{tid}' ({len(tl.v1_segments)} klip, {tl.total_duration_sec:.2f}s)")


def tool_extract_frame_anchor(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    if args.get("createBridgeSpan") and args.get("timelineId") and args.get("segmentId"):
        res = export_bridge_span(
            store,
            pid,
            args["timelineId"],
            args["segmentId"],
            span_id=args.get("spanId"),
            library_root=args.get("libraryRoot"),
        )
        clip = store.load_index(pid).by_id().get(res["span"]["source"]["clipId"])
        root = store.resolve_project_root(pid)
        im, _ = extract_frame_anchor(clip, res["span"]["source"]["inSec"], root)
        return _img_res(im, json.dumps(res, ensure_ascii=False, indent=2))
    root = store.resolve_project_root(pid)
    clip = store.load_index(pid).by_id().get(args["clipId"])
    if clip is None:
        raise KeyError(f"Ukendt clip_id: '{args['clipId']}'")
    t = float(args.get("timeSec", 0.0))
    out_p = None
    if args.get("outRelPath"):
        out_p = safe_subpath(root, args["outRelPath"])
        store.assert_writable(pid, out_p, is_edit=False)
    im, info = extract_frame_anchor(clip, t, root, out_path=out_p)
    return _img_res(im, json.dumps(info, ensure_ascii=False, indent=2))


def tool_build_interview_cut(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    idx = store.load_index(pid)
    with store.timeline_lock(pid, tid):
        prev = store.load_timeline(pid, tid)
        segs = build_interview_segments(
            idx,
            selections=args["selections"],
            fps=prev.fps,
            j_cut_sec=float(args.get("jCutSec", -0.35)),
            layout_mode=args.get("layoutMode", "postcard"),
            scene_name=args.get("sceneName", "Interview"),
        )
        data = prev.model_dump()
        if args.get("append", True):
            data["v1_segments"].extend(s.model_dump() for s in segs)
        else:
            data["v1_segments"] = [s.model_dump() for s in segs]
        new_tl = Timeline.model_validate(data)
        res = _save_and_summarize(store, pid, tid, new_tl, prev)
        res["added_interview_segments"] = [s.id for s in segs]
        return _text_res(res)


def tool_track_video_point(args: dict) -> dict:
    store = _get_store()
    root = store.resolve_project_root(args["projectId"])
    clip = store.load_index(args["projectId"]).by_id().get(args["clipId"])
    if clip is None:
        raise KeyError(f"Ukendt clip_id: '{args['clipId']}'")
    vp = resolve_project_path(root, clip.proxy_path or clip.source_path)
    res = track_video_point(
        vp,
        x_norm=float(args["xNorm"]),
        y_norm=float(args["yNorm"]),
        fps=int(args.get("fps", 12)),
        max_frames=int(args.get("maxFrames", 120)),
    )
    return _text_res(res)


def tool_build_freeze_sketch(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    cfg = store.get_config(pid)
    clip = store.load_index(pid).by_id().get(args["clipId"])
    if clip is None:
        raise KeyError(f"Ukendt clip_id: '{args['clipId']}'")
    vp = resolve_project_path(root, clip.source_path)
    out_rel = args.get("outRelPath") or f"processed/freeze_sketch/{slugify(clip.clip_id)}_{int(float(args['atSec'])*100)}.mp4"
    out_p = safe_subpath(root, out_rel)
    store.assert_writable(pid, out_p, is_edit=False)
    fps = float(validate_fps(args.get("fps"), default=int(round(cfg.default_fps or 25))))
    build_freeze_sketch_clip(
        vp,
        at_sec=float(args["atSec"]),
        hold_sec=float(args.get("holdSec", 2.0)),
        out_mp4=out_p,
        fps=fps,
        caption=args.get("caption"),
    )
    return _text_res({"ok": True, "out_path": str(out_p), "relative_path": out_rel, "fps": fps})


def tool_validate_timeline_qa(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    sibling = store.load_timeline(pid, args["siblingTimelineId"]) if args.get("siblingTimelineId") else None
    rep = validate_timeline_qa(
        tl,
        idx,
        root,
        timeline_id=tid,
        sibling_timeline=sibling,
        safe_zone_profile=str(args.get("safeZoneProfile") or "universal_ig_2026"),
        cache_root=store.project_cache_root(pid),
    )
    return _text_res(rep.model_dump())


def tool_undo_or_diff_timeline(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    action = str(args.get("action", "diff") or "diff").strip().lower()
    if action == "undo":
        res = store.rollback_timeline(pid, tid, snapshot_id=args.get("snapshotId"))
        restored = res["restored"]
        return _text_res({
            "ok": True,
            "action": "undo",
            "timelineId": tid,
            "restoredSnapshotId": res["restored_snapshot_id"],
            "preRollbackSnapshotId": res["pre_rollback_snapshot_id"],
            "historyCount": res["history_count"],
            "duration_sec": round(restored.total_duration_sec, 3),
            "segments": len(restored.v1_segments),
        })
    if action == "rollback":
        res = store.rollback_timeline(pid, tid, snapshot_id=args.get("snapshotId"))
        restored = res["restored"]
        return _text_res({
            "ok": True,
            "action": "rollback",
            "timelineId": tid,
            "restoredSnapshotId": res["restored_snapshot_id"],
            "preRollbackSnapshotId": res["pre_rollback_snapshot_id"],
            "historyCount": res["history_count"],
            "duration_sec": round(restored.total_duration_sec, 3),
            "segments": len(restored.v1_segments),
        })
    if action == "history":
        items = store.list_timeline_history(pid, tid, limit=int(args.get("limit") or 20))
        return _text_res({"ok": True, "projectId": pid, "timelineId": tid, "count": len(items), "history": items})
    if action == "prune_history":
        res = store.prune_timeline_history(
            pid,
            timeline_id=(None if args.get("allTimelines") else tid),
            max_snapshots=(int(args["maxSnapshots"]) if args.get("maxSnapshots") is not None else None),
            max_bytes=int(args.get("maxHistoryMb") or 128) * 1024 * 1024,
        )
        return _text_res({"ok": True, "projectId": pid, "timelineId": tid, **res})
    if action == "visual_diff":
        root = store.resolve_project_root(pid)
        idx = store.load_index(pid)
        cur_tl = store.load_timeline(pid, tid)
        if args.get("fromSnapshotId"):
            tl_a = store.load_timeline_snapshot(pid, tid, args["fromSnapshotId"])
            lbl_a = str(args["fromSnapshotId"])
        elif args.get("otherTimelineId"):
            tl_a = store.load_timeline(pid, args["otherTimelineId"])
            lbl_a = str(args["otherTimelineId"])
        else:
            raw_cur = store.timeline_path(pid, tid).read_text(encoding="utf-8")
            snap_id = store.resolve_snapshot_id(pid, tid, current_raw=raw_cur)
            tl_a = store.load_timeline_snapshot(pid, tid, snap_id)
            lbl_a = snap_id
        if args.get("toSnapshotId"):
            tl_b = store.load_timeline_snapshot(pid, tid, args["toSnapshotId"])
            lbl_b = str(args["toSnapshotId"])
        else:
            tl_b = cur_tl
            lbl_b = "current"
        struct_diff = store.diff_timelines(tl_a, tl_b, lbl_a, lbl_b).model_dump()
        sheet, vis_metrics = render_timeline_visual_diff(
            tl_a,
            tl_b,
            idx,
            root,
            times_sec=args.get("timesSec"),
            width=int(args.get("width") or 420),
            from_label=lbl_a,
            to_label=lbl_b,
            cache_root=store.project_cache_root(pid),
        )
        if args.get("outPath"):
            out_p = Path(args["outPath"])
            dest = out_p if out_p.is_absolute() else safe_subpath(root, str(out_p))
            dest.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(dest, format="PNG")
            vis_metrics["outPath"] = str(dest)
        return _img_res(sheet, json.dumps({"ok": True, "projectId": pid, "timelineId": tid, "structuralDiff": struct_diff, "visualDiff": vis_metrics}, ensure_ascii=False, indent=2))
    other_id = args.get("otherTimelineId") or tid
    tl_a = store.load_timeline(pid, tid)
    tl_b = store.load_timeline(pid, other_id)
    return _text_res(store.diff_timelines(tl_a, tl_b, tid, other_id).model_dump())


def tool_render_timeline(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    if args.get("outPath"):
        p_out = Path(args["outPath"])
        out_p = p_out if p_out.is_absolute() else safe_subpath(root, str(p_out))
    else:
        out_p = safe_subpath(root, "exports", f"{slugify(tid)}.mp4")
    silent_p: Path | None = None
    if args.get("silentOutPath"):
        p_sil = Path(args["silentOutPath"])
        silent_p = p_sil if p_sil.is_absolute() else safe_subpath(root, str(p_sil))
        store.assert_writable(pid, silent_p, is_edit=False)
    store.assert_writable(pid, out_p, is_edit=False)
    res = render_timeline(
        tl, idx, root, out_p,
        use_originals=(bool(args["useOriginals"]) if args.get("useOriginals") is not None else None),
        use_cache=bool(args.get("useCache", True)),
        workers=int(args.get("workers", 2)),
        target_lufs=(float(args["targetLufs"]) if args.get("targetLufs") is not None else None),
        mute_music_on_export=args.get("muteMusicOnExport"),
        audio_start_offset_ms=args.get("audioStartOffsetMs"),
        silent_tail_ms=args.get("silentTailMs"),
        strip_audio=bool(args.get("stripAudio", False)),
        dual_export=bool(args.get("dualExport", False)),
        silent_out_mp4=silent_p,
        render_profile=normalize_render_profile(args.get("renderProfile")),
        cache_root=store.project_cache_root(pid),
        fps=(float(args["fps"]) if args.get("fps") is not None else None),
        match_source_fps=bool(args.get("matchSourceFps", False)),
        uhd_4k=bool(args.get("uhd4k", False)),
    )
    return _text_res(res.model_dump())


def tool_portal_chain(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    action = str(args.get("action") or "preflight_sheet")
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)

    if action == "configure":
        cfg = PortalChainConfig.model_validate(args["portalChain"])
        with store.timeline_lock(pid, tid):
            tl = store.load_timeline(pid, tid)
            tl.portal_chain = cfg
            snap = store.save_timeline(pid, tid, tl, reason="portal_chain configure")
        return _text_res({
            "ok": True,
            "timelineId": tid,
            "snapshotId": str(snap),
            "durationSec": tl.total_duration_sec,
            "nodeCount": len(cfg.nodes),
        })

    if tl.portal_chain is None or not tl.portal_chain.enabled:
        raise ValueError(f"Tidslinjen '{tid}' har ingen aktiv portal_chain.")

    skip_bridges = bool(args.get("skipMacroBridges", False))
    if action == "preflight_sheet":
        out_p = safe_subpath(root, "exports", f"{slugify(tid)}_portal_preflight.png")
        store.assert_writable(pid, out_p, is_edit=False)
        render_portal_preflight_sheet(
            tl, idx.by_id(), root, out_p, skip_macro_bridges=skip_bridges,
        )
        return _text_res({"ok": True, "action": action, "outPng": str(out_p)})

    if action == "transition_strip":
        out_p = safe_subpath(root, "exports", f"{slugify(tid)}_portal_transitions.png")
        store.assert_writable(pid, out_p, is_edit=False)
        render_portal_transition_strip(
            tl, idx.by_id(), root, out_p, skip_macro_bridges=skip_bridges,
        )
        return _text_res({"ok": True, "action": action, "outPng": str(out_p)})

    raise ValueError(f"Ukendt portal_chain action: '{action}'.")


def tool_export_interchange(args: dict) -> dict:
    store = _get_store()
    pid, tid = args["projectId"], args["timelineId"]
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    fmt = args.get("format", "both")
    written: dict[str, str] = {}
    if fmt in ("fcpxml", "both", "all"):
        xml_p = safe_subpath(root, "exports", f"{slugify(tid)}.fcpxml")
        store.assert_writable(pid, xml_p, is_edit=False)
        export_fcpxml(tl, idx, root, xml_p, cache_root=store.project_cache_root(pid))
        written["fcpxml"] = str(xml_p)
    if fmt in ("otio", "both", "all"):
        otio_p = safe_subpath(root, "exports", f"{slugify(tid)}.otio")
        store.assert_writable(pid, otio_p, is_edit=False)
        export_otio(tl, idx, root, otio_p, cache_root=store.project_cache_root(pid))
        written["otio"] = str(otio_p)
    if fmt in ("srt", "all"):
        srt_p = safe_subpath(root, "exports", f"{slugify(tid)}.srt")
        store.assert_writable(pid, srt_p, is_edit=False)
        export_srt(tl, idx, srt_p)
        written["srt"] = str(srt_p)
    return _text_res({"ok": True, "exports": written})


def tool_studio_library(args: dict) -> dict:
    action = str(args.get("action") or "status").strip().lower()
    store = _get_store()
    lib = StudioLibrary(args.get("libraryRoot"))
    ov_store = OverlayTemplateStore(args.get("libraryRoot"))
    if action == "status":
        return _text_res(lib.status(cutstudio_workspace=store.workspace_root))
    if action == "list":
        items = lib.list_assets(
            asset_type=args.get("assetType"),
            query=args.get("query"),
            resolve_paths=bool(args.get("resolvePaths", False)),
        )
        return _text_res({"ok": True, "count": len(items), "items": items})
    if action == "get":
        return _text_res(lib.get(
            args["assetType"],
            args["assetId"],
            resolve_paths=bool(args.get("resolvePaths", True)),
        ))
    if action == "upsert":
        doc = lib.upsert(
            args["assetType"],
            args["payload"],
            copy_media=bool(args.get("copyMedia", False)),
        )
        return _text_res({"ok": True, "asset": doc})
    if action == "delete":
        return _text_res({"ok": True, "deleted": lib.delete(args["assetType"], args["assetId"])})
    if action == "list_overlays":
        items = ov_store.list_templates(query=args.get("query"), resolve_paths=bool(args.get("resolvePaths", False)))
        return _text_res({"ok": True, "count": len(items), "items": items})
    if action == "get_overlay":
        return _text_res(ov_store.get(args["templateId"], resolve_paths=bool(args.get("resolvePaths", True))))
    if action == "upsert_overlay":
        pl = args.get("payload") or {}
        doc = ov_store.upsert(
            template_id=args.get("templateId") or pl.get("id") or pl.get("name"),
            name=pl.get("name") or args.get("templateId"),
            entry_html=args.get("entryHtml") or pl.get("entryHtml"),
            description=pl.get("description") or "",
            default_props=pl.get("defaultProps"),
            assets=pl.get("assets"),
            copy_files=bool(args.get("copyMedia", True)),
        )
        return _text_res({"ok": True, "template": doc})
    if action == "delete_overlay":
        return _text_res({"ok": True, "deleted": ov_store.delete(args["templateId"])})
    if action == "prune_cache":
        pid = args.get("projectId")
        if not pid:
            raise ValueError("prune_cache i CutStudio kræver projectId.")
        croot = store.project_cache_root(pid)
        max_ov_mb = max(1, int(args.get("maxOverlayCacheMb") or os.environ.get("CUTSTUDIO_OVERLAY_CACHE_MAX_MB", "512")))
        max_opt_mb = max(1, int(args.get("maxOpticalCacheMb") or os.environ.get("CUTSTUDIO_OPTICAL_CACHE_MAX_MB", "1024")))
        max_hist_mb = max(1, int(args.get("maxHistoryMb") or 128))
        ev_ov = evict_lru_dir_cache(croot / "overlays", max_ov_mb * 1024 * 1024)
        ev_opt = evict_lru_dir_cache(croot / "optical_titles", max_opt_mb * 1024 * 1024)
        ev_hist = store.prune_timeline_history(pid, max_bytes=max_hist_mb * 1024 * 1024)
        return _text_res({
            "ok": True,
            "projectId": pid,
            "overlayCache": {"maxOverlayCacheMb": max_ov_mb, **ev_ov},
            "opticalTitleCache": {"maxOpticalCacheMb": max_opt_mb, **ev_opt},
            "timelineHistory": ev_hist,
        })
    if action == "resolve":
        return _text_res(lib.resolve_ref(args["uri"]))
    raise ValueError(f"Ukendt studio_library action: '{action}'")


def tool_bridge_span(args: dict) -> dict:
    action = str(args.get("action") or "status").strip().lower()
    store = _get_store()
    lib_root = args.get("libraryRoot")
    if action == "export":
        return _text_res(export_bridge_span(
            store,
            args["projectId"],
            args["timelineId"],
            args["segmentId"],
            span_id=args.get("spanId"),
            library_root=lib_root,
            anchor_at=str(args.get("anchorAt") or "in"),
        ))
    if action == "import":
        return _text_res(import_bridge_span(
            store,
            args["projectId"],
            args["spanId"],
            timeline_id=args.get("timelineId"),
            segment_id=args.get("segmentId"),
            allow_fps_convert=bool(args.get("allowFpsConvert", False)),
            library_root=lib_root,
        ))
    if action == "batch_export":
        return _text_res(export_bridge_batch(
            store,
            args["projectId"],
            args["timelineId"],
            segment_ids=args.get("segmentIds"),
            plan_id=args.get("planId"),
            library_root=lib_root,
            anchor_at=str(args.get("anchorAt") or "in"),
            batch_id=args.get("batchId"),
        ))
    if action == "batch_status":
        return _text_res(bridge_batch_status(
            store,
            args["projectId"],
            args["timelineId"],
            library_root=lib_root,
        ))
    if action == "batch_import":
        return _text_res(import_bridge_batch(
            store,
            args["projectId"],
            args["timelineId"],
            span_ids=args.get("spanIds"),
            library_root=lib_root,
            allow_partial=bool(args.get("allowPartial", True)),
            allow_fps_convert=bool(args.get("allowFpsConvert", False)),
        ))
    bstore = BridgeSpanStore(lib_root)
    if action == "list":
        spans = bstore.list_spans(status=args.get("status"), project_id=args.get("projectId"))
        return _text_res({"ok": True, "count": len(spans), "spans": spans})
    if action == "status":
        if args.get("spanId"):
            return _text_res({"ok": True, "span": bstore.load_span(args["spanId"])})
        spans = bstore.list_spans(status=args.get("status"), project_id=args.get("projectId"))
        return _text_res({"ok": True, "count": len(spans), "spans": spans})
    raise ValueError(f"Ukendt bridge_span action: '{action}'")


def tool_narrative_plan(args: dict) -> dict:
    action = str(args.get("action") or "list").strip().lower()
    store = _get_store()
    pid = slugify(args["projectId"])
    if action == "list":
        plans = list_narrative_plans(store, pid)
        return _text_res({"ok": True, "project_id": pid, "count": len(plans), "plans": plans})
    if action == "get":
        pl = load_narrative_plan(store, pid, args["planId"])
        return _text_res({"ok": True, "plan": pl.model_dump()})
    if action == "create":
        raw = dict(args.get("plan") or {})
        raw.setdefault("id", args.get("planId") or "main_narrative")
        raw["project_id"] = pid
        if args.get("title") and not raw.get("title"):
            raw["title"] = args["title"]
        if args.get("fps") is not None and "fps" not in raw:
            raw["fps"] = args["fps"]
        if args.get("aspect") and "aspect_ratio" not in raw:
            raw["aspect_ratio"] = args["aspect"]
        pl = NarrativePlan.model_validate(raw)
        p = save_narrative_plan(store, pl)
        return _text_res({"ok": True, "plan_id": pl.id, "plan_path": str(p), "plan": pl.model_dump()})
    if action == "upsert_beat":
        return _text_res(upsert_narrative_beat(
            store,
            pid,
            args["planId"],
            args["actId"],
            dict(args["beat"]),
            act_title=args.get("actTitle"),
        ))
    if action == "compile_timeline":
        return _text_res(compile_narrative_timeline(
            store,
            pid,
            args["planId"],
            args["timelineId"],
            preserve_bridges=bool(args.get("preserveBridges", True)),
            auto_duck=bool(args.get("autoDuck", True)),
            micro_fade_sec=float(args.get("microFadeSec", 0.025)),
        ))
    if action == "run_pipeline":
        return _text_res(run_pipeline(
            store,
            pid,
            args["planId"],
            args["timelineId"],
            library_root=args.get("libraryRoot"),
            resume=bool(args.get("resume", True)),
            max_qa_retries=int(args.get("maxQaRetries", 2)),
            run_critic=bool(args.get("runCritic", False)),
            critic_backend=str(args.get("criticBackend") or "auto"),
            workers=int(args.get("workers", 2)),
        ))
    if action == "pipeline_status":
        return _text_res(pipeline_status(store, pid, args["planId"], args["timelineId"]))
    raise ValueError(f"Ukendt narrative_plan action: '{action}'")


def tool_dialogue_edit(args: dict) -> dict:
    action = str(args.get("action") or "search_soundbites").strip().lower()
    store = _get_store()
    pid = slugify(args["projectId"])
    if action == "search_soundbites":
        idx = store.load_index(pid)
        hits = search_soundbites(
            idx,
            query=args.get("query"),
            clip_id=args.get("clipId"),
            min_duration=float(args.get("minDuration", 0.25)),
            limit=int(args.get("limit", 25)),
        )
        return _text_res({"ok": True, "count": len(hits), "soundbites": hits})
    if action == "assemble_dialogue":
        return _text_res(assemble_dialogue_timeline(
            store,
            pid,
            args["timelineId"],
            list(args.get("selections") or []),
            j_cut_sec=float(args.get("jCutSec", -0.25)),
            layout_mode=str(args.get("layoutMode") or "postcard"),
            scene_name=str(args.get("sceneName") or "Dialogue"),
            broll_covers=args.get("brollCovers"),
            append=bool(args.get("append", False)),
            micro_fade_sec=float(args.get("microFadeSec", 0.025)),
        ))
    if action == "cover_with_broll":
        return _text_res(cover_segment_with_broll(
            store,
            pid,
            args["timelineId"],
            args["segmentId"],
            args["brollClipId"],
            broll_in_sec=float(args.get("brollInSec", 0.0)),
            cover_offset_sec=float(args.get("coverOffsetSec", 0.6)),
            cover_duration_sec=args.get("coverDurationSec"),
            layout_mode=args.get("layoutMode"),
            micro_fade_sec=float(args.get("microFadeSec", 0.025)),
        ))
    raise ValueError(f"Ukendt dialogue_edit action: '{action}'")


def tool_narrative_qa(args: dict) -> dict:
    action = str(args.get("action") or "validate").strip().lower()
    store = _get_store()
    pid = slugify(args["projectId"])
    tid = slugify(args["timelineId"])
    if action == "validate":
        return _text_res(validate_narrative_qa(
            store,
            pid,
            tid,
            plan_id=args.get("planId"),
            library_root=args.get("libraryRoot"),
            dead_air_threshold_sec=float(args.get("deadAirThresholdSec", 1.5)),
            max_uncovered_dialogue_sec=float(args.get("maxUncoveredDialogueSec", 8.0)),
            strict_flash_frames=bool(args.get("strictFlashFrames", True)),
        ))
    if action == "auto_fix":
        return _text_res(auto_fix_narrative_qa(
            store,
            pid,
            tid,
            plan_id=args.get("planId"),
            library_root=args.get("libraryRoot"),
            max_retries=int(args.get("maxRetries", 2)),
            dead_air_threshold_sec=float(args.get("deadAirThresholdSec", 1.5)),
            max_uncovered_dialogue_sec=float(args.get("maxUncoveredDialogueSec", 8.0)),
        ))
    if action == "visual_critic":
        return _text_res(critique_timeline(
            store,
            pid,
            tid,
            mp4_path=args.get("mp4Path"),
            sample_count=int(args.get("sampleCount", 8)),
            backend=str(args.get("backend") or "auto"),
            model=str(args.get("model") or "llama3.2-vision"),
            min_score=float(args.get("minScore", 6.0)),
        ))
    raise ValueError(f"Ukendt narrative_qa action: '{action}'")


# ---------- Compact MCP Profile (v2.8.0: 3 high-level tools) ----------
def tool_assemble_timeline(args: dict) -> dict:
    mode = str(args.get("mode") or "auto").strip().lower()
    if mode == "assemble_timelines" or args.get("scenes"):
        if "outTimelineId" not in args and args.get("timelineId"):
            args = {**args, "outTimelineId": args["timelineId"]}
        return tool_assemble_timelines(args)
    if mode == "narrative" or args.get("planId"):
        store = _get_store()
        pid = slugify(args["projectId"])
        tid = slugify(args.get("timelineId") or "main")
        return _text_res(compile_narrative_timeline(
            store,
            pid,
            args["planId"],
            tid,
            preserve_bridges=bool(args.get("preserveBridges", True)),
            auto_duck=bool(args.get("autoDuck", True)),
            micro_fade_sec=float(args.get("microFadeSec", 0.025)),
        ))
    return tool_build_beat_synced_reel(args)


def tool_timeline_history(args: dict) -> dict:
    store = _get_store()
    snap_id = args.get("snapshotId") or args.get("historyId")
    env, sheet = hh_timeline_history(
        store,
        str(args.get("projectId") or ""),
        str(args.get("timelineId") or ""),
        action=str(args.get("action") or "history"),
        snapshot_id=(str(snap_id) if snap_id is not None else None),
        from_snapshot_id=args.get("fromSnapshotId"),
        to_snapshot_id=args.get("toSnapshotId"),
        other_timeline_id=args.get("otherTimelineId"),
        limit=args.get("limit", 20),
        include_diff_keys=bool(args.get("includeDiffKeys", True)),
        times_sec=args.get("timesSec"),
        width=int(args.get("width") or 420),
        out_path=args.get("outPath"),
    )
    if sheet is not None:
        return _img_res(sheet, json.dumps(env, ensure_ascii=False, indent=2))
    return _text_res(env)


def tool_audit_timeline_seams(args: dict) -> dict:
    store = _get_store()
    return _text_res(mcp_audit_timeline_seams(
        store,
        str(args.get("projectId") or ""),
        args.get("timelineId"),
        mp4_path=args.get("mp4Path"),
        out_dir=args.get("outDir"),
        cut_timestamps_sec=args.get("cutTimestampsSec"),
        window_half_sec=float(args.get("windowHalfSec") or 0.50),
        generate_strips=bool(args.get("generateStrips", False)),
        skip_macro_bridges=bool(args.get("skipMacroBridges", False)),
    ))


_NEW_TOOL_WRITE_KEYS = ("outPath", "outDir", "outMp4", "outPng", "historyDir", "previewPng")
_NEW_TOOL_READ_KEYS = (
    "videoPath",
    "incomingVideo",
    "outgoingVideo",
    "bridgeMp4",
    "exitAnchorPng",
    "entryAnchorPng",
    "referencePath",
    "targetMp4",
    "referenceMp4",
    "platePath",
    "overlayPath",
    "mp4Path",
)
_NEW_TOOL_READ_LIST_KEYS = ("cameraPaths", "previewFrames")


def _check_not_in_raw_dir(target: Path, store) -> None:
    """Reject any write/delete inside a project's read-only raw/ directory."""
    t_abs = target.resolve()
    # Check against all registered projects in the store
    try:
        for proj in store.list_projects():
            pid = proj.get("id")
            if not pid:
                continue
            try:
                p_root = store.resolve_project_root(pid).resolve()
            except Exception:
                continue
            raw_abs = (p_root / "raw").resolve()
            if t_abs == raw_abs or t_abs.is_relative_to(raw_abs):
                raise PermissionError(f"Skriveforbud brudt: 'raw/' er strengt read-only ({t_abs}).")
    except PermissionError:
        raise
    except Exception:
        pass
    # Also guard unregistered/mounted paths that contain a project raw/ directory.
    parts = t_abs.parts
    for i, part in enumerate(parts):
        if part == "raw" and i > 0:
            parent_proj = Path(*parts[:i])
            if (parent_proj / "index" / "clips_index.json").is_file() or (parent_proj / "project.json").is_file() or (parent_proj / "edits").is_dir():
                raise PermissionError(f"Skriveforbud brudt: 'raw/' er strengt read-only ({t_abs}).")


def _validate_new_tool_args(args: dict, *, store, cache_subdir: str) -> tuple[dict, Path]:
    """Enforce raw/ write protection, read_only_edits, libraryRoot containment, and workspace cache defaults."""
    safe_args = dict(args or {})
    pid = str(safe_args.get("projectId") or "").strip() or None
    if pid:
        cache_root = store.project_cache_root(pid) / cache_subdir
    else:
        cache_root = store.workspace_root / ".thumb_cache" / "_studio" / cache_subdir

    env_lib = os.environ.get("STUDIO_LIBRARY_DIR") or os.environ.get("STUDIO_LIBRARY_ROOT")
    cfg_lib = Path(env_lib).expanduser().resolve() if (env_lib and env_lib.strip()) else (Path.home() / "StudioLibrary").resolve()
    allowed_lib_roots = [cfg_lib, Path(ROOT).resolve(), store.workspace_root.resolve()]

    lib_override = safe_args.get("libraryRoot")
    if lib_override is not None and str(lib_override).strip():
        cand = Path(str(lib_override)).expanduser().resolve()
        if not any(cand.is_relative_to(ar) for ar in allowed_lib_roots):
            raise StudioToolError("PATH_OUTSIDE_ROOT", f"libraryRoot escapes allowed roots: {lib_override}")
        safe_args["libraryRoot"] = str(cand)

    base_root = store.resolve_project_root(pid).resolve() if pid else store.workspace_root.resolve()

    def _resolve_rel(raw_val: str, *, allow_outside_if_abs: bool = True) -> Path:
        p = Path(str(raw_val)).expanduser()
        if p.is_absolute():
            target = p.resolve()
            if not allow_outside_if_abs and not target.is_relative_to(base_root):
                raise StudioToolError("PATH_OUTSIDE_ROOT", f"Path escapes base root: {raw_val}")
            return target
        target = (base_root / p).resolve()
        if not target.is_relative_to(base_root):
            raise StudioToolError("PATH_OUTSIDE_ROOT", f"Path escapes project/workspace root: {raw_val}")
        return target

    for k in _NEW_TOOL_READ_KEYS:
        raw_val = safe_args.get(k)
        if raw_val is None or not str(raw_val).strip():
            continue
        safe_args[k] = str(_resolve_rel(str(raw_val)))

    for k in _NEW_TOOL_READ_LIST_KEYS:
        raw_list = safe_args.get(k)
        if not isinstance(raw_list, list):
            continue
        safe_args[k] = [
            str(_resolve_rel(str(item))) if (isinstance(item, str) and item.strip()) else item
            for item in raw_list
        ]

    for k in _NEW_TOOL_WRITE_KEYS:
        raw_val = safe_args.get(k)
        if raw_val is None or not str(raw_val).strip():
            continue
        target = _resolve_rel(str(raw_val))
        _check_not_in_raw_dir(target, store)
        if pid:
            store.assert_writable(pid, target, is_edit=True)
        safe_args[k] = str(target)

    return safe_args, cache_root


def _run_guarded_tool(tool_fn, args: dict, *, cache_subdir: str, pass_root_as_cache: bool = True, extra_kwargs: dict | None = None) -> dict:
    store = _get_store()
    try:
        safe_args, cache_root = _validate_new_tool_args(args, store=store, cache_subdir=cache_subdir)
    except StudioToolError as exc:
        return _text_res(exc.to_envelope())
    except PermissionError as exc:
        return _text_res(err_envelope("READ_ONLY_TARGET", str(exc)))
    kwargs = dict(extra_kwargs or {})
    if pass_root_as_cache:
        kwargs["root"] = cache_root.parent
    env, img = tool_fn(safe_args, **kwargs)
    if img is not None:
        return _img_res(img, json.dumps(env, ensure_ascii=False, indent=2))
    return _text_res(env)


def tool_motion_anchor(args: dict) -> dict:
    def _resolve_clip_video(project_id: str, clip_id: str) -> Path:
        store = _get_store()
        root = store.resolve_project_root(project_id)
        clip = store.load_index(project_id).by_id().get(clip_id)
        if clip is None:
            raise KeyError(f"Ukendt clip_id: '{clip_id}'")
        return resolve_project_path(root, clip.source_path if clip.source_path else clip.proxy_path)

    return _run_guarded_tool(
        run_mcp_motion_anchor,
        args,
        cache_subdir="motion_anchor",
        pass_root_as_cache=False,
        extra_kwargs={"resolve_video_fn": _resolve_clip_video},
    )


def tool_character_studio(args: dict) -> dict:
    store = _get_store()
    return _run_guarded_tool(
        run_mcp_character_studio,
        args,
        cache_subdir="character_studio",
        pass_root_as_cache=False,
        extra_kwargs={"store": store},
    )


def tool_motion_pack(args: dict) -> dict:
    return _run_guarded_tool(run_mcp_motion_pack, args, cache_subdir="motion_pack")


def tool_story_memory(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    root = store.resolve_project_root(pid)
    action = str(args.get("action") or "search").strip().lower()
    try:
        safe_args, _ = _validate_new_tool_args(args, store=store, cache_subdir="story_memory")
        if action in ("index", "assign_person", "tag"):
            store.assert_writable(pid, root / "index" / "story_memory.json", is_edit=True)
    except StudioToolError as exc:
        return _text_res(exc.to_envelope())
    except PermissionError as exc:
        return _text_res(err_envelope("READ_ONLY_TARGET", str(exc)))
    idx = store.load_index(pid) if action == "index" else None
    env, sheet_im = run_mcp_story_memory(safe_args, project_root=root, media_index=idx)
    if sheet_im is not None:
        return _img_res(sheet_im, json.dumps(env, ensure_ascii=False, indent=2))
    return _text_res(env)


def tool_flow_bridge(args: dict) -> dict:
    return _run_guarded_tool(run_mcp_flow_bridge, args, cache_subdir="flow_bridge")


def _sample_mp4_preview_frames(mp4_path: Path, out_dir: Path, ratios: tuple[float, ...] = (0.2, 0.5, 0.8)) -> list[str]:
    """Extract 3 evenly spaced preview PNGs from an MP4 for design_critic contrast & face checks."""
    import subprocess

    out_dir.mkdir(parents=True, exist_ok=True)
    dur_sec = 0.0
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(mp4_path),
            ],
            capture_output=True, text=True, timeout=15, check=True,
        )
        dur_sec = max(0.0, float(probe.stdout.strip()))
    except Exception:
        dur_sec = 0.0

    sampled: list[str] = []
    for idx, ratio in enumerate(ratios):
        t_sec = round(max(0.0, dur_sec * ratio), 3) if dur_sec > 0.0 else 0.0
        out_png = out_dir / f"critic_sample_{idx}_{int(ratio * 100)}.png"
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str(t_sec), "-i", str(mp4_path),
                "-frames:v", "1", str(out_png),
            ],
            capture_output=True, text=True, timeout=20,
        )
        if proc.returncode == 0 and out_png.is_file():
            sampled.append(str(out_png))
    return sampled


def tool_design_critic(args: dict) -> dict:
    a = dict(args or {})
    store = _get_store()
    if a.get("projectId") and a.get("timelineId") and not a.get("targetSpec"):
        try:
            tl = store.load_timeline(str(a["projectId"]), str(a["timelineId"]))
            a["targetSpec"] = tl.model_dump()
        except Exception as exc:
            return _text_res(err_envelope("TARGET_NOT_FOUND", f"Kunne ikke loade tidslinje: {exc}"))
    if a.get("mp4Path") and not a.get("previewFrames"):
        raw_mp4 = str(a["mp4Path"])
        if a.get("projectId"):
            mp4_p = resolve_project_path(store.resolve_project_root(str(a["projectId"])), raw_mp4)
            sample_dir = store.project_cache_root(str(a["projectId"])) / "design_critic" / "samples"
        else:
            mp4_p = Path(raw_mp4).expanduser().resolve()
            sample_dir = store.workspace_root / ".thumb_cache" / "_studio" / "design_critic" / "samples"
        if mp4_p.is_file():
            sampled = _sample_mp4_preview_frames(mp4_p, sample_dir)
            if sampled:
                a["previewFrames"] = sampled
    return _run_guarded_tool(run_mcp_design_critic, a, cache_subdir="design_critic")


def tool_style_pack(args: dict) -> dict:
    store = _get_store()
    action = str(args.get("action") or "list").strip().lower()
    if action == "apply" and args.get("projectId") and args.get("timelineId"):
        pid = str(args["projectId"])
        tid = str(args["timelineId"])
        try:
            safe_args, _ = _validate_new_tool_args(args, store=store, cache_subdir="style_pack")
        except StudioToolError as exc:
            return _text_res(exc.to_envelope())
        except PermissionError as exc:
            return _text_res(err_envelope("READ_ONLY_TARGET", str(exc)))
        env, _ = run_mcp_style_pack(safe_args)
        if not env.get("ok"):
            return _text_res(env)
        pack = env["data"]["pack"]
        grade = dict(pack.get("grade") or {})
        tl = store.load_timeline(pid, tid)
        tl.style_pack = pack["id"]
        if grade.get("lut"):
            tl.look_lut = str(grade["lut"])
        if grade.get("filmGrain") is not None:
            tl.film_grain = float(grade["filmGrain"])
        if grade.get("targetLufs") is not None:
            tl.target_lufs = float(grade["targetLufs"])
        store.save_timeline(pid, tid, tl)
        env["data"]["persisted"] = True
        env["data"]["projectId"] = pid
        env["data"]["timelineId"] = tid
        return _text_res(env)
    return _run_guarded_tool(run_mcp_style_pack, args, cache_subdir="style_pack")


def tool_configure_speech_chain(args: dict) -> dict:
    store = _get_store()
    pid = str(args.get("projectId") or "").strip()
    tid = str(args.get("timelineId") or "").strip()
    if not pid or not tid:
        return _text_res(err_envelope("INVALID_ARGUMENTS", "projectId og timelineId er påkrævet."))
    try:
        tl = store.load_timeline(pid, tid)
    except Exception as exc:
        return _text_res(err_envelope("TARGET_NOT_FOUND", f"Kunne ikke loade tidslinje: {exc}"))
    tl.speech_chain_enabled = bool(args.get("enabled", True))
    if args.get("targetLufs") is not None:
        tl.target_lufs = float(args["targetLufs"])
    if args.get("autoDuckMusicDb") is not None:
        tl.auto_duck_music_db = float(args["autoDuckMusicDb"])
    if args.get("roomToneGainDb") is not None:
        tl.room_tone_gain_db = float(args["roomToneGainDb"])
    if args.get("roomTonePath") is not None:
        rtp = str(args["roomTonePath"]).strip()
        tl.room_tone_path = rtp or None
    try:
        store.save_timeline(pid, tid, tl)
    except Exception as exc:
        return _text_res(err_envelope("READ_ONLY_TARGET", str(exc)))
    return _text_res(ok_envelope({
        "projectId": pid,
        "timelineId": tid,
        "speech_chain_enabled": tl.speech_chain_enabled,
        "target_lufs": tl.target_lufs,
        "auto_duck_music_db": tl.auto_duck_music_db,
        "room_tone_gain_db": tl.room_tone_gain_db,
        "room_tone_path": tl.room_tone_path,
    }))


def tool_media_sync_color(args: dict) -> dict:
    return _run_guarded_tool(run_mcp_media_sync_color, args, cache_subdir="color_match")


def tool_optical_title(args: dict) -> dict:
    store = _get_store()
    env, preview_im = mcp_optical_title(
        store,
        str(args.get("projectId") or ""),
        str(args.get("timelineId") or ""),
        action=str(args.get("action") or "list"),
        title_id=(str(args["titleId"]) if args.get("titleId") is not None else None),
        title=args.get("title"),
        time_sec=args.get("timeSec"),
        width=args.get("width"),
        out_path=args.get("outPath"),
        proxy_fast=bool(args.get("proxyFast", False)),
    )
    if preview_im is not None:
        return _img_res(preview_im, json.dumps(env, ensure_ascii=False, indent=2))
    return _text_res(env)


def tool_export_delivery(args: dict) -> dict:
    store = _get_store()
    pid = args["projectId"]
    tid = slugify(args["timelineId"])
    eff_profile = normalize_render_profile(args.get("renderProfile"))
    dual = bool(args.get("dualExport", True))

    if args.get("outPath") or not dual:
        out_res = json.loads(tool_render_timeline({**args, "renderProfile": eff_profile, "dualExport": dual})["content"][0]["text"])
        payload: dict[str, object] = {"ok": True, "renderProfile": eff_profile, "dualExport": dual, "render": out_res}
    else:
        root = store.resolve_project_root(pid)
        out_d = None
        if args.get("outDir"):
            p_od = Path(args["outDir"])
            out_d = p_od if p_od.is_absolute() else safe_subpath(root, str(p_od))
        exp = export_dual_reel(
            store,
            pid,
            tid,
            out_dir=out_d,
            preview_name=str(args.get("previewName") or "preview_med_lyd.mp4"),
            silent_name=str(args.get("silentName") or "instagram_lydloes.mp4"),
            use_originals=(bool(args["useOriginals"]) if args.get("useOriginals") is not None else None),
            use_cache=bool(args.get("useCache", True)),
            workers=int(args.get("workers", 2)),
            beat_map=args.get("beatMap"),
            render_profile=eff_profile,
            dual_export=True,
            fps=(float(args["fps"]) if args.get("fps") is not None else None),
            match_source_fps=bool(args.get("matchSourceFps", False)),
            uhd_4k=bool(args.get("uhd4k", False)),
        )
        payload = exp

    inter = args.get("interchange")
    if inter:
        fmts = inter if isinstance(inter, list) else [str(inter)]
        exports_acc: dict[str, str] = {}
        for fmt_item in fmts:
            sub = json.loads(tool_export_interchange({"projectId": pid, "timelineId": tid, "format": fmt_item})["content"][0]["text"])
            exports_acc.update(sub.get("exports") or {})
        payload["interchange"] = exports_acc
    return _text_res(payload)


# ---------- MCP værktøjs-katalog (36 tools) ----------
TOOLS = [
    ("list_projects", "Vis alle lokale og eksternt monterede CutStudio-projekter.", {"type": "object", "properties": {}}, tool_list_projects),
    ("create_project", "Opret nyt projekt eller registrér ekstern projektmappe (f.eks. bryllupsvideo).", {
        "type": "object", "required": ["name"], "properties": {
            "name": {"type": "string"}, "projectId": {"type": "string"}, "externalPath": {"type": "string"},
            "description": {"type": "string"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)}, "aspect": {"type": "string", "enum": ["16:9", "9:16", "4:5"]}, "readOnlyEdits": {"type": "boolean"},
            "overwrite": {"type": "boolean"},
        }}, tool_create_project),
    ("get_project_state", "Hent projektkonfiguration, antal råklip og alle tidslinjer.", {
        "type": "object", "required": ["projectId"], "properties": {"projectId": {"type": "string"}}}, tool_get_project_state),
    ("ingest_media", "Kør lokal ingest af raw/ (ffprobe, proxies, lydtoppe, shot-detect, valgfri Whisper/Gemini).", {
        "type": "object", "required": ["projectId"], "properties": {
            "projectId": {"type": "string"}, "subdir": {"type": "string"}, "merge": {"type": "boolean"},
            "skipWhisper": {"type": "boolean"}, "skipGemini": {"type": "boolean"}, "detectShots": {"type": "boolean"}, "forceProxy": {"type": "boolean"},
        }}, tool_ingest_media),
    ("search_clips", "Søg multimodalt i indekserede klip efter tekst, transskription, tags, orientering eller lydtoppe.", {
        "type": "object", "required": ["projectId"], "properties": {
            "projectId": {"type": "string"}, "query": {"type": "string"}, "orientation": {"type": "string"},
            "mediaType": {"type": "string"}, "minDuration": {"type": "number"}, "maxDuration": {"type": "number"},
            "hasAudio": {"type": "boolean"}, "minPeaks": {"type": "integer"}, "limit": {"type": "integer"},
        }}, tool_search_clips),
    ("list_timelines", "List alle tidslinje-versioner i et projekt inkl. eksportstatus.", {
        "type": "object", "required": ["projectId"], "properties": {"projectId": {"type": "string"}}}, tool_list_timelines),
    ("get_timeline", "Hent komplet Timeline IR + beregnede start/slut-tidskoder på V1.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {"projectId": {"type": "string"}, "timelineId": {"type": "string"}}}, tool_get_timeline),
    ("create_timeline", "Opret ny tom tidslinje (16:9 eller 9:16).", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "name": {"type": "string"},
            "version": {"type": "string"}, "aspect": {"type": "string", "enum": ["16:9", "9:16", "4:5", "1:1"]}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)}, "description": {"type": "string"},
            "audioStartOffsetMs": {"type": "integer"}, "muteMusicOnExport": {"type": "boolean"}, "silentTailMs": {"type": "integer"},
            "overwrite": {"type": "boolean"},
        }}, tool_create_timeline),
    ("upsert_segment", "Indsæt eller opdatér et V1 VideoSegment med Pydantic-validering og automatisk snapshot.", {
        "type": "object", "required": ["projectId", "timelineId", "segment"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "segment": {"type": "object"}, "insertAt": {"type": "integer"},
        }}, tool_upsert_segment),
    ("trim_segment", "Justér in/out, hastighed, J/L-cut offsets, layout eller lyd-gain på ét segment.", {
        "type": "object", "required": ["projectId", "timelineId", "segmentId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "segmentId": {"type": "string"},
            "inSec": {"type": "number"}, "outSec": {"type": "number"}, "speed": {"type": "number"},
            "layoutMode": {"type": "string"}, "audioGainDb": {"type": "number"}, "audioInOffset": {"type": "number"},
            "audioOutOffset": {"type": "number"}, "transitionIn": {"type": "string"},
            "gamma": {"type": "number"}, "brightness": {"type": "number"}, "stabilize": {"type": "boolean"},
            "zoomStart": {"type": "number"}, "zoomEnd": {"type": "number"},
            "zoomEase": {"type": "string", "enum": ["linear", "ease_in", "ease_out", "ease_in_out", "punch_in", "punch_out"]},
            "zoomAnchorX": {"type": "number"}, "zoomAnchorY": {"type": "number"},
            "speedRamp": {"type": "string", "enum": ["none", "ramp_in", "ramp_out", "pulse_dip", "burst_mid"]},
            "speedRampStrength": {"type": "number"}, "transitionDurationSec": {"type": "number"},
            "videoOverride": {"type": "string"}, "videoOverrideOffsetSec": {"type": "number"},
            "videoOverrideIsTimelineSpeed": {"type": "boolean"}, "libraryRefs": {"type": "array"}, "note": {"type": "string"},
        }}, tool_trim_segment),
    ("split_segment", "Split ét V1-segment i to præcist ved tidslinje-tidspunktet atTimelineSec.", {
        "type": "object", "required": ["projectId", "timelineId", "segmentId", "atTimelineSec"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "segmentId": {"type": "string"}, "atTimelineSec": {"type": "number"},
        }}, tool_split_segment),
    ("reorder_segments", "Skift rækkefølge af alle V1-segmenter via ordnet liste af segmentIds.", {
        "type": "object", "required": ["projectId", "timelineId", "segmentIds"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "segmentIds": {"type": "array", "items": {"type": "string"}},
        }}, tool_reorder_segments),
    ("delete_segment", "Fjern et V1-segment fra tidslinjen (bevarer snapshot til undo).", {
        "type": "object", "required": ["projectId", "timelineId", "segmentId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "segmentId": {"type": "string"},
        }}, tool_delete_segment),
    ("apply_edit_preset", f"Anvend stil-preset ({', '.join(EDIT_PRESETS)}) på hele eller dele af tidslinjen.", {
        "type": "object", "required": ["projectId", "timelineId", "preset"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "preset": {"type": "string", "enum": list(EDIT_PRESETS)},
            "segmentIds": {"type": "array", "items": {"type": "string"}},
        }}, tool_apply_edit_preset),
    ("assemble_timelines", "Saml flere godkendte scenetidslinjer til én samlet master-tidslinje med SFX- & titel-offset.", {
        "type": "object", "required": ["projectId", "outTimelineId", "scenes"], "properties": {
            "projectId": {"type": "string"}, "outTimelineId": {"type": "string"}, "scenes": {"type": "array"},
            "name": {"type": "string"}, "version": {"type": "string"}, "aspect": {"type": "string", "enum": ["16:9", "9:16", "4:5"]},
            "description": {"type": "string"}, "lookLut": {"type": "string"}, "filmGrain": {"type": "number"}, "musicClip": {"type": "object"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
        }}, tool_assemble_timelines),
    ("clone_aspect_variant", "Konvertér en tidslinje mellem 16:9 og 9:16 med automatisk layout-tilpasning.", {
        "type": "object", "required": ["projectId", "sourceTimelineId", "outTimelineId", "targetAspect"], "properties": {
            "projectId": {"type": "string"}, "sourceTimelineId": {"type": "string"}, "outTimelineId": {"type": "string"},
            "targetAspect": {"type": "string", "enum": ["16:9", "9:16", "4:5"]}, "version": {"type": "string"},
        }}, tool_clone_aspect_variant),
    ("resolve_song_guide", "Slå sangnavn op (lokal -> yt-dlp fuldt studiemaster -> officiel 30s preview fallback), mål BPM fra bølgeformen og udtræk hele sangens sektioner + anbefalede Reel-udsnit.", {
        "type": "object", "required": ["projectId", "query"], "properties": {
            "projectId": {"type": "string"}, "query": {"type": "string"},
            "scoutSections": {"type": "boolean"}, "preferFullTrack": {"type": "boolean"},
            "sectionHint": {"type": "string"},
            "startSec": {"type": ["number", "string"]}, "endSec": {"type": ["number", "string"]},
            "maxDurationSec": {"type": "number"}, "buildBeatMap": {"type": "boolean"},
            "outBeatMapPath": {"type": "string"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
        }}, tool_resolve_song_guide),
    ("analyze_music_track", "Mål indledende stilhed, BPM, beat-grid, bars, stærke accenter, 2s RMS-kurve eller byg komplet beat_map.json v1.0 fra lokal fil eller songQuery.", {
        "type": "object", "required": ["projectId"], "properties": {
            "projectId": {"type": "string"}, "audioPath": {"type": "string"}, "songQuery": {"type": "string"},
            "sectionHint": {"type": "string"}, "preferFullTrack": {"type": "boolean"},
            "targetBpm": {"type": "number"}, "autoSkipSilence": {"type": "boolean"},
            "startSec": {"type": ["number", "string"]}, "endSec": {"type": ["number", "string"]}, "maxDurationSec": {"type": "number"},
            "pacing": {"type": "string", "enum": ["auto", "1_beat", "2_beats", "slow"]}, "minPeakClipSec": {"type": "number"},
            "autoBpm": {"type": "boolean"}, "autoAnchor": {"type": "boolean"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
            "outBeatMapPath": {"type": "string"}, "exportAudioPath": {"type": "string"},
        }}, tool_analyze_music_track),
    ("build_beat_synced_reel", "Byg beat-synced 9:16 Instagram Reel-tidslinje ud fra beat_map.json og CelStudio manifest (med valgfri dobbelt eksport).", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "beatMap": {"type": "object"}, "beatMapPath": {"type": "string"},
            "celManifestPath": {"type": "string"}, "direction": {"type": "object"}, "directionPath": {"type": "string"},
            "clipIds": {"type": "array", "items": {"type": "string"}},
            "audioPath": {"type": "string"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
            "aspect": {"type": "string", "enum": ["9:16", "4:5", "1:1", "16:9"]},
            "layoutMode": {"type": "string", "enum": ["fill", "postcard", "fit", "split_2h", "split_2v", "grid_2x2", "frame_4x3"]},
            "handlePreSec": {"type": "number"}, "autoIngestCelClips": {"type": "boolean"},
            "dualExport": {"type": "boolean"}, "outDir": {"type": "string"},
            "previewName": {"type": "string"}, "silentName": {"type": "string"},
            "useOriginals": {"type": "boolean"}, "useCache": {"type": "boolean"}, "workers": {"type": "integer"},
        }}, tool_build_beat_synced_reel),
    ("set_audio_track", "Tilføj/opdatér lydklip på A1 (vo), A2 (sfx — også 'preset:whoosh' m.fl.) eller A3 (music).", {
        "type": "object", "required": ["projectId", "timelineId", "track", "clip"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "track": {"type": "string", "enum": ["vo", "sfx", "music"]}, "clip": {"type": "object"},
        }}, tool_set_audio_track),
    ("auto_duck_music", "Beregn automatisk bløde volume_keyframes på A3-musik over voiceover, boosted reallyd eller vinduer.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "musicId": {"type": "string"},
            "duckDb": {"type": "number"}, "rampSec": {"type": "number"}, "windows": {"type": "array"},
        }}, tool_auto_duck_music),
    ("add_title_card", "Tilføj eller opdatér V2-titelkort (kapitel- eller overlay-tekst).", {
        "type": "object", "required": ["projectId", "timelineId", "card"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "card": {"type": "object"},
        }}, tool_add_title_card),
    ("add_web_overlay", "Tilføj eller opdatér deterministisk V2 HTML/SVG motion overlay (post-grade, content-addressed cache, studio:// URIs).", {
        "type": "object", "required": ["projectId", "timelineId", "overlay"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "overlay": {"type": "object"},
        }}, tool_add_web_overlay),
    ("inspect_cut_strip", "Render 12-frame kontaktark omkring tidspunkt (returnerer inline PNG til visuel inspektion).", {
        "type": "object", "required": ["projectId", "clipId", "centerSec"], "properties": {
            "projectId": {"type": "string"}, "clipId": {"type": "string"}, "centerSec": {"type": "number"},
            "stepSec": {"type": "number"}, "count": {"type": "integer"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)}, "crop": {"type": "object"},
        }}, tool_inspect_cut_strip),
    ("compare_cut_transition", "Sidestil udgangsframe A og indgangsframe B i inline PNG til match-cut vurdering.", {
        "type": "object", "required": ["projectId", "clipA", "timeA", "clipB", "timeB"], "properties": {
            "projectId": {"type": "string"}, "clipA": {"type": "string"}, "timeA": {"type": "number"},
            "clipB": {"type": "string"}, "timeB": {"type": "number"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)}, "cropA": {"type": "object"}, "cropB": {"type": "object"},
        }}, tool_compare_cut_transition),
    ("render_timeline_storyboard", "Render visuelt storyboard-kontaktark af hele tidslinjen (inline PNG).", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "maxThumbs": {"type": "integer"}, "cols": {"type": "integer"},
        }}, tool_render_timeline_storyboard),
    ("extract_frame_anchor", "Udtræk reference-frame (inline PNG) + farvepalet/lysprofil til match cut eller Google Flow.", {
        "type": "object", "required": ["projectId"], "properties": {
            "projectId": {"type": "string"}, "clipId": {"type": "string"}, "timeSec": {"type": "number"}, "outRelPath": {"type": "string"},
            "timelineId": {"type": "string"}, "segmentId": {"type": "string"}, "createBridgeSpan": {"type": "boolean"}, "spanId": {"type": "string"}, "libraryRoot": {"type": "string"},
        }}, tool_extract_frame_anchor),
    ("build_interview_cut", "Byg stramme J-cut interview-segmenter ud fra Whisper-transskription eller tidsspand.", {
        "type": "object", "required": ["projectId", "timelineId", "selections"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "selections": {"type": "array"},
            "jCutSec": {"type": "number"}, "layoutMode": {"type": "string"}, "sceneName": {"type": "string"}, "append": {"type": "boolean"},
        }}, tool_build_interview_cut),
    ("track_video_point", "Track et punkt i real-life video (2D NCC) og returnér motion-keyframes.", {
        "type": "object", "required": ["projectId", "clipId", "xNorm", "yNorm"], "properties": {
            "projectId": {"type": "string"}, "clipId": {"type": "string"}, "xNorm": {"type": "number"}, "yNorm": {"type": "number"},
            "fps": {"type": "integer"}, "maxFrames": {"type": "integer"},
        }}, tool_track_video_point),
    ("build_freeze_sketch", "Skab en akvarel/blæk Freeze-Sketch MP4 fra en valgt videoramme klar som video_override.", {
        "type": "object", "required": ["projectId", "clipId", "atSec"], "properties": {
            "projectId": {"type": "string"}, "clipId": {"type": "string"}, "atSec": {"type": "number"},
            "holdSec": {"type": "number"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)}, "caption": {"type": "string"}, "outRelPath": {"type": "string"},
        }}, tool_build_freeze_sketch),
    ("validate_timeline_qa", "Kør pre-render QA-gate (manglende filer, jump-cuts, Safe Zones, indledende musikstilhed, paritet).", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "siblingTimelineId": {"type": "string"},
        }}, tool_validate_timeline_qa),
    ("undo_or_diff_timeline", "Ikke-destruktiv snapshot-historik ('history', 'undo', 'rollback', 'prune_history') samt strukturel ('diff') og multimodal visuel diff ('visual_diff').", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "action": {"type": "string", "enum": ["diff", "undo", "rollback", "history", "visual_diff", "prune_history"]},
            "otherTimelineId": {"type": "string"}, "snapshotId": {"type": "string"},
            "fromSnapshotId": {"type": "string"}, "toSnapshotId": {"type": "string"},
            "limit": {"type": "integer"}, "timesSec": {"type": "array", "items": {"type": "number"}},
            "width": {"type": "integer"}, "outPath": {"type": "string"},
            "maxSnapshots": {"type": "integer"}, "maxHistoryMb": {"type": "integer"}, "allTimelines": {"type": "boolean"},
        }}, tool_undo_or_diff_timeline),
    ("render_timeline", "Render tidslinje til 24/25/30 fps H.264 MP4 med content-addressed segment-cache og parallel eksekvering.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "useOriginals": {"type": "boolean"},
            "renderProfile": {"type": "string", "enum": ["proxy", "master"], "default": "master"},
            "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
            "matchSourceFps": {"type": "boolean"},
            "uhd4k": {"type": "boolean"},
            "useCache": {"type": "boolean"}, "workers": {"type": "integer"}, "targetLufs": {"type": "number"},
            "muteMusicOnExport": {"type": "boolean"}, "audioStartOffsetMs": {"type": "integer"},
            "silentTailMs": {"type": "integer"}, "stripAudio": {"type": "boolean"},
            "dualExport": {"type": "boolean"}, "outPath": {"type": "string"}, "silentOutPath": {"type": "string"},
        }}, tool_render_timeline),
    ("export_interchange", "Eksportér tidslinje til FCPXML 1.10 (DaVinci Resolve m/volume-keyframes, titler & markers), OTIO og/eller SRT undertekster.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "format": {"type": "string", "enum": ["fcpxml", "otio", "srt", "both", "all"]},
        }}, tool_export_interchange),
    ("studio_library", "Administrér Shared Studio Library (~/StudioLibrary) inkl. delte overlay-skabeloner på tværs af CutStudio og CelStudio samt resource-status.", {
        "type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": ["status", "list", "get", "upsert", "delete", "resolve", "list_overlays", "get_overlay", "upsert_overlay", "delete_overlay", "prune_cache"]},
            "assetType": {"type": "string", "enum": list(ASSET_TYPES)},
            "assetId": {"type": "string"}, "templateId": {"type": "string"}, "entryHtml": {"type": "string"},
            "projectId": {"type": "string"}, "payload": {"type": "object"},
            "query": {"type": "string"}, "uri": {"type": "string"},
            "copyMedia": {"type": "boolean"}, "resolvePaths": {"type": "boolean"}, "libraryRoot": {"type": "string"},
            "maxOverlayCacheMb": {"type": "integer"}, "maxHistoryMb": {"type": "integer"},
        }}, tool_studio_library),
    ("bridge_span", "Tovejs BridgeSpan-kontrakt mellem CutStudio og CelStudio (export, import, status, list, batch_export, batch_status, batch_import) m. SHA-256 cache-invalidering.", {
        "type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": ["export", "import", "status", "list", "batch_export", "batch_status", "batch_import"]},
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "segmentId": {"type": "string"},
            "segmentIds": {"type": "array", "items": {"type": "string"}}, "planId": {"type": "string"},
            "spanId": {"type": "string"}, "spanIds": {"type": "array", "items": {"type": "string"}},
            "batchId": {"type": "string"}, "anchorAt": {"type": "string", "enum": ["in", "mid", "out"]},
            "allowFpsConvert": {"type": "boolean"}, "allowPartial": {"type": "boolean"},
            "status": {"type": "string"}, "libraryRoot": {"type": "string"},
        }}, tool_bridge_span),
    ("narrative_plan", "CutStudio v2.1 narrativ planlægning (akter, beats, pacing, B-roll & bridge inserts) m. idempotent tidslinje-kompilering & genoptagelig pipeline.", {
        "type": "object", "required": ["action", "projectId"], "properties": {
            "action": {"type": "string", "enum": ["create", "get", "list", "upsert_beat", "compile_timeline", "run_pipeline", "pipeline_status"]},
            "projectId": {"type": "string"}, "planId": {"type": "string"}, "timelineId": {"type": "string"},
            "title": {"type": "string"}, "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
            "aspect": {"type": "string", "enum": ["16:9", "9:16", "4:5"]}, "plan": {"type": "object"},
            "actId": {"type": "string"}, "actTitle": {"type": "string"}, "beat": {"type": "object"},
            "preserveBridges": {"type": "boolean"}, "autoDuck": {"type": "boolean"}, "microFadeSec": {"type": "number"},
            "libraryRoot": {"type": "string"}, "resume": {"type": "boolean"}, "maxQaRetries": {"type": "integer"},
            "runCritic": {"type": "boolean"}, "criticBackend": {"type": "string", "enum": ["auto", "ollama", "heuristic"]},
            "workers": {"type": "integer"},
        }}, tool_narrative_plan),
    ("dialogue_edit", "Transskriptionsdrevet dialogklipning (search_soundbites, assemble_dialogue, cover_with_broll) med A1-udtræk og 0 dobbelt-lyd.", {
        "type": "object", "required": ["action", "projectId"], "properties": {
            "action": {"type": "string", "enum": ["search_soundbites", "assemble_dialogue", "cover_with_broll"]},
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "query": {"type": "string"},
            "clipId": {"type": "string"}, "minDuration": {"type": "number"}, "limit": {"type": "integer"},
            "selections": {"type": "array"}, "jCutSec": {"type": "number"}, "layoutMode": {"type": "string"},
            "sceneName": {"type": "string"}, "brollCovers": {"type": "array"}, "append": {"type": "boolean"},
            "segmentId": {"type": "string"}, "brollClipId": {"type": "string"}, "brollInSec": {"type": "number"},
            "coverOffsetSec": {"type": "number"}, "coverDurationSec": {"type": "number"}, "microFadeSec": {"type": "number"},
        }}, tool_dialogue_edit),
    ("narrative_qa", "Deterministisk narrativ & teknisk QA (uafsluttede BridgeSpans, dead air, flash frames, clipping, studio://-refs) & begrænset auto_fix.", {
        "type": "object", "required": ["action", "projectId", "timelineId"], "properties": {
            "action": {"type": "string", "enum": ["validate", "auto_fix", "visual_critic"]},
            "projectId": {"type": "string"}, "timelineId": {"type": "string"}, "planId": {"type": "string"},
            "libraryRoot": {"type": "string"}, "maxRetries": {"type": "integer"},
            "deadAirThresholdSec": {"type": "number"}, "maxUncoveredDialogueSec": {"type": "number"},
            "strictFlashFrames": {"type": "boolean"},
            "mp4Path": {"type": "string"}, "sampleCount": {"type": "integer"},
            "backend": {"type": "string", "enum": ["auto", "ollama", "heuristic"]},
            "model": {"type": "string"}, "minScore": {"type": "number"},
        }}, tool_narrative_qa),
    ("portal_chain", "Konfigurér eller inspicér kontinuerlig 'infinite portal zoom'-sekvens (configure, preflight_sheet, transition_strip).", {
        "type": "object", "required": ["action", "projectId", "timelineId"], "properties": {
            "action": {"type": "string", "enum": ["configure", "preflight_sheet", "transition_strip"]},
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "portalChain": {"type": "object"}, "skipMacroBridges": {"type": "boolean"},
        }}, tool_portal_chain),
    ("motion_anchor", "Universal MotionAnchor (motion_anchor/1.0): samlet point/planar tracking, Apple Vision person-matte, dybde & light-wrap til live-action okklusion m. 3-frame kontaktark.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["create", "preview", "get", "list", "delete"], "default": "list"},
            "anchorId": {"type": "string"}, "projectId": {"type": "string"}, "clipId": {"type": "string"},
            "videoPath": {"type": "string"}, "mode": {"type": "string", "enum": ["point", "planar"], "default": "point"},
            "xNorm": {"type": "number"}, "yNorm": {"type": "number"},
            "p1Norm": {"type": "array", "items": {"type": "number"}},
            "p2Norm": {"type": "array", "items": {"type": "number"}},
            "occlusionMode": {"type": "string", "enum": ["none", "person_matte", "depth", "person_and_depth"], "default": "person_matte"},
            "trackFps": {"type": "integer", "default": 12}, "maxFrames": {"type": "integer", "default": 90},
            "strideFrames": {"type": "integer", "default": 2},
            "depthPlane": {"type": "number"}, "depthSoftness": {"type": "number"},
            "featherPx": {"type": "number"}, "invertOcclusion": {"type": "boolean"},
            "lightWrapEnabled": {"type": "boolean"}, "lightWrapStrength": {"type": "number"},
            "lightWrapSigmaPx": {"type": "number"}, "matchLighting": {"type": "boolean"},
            "lightingStrength": {"type": "number"}, "overlayPath": {"type": "string"},
            "titleText": {"type": "string"}, "outPath": {"type": "string"}, "query": {"type": "string"},
            "name": {"type": "string"}, "description": {"type": "string"},
            "resolvePaths": {"type": "boolean"}, "libraryRoot": {"type": "string"},
        }}, tool_motion_anchor),
    ("character_studio", "StudioLibrary karakter-bro (character_rig/1.0): list, hent, preview og placér tegnede karakterer på tidslinje-segmenter m. valgfri MotionAnchor okklusion.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["list", "get", "preview", "place_on_timeline"], "default": "list"},
            "characterId": {"type": "string"}, "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "segmentId": {"type": "string"}, "pose": {"type": "string", "default": "idle"},
            "startSec": {"type": "number", "default": 0.0}, "durationSec": {"type": "number", "default": 2.0},
            "scale": {"type": "number", "default": 0.45},
            "xNorm": {"type": "number", "default": 0.5}, "yNorm": {"type": "number", "default": 0.72},
            "motionAnchorId": {"type": "string"}, "matchLighting": {"type": "boolean", "default": True},
            "contactShadow": {"type": "boolean", "default": True},
            "query": {"type": "string"}, "resolvePaths": {"type": "boolean"}, "libraryRoot": {"type": "string"},
        }}, tool_character_studio),
    ("motion_pack", "MotionPack 2.0 (motion_pack/2.0): multi-layer HTML/SVG/Canvas/GLSL-shader kompositioner bundet deterministisk til audio-envelopes og MotionAnchor m. 3-frame kontaktark.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["presets", "create", "preview", "render", "get", "list", "delete"], "default": "presets"},
            "packId": {"type": "string"}, "pack": {"type": "object"},
            "width": {"type": "integer", "default": 540}, "height": {"type": "integer", "default": 960},
            "fps": {"type": "integer", "enum": list(ALLOWED_FPS), "default": 24},
            "durationMs": {"type": "number", "default": 2000},
            "beatMap": {"type": "object"}, "audioEnvelopes": {"type": "object"},
            "motionAnchor": {"type": ["string", "object"]},
            "preferChrome": {"type": "boolean", "default": True},
            "outDir": {"type": "string"}, "query": {"type": "string"}, "libraryRoot": {"type": "string"},
        }}, tool_motion_pack),
    ("story_memory", "StoryMemory (story_memory/1.0): indeksér klip, person-klynger, søg og byg historie-skitse m. kontaktark.", {
        "type": "object", "required": ["projectId"], "properties": {
            "projectId": {"type": "string"},
            "action": {"type": "string", "enum": ["index", "search", "list_persons", "name_person", "assemble_outline"]},
            "query": {"type": "string"}, "prompt": {"type": "string"},
            "person": {"type": "string"}, "personId": {"type": "string"}, "name": {"type": "string"},
            "mood": {"type": "string"}, "quote": {"type": "string"}, "limit": {"type": "integer"},
            "targetDurationSec": {"type": "number"}, "runWhisper": {"type": "boolean"},
        }}, tool_story_memory),
    ("flow_bridge", "Flow-bro orkestrator (flow_bridge/1.0): BT.709 ankre, sømkalibrering og <0.5px seam_metrics.json.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["prepare", "calibrate", "verify", "run_all"]},
            "incomingVideo": {"type": "string"}, "outgoingVideo": {"type": "string"},
            "bridgeMp4": {"type": "string"}, "exitAnchorPng": {"type": "string"},
            "entryAnchorPng": {"type": "string"}, "targetFps": {"type": "number"},
            "matchGrain": {"type": "boolean"}, "maxJumpPx": {"type": "number"},
            "outDir": {"type": "string"}, "outMp4": {"type": "string"},
        }}, tool_flow_bridge),
    ("design_critic", "Design-Critic (design_critic/1.0): rigtig tidslinje/rendered-frame 360px/kontrast/læsetid/Vision-ansigt/pacing QA, RFC 6902, maks. 3 runder m. rollback.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["critique", "autofix", "rollback"]},
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "targetSpec": {"type": "object"},
            "mp4Path": {"type": "string"},
            "previewFrames": {"type": "array", "items": {"type": "string"}},
            "mobileWidth": {"type": "integer"}, "maxIterations": {"type": "integer"},
            "targetScore": {"type": "number"}, "historyDir": {"type": "string"}, "round": {"type": "integer"},
        }}, tool_design_critic),
    ("style_pack", "Stilpakker (style_pack/1.0): 3 packs, fælles motion_pack/2.0-renderer, 3-frame sheet, Lookbook A/B og persistens på tidslinje.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["list", "get", "preview_sheet", "lookbook_ab", "apply"]},
            "packId": {"type": "string"}, "packA": {"type": "string"}, "packB": {"type": "string"},
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "title": {"type": "string"}, "subtitle": {"type": "string"}, "platePath": {"type": "string"},
            "preferChrome": {"type": "boolean", "default": True}, "outPng": {"type": "string"},
        }}, tool_style_pack),
    ("configure_speech_chain", "Tænd/sluk og konfigurér CutStudios tale-lydkæde (highpass 80Hz, afftdn, EQ, -16 LUFS, auto-ducking & room tone) på en tidslinje.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "enabled": {"type": "boolean", "default": True},
            "targetLufs": {"type": "number"}, "autoDuckMusicDb": {"type": "number"},
            "roomToneGainDb": {"type": "number"}, "roomTonePath": {"type": "string"},
        }}, tool_configure_speech_chain),
    ("media_sync_color", "Flerkamera FFT-lydsynk og CIE LAB farvematch m. før/efter preview.", {
        "type": "object", "properties": {
            "action": {"type": "string", "enum": ["sync", "color_match"]},
            "referencePath": {"type": "string"}, "cameraPaths": {"type": "array", "items": {"type": "string"}},
            "targetMp4": {"type": "string"}, "referenceMp4": {"type": "string"},
            "outMp4": {"type": "string"}, "strength": {"type": "number"}, "matchGrain": {"type": "boolean"},
        }}, tool_media_sync_color),
]

FULL_TOOLS = TOOLS

COMPACT_TOOLS = [
    ("assemble_timeline", "Saml en CutStudio-tidslinje (beat_synced, scene_timed fra direction/directionPath, narrativ plan eller del-tidslinjer) i proxy/master.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "mode": {"type": "string", "enum": ["auto", "beat_synced", "scene_timed", "narrative", "assemble_timelines"], "default": "auto"},
            "direction": {"type": "object"}, "directionPath": {"type": "string"},
            "beatMap": {"type": "object"}, "beatMapPath": {"type": "string"},
            "celManifestPath": {"type": "string"}, "clipIds": {"type": "array", "items": {"type": "string"}},
            "audioPath": {"type": "string"}, "fps": {"type": "integer", "enum": list(ALLOWED_FPS)},
            "aspect": {"type": "string", "enum": ["9:16", "16:9", "4:5", "1:1"]},
            "layoutMode": {"type": "string"}, "handlePreSec": {"type": "number"},
            "autoIngestCelClips": {"type": "boolean"}, "planId": {"type": "string"}, "scenes": {"type": "array"},
            "renderProfile": {"type": "string", "enum": ["proxy", "master"], "default": "master"},
            "dualExport": {"type": "boolean"}, "outDir": {"type": "string"},
        }}, tool_assemble_timeline),
    ("validate_timeline_qa", "Kør pre-render QA (flash-frames, jump-cuts, audio-clipping, WebOverlays & universal_ig_2026 Safe Zones).", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "siblingTimelineId": {"type": "string"},
            "safeZoneProfile": {"type": "string", "default": "universal_ig_2026"},
            "renderProfile": {"type": "string", "enum": ["proxy", "master"]},
        }}, tool_validate_timeline_qa),
    ("export_delivery", "Eksportér tidslinje (dual_export preview_med_lyd + instagram_lydloes eller single med lyd) i proxy/master + evt. FCPXML/OTIO/SRT.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "renderProfile": {"type": "string", "enum": ["proxy", "master"], "default": "master"},
            "fps": {"type": "number", "enum": list(ALLOWED_FPS)},
            "matchSourceFps": {"type": "boolean"},
            "uhd4k": {"type": "boolean"},
            "dualExport": {"type": "boolean", "default": True},
            "outDir": {"type": "string"}, "outPath": {"type": "string"}, "silentOutPath": {"type": "string"},
            "previewName": {"type": "string"}, "silentName": {"type": "string"},
            "useOriginals": {"type": "boolean"}, "useCache": {"type": "boolean"}, "workers": {"type": "integer"},
            "targetLufs": {"type": "number"}, "muteMusicOnExport": {"type": "boolean"},
            "audioStartOffsetMs": {"type": "integer"}, "silentTailMs": {"type": "integer"},
            "stripAudio": {"type": "boolean"},
            "interchange": {"type": ["string", "array"]},
        }}, tool_export_delivery),
    ("timeline_history", "Headless historik, undo, rollback og visual_diff med standard ok/error-envelope.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "action": {"type": "string", "enum": ["history", "undo", "rollback", "visual_diff"], "default": "history"},
            "snapshotId": {"type": "string"}, "historyId": {"type": "string"},
            "fromSnapshotId": {"type": "string"}, "toSnapshotId": {"type": "string"},
            "otherTimelineId": {"type": "string"}, "limit": {"type": "integer", "default": 20},
            "includeDiffKeys": {"type": "boolean", "default": True},
            "timesSec": {"type": "array", "items": {"type": "number"}},
            "width": {"type": "integer"}, "outPath": {"type": "string"},
        }}, tool_timeline_history),
    ("audit_timeline_seams", "BT.709 søm-QA for alle V1-klipskift og portal_chain; skriver seam_metrics.json.", {
        "type": "object", "required": ["projectId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "mp4Path": {"type": "string"}, "outDir": {"type": "string"},
            "cutTimestampsSec": {"type": "array", "items": {"type": "number"}},
            "windowHalfSec": {"type": "number"}, "generateStrips": {"type": "boolean"},
            "skipMacroBridges": {"type": "boolean"},
        }}, tool_audit_timeline_seams),
    next(t for t in FULL_TOOLS if t[0] == "motion_anchor"),
    next(t for t in FULL_TOOLS if t[0] == "character_studio"),
    next(t for t in FULL_TOOLS if t[0] == "motion_pack"),
    next(t for t in FULL_TOOLS if t[0] == "story_memory"),
    next(t for t in FULL_TOOLS if t[0] == "flow_bridge"),
    next(t for t in FULL_TOOLS if t[0] == "design_critic"),
    next(t for t in FULL_TOOLS if t[0] == "style_pack"),
    next(t for t in FULL_TOOLS if t[0] == "configure_speech_chain"),
    next(t for t in FULL_TOOLS if t[0] == "media_sync_color"),
    ("optical_title", "Tilføj, ret, slet, list eller preview én frame af V2 Optical Title (16mm) med standard ok/error-envelope.", {
        "type": "object", "required": ["projectId", "timelineId"], "properties": {
            "projectId": {"type": "string"}, "timelineId": {"type": "string"},
            "action": {"type": "string", "enum": ["list", "add", "edit", "delete", "preview"], "default": "list"},
            "titleId": {"type": "string"}, "title": {"type": "object"},
            "timeSec": {"type": "number"}, "width": {"type": "integer"},
            "outPath": {"type": "string"}, "proxyFast": {"type": "boolean"},
        }}, tool_optical_title),
]

PRODUCTION_TOOLS = [
    *COMPACT_TOOLS,
    next(t for t in FULL_TOOLS if t[0] == "create_project"),
    next(t for t in FULL_TOOLS if t[0] == "ingest_media"),
]

TOOL_MAP = {name: fn for name, _, _, fn in [*FULL_TOOLS, *COMPACT_TOOLS, *PRODUCTION_TOOLS]}


def _active_tools_for_profile() -> list[tuple]:
    profile = os.environ.get("STUDIO_MCP_PROFILE", "production").strip().lower()
    if profile == "full":
        return FULL_TOOLS
    if profile == "compact":
        return COMPACT_TOOLS
    return PRODUCTION_TOOLS


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict) -> dict | None:
    mid = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized" or mid is None:
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "initialize":
        proto = params.get("protocolVersion") or "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cutstudio", "version": __version__},
            },
        }
    if method == "tools/list":
        active = _active_tools_for_profile()
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "tools": [{"name": n, "description": d, "inputSchema": s} for n, d, s, _ in active]
            },
        }
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = TOOL_MAP.get(name)
        if not fn:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Ukendt værktøj: {name}"}}
        try:
            res = fn(args)
            return {"jsonrpc": "2.0", "id": mid, "result": res}
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"isError": True, "content": [{"type": "text", "text": f"Fejl: {e}"}]},
            }
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Ukendt metode: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}})
            continue
        resp = handle_request(req)
        if resp is not None:
            _send(resp)


if __name__ == "__main__":
    main()
