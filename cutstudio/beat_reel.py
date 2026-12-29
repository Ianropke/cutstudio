"""CutStudio Beat-Synced Reel Builder (beat_map.json v1.0 -> handle-aware Timeline + Dual Export)."""

from __future__ import annotations

import copy
import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

from cutstudio.beats import snap_to_nearest_beat
from cutstudio.direction import normalize_render_profile, validate_direction
from cutstudio.project_store import ProjectStore, safe_subpath, slugify
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import (
    AudioClip,
    ClipEntry,
    FrameEchoConfig,
    Marker,
    StutterEvent,
    Timeline,
    VideoSegment,
    WebOverlay,
    aspect_dimensions,
    quantize_to_fps,
)
from cutstudio.studio_fabric import validate_fps

_SUPPORTED_TRANSITIONS = {
    "cut", "whip_left", "whip_right", "dip_cream", "dissolve",
    "flash_white", "flash_invert", "dip_black", "zoom_in", "smooth_left", "smooth_right", "hblur",
}


def load_beat_map(beat_map_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Indlæs og validér et beat_map.json v1.0 objekt."""
    if isinstance(beat_map_or_path, dict):
        data = dict(beat_map_or_path)
    else:
        p = Path(beat_map_or_path)
        if not p.exists():
            raise FileNotFoundError(f"beat_map.json ikke fundet: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))

    for req in ("beats_sec", "segments", "duration_sec"):
        if req not in data:
            raise ValueError(f"Ugyldigt beat_map.json: mangler feltet '{req}'.")
    if not data["segments"]:
        raise ValueError("Ugyldigt beat_map.json: 'segments' er tom.")
    return data


def snap_timeline_to_beats(
    timeline: Timeline,
    beats_sec: list[float],
    max_shift_sec: float = 0.25,
) -> Timeline:
    """Snappér V1-segmenters slut-klippepunkter til nærmeste kvantiserede beat inden for kildegrænser."""
    if not beats_sec or not timeline.v1_segments:
        return timeline
    fps = timeline.fps
    data = timeline.model_dump()
    segs = data["v1_segments"]
    cursor = 0.0
    prev_dur = 0.0
    for idx, seg in enumerate(segs):
        dur = quantize_to_fps((seg["out_sec"] - seg["in_sec"]) / max(0.05, seg["speed"]), fps)
        ov = 0.0
        if idx > 0 and seg["transition_in"] != "cut":
            ov = quantize_to_fps(min(seg["transition_duration_sec"], prev_dur * 0.4, dur * 0.4), fps)
        start = quantize_to_fps(max(0.0, cursor - ov), fps)
        raw_end = quantize_to_fps(start + dur, fps)
        snapped_end = snap_to_nearest_beat(raw_end, beats_sec, max_shift_sec=max_shift_sec)
        snapped_end = quantize_to_fps(snapped_end, fps)
        if idx < len(segs) - 1 and snapped_end > start + max(0.25, 4.0 / fps):
            new_tl_dur = snapped_end - start
            seg["out_sec"] = round(seg["in_sec"] + new_tl_dur * seg["speed"], 4)
            end = snapped_end
        else:
            end = raw_end
        cursor = end
        prev_dur = quantize_to_fps(end - start, fps)
    return Timeline.model_validate(data)


def _parse_fps_str(r_frame_rate: str | None, fallback: float = 30.0) -> float:
    if not r_frame_rate:
        return fallback
    if "/" in r_frame_rate:
        num, den = r_frame_rate.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d else fallback
        except ValueError:
            return fallback
    try:
        return float(r_frame_rate)
    except ValueError:
        return fallback


def plan_reel_segments(
    beat_map: dict[str, Any] | None,
    clip_entries: list[dict[str, Any]],
    *,
    fps: int = 30,
    default_handle_pre_sec: float = 0.25,
    layout_mode: str = "fill",
    clip_order: list[str] | None = None,
    dir_keep_ambient: bool = False,
    ambient_gain_db: float = -8.0,
    pacing_mode: str = "beat_synced",
) -> list[VideoSegment]:
    """Omsæt beat_map.segments (eller scene_timed sekvens) til VideoSegmenter med handle-forbrug og nul akkumuleret drift."""
    if not clip_entries:
        raise ValueError("Ingen klip angivet til plan_reel_segments.")

    by_id = {c["clip_id"]: c for c in clip_entries}
    ordered_clips = (
        [by_id[cid] for cid in clip_order if cid in by_id]
        if clip_order
        else list(clip_entries)
    )
    if not ordered_clips:
        ordered_clips = list(clip_entries)

    bm_dict = beat_map if isinstance(beat_map, dict) else {}
    bsegs = list(bm_dict.get("segments") or [])
    if not bsegs:
        cur_t = 0.0
        bsegs = []
        for idx_c, ent in enumerate(ordered_clips):
            if ent.get("target_duration_sec") is not None:
                d_s = max(0.3, float(ent["target_duration_sec"]))
            elif ent.get("target_duration_ms") is not None:
                d_s = max(0.3, float(ent["target_duration_ms"]) / 1000.0)
            elif ent.get("trim_end_sec") is not None:
                d_s = max(0.3, float(ent["trim_end_sec"]) - float(ent.get("trim_start_sec", 0.0) or 0.0))
            else:
                d_s = max(0.3, float(ent.get("duration_sec") or 3.0))
            bsegs.append({
                "start_sec": round(cur_t, 4),
                "end_sec": round(cur_t + d_s, 4),
                "energy_tier": "rising",
                "section_label": f"scene_{idx_c + 1:02d}",
                "recommended_transition": "cut",
            })
            cur_t += d_s
    v1_segments: list[VideoSegment] = []
    prev_dur = 0.0

    for idx, bseg in enumerate(bsegs):
        entry = ordered_clips[idx % len(ordered_clips)]
        clip_id = str(entry["clip_id"])
        clip_dur = float(entry.get("duration_sec") or 0.0)
        is_image = entry.get("media_type") == "image"
        pre_h = float(entry.get("handle_pre_sec", default_handle_pre_sec))

        t_start = quantize_to_fps(float(bseg.get("start_sec", 0.0)), fps)
        t_end = quantize_to_fps(float(bseg.get("end_sec", t_start + 1.0)), fps)
        if pacing_mode == "scene_timed":
            if entry.get("target_duration_sec") is not None:
                t_end = t_start + float(entry["target_duration_sec"])
            elif entry.get("target_duration_ms") is not None:
                t_end = t_start + float(entry["target_duration_ms"]) / 1000.0
        active_dur = quantize_to_fps(max(4.0 / fps, t_end - t_start), fps)

        tier = str(bseg.get("energy_tier") or "rising")
        sec_lbl = str(bseg.get("section_label") or "buildup")
        is_lm = bool(bseg.get("is_sync_landmark", False))

        raw_trans = str((entry.get("cut_fx") or {}).get("transition_in") or bseg.get("recommended_transition") or "cut")
        trans_in = raw_trans if raw_trans in _SUPPORTED_TRANSITIONS else "cut"
        if idx == 0 or (is_lm and not (entry.get("cut_fx") or {}).get("transition_in")):
            trans_in = "cut"

        # Energistyret transition-varighed & eksakt drift-kompensation mod xfade-overlap
        if trans_in != "cut":
            req_ov = float(bseg.get("transition_duration_sec") or (0.30 if tier == "low" else (0.18 if tier == "rising" else 0.12)))
            max_ov = min(req_ov, prev_dur * 0.4, active_dur * 0.4)
            eff_ov = quantize_to_fps(max(0.0, max_ov), fps)
            if eff_ov < 0.06:
                trans_in = "cut"
                eff_ov = 0.0
        else:
            eff_ov = 0.0

        target_tl_dur = quantize_to_fps(active_dur + eff_ov, fps)

        if is_image:
            in_sec = 0.0
            out_sec = round(target_tl_dur, 4)
        else:
            if entry.get("trim_start_sec") is not None:
                in_sec = round(max(0.0, float(entry["trim_start_sec"])), 4)
            elif eff_ov > 0.0 and pre_h >= eff_ov:
                in_sec = round(pre_h - eff_ov, 4)
            else:
                in_sec = round(max(0.0, min(pre_h, max(0.0, clip_dur - target_tl_dur))), 4)
            max_end = float(entry["trim_end_sec"]) if entry.get("trim_end_sec") is not None else clip_dur
            max_end = min(clip_dur, max_end) if clip_dur > 0 else max_end
            out_sec = round(in_sec + target_tl_dur, 4)
            if out_sec > max_end:
                shift = out_sec - max_end
                if entry.get("trim_start_sec") is None and in_sec >= shift:
                    in_sec = round(in_sec - shift, 4)
                    out_sec = round(in_sec + target_tl_dur, 4)
                else:
                    if entry.get("trim_start_sec") is None:
                        in_sec = 0.0
                    trans_in = "cut"
                    eff_ov = 0.0
                    avail = max(0.05, max_end - in_sec)
                    target_tl_dur = quantize_to_fps(min(active_dur, avail), fps)
                    out_sec = round(min(max_end, in_sec + target_tl_dur), 4)
            if out_sec <= in_sec:
                in_sec = 0.0
                out_sec = round(max(0.05, clip_dur), 4)

        # Energistyret zoom og speed ramp
        if is_lm:
            z0, z1, z_ease, ramp, ramp_str = 1.0, 1.18, "punch_in", "none", 0.0
        elif tier == "peak":
            z0 = float(bseg.get("recommended_zoom_start", 1.0 if idx % 2 == 0 else 1.18))
            z1 = float(bseg.get("recommended_zoom_end", 1.22 if idx % 2 == 0 else 1.0))
            z_ease = str(bseg.get("recommended_zoom_ease") or ("punch_in" if idx % 2 == 0 else "punch_out"))
            ramp = str(bseg.get("recommended_speed_ramp") or ("ramp_in" if idx % 2 == 0 else "pulse_dip"))
            ramp_str = 0.50 if (not is_image and clip_dur - (out_sec - in_sec) >= 0.40) else 0.35
        elif tier == "rising":
            z0 = float(bseg.get("recommended_zoom_start", 1.0))
            z1 = float(bseg.get("recommended_zoom_end", 1.14))
            z_ease = str(bseg.get("recommended_zoom_ease") or "ease_out")
            ramp = str(bseg.get("recommended_speed_ramp") or "ramp_out")
            ramp_str = 0.35
        else:
            z0 = float(bseg.get("recommended_zoom_start", 1.0))
            z1 = float(bseg.get("recommended_zoom_end", 1.07))
            z_ease = str(bseg.get("recommended_zoom_ease") or "ease_in_out")
            ramp = "none"
            ramp_str = 0.0

        if bseg.get("recommended_speed_ramp_strength") is not None:
            ramp_str = float(bseg["recommended_speed_ramp_strength"])

        if is_image:
            ramp = "none"
            ramp_str = 0.0

        z_ax = float(bseg.get("zoom_anchor_x", entry.get("zoom_anchor_x", 0.5)))
        z_ay = float(bseg.get("zoom_anchor_y", entry.get("zoom_anchor_y", 0.5)))

        cut_fx = dict(entry.get("cut_fx") or {})
        stutter_objs: list[StutterEvent] = []
        seg_beats = [float(b) for b in (bm_dict.get("beats_sec") or []) if t_start - 0.02 <= float(b) < t_end - 0.05]
        for st_cfg in cut_fx.get("stutter_events") or []:
            if not isinstance(st_cfg, dict):
                continue
            if st_cfg.get("at_sec") is not None:
                at_s = max(0.0, float(st_cfg["at_sec"]))
            elif st_cfg.get("at_beat_offset") is not None and seg_beats:
                bi = max(0, min(len(seg_beats) - 1, int(st_cfg["at_beat_offset"])))
                at_s = max(0.0, seg_beats[bi] - t_start + eff_ov)
            else:
                at_s = max(0.0, (target_tl_dur * 0.5))
            stutter_objs.append(StutterEvent(
                at_sec=round(at_s, 4),
                window_frames=max(1, min(12, int(st_cfg.get("window_frames", 3)))),
                repeats=max(2, min(8, int(st_cfg.get("repeats", 3)))),
            ))
        out_stepped = float(cut_fx["output_stepped_fps"]) if cut_fx.get("output_stepped_fps") else None
        fe_raw = cut_fx.get("frame_echo")
        frame_echo_obj = (
            FrameEchoConfig(
                frames=max(2, min(6, int(fe_raw.get("frames", 4)))),
                decay=max(0.1, min(0.95, float(fe_raw.get("decay", 0.65)))),
                blend_mode=str(fe_raw.get("blend_mode", fe_raw.get("blendMode", "screen"))).lower(),  # type: ignore[arg-type]
                step_frames=max(1, min(4, int(fe_raw.get("step_frames", fe_raw.get("stepFrames", 1))))),
            )
            if isinstance(fe_raw, dict)
            else None
        )

        seg_note = str(bseg.get("note") or (f"{sec_lbl} ({tier})" + (" · IG Sync Landmark" if is_lm else "")))
        seg = VideoSegment(
            id=f"rseg_{idx + 1:02d}",
            clip_id=clip_id,
            scene=sec_lbl,
            in_sec=round(in_sec, 4),
            out_sec=round(out_sec, 4),
            speed=1.0,
            layout_mode=str(cut_fx.get("layout_mode") or layout_mode),  # type: ignore[arg-type]
            zoom_start=max(1.0, min(2.0, z0)),
            zoom_end=max(1.0, min(2.0, z1)),
            zoom_ease=z_ease,  # type: ignore[arg-type]
            zoom_anchor_x=max(0.0, min(1.0, z_ax)),
            zoom_anchor_y=max(0.0, min(1.0, z_ay)),
            speed_ramp=ramp,  # type: ignore[arg-type]
            speed_ramp_strength=max(0.0, min(0.85, ramp_str)),
            stutter_events=stutter_objs,
            output_stepped_fps=out_stepped,
            frame_echo=frame_echo_obj,
            source_type=str(entry.get("source_type") or ("photo" if is_image else "video")),  # type: ignore[arg-type]
            overlay_layers=list(entry.get("overlay_layers") or []),
            use_source_audio=bool(entry.get("keep_source_audio") or dir_keep_ambient),
            audio_gain_db=float(entry.get("ambient_gain_db", ambient_gain_db)),
            transition_in=trans_in,  # type: ignore[arg-type]
            transition_duration_sec=max(0.06, round(eff_ov if eff_ov > 0 else 0.24, 4)),
            note=seg_note,
        )
        v1_segments.append(seg)
        prev_dur = quantize_to_fps(seg.timeline_duration_sec, fps)

    return v1_segments


def _ingest_cel_manifest(
    store: ProjectStore,
    project_id: str,
    root: Path,
    manifest_path: Path,
) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"cel_clips_manifest.json ikke fundet: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips_dir = safe_subpath(root, "processed", "cel_clips")
    clips_dir.mkdir(parents=True, exist_ok=True)
    store.assert_writable(project_id, clips_dir, is_edit=False)

    idx = store.load_index(project_id)
    by_id = {c.clip_id: c for c in idx.clips}
    entries_meta: list[dict[str, Any]] = []

    for i, cmeta in enumerate(manifest.get("clips") or []):
        raw_mp4 = cmeta.get("mp4_path")
        if not raw_mp4:
            continue
        src = Path(raw_mp4)
        if not src.exists():
            raise FileNotFoundError(f"CelStudio klip mangler: {src}")
        clip_id = slugify(f"cel_{manifest.get('film_id', 'reel')}_{i + 1:02d}")
        dst = clips_dir / f"{clip_id}.mp4"
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        info = probe_media_streams(dst)
        w = int(info.get("width") or cmeta.get("width") or 1080)
        h = int(info.get("height") or cmeta.get("height") or 1920)
        fps_v = _parse_fps_str(info.get("r_frame_rate"), float(cmeta.get("fps") or 30.0))
        dur = float(info.get("duration_sec") or ((cmeta.get("total_duration_ms") or 2000) / 1000.0))
        orient = "vertical" if h > w else ("square" if h == w else "horizontal")
        rel_src = dst.relative_to(root).as_posix()

        by_id[clip_id] = ClipEntry(
            clip_id=clip_id,
            media_type="video",
            source_path=rel_src,
            proxy_path=rel_src,
            duration_sec=max(0.1, dur),
            width=w,
            height=h,
            display_width=w,
            display_height=h,
            orientation=orient,
            fps=round(fps_v, 3),
            avg_fps=round(fps_v, 3),
            codec_name=info.get("codec_name"),
            has_audio=bool(info.get("audio_streams", 0) > 0),
        )
        entries_meta.append({
            "clip_id": clip_id,
            "media_type": "video",
            "duration_sec": max(0.1, dur),
            "handle_pre_sec": float(cmeta.get("handle_pre_ms", 250)) / 1000.0,
            "handle_post_sec": float(cmeta.get("handle_post_ms", 500)) / 1000.0,
            "active_duration_sec": float(cmeta.get("active_duration_ms", 2000)) / 1000.0,
            "energy_tier": cmeta.get("energy_tier"),
            "cut_fx": dict(cmeta.get("cut_fx") or {}),
        })

    idx.clips = list(by_id.values())
    idx.generated_at = dt.datetime.now(dt.timezone.utc).isoformat()
    store.save_index(project_id, idx)
    return entries_meta


def build_beat_synced_timeline(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    beat_map: dict[str, Any] | None = None,
    beat_map_path: str | Path | None = None,
    cel_manifest_path: str | Path | None = None,
    direction: dict[str, Any] | None = None,
    direction_path: str | Path | None = None,
    clip_ids: list[str] | None = None,
    audio_path: str | Path | None = None,
    fps: int = 30,
    aspect: str = "9:16",
    layout_mode: str = "fill",
    handle_pre_sec: float = 0.25,
    auto_ingest_cel_clips: bool = True,
    render_profile: str | None = None,
) -> dict[str, Any]:
    """Byg og gem en beat-synced CutStudio 9:16 tidslinje med markers, guide-track og QA-rapport."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    fps_val = validate_fps(fps, default=30)

    dir_doc: dict[str, Any] | None = None
    if direction is not None:
        dir_doc = validate_direction(direction)
    elif direction_path is not None:
        dp = Path(direction_path)
        if not dp.is_absolute():
            dp = root / dp
        dir_doc = validate_direction(dp)

    eff_pacing = str(dir_doc.get("pacing_mode") or "beat_synced") if dir_doc else "beat_synced"
    has_shot_durs = bool(
        dir_doc
        and any(sh.get("duration_sec") is not None or sh.get("duration_ms") is not None for sh in (dir_doc.get("shots") or []))
    )

    bmap: dict[str, Any] = {}
    if beat_map is not None:
        bmap = load_beat_map(beat_map) if beat_map.get("segments") else dict(beat_map)
    elif beat_map_path is not None:
        bp = Path(beat_map_path)
        if not bp.is_absolute():
            bp = root / bp
        bmap = load_beat_map(bp)
    elif eff_pacing == "scene_timed" or has_shot_durs:
        bmap = {}
    else:
        raise ValueError("Angiv enten beat_map eller beat_map_path.")

    eff_profile = normalize_render_profile(render_profile or (dir_doc.get("render_profile") if dir_doc else None))

    clip_entries: list[dict[str, Any]] = []
    if cel_manifest_path is not None and auto_ingest_cel_clips:
        mp = Path(cel_manifest_path)
        if not mp.is_absolute():
            mp = root / mp
        clip_entries = _ingest_cel_manifest(store, pid, root, mp)
    else:
        idx = store.load_index(pid)
        cmap = idx.by_id()
        target_ids = list(clip_ids) if clip_ids else [c.clip_id for c in idx.clips]
        for cid in target_ids:
            c = cmap.get(cid)
            if c is None:
                raise KeyError(f"Ukendt clip_id '{cid}' i projekt '{pid}'.")
            clip_entries.append({
                "clip_id": c.clip_id,
                "media_type": c.media_type,
                "duration_sec": c.duration_sec,
                "handle_pre_sec": handle_pre_sec if c.media_type == "video" else 0.0,
            })

        if dir_doc and dir_doc.get("shots"):
            dir_shots = list(dir_doc["shots"])
            if not clip_entries:
                # Auto-register video/photo paths from direction shots when project index is empty
                for si, sh in enumerate(dir_shots):
                    src_type = str(sh.get("source_type") or "photo").lower()
                    raw_media = sh.get("source_video") or sh.get("video_path") or (sh.get("images") or [None])[0]
                    if not raw_media:
                        continue
                    mp_abs = Path(str(raw_media))
                    if not mp_abs.is_absolute():
                        mp_abs = root / mp_abs
                    if not mp_abs.is_file():
                        continue
                    cid_s = slugify(f"dir_{tid}_{si + 1:02d}")
                    is_img_s = src_type == "photo"
                    if is_img_s:
                        from PIL import Image as _PilImage
                        with _PilImage.open(mp_abs) as _im:
                            mw, mh = _im.size
                        dur_s = float(sh.get("duration_sec") or 4.0)
                        fps_s = float(fps_val)
                        has_a = False
                    else:
                        info_s = probe_media_streams(mp_abs)
                        mw = int(info_s.get("width") or 1080)
                        mh = int(info_s.get("height") or 1920)
                        fps_s = _parse_fps_str(info_s.get("r_frame_rate"), float(fps_val))
                        dur_s = float(info_s.get("duration_sec") or 4.0)
                        has_a = bool(info_s.get("audio_streams", 0) > 0)
                    orient_s = "vertical" if mh > mw else ("square" if mh == mw else "horizontal")
                    cmap[cid_s] = ClipEntry(
                        clip_id=cid_s,
                        media_type="image" if is_img_s else "video",
                        source_path=str(mp_abs.resolve()),
                        duration_sec=max(0.1, dur_s),
                        width=mw,
                        height=mh,
                        display_width=mw,
                        display_height=mh,
                        orientation=orient_s,
                        fps=round(fps_s, 3),
                        avg_fps=round(fps_s, 3),
                        has_audio=has_a,
                    )
                    clip_entries.append({
                        "clip_id": cid_s,
                        "media_type": "image" if is_img_s else "video",
                        "duration_sec": max(0.1, dur_s),
                        "handle_pre_sec": 0.0 if is_img_s else handle_pre_sec,
                        "source_type": src_type,
                        "trim_start_sec": sh.get("trim_start_sec"),
                        "trim_end_sec": sh.get("trim_end_sec"),
                        "keep_source_audio": bool(sh.get("keep_source_audio", False)),
                        "overlay_layers": list(sh.get("overlay_layers") or []),
                        **({"target_duration_sec": float(sh["duration_sec"])} if sh.get("duration_sec") is not None else {}),
                        **({"target_duration_ms": float(sh["duration_ms"])} if sh.get("duration_ms") is not None else {}),
                    })
                idx.clips = list(cmap.values())
                idx.generated_at = dt.datetime.now(dt.timezone.utc).isoformat()
                store.save_index(pid, idx)
            else:
                # Expand/annotate clip_entries per direction shot
                annotated: list[dict[str, Any]] = []
                n_map = max(len(clip_entries), len(dir_shots))
                for si in range(n_map):
                    base_e = dict(clip_entries[si % len(clip_entries)])
                    if si < len(dir_shots):
                        sh = dir_shots[si]
                        if sh.get("source_type"):
                            base_e["source_type"] = sh["source_type"]
                        if sh.get("trim_start_sec") is not None:
                            base_e["trim_start_sec"] = sh["trim_start_sec"]
                        if sh.get("trim_end_sec") is not None:
                            base_e["trim_end_sec"] = sh["trim_end_sec"]
                        if sh.get("keep_source_audio") is not None:
                            base_e["keep_source_audio"] = bool(sh["keep_source_audio"])
                        if sh.get("overlay_layers"):
                            base_e["overlay_layers"] = list(sh["overlay_layers"])
                        if sh.get("duration_sec") is not None:
                            base_e["target_duration_sec"] = float(sh["duration_sec"])
                        if sh.get("duration_ms") is not None:
                            base_e["target_duration_ms"] = float(sh["duration_ms"])
                    annotated.append(base_e)
                clip_entries = annotated

    if not clip_entries:
        raise ValueError("Ingen klip fundet til beat-synced tidslinje.")

    amix_cfg = dir_doc.get("audio_mix") if (dir_doc and isinstance(dir_doc.get("audio_mix"), dict)) else None
    dir_keep_ambient = bool(amix_cfg.get("keep_clip_ambient", False)) if amix_cfg else False
    ambient_gain_db = float(amix_cfg.get("ambient_gain_db", -8.0)) if amix_cfg else -8.0

    v1_segments = plan_reel_segments(
        bmap,
        clip_entries,
        fps=fps_val,
        default_handle_pre_sec=handle_pre_sec,
        layout_mode=layout_mode,
        clip_order=clip_ids if (cel_manifest_path is None and clip_ids and not (dir_doc and dir_doc.get("shots"))) else None,
        dir_keep_ambient=dir_keep_ambient,
        ambient_gain_db=ambient_gain_db,
        pacing_mode=eff_pacing,
    )

    # Markers: downbeats, section transitions og Instagram sync landmark
    markers: list[Marker] = []
    for i, db in enumerate(bmap.get("downbeats_sec") or []):
        markers.append(Marker(id=f"beat_{i + 1:02d}", time_sec=round(float(db), 3), label=f"Bar {i + 1}", kind="beat", color="#00B4D8"))
    for i, sec in enumerate(bmap.get("sections") or []):
        markers.append(Marker(
            id=f"sec_{i + 1:02d}",
            time_sec=round(float(sec["start_sec"]), 3),
            label=f"{sec['label']} ({sec['energy_tier']})",
            kind="chapter",
            color="#E85D75",
        ))
    sync_guide = bmap.get("instagram_sync_guide") or {}
    lm_sec = float(sync_guide.get("first_sync_landmark_sec", 0.0))
    if lm_sec > 0.0:
        markers.append(Marker(id="ig_sync_landmark", time_sec=round(lm_sec, 3), label="IG Sync Landmark", kind="review", color="#FFD166"))

    # guide-track på A3
    a3_music: list[AudioClip] = []
    eff_audio_src: str | None = None
    in_audio_sec = 0.0
    if audio_path is not None:
        eff_audio_src = str(audio_path)
        in_audio_sec = float(bmap.get("original_start_sec", 0.0)) if str(audio_path) == str(bmap.get("source_audio_path")) else 0.0
    elif bmap.get("excerpt_audio_path") and Path(bmap["excerpt_audio_path"]).exists():
        eff_audio_src = str(bmap["excerpt_audio_path"])
        in_audio_sec = 0.0
    elif bmap.get("source_audio_path") and Path(bmap["source_audio_path"]).exists():
        eff_audio_src = str(bmap["source_audio_path"])
        in_audio_sec = float(bmap.get("original_start_sec", 0.0))

    v2_overlays: list[WebOverlay] = []
    if dir_doc and dir_doc.get("global_overlays"):
        for oi, gov in enumerate(dir_doc["global_overlays"]):
            if not isinstance(gov, dict) or not gov.get("template"):
                continue
            ov_rs = 1 if eff_profile == "proxy" else max(1, min(2, int(gov.get("render_scale", gov.get("renderScale", 2)) or 2)))
            v2_overlays.append(WebOverlay(
                id=str(gov.get("id") or f"dir_ov_{oi + 1:02d}"),
                start_sec=max(0.0, float(gov.get("start_sec", 0.0))),
                duration_sec=max(0.1, float(gov.get("duration_sec", 2.0))),
                template=str(gov["template"]),
                props=dict(gov.get("props") or {}),
                opacity=max(0.0, min(1.0, float(gov.get("opacity", 1.0)))),
                role=str(gov.get("role") or "overlay"),
                require_non_empty=bool(gov.get("require_non_empty", False)),
                render_scale=ov_rs,  # type: ignore[arg-type]
            ))

    saved_bm_rel: str | None = None
    if beat_map_path is not None:
        bp_abs = Path(beat_map_path)
        if not bp_abs.is_absolute():
            bp_abs = root / bp_abs
        try:
            saved_bm_rel = bp_abs.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            saved_bm_rel = str(bp_abs.resolve())

    w, h = aspect_dimensions(aspect)
    tl_desc = (
        f"Scene-timed Reel ({tid})"
        if eff_pacing == "scene_timed"
        else f"Beat-synced Instagram Reel ({bmap.get('bpm')} BPM)"
    )
    tl_tmp = Timeline(
        name=tid,
        version="v01",
        description=tl_desc,
        fps=float(fps_val),
        aspect_ratio=aspect,  # type: ignore[arg-type]
        width=w,
        height=h,
        v1_segments=v1_segments,
        v2_overlays=v2_overlays,
        markers=markers,
        audio_start_offset_ms=0,
        mute_music_track_on_export=False,
        beat_map_path=saved_bm_rel,
        visual_glue=copy.deepcopy(dir_doc.get("visual_glue")) if (dir_doc and dir_doc.get("visual_glue")) else None,
        ducking_config=copy.deepcopy(amix_cfg.get("ducking")) if (amix_cfg and isinstance(amix_cfg.get("ducking"), dict)) else None,
    )
    total_dur = tl_tmp.total_duration_sec

    a1_voiceover: list[AudioClip] = []
    if amix_cfg and isinstance(amix_cfg.get("voiceover_track"), dict) and amix_cfg["voiceover_track"].get("path"):
        voc = amix_cfg["voiceover_track"]
        a1_voiceover.append(AudioClip(
            id="dir_voiceover",
            source_path=str(voc["path"]),
            timeline_start_sec=max(0.0, float(voc.get("start_sec", 0.0) or 0.0)),
            in_sec=0.0,
            out_sec=None,
            gain_db=float(voc.get("volume_db", 0.0) if voc.get("volume_db") is not None else 0.0),
            fade_in_sec=max(0.0, float(voc.get("fade_in_sec", 0.05) or 0.0)),
            fade_out_sec=max(0.0, float(voc.get("fade_out_sec", 0.1) or 0.0)),
            note="Direction voiceover_track",
        ))

    if amix_cfg and isinstance(amix_cfg.get("music_track"), dict) and amix_cfg["music_track"].get("path"):
        mc = amix_cfg["music_track"]
        m_in = max(0.0, float(mc.get("in_sec", 0.0) or 0.0))
        a3_music.append(AudioClip(
            id="dir_music",
            source_path=str(mc["path"]),
            timeline_start_sec=0.0,
            in_sec=round(m_in, 4),
            out_sec=round(m_in + total_dur, 4),
            gain_db=float(mc.get("volume_db", -6.0) if mc.get("volume_db") is not None else -6.0),
            fade_in_sec=max(0.0, float(mc.get("fade_in_sec", 0.5) or 0.0)),
            fade_out_sec=max(0.0, float(mc.get("fade_out_sec", 1.0) or 0.0)),
            note="Direction music_track",
        ))
    elif eff_audio_src:
        a3_music.append(AudioClip(
            id="guide_music",
            source_path=eff_audio_src,
            timeline_start_sec=0.0,
            in_sec=round(max(0.0, in_audio_sec), 4),
            out_sec=round(max(0.0, in_audio_sec) + total_dur, 4),
            gain_db=0.0,
            fade_in_sec=0.0,
            fade_out_sec=0.12,
            note="Guide-track til beat-sync QA (fjernes i instagram_lydloes.mp4)",
        ))

    tl = tl_tmp.model_copy(update={"a1_voiceover": a1_voiceover, "a3_music": a3_music})
    if dir_doc and dir_doc.get("shots"):
        seg_layout = tl.computed_v1_layout()
        extra_ov: list[WebOverlay] = list(tl.v2_overlays)
        for si, sh in enumerate(dir_doc["shots"]):
            if si >= len(seg_layout):
                break
            tl_s0 = float(seg_layout[si]["timeline_start"])
            tl_dur = float(seg_layout[si]["timeline_duration"])
            for oi, wov in enumerate(sh.get("web_overlays") or []):
                if not isinstance(wov, dict) or not wov.get("template"):
                    continue
                ov_rs = 1 if eff_profile == "proxy" else max(1, min(2, int(wov.get("render_scale", wov.get("renderScale", 2)) or 2)))
                in_s = float(wov["start_sec"]) if wov.get("start_sec") is not None else (float(wov.get("in_ms", 0.0) or 0.0) / 1000.0)
                if wov.get("duration_sec") is not None:
                    d_s = max(0.1, float(wov["duration_sec"]))
                elif wov.get("out_ms") is not None:
                    d_s = max(0.1, (float(wov["out_ms"]) - float(wov.get("in_ms", 0.0) or 0.0)) / 1000.0)
                else:
                    d_s = max(0.1, tl_dur - in_s)
                extra_ov.append(WebOverlay(
                    id=str(wov.get("id") or f"shot_{si + 1:02d}_ov_{oi + 1:02d}"),
                    start_sec=round(max(0.0, tl_s0 + in_s), 4),
                    duration_sec=round(d_s, 4),
                    template=str(wov["template"]),
                    props=dict(wov.get("props") or {}),
                    opacity=max(0.0, min(1.0, float(wov.get("opacity", 1.0)))),
                    role=str(wov.get("role") or "overlay"),
                    require_non_empty=bool(wov.get("require_non_empty", True)),
                    render_scale=ov_rs,  # type: ignore[arg-type]
                ))
        if len(extra_ov) != len(tl.v2_overlays):
            tl = tl.model_copy(update={"v2_overlays": extra_ov})
    store.save_timeline(pid, tid, tl)
    idx_final = store.load_index(pid)
    qa = validate_timeline_qa(tl, idx_final, root, timeline_id=tid, check_music_silence=False, cache_root=store.project_cache_root(pid))
    layout = tl.computed_v1_layout()

    return {
        "ok": True,
        "projectId": pid,
        "timelineId": tid,
        "aspect": aspect,
        "width": w,
        "height": h,
        "fps": fps_val,
        "renderProfile": eff_profile,
        "pacingMode": eff_pacing,
        "bpm": bmap.get("bpm"),
        "segmentCount": len(v1_segments),
        "totalDurationSec": round(total_dur, 4),
        "cutTimesSec": [round(it["timeline_start"], 4) for it in layout[1:]],
        "instagramSyncGuide": sync_guide,
        "qa": qa.model_dump(),
    }


def export_dual_reel(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    out_dir: Path | None = None,
    preview_name: str = "preview_med_lyd.mp4",
    silent_name: str = "instagram_lydloes.mp4",
    use_originals: bool | None = None,
    use_cache: bool = True,
    workers: int = 2,
    beat_map: dict[str, Any] | None = None,
    render_profile: str = "master",
    dual_export: bool = True,
    fps: float | None = None,
    match_source_fps: bool = False,
    uhd_4k: bool = False,
) -> dict[str, Any]:
    """Eksportér preview_med_lyd.mp4 (+ valgfri instagram_lydloes.mp4 via -c:v copy -an når dual_export=True)."""
    eff_profile = normalize_render_profile(render_profile)
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)

    base_out = Path(out_dir) if out_dir else safe_subpath(root, "exports", tid)
    if not base_out.is_absolute():
        base_out = safe_subpath(root, str(base_out))
    base_out.mkdir(parents=True, exist_ok=True)
    preview_mp4 = base_out / preview_name
    silent_mp4 = (base_out / silent_name) if dual_export else None
    store.assert_writable(pid, preview_mp4, is_edit=False)
    if silent_mp4 is not None:
        store.assert_writable(pid, silent_mp4, is_edit=False)

    res = render_timeline(
        tl,
        idx,
        root,
        preview_mp4,
        use_originals=use_originals,
        use_cache=use_cache,
        workers=workers,
        dual_export=bool(dual_export),
        silent_out_mp4=silent_mp4,
        render_profile=eff_profile,
        cache_root=store.project_cache_root(pid),
        fps=fps,
        match_source_fps=match_source_fps,
        uhd_4k=uhd_4k,
    )
    if beat_map and beat_map.get("instagram_sync_guide"):
        res.instagram_sync_guide = beat_map["instagram_sync_guide"]

    return {
        "ok": True,
        "renderProfile": eff_profile,
        "dualExport": bool(dual_export),
        "previewMp4": str(preview_mp4),
        "silentMp4": str(silent_mp4) if silent_mp4 is not None else None,
        "preview_mp4": str(preview_mp4),
        "silent_mp4": str(silent_mp4) if silent_mp4 is not None else None,
        "preview_streams": probe_media_streams(preview_mp4),
        "silent_streams": probe_media_streams(silent_mp4) if silent_mp4 is not None else None,
        "render": res.model_dump(),
        "instagram_sync_guide": res.instagram_sync_guide,
    }
