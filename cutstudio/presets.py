"""Redigerings-presets, generisk scene-samler og automatisk 16:9 <-> 9:16 variant-generator."""

from __future__ import annotations

from typing import Literal

from cutstudio.project_store import ProjectStore
from cutstudio.schema import (
    AudioClip,
    Timeline,
    VideoSegment,
    aspect_dimensions,
    quantize_to_fps,
)
from cutstudio.studio_fabric import validate_fps

EDIT_PRESETS: dict[str, dict] = {
    "wes_anderson_postcard": {
        "layout_mode": "postcard",
        "bg_color": "#F4EFE6",
        "transition_in": "cut",
    },
    "widescreen_cinematic": {
        "layout_mode": "fill",
        "transition_in": "cut",
    },
    "hard_match_cut": {
        "transition_in": "cut",
        "transition_duration_sec": 0.24,
        "transition_note": "1-frame hard match cut",
    },
    "interview_j_cut": {
        "use_source_audio": True,
        "audio_in_offset": -0.35,
        "audio_out_offset": 0.20,
        "transition_in": "cut",
    },
    "slowmo_40pct": {
        "speed": 0.4167,
        "optical_flow": False,
    },
    "optical_flow_25pct": {
        "speed": 0.25,
        "optical_flow": True,
    },
    "reel_slow_build": {
        "layout_mode": "fill",
        "transition_in": "dissolve",
        "transition_duration_sec": 0.35,
        "zoom_start": 1.0,
        "zoom_end": 1.08,
        "zoom_ease": "ease_in_out",
        "speed_ramp": "none",
    },
    "reel_punch_in": {
        "layout_mode": "fill",
        "transition_in": "cut",
        "zoom_start": 1.0,
        "zoom_end": 1.20,
        "zoom_ease": "punch_in",
        "speed_ramp": "none",
    },
    "reel_beat_drop": {
        "layout_mode": "fill",
        "transition_in": "flash_white",
        "transition_duration_sec": 0.14,
        "zoom_start": 1.0,
        "zoom_end": 1.24,
        "zoom_ease": "punch_in",
        "speed_ramp": "ramp_in",
        "speed_ramp_strength": 0.55,
    },
}


def apply_edit_preset(
    timeline: Timeline,
    preset: str,
    segment_ids: list[str] | None = None,
) -> tuple[Timeline, list[str]]:
    if preset not in EDIT_PRESETS:
        raise ValueError(f"Ukendt preset '{preset}'. Vælg mellem: {', '.join(EDIT_PRESETS)}")
    patch = EDIT_PRESETS[preset]
    targets = set(segment_ids) if segment_ids else None
    updated_ids: list[str] = []
    new_segs: list[VideoSegment] = []

    for seg in timeline.v1_segments:
        if targets is None or seg.id in targets:
            data = seg.model_dump()
            data.update(patch)
            new_segs.append(VideoSegment.model_validate(data))
            updated_ids.append(seg.id)
        else:
            new_segs.append(seg)

    tl_data = timeline.model_dump()
    tl_data["v1_segments"] = [s.model_dump() for s in new_segs]
    return Timeline.model_validate(tl_data), updated_ids


def assemble_timelines(
    project_store: ProjectStore,
    project_id: str,
    scene_specs: list[dict],
    name: str,
    version: str,
    description: str,
    aspect_ratio: Literal["16:9", "9:16", "4:5"] = "16:9",
    look_lut: str | None = None,
    film_grain: float = 0.0,
    music_clip: AudioClip | None = None,
    fps: float | None = None,
) -> Timeline:
    """Generisk samler der kæder flere del-tidslinjer sammen med eksakt SFX/V2/A1/A3 offset."""
    cfg = project_store.get_config(project_id)
    fps = float(validate_fps(fps if fps is not None else cfg.default_fps, default=25))
    width, height = aspect_dimensions(aspect_ratio)
    all_v1: list[VideoSegment] = []
    all_v2 = []
    all_a1: list[AudioClip] = []
    all_a2: list[AudioClip] = []
    all_a3: list[AudioClip] = []
    all_markers = []

    cursor = 0.0
    for spec in scene_specs:
        prefix = str(spec["prefix"])
        tl_id = str(spec["timeline_id"])
        force_layout = spec.get("layout_mode")
        tl = project_store.load_timeline(project_id, tl_id)
        scene_dur = quantize_to_fps(tl.total_duration_sec, fps)

        for seg in tl.v1_segments:
            data = seg.model_dump()
            data["id"] = f"{prefix}__{seg.id}"
            if force_layout is not None:
                data["layout_mode"] = force_layout
            all_v1.append(VideoSegment.model_validate(data))

        for card in tl.v2_titles:
            cdata = card.model_dump()
            cdata["id"] = f"{prefix}__{card.id}"
            cdata["start_sec"] = quantize_to_fps(cursor + card.start_sec, fps)
            all_v2.append(type(card).model_validate(cdata))

        for m in tl.markers:
            mdata = m.model_dump()
            mdata["id"] = f"{prefix}__{m.id}"
            mdata["time_sec"] = quantize_to_fps(cursor + m.time_sec, fps)
            all_markers.append(type(m).model_validate(mdata))

        for src_list, dst_list in ((tl.a1_voiceover, all_a1), (tl.a2_sfx, all_a2), (tl.a3_music, all_a3)):
            for aclip in src_list:
                adata = aclip.model_dump()
                adata["id"] = f"{prefix}__{aclip.id}"
                adata["timeline_start_sec"] = quantize_to_fps(cursor + aclip.timeline_start_sec, fps)
                dst_list.append(AudioClip.model_validate(adata))

        cursor = quantize_to_fps(cursor + scene_dur, fps)

    if music_clip is not None:
        all_a3.append(music_clip)

    return Timeline(
        name=name,
        version=version,
        description=description,
        fps=fps,
        aspect_ratio=aspect_ratio,
        width=width,
        height=height,
        look_lut=look_lut if look_lut is not None else cfg.default_lut,
        film_grain=film_grain,
        default_stabilize=False,
        v1_segments=all_v1,
        v2_titles=all_v2,
        a1_voiceover=all_a1,
        a2_sfx=all_a2,
        a3_music=all_a3,
        markers=all_markers,
    )


def clone_aspect_variant(
    timeline: Timeline,
    target_aspect: Literal["16:9", "9:16", "4:5"],
    new_name: str | None = None,
    new_version: str | None = None,
    *,
    auto_reframe: bool = False,
    media_index: object | None = None,
    project_root: object | None = None,
) -> Timeline:
    """Konvertér mellem 16:9, 9:16 og 4:5 med automatisk tilpasning af diptykon/triptykon & valgfri smart auto-reframe."""
    from pathlib import Path

    data = timeline.model_dump()
    data["aspect_ratio"] = target_aspect
    data["width"], data["height"] = aspect_dimensions(target_aspect)
    if new_name:
        data["name"] = new_name
    else:
        base_name = data["name"]
        for sfx in ("_9x16", "_4x5"):
            if base_name.endswith(sfx):
                base_name = base_name[: -len(sfx)]
        if target_aspect == "9:16":
            data["name"] = f"{base_name}_9x16"
        elif target_aspect == "4:5":
            data["name"] = f"{base_name}_4x5"
        else:
            data["name"] = base_name
    if new_version:
        data["version"] = new_version

    clips_map = media_index.by_id() if (auto_reframe and media_index is not None and hasattr(media_index, "by_id")) else {}
    for seg in data["v1_segments"]:
        if target_aspect in ("9:16", "4:5") and seg.get("layout_mode") in ("diptych", "triptych"):
            seg["layout_mode"] = "postcard" if target_aspect == "9:16" else "fill"
            seg["companion_panels"] = []
        if auto_reframe and target_aspect in ("9:16", "4:5") and not seg.get("crop"):
            clip = clips_map.get(seg.get("clip_id"))
            if clip is not None:
                raw_p = getattr(clip, "proxy_path", None) or getattr(clip, "source_path", None)
                if raw_p:
                    mp = Path(raw_p)
                    if project_root is not None and not mp.is_absolute():
                        mp = Path(project_root) / mp
                    if mp.is_file():
                        try:
                            from cutstudio.reframe import compute_face_tracked_reframe

                            rf, _ = compute_face_tracked_reframe(mp, target_aspect)
                            seg["crop"] = rf["crop_box"]
                        except Exception as exc:
                            import logging

                            logging.getLogger(__name__).warning("auto_reframe skipped for %s: %s", seg.get("clip_id"), exc)

    return Timeline.model_validate(data)
