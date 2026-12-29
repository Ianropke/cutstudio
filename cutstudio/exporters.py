"""Interchange-eksport til DaVinci Resolve Free (FCPXML 1.10 m/keyframes & markers) + OpenTimelineIO (.otio)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from cutstudio.audio_mix import synth_sfx_wav
from cutstudio.inspect import resolve_project_path
from cutstudio.project_store import resolve_render_cache_root
from cutstudio.schema import (
    AudioClip,
    ClipEntry,
    ClipsIndex,
    CropBox,
    Timeline,
    validate_timeline_against_index,
)


def to_fcpx_time(seconds: float, fps: float = 25.0) -> str:
    fps_int = max(1, round(fps))
    frames = round(max(0.0, seconds) * fps_int)
    if frames == 0:
        return "0s"
    frac = Fraction(frames, fps_int)
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


def append_crop_elem(parent: ET.Element, crop: CropBox | None) -> None:
    if crop is None:
        return
    left = round(crop.x * 100.0, 2)
    right = round(max(0.0, (1.0 - crop.x - crop.w) * 100.0), 2)
    top = round(crop.y * 100.0, 2)
    bottom = round(max(0.0, (1.0 - crop.y - crop.h) * 100.0), 2)
    acrop = ET.SubElement(parent, "adjust-crop", mode="trim")
    ET.SubElement(acrop, "trim-rect", left=str(left), right=str(right), top=str(top), bottom=str(bottom))


def _append_audio_adjust_volume(elem: ET.Element, aclip: AudioClip, anchor_src_start: float, fps: float) -> None:
    """Tilføj <adjust-volume> inkl. FCPXML <keyframeAnimation> for volume_keyframes."""
    kfs = sorted(aclip.volume_keyframes, key=lambda k: k.time_sec)
    if not kfs:
        if abs(aclip.gain_db) > 0.05:
            ET.SubElement(elem, "adjust-volume", amount=f"{aclip.gain_db:.1f}dB")
        return

    adj = ET.SubElement(elem, "adjust-volume", amount=f"{aclip.gain_db:.1f}dB")
    param = ET.SubElement(adj, "param", name="amount", value=f"{aclip.gain_db:.1f}dB")
    anim = ET.SubElement(param, "keyframeAnimation")
    for kf in kfs:
        # FCPXML keyframe time er relativ til klippets start i kilden (anchor_src_start)
        rel_sec = max(0.0, kf.time_sec - aclip.timeline_start_sec)
        kf_time = to_fcpx_time(anchor_src_start + rel_sec, fps)
        total_db = aclip.gain_db + kf.gain_db
        ET.SubElement(anim, "keyframe", time=kf_time, value=f"{total_db:.1f}dB")


def _hex_to_fcpx_rgba(hex_color: str) -> str:
    h = (hex_color or "#F4EFE6").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return "0.957 0.937 0.902 1"
    try:
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
        return f"{r:.3f} {g:.3f} {b:.3f} 1"
    except ValueError:
        return "0.957 0.937 0.902 1"


def export_fcpxml(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    out_xml: Path,
    cache_root: Path | None = None,
) -> Path:
    """Eksportér Timeline -> FCPXML 1.10 med fuld opløsningsreferencer, volume-keyframes og markers."""
    errors = validate_timeline_against_index(timeline, index)
    if errors:
        raise ValueError("Ugyldig timeline.json:\n - " + "\n - ".join(errors))

    clips_map = index.by_id()
    fps_int = max(1, round(timeline.fps))
    layout = timeline.computed_v1_layout()
    total_dur = timeline.total_duration_sec

    fcpxml = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{timeline.height}p{fps_int}",
        frameDuration=f"1/{fps_int}s",
        width=str(timeline.width),
        height=str(timeline.height),
        colorSpace="1-1-1 (Rec. 709)",
    )

    if timeline.v2_titles:
        ET.SubElement(
            resources,
            "effect",
            id="r_title",
            name="Basic Title",
            uid=".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti",
        )

    asset_ids: dict[str, str] = {}
    res_counter = 2

    def register_asset(
        key: str,
        src_path: Path,
        dur: float,
        has_video: bool,
        has_audio: bool,
        is_image: bool = False,
        sr: int = 48000,
        ch: int = 2,
    ) -> str:
        nonlocal res_counter
        if key in asset_ids:
            return asset_ids[key]
        rid = f"r{res_counter}"
        res_counter += 1
        asset_ids[key] = rid
        attrs = {
            "id": rid,
            "name": src_path.name,
            "start": "0s",
            "duration": "0s" if is_image else to_fcpx_time(dur, timeline.fps),
            "hasVideo": "1" if has_video else "0",
            "hasAudio": "1" if has_audio else "0",
        }
        if has_audio and not is_image:
            attrs["audioSources"] = "1"
            attrs["audioChannels"] = str(ch)
            attrs["audioRate"] = str(sr)
        asset = ET.SubElement(resources, "asset", **attrs)
        ET.SubElement(asset, "media-rep", kind="original-media", src=src_path.resolve().as_uri())
        return rid

    def register_clip_entry(clip: ClipEntry) -> str:
        is_img = clip.media_type == "image"
        raw_ref = (clip.clean_path or clip.source_path) if is_img else clip.source_path
        src_p = resolve_project_path(project_root, raw_ref)
        return register_asset(
            clip.clip_id,
            src_p,
            clip.duration_sec,
            has_video=True,
            has_audio=clip.has_audio and not is_img,
            is_image=is_img,
            sr=clip.audio_sample_rate or 48000,
            ch=clip.audio_channels or 2,
        )

    for seg in timeline.v1_segments:
        register_clip_entry(clips_map[seg.clip_id])
        if seg.video_override:
            ov_p = resolve_project_path(project_root, seg.video_override)
            if ov_p.exists():
                register_asset(
                    f"override::{seg.id}",
                    ov_p,
                    max(seg.timeline_duration_sec, 1.0),
                    has_video=True,
                    has_audio=False,
                    is_image=False,
                )
        for panel in seg.companion_panels:
            register_clip_entry(clips_map[panel.clip_id])

    audio_cache_dir = resolve_render_cache_root(project_root, cache_root) / "audio"
    for aclip in [*timeline.a1_voiceover, *timeline.a2_sfx, *timeline.a3_music]:
        if aclip.source_path.startswith("preset:"):
            pname = aclip.source_path.split(":", 1)[1]
            src_p = synth_sfx_wav(pname, audio_cache_dir / f"sfx_{pname}.wav")
        else:
            src_p = resolve_project_path(project_root, aclip.source_path)
        dur = (aclip.out_sec or (aclip.in_sec + total_dur)) + 1.0
        register_asset(f"audio::{aclip.id}", src_p, dur, has_video=False, has_audio=True)

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name=f"{timeline.name}")
    project = ET.SubElement(event, "project", name=f"{timeline.name}_{timeline.version}")
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=to_fcpx_time(total_dur, timeline.fps),
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(sequence, "spine")
    first_clip_elem: ET.Element | None = None
    first_clip_start_sec: float = 0.0

    for item in layout:
        seg = item["segment"]
        clip = clips_map[seg.clip_id]
        ov_key = f"override::{seg.id}"
        using_override = bool(seg.video_override and ov_key in asset_ids)
        rid = asset_ids[ov_key] if using_override else asset_ids[seg.clip_id]
        is_img = False if using_override else (clip.media_type == "image")
        tl_dur = item["timeline_duration"]
        v_src_start = max(0.0, seg.in_sec - seg.video_override_offset_sec) if using_override else seg.in_sec

        has_jl_offset = (clip.media_type != "image") and seg.use_source_audio and clip.has_audio and (
            using_override or abs(seg.audio_in_offset) > 0.01 or abs(seg.audio_out_offset) > 0.01
        )

        if is_img:
            ac = ET.SubElement(
                spine,
                "video",
                ref=rid,
                name=f"{seg.id} · {seg.clip_id}",
                offset=to_fcpx_time(item["timeline_start"], timeline.fps),
                start="0s",
                duration=to_fcpx_time(tl_dur, timeline.fps),
            )
        else:
            clip_attrs = {
                "ref": rid,
                "name": f"{seg.id} · {seg.clip_id}",
                "offset": to_fcpx_time(item["timeline_start"], timeline.fps),
                "start": to_fcpx_time(v_src_start, timeline.fps),
                "duration": to_fcpx_time(tl_dur, timeline.fps),
            }
            if seg.use_source_audio and clip.has_audio and not has_jl_offset and not using_override:
                clip_attrs["audioRole"] = "dialogue"
            ac = ET.SubElement(spine, "asset-clip", **clip_attrs)

        if first_clip_elem is None:
            first_clip_elem = ac
            first_clip_start_sec = 0.0 if is_img else v_src_start

        append_crop_elem(ac, seg.crop)

        if seg.layout_mode in ("diptych", "triptych") and seg.companion_panels and timeline.aspect_ratio == "16:9":
            n_panels = 1 + len(seg.companion_panels)
            step = 100.0 / n_panels
            main_pos = -50.0 + step * 0.5
            scale_val = f"{round(0.9 / n_panels, 3)} {round(0.9 / n_panels, 3)}"
            ET.SubElement(ac, "adjust-transform", position=f"{main_pos:.1f} 0", scale=scale_val)
            for p_idx, panel in enumerate(seg.companion_panels):
                pclip = clips_map[panel.clip_id]
                prid = asset_ids[panel.clip_id]
                px_pos = f"{(-50.0 + step * (p_idx + 1.5)):.1f}"
                if pclip.media_type == "image":
                    p_elem = ET.SubElement(
                        ac, "video", ref=prid, lane=str(p_idx + 1), name=f"{seg.id}_panel_{p_idx + 1}",
                        offset="0s" if is_img else to_fcpx_time(seg.in_sec, timeline.fps),
                        start="0s", duration=to_fcpx_time(tl_dur, timeline.fps),
                    )
                else:
                    p_elem = ET.SubElement(
                        ac, "asset-clip", ref=prid, lane=str(p_idx + 1), name=f"{seg.id}_panel_{p_idx + 1}",
                        offset="0s" if is_img else to_fcpx_time(seg.in_sec, timeline.fps),
                        start=to_fcpx_time(panel.in_sec, timeline.fps), duration=to_fcpx_time(tl_dur, timeline.fps),
                    )
                    ET.SubElement(p_elem, "adjust-volume", amount="-96dB")
                append_crop_elem(p_elem, panel.crop)
                ET.SubElement(p_elem, "adjust-transform", position=f"{px_pos} 0", scale=scale_val)
        elif seg.layout_mode == "postcard" and clip.orientation == "vertical" and timeline.aspect_ratio == "16:9":
            t_attrs = {"position": "0 0", "scale": "0.88 0.88"}
            if seg.rotate_deg != 0:
                rot_map = {90: "90", 180: "180", 270: "-90"}
                t_attrs["rotation"] = rot_map.get(seg.rotate_deg, "0")
            ET.SubElement(ac, "adjust-transform", **t_attrs)
        elif seg.rotate_deg != 0:
            rot_map = {90: "90", 180: "180", 270: "-90"}
            ET.SubElement(ac, "adjust-transform", position="0 0", rotation=rot_map.get(seg.rotate_deg, "0"))

        if (not is_img) and abs(seg.speed - 1.0) > 0.005 and not (using_override and seg.video_override_is_timeline_speed):
            tm = ET.SubElement(ac, "timeMap")
            ET.SubElement(tm, "timept", time="0s", value=to_fcpx_time(v_src_start, timeline.fps), interp="linear")
            ET.SubElement(tm, "timept", time=to_fcpx_time(tl_dur, timeline.fps), value=to_fcpx_time(v_src_start + tl_dur * seg.speed if not using_override else seg.out_sec, timeline.fps), interp="linear")

        if not is_img:
            if not seg.use_source_audio or has_jl_offset or using_override:
                ET.SubElement(ac, "adjust-volume", amount="-96dB")
            elif abs(seg.audio_gain_db) > 0.05:
                ET.SubElement(ac, "adjust-volume", amount=f"{seg.audio_gain_db:.1f}dB")

        if has_jl_offset:
            src_rid = asset_ids[seg.clip_id]
            a_src_in = max(0.0, seg.in_sec + seg.audio_in_offset)
            a_src_out = min(clip.duration_sec, seg.out_sec + seg.audio_out_offset)
            a_dur = max(0.04, (a_src_out - a_src_in) / seg.speed)
            rel_offset = a_src_in - seg.in_sec
            conn_offset = max(0.0, v_src_start + rel_offset)
            conn = ET.SubElement(
                ac, "asset-clip", ref=src_rid, lane="-1", name=f"{seg.id}_JL_audio",
                offset=to_fcpx_time(conn_offset, timeline.fps), start=to_fcpx_time(a_src_in, timeline.fps),
                duration=to_fcpx_time(a_dur, timeline.fps), audioRole="effects",
            )
            if abs(seg.speed - 1.0) > 0.005:
                atm = ET.SubElement(conn, "timeMap")
                ET.SubElement(atm, "timept", time="0s", value=to_fcpx_time(a_src_in, timeline.fps), interp="linear")
                ET.SubElement(atm, "timept", time=to_fcpx_time(a_dur, timeline.fps), value=to_fcpx_time(a_src_out, timeline.fps), interp="linear")
            if abs(seg.audio_gain_db) > 0.05:
                ET.SubElement(conn, "adjust-volume", amount=f"{seg.audio_gain_db:.1f}dB")

        if seg.note or seg.transition_note:
            ET.SubElement(ac, "note").text = " | ".join(x for x in [seg.note, seg.transition_note] if x)

    if first_clip_elem is not None:
        anchor_start = first_clip_start_sec
        for marker in timeline.markers:
            ET.SubElement(
                first_clip_elem,
                "marker",
                start=to_fcpx_time(anchor_start + marker.time_sec, timeline.fps),
                duration=to_fcpx_time(1.0 / timeline.fps, timeline.fps),
                value=f"[{marker.kind}] {marker.label}",
            )

        for t_idx, card in enumerate(timeline.v2_titles, start=1):
            t_elem = ET.SubElement(
                first_clip_elem,
                "title",
                ref="r_title",
                lane="1",
                name=card.id,
                offset=to_fcpx_time(anchor_start + card.start_sec, timeline.fps),
                duration=to_fcpx_time(card.duration_sec, timeline.fps),
                start="3600s",
            )
            full_txt = f"{card.title}\n{card.subtitle}" if card.subtitle else card.title
            text_elem = ET.SubElement(t_elem, "text")
            ET.SubElement(text_elem, "text-style", ref=f"ts_{t_idx}").text = full_txt
            tdef = ET.SubElement(t_elem, "text-style-def", id=f"ts_{t_idx}")
            ET.SubElement(
                tdef,
                "text-style",
                font="Helvetica",
                fontSize="64",
                fontFace="Regular",
                fontColor=_hex_to_fcpx_rgba(card.text_color),
                alignment="center",
            )

        audio_offset_sec = max(0, int(timeline.audio_start_offset_ms)) / 1000.0
        music_cutoff = (
            max(0.0, total_dur - timeline.planned_silent_tail_sec)
            if timeline.planned_silent_tail_sec > 0.0
            else None
        )
        track_specs = [
            (timeline.a1_voiceover, "-2", "dialogue"),
            (timeline.a2_sfx, "-3", "effects"),
            (timeline.a3_music, "-4", "music"),
        ]
        for group, lane, role in track_specs:
            for aclip in group:
                rid = asset_ids[f"audio::{aclip.id}"]
                eff_in = aclip.in_sec + (audio_offset_sec if role == "music" else 0.0)
                dur = (aclip.out_sec - aclip.in_sec) if aclip.out_sec else max(0.5, total_dur - aclip.timeline_start_sec)
                if role == "music" and music_cutoff is not None:
                    if aclip.timeline_start_sec >= music_cutoff - 1e-3:
                        continue
                    dur = min(dur, max(1.0 / timeline.fps, music_cutoff - aclip.timeline_start_sec))
                ac_attrs = {
                    "ref": rid,
                    "lane": lane,
                    "name": aclip.id,
                    "offset": to_fcpx_time(anchor_start + aclip.timeline_start_sec, timeline.fps),
                    "start": to_fcpx_time(eff_in, timeline.fps),
                    "duration": to_fcpx_time(dur, timeline.fps),
                    "audioRole": role,
                }
                if role == "music" and timeline.mute_music_track_on_export:
                    ac_attrs["enabled"] = "0"
                elem = ET.SubElement(first_clip_elem, "asset-clip", **ac_attrs)
                if role == "music" and timeline.mute_music_track_on_export:
                    ET.SubElement(elem, "adjust-volume", amount="-96dB")
                else:
                    _append_audio_adjust_volume(elem, aclip, eff_in, timeline.fps)

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(full_xml, encoding="utf-8")
    return out_xml


def _otio_time(seconds: float, rate: float) -> dict:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": round(seconds * rate)}


def _otio_range(start_sec: float, dur_sec: float, rate: float) -> dict:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _otio_time(start_sec, rate),
        "duration": _otio_time(dur_sec, rate),
    }


def export_otio(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    out_otio: Path,
    cache_root: Path | None = None,
) -> Path:
    """Eksportér Timeline -> OpenTimelineIO (.otio) JSON (pure Python, uden C++ afhængigheder)."""
    errors = validate_timeline_against_index(timeline, index)
    if errors:
        raise ValueError("Ugyldig timeline.json:\n - " + "\n - ".join(errors))

    clips_map = index.by_id()
    fps = timeline.fps
    layout = timeline.computed_v1_layout()
    total_dur = timeline.total_duration_sec

    v1_children = []
    for item in layout:
        seg = item["segment"]
        clip = clips_map[seg.clip_id]
        ov_p = resolve_project_path(project_root, seg.video_override) if seg.video_override else None
        using_override = bool(ov_p is not None and ov_p.exists())
        src_p = ov_p if using_override else resolve_project_path(project_root, clip.source_path)
        src_in = max(0.0, seg.in_sec - seg.video_override_offset_sec) if using_override else seg.in_sec
        src_dur = item["timeline_duration"] if (using_override and seg.video_override_is_timeline_speed) else (seg.out_sec - seg.in_sec)
        effects = []
        if abs(seg.speed - 1.0) > 0.005 and not (using_override and seg.video_override_is_timeline_speed):
            effects.append({
                "OTIO_SCHEMA": "LinearTimeWarp.1",
                "name": f"Speed_{seg.speed:.2f}x",
                "time_scalar": seg.speed,
            })
        v1_children.append({
            "OTIO_SCHEMA": "Clip.2",
            "name": f"{seg.id} · {seg.scene}",
            "source_range": _otio_range(src_in, src_dur, fps),
            "media_reference": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "target_url": src_p.resolve().as_uri(),
                "available_range": _otio_range(0.0, max(clip.duration_sec, src_in + src_dur), fps),
            },
            "effects": effects,
            "metadata": {
                "cutstudio": {
                    "clip_id": seg.clip_id,
                    "layout_mode": seg.layout_mode,
                    "bg_color": seg.bg_color,
                    "audio_gain_db": seg.audio_gain_db,
                    "audio_in_offset": seg.audio_in_offset,
                    "audio_out_offset": seg.audio_out_offset,
                    "video_override": seg.video_override,
                    "bridge_span_id": seg.bridge_span_id,
                    "note": seg.note,
                }
            },
        })

    v1_markers = [
        {
            "OTIO_SCHEMA": "Marker.2",
            "name": m.label,
            "marked_range": _otio_range(m.time_sec, 1.0 / fps, fps),
            "color": m.kind.upper(),
            "metadata": {"id": m.id, "hex": m.color},
        }
        for m in timeline.markers
    ]

    audio_offset_sec = max(0, int(timeline.audio_start_offset_ms)) / 1000.0
    music_cutoff = (
        max(0.0, total_dur - timeline.planned_silent_tail_sec)
        if timeline.planned_silent_tail_sec > 0.0
        else None
    )

    def build_audio_track(name: str, aclips: list[AudioClip]) -> dict:
        children = []
        cursor = 0.0
        is_music = name == "A3_Music"
        for ac in sorted(aclips, key=lambda c: c.timeline_start_sec):
            dur = (ac.out_sec - ac.in_sec) if ac.out_sec else max(0.5, total_dur - ac.timeline_start_sec)
            if is_music and music_cutoff is not None:
                if ac.timeline_start_sec >= music_cutoff - 1e-3:
                    continue
                dur = min(dur, max(1.0 / fps, music_cutoff - ac.timeline_start_sec))
            eff_in = ac.in_sec + (audio_offset_sec if is_music else 0.0)
            if ac.timeline_start_sec > cursor + 0.02:
                children.append({
                    "OTIO_SCHEMA": "Gap.1",
                    "source_range": _otio_range(0.0, ac.timeline_start_sec - cursor, fps),
                })
            if ac.source_path.startswith("preset:"):
                pname = ac.source_path.split(":", 1)[1]
                url = (resolve_render_cache_root(project_root, cache_root) / "audio" / f"sfx_{pname}.wav").resolve().as_uri()
            else:
                url = resolve_project_path(project_root, ac.source_path).resolve().as_uri()
            children.append({
                "OTIO_SCHEMA": "Clip.2",
                "name": ac.id,
                "source_range": _otio_range(eff_in, dur, fps),
                "media_reference": {"OTIO_SCHEMA": "ExternalReference.1", "target_url": url},
                "metadata": {
                    "cutstudio": {
                        "gain_db": ac.gain_db,
                        "muted": bool(is_music and timeline.mute_music_track_on_export),
                        "fade_in_sec": ac.fade_in_sec,
                        "fade_out_sec": ac.fade_out_sec,
                        "volume_keyframes": [k.model_dump() for k in ac.volume_keyframes],
                    }
                },
            })
            cursor = ac.timeline_start_sec + dur
        return {
            "OTIO_SCHEMA": "Track.1",
            "name": name,
            "kind": "Audio",
            "children": children,
        }

    otio_doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": f"{timeline.name}_{timeline.version}",
        "global_start_time": _otio_time(0.0, fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [
                {
                    "OTIO_SCHEMA": "Track.1",
                    "name": "V1_Video",
                    "kind": "Video",
                    "children": v1_children,
                    "markers": v1_markers,
                },
                build_audio_track("A1_Voiceover", timeline.a1_voiceover),
                build_audio_track("A2_SFX", timeline.a2_sfx),
                build_audio_track("A3_Music", timeline.a3_music),
            ],
        },
        "metadata": {
            "cutstudio": {
                "fps": timeline.fps,
                "aspect_ratio": timeline.aspect_ratio,
                "width": timeline.width,
                "height": timeline.height,
                "look_lut": timeline.look_lut,
                "film_grain": timeline.film_grain,
                "audio_start_offset_ms": timeline.audio_start_offset_ms,
                "mute_music_track_on_export": timeline.mute_music_track_on_export,
                "planned_silent_tail_sec": timeline.planned_silent_tail_sec,
                "description": timeline.description,
            }
        },
    }
    out_otio.parent.mkdir(parents=True, exist_ok=True)
    out_otio.write_text(json.dumps(otio_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_otio


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    s = s_total % 60
    m = (s_total // 60) % 60
    h = s_total // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def export_srt(
    timeline: Timeline,
    index: ClipsIndex,
    out_srt: Path,
) -> Path:
    """Eksportér Undertekster (.srt) ud fra V1-klips Whisper-transskriptioner og V2-titelkort."""
    clips_map = index.by_id()
    cues: list[tuple[float, float, str]] = []

    for item in timeline.computed_v1_layout():
        seg = item["segment"]
        clip = clips_map.get(seg.clip_id)
        if clip is None or not clip.transcript:
            continue
        t_start = float(item["timeline_start"])
        for tseg in clip.transcript:
            ov_start = max(seg.in_sec, tseg.start_sec)
            ov_end = min(seg.out_sec, tseg.end_sec)
            if ov_end - ov_start <= 0.05:
                continue
            txt = tseg.text.strip()
            if not txt:
                continue
            cue_start = t_start + (ov_start - seg.in_sec) / seg.speed
            cue_end = t_start + (ov_end - seg.in_sec) / seg.speed
            if cue_end > cue_start + 0.05:
                cues.append((cue_start, cue_end, txt))

    for card in timeline.v2_titles:
        txt = f"{card.title}\n{card.subtitle}".strip() if card.subtitle else card.title.strip()
        if txt:
            cues.append((card.start_sec, card.start_sec + card.duration_sec, txt))

    cues.sort(key=lambda c: (c[0], c[1]))
    blocks: list[str] = []
    for idx_i, (st, en, txt) in enumerate(cues, start=1):
        blocks.append(f"{idx_i}\n{_fmt_srt_time(st)} --> {_fmt_srt_time(en)}\n{txt}")

    out_srt.parent.mkdir(parents=True, exist_ok=True)
    out_srt.write_text(("\n\n".join(blocks) + "\n") if blocks else "", encoding="utf-8")
    return out_srt
