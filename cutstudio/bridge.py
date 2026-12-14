"""CutStudio <-> CelStudio Bidirectional BridgeSpan engine (bridge_span/1.0)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from cutstudio.cache import SegmentCache, compute_segment_cache_key
from cutstudio.inspect import extract_frame_anchor
from cutstudio.project_store import ProjectStore, safe_subpath, slugify
from cutstudio.schema import Timeline
from cutstudio.studio_fabric import (
    BridgeSpanStore,
    sha256_file,
    slugify_id,
    validate_fps,
)


def export_bridge_span(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    segment_id: str,
    *,
    span_id: str | None = None,
    library_root: str | Path | None = None,
    anchor_at: str = "in",
) -> dict[str, Any]:
    """Export a CutStudio V1 segment + frame anchor + lighting + FPS into a BridgeSpan manifest."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    cfg = store.get_config(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    clips_map = idx.by_id()

    layout = tl.computed_v1_layout()
    target_item = next((it for it in layout if it["segment"].id == segment_id), None)
    if target_item is None:
        raise KeyError(f"Segment '{segment_id}' ikke fundet i tidslinje '{tid}'.")
    seg = target_item["segment"]
    clip = clips_map.get(seg.clip_id)
    if clip is None:
        raise KeyError(f"Ukendt clip_id '{seg.clip_id}' for segment '{segment_id}'.")

    fps = validate_fps(tl.fps, default=25)
    bstore = BridgeSpanStore(library_root)
    sid_span = slugify_id(span_id or f"{pid}_{tid}_{seg.id}")

    if anchor_at == "mid":
        anchor_t = (seg.in_sec + seg.out_sec) * 0.5
    elif anchor_at == "out":
        anchor_t = max(seg.in_sec, seg.out_sec - (1.0 / fps))
    else:
        anchor_t = seg.in_sec

    anchor_rel = f"processed/bridges/{sid_span}_anchor.png"
    anchor_abs = safe_subpath(root, anchor_rel)
    store.assert_writable(pid, anchor_abs, is_edit=False)
    _, anchor_info = extract_frame_anchor(clip, anchor_t, root, out_path=anchor_abs)

    tl_start = float(target_item["timeline_start"])
    tl_dur = float(target_item["timeline_duration"])
    beat_marker = next(
        (m for m in tl.markers if m.kind == "beat" and tl_start - 0.5 <= m.time_sec <= tl_start + tl_dur + 0.5),
        None,
    )
    beat_anchor = None
    if beat_marker is not None or tl.a3_music:
        beat_anchor = {
            "markerLabel": beat_marker.label if beat_marker else None,
            "beatTimeSec": beat_marker.time_sec if beat_marker else tl_start,
            "audioStartOffsetMs": tl.audio_start_offset_ms,
        }

    merged_refs = list(dict.fromkeys([*cfg.library_refs, *seg.library_refs]))
    source_payload = {
        "studio": "cutstudio",
        "projectId": pid,
        "projectRoot": str(root),
        "timelineId": tid,
        "segmentId": seg.id,
        "clipId": seg.clip_id,
        "inSec": seg.in_sec,
        "outSec": seg.out_sec,
        "durationSec": round(tl_dur, 4),
        "speed": seg.speed,
        "layoutMode": seg.layout_mode,
        "timelineStartSec": round(tl_start, 4),
    }
    spec_payload = {
        "fps": fps,
        "width": tl.width,
        "height": tl.height,
        "aspectRatio": tl.aspect_ratio,
        "anchorImagePath": str(anchor_abs),
        "anchorImageRelPath": anchor_rel,
        "lighting": anchor_info.get("lighting") or {},
        "audioBeatAnchor": beat_anchor,
        "libraryRefs": merged_refs,
    }
    manifest = bstore.create_span(source_payload, spec_payload, span_id=sid_span)
    return {
        "ok": True,
        "spanId": manifest["spanId"],
        "manifestPath": str(bstore.span_path(manifest["spanId"])),
        "anchorImagePath": str(anchor_abs),
        "fps": fps,
        "durationSec": round(tl_dur, 4),
        "span": manifest,
    }


def import_bridge_span(
    store: ProjectStore,
    project_id: str,
    span_id: str,
    *,
    timeline_id: str | None = None,
    segment_id: str | None = None,
    allow_fps_convert: bool = False,
    library_root: str | Path | None = None,
) -> dict[str, Any]:
    """Pull an approved CelStudio render into CutStudio as a self-contained video_override + targeted cache bust."""
    bstore = BridgeSpanStore(library_root)
    manifest = bstore.load_span(span_id)
    src = manifest.get("source") or {}
    delivery = manifest.get("delivery") or {}
    spec = manifest.get("spec") or {}

    render_raw = delivery.get("renderPath")
    if not render_raw or not os.path.exists(str(render_raw)):
        raise FileNotFoundError(
            f"BridgeSpan '{span_id}' mangler færdigrenderet fil (delivery.renderPath={render_raw})."
        )
    render_src = Path(str(render_raw)).resolve()
    expected_sha = delivery.get("renderSha256")
    actual_sha = sha256_file(render_src)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"BridgeSpan '{span_id}' SHA-256 mismatch på renderfil: {actual_sha} != {expected_sha}")

    pid = slugify(project_id or src.get("projectId") or "")
    tid = slugify(timeline_id or src.get("timelineId") or "")
    sid = str(segment_id or src.get("segmentId") or "")
    if not sid:
        raise ValueError("segment_id mangler for BridgeSpan import.")

    root = store.resolve_project_root(pid)
    prev_tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    clips_map = idx.by_id()

    deliv_fps = float(delivery.get("fps") or spec.get("fps") or prev_tl.fps)
    if abs(deliv_fps - prev_tl.fps) > 0.05 and not allow_fps_convert:
        raise ValueError(
            f"FPS-afvigelse: BridgeSpan '{span_id}' er {deliv_fps} fps, men tidslinjen '{tid}' er {prev_tl.fps} fps."
        )

    seg_idx = next((i for i, s in enumerate(prev_tl.v1_segments) if s.id == sid), None)
    if seg_idx is None:
        raise KeyError(f"Segment '{sid}' ikke fundet i tidslinje '{tid}'.")
    old_seg = prev_tl.v1_segments[seg_idx]
    clip = clips_map.get(old_seg.clip_id)

    # Copy render cleanly into <project_root>/processed/bridges/ (self-contained, never raw/)
    take_tag = slugify_id(str(delivery.get("take") or "A"))
    dest_name = f"{manifest['spanId']}_{take_tag}_{actual_sha[:8]}.mp4"
    rel_override = f"processed/bridges/{dest_name}"
    dest_abs = safe_subpath(root, rel_override)
    store.assert_writable(pid, dest_abs, is_edit=False)
    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    tmp_copy = dest_abs.with_name(f"{dest_abs.name}.{os.getpid()}.tmp")
    shutil.copy2(render_src, tmp_copy)
    os.replace(tmp_copy, dest_abs)

    # Targeted SHA-256 cache invalidation for ONLY the affected segment
    cache = SegmentCache(root / ".segment_cache")
    invalidated_keys: list[str] = []
    if clip is not None:
        for u_orig in (False, True):
            old_key = compute_segment_cache_key(old_seg, clip, prev_tl, clips_map, root, u_orig)
            if cache.invalidate(old_key):
                invalidated_keys.append(old_key)

    data = prev_tl.model_dump()
    seg_data = dict(data["v1_segments"][seg_idx])
    seg_data["video_override"] = rel_override
    seg_data["video_override_offset_sec"] = float(old_seg.in_sec)
    seg_data["video_override_is_timeline_speed"] = True
    seg_data["bridge_span_id"] = manifest["spanId"]
    data["v1_segments"][seg_idx] = seg_data

    new_tl = Timeline.model_validate(data)
    store.save_timeline(pid, tid, new_tl, snapshot=True)
    diff = store.diff_timelines(prev_tl, new_tl, prev_tl.version, new_tl.version).model_dump()

    manifest["status"] = "imported"
    bstore.append_history(
        manifest,
        "imported",
        {
            "studio": "cutstudio",
            "projectId": pid,
            "timelineId": tid,
            "segmentId": sid,
            "localOverridePath": rel_override,
            "renderSha256": actual_sha,
            "invalidatedCacheKeys": invalidated_keys,
        },
    )
    bstore.save_span(manifest)

    return {
        "ok": True,
        "spanId": manifest["spanId"],
        "projectId": pid,
        "timelineId": tid,
        "segmentId": sid,
        "videoOverride": rel_override,
        "videoOverrideOffsetSec": float(old_seg.in_sec),
        "videoOverrideIsTimelineSpeed": True,
        "invalidatedCacheKeys": invalidated_keys,
        "diff": diff,
    }
