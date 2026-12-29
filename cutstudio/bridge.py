"""CutStudio <-> CelStudio Bidirectional BridgeSpan engine (bridge_span/1.0) inkl. batch-orkestrering."""

from __future__ import annotations

import os
import shutil
import time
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
    batch_id: str | None = None,
    prompt_note: str | None = None,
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
    sid_span = slugify_id(span_id or seg.bridge_span_id or f"{pid}_{tid}_{seg.id}")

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
    if batch_id:
        source_payload["batchId"] = batch_id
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
    if prompt_note:
        spec_payload["promptNote"] = prompt_note
    manifest = bstore.create_span(source_payload, spec_payload, span_id=sid_span)
    return {
        "ok": True,
        "spanId": manifest["spanId"],
        "manifestPath": str(bstore.span_path(manifest["spanId"])),
        "anchorImagePath": str(anchor_abs),
        "fps": fps,
        "speed": seg.speed,
        "durationSec": round(tl_dur, 4),
        "span": manifest,
    }


def _prepare_bridge_segment_import(
    store: ProjectStore,
    bstore: BridgeSpanStore,
    pid: str,
    tid: str,
    root: Path,
    tl: Timeline,
    clips_map: dict,
    manifest: dict[str, Any],
    *,
    segment_id: str | None = None,
    allow_fps_convert: bool = False,
) -> tuple[int, dict[str, Any], dict[str, Any], list[str], str, str]:
    """Validate BridgeSpan delivery, copy to processed/bridges/, invalidate segment cache, return updated seg dict."""
    src = manifest.get("source") or {}
    delivery = manifest.get("delivery") or {}
    spec = manifest.get("spec") or {}
    span_id = manifest["spanId"]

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

    sid = str(segment_id or src.get("segmentId") or "")
    if not sid:
        raise ValueError(f"segment_id mangler for BridgeSpan '{span_id}'.")

    deliv_fps = float(delivery.get("fps") or spec.get("fps") or tl.fps)
    if abs(deliv_fps - tl.fps) > 0.05 and not allow_fps_convert:
        raise ValueError(
            f"FPS-afvigelse: BridgeSpan '{span_id}' er {deliv_fps} fps, men tidslinjen '{tid}' er {tl.fps} fps."
        )

    seg_idx = next((i for i, s in enumerate(tl.v1_segments) if s.id == sid), None)
    if seg_idx is None:
        raise KeyError(f"Segment '{sid}' ikke fundet i tidslinje '{tid}'.")
    old_seg = tl.v1_segments[seg_idx]
    clip = clips_map.get(old_seg.clip_id)

    take_tag = slugify_id(str(delivery.get("take") or "A"))
    dest_name = f"{span_id}_{take_tag}_{actual_sha[:8]}.mp4"
    rel_override = f"processed/bridges/{dest_name}"
    dest_abs = safe_subpath(root, rel_override)
    store.assert_writable(pid, dest_abs, is_edit=False)
    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    tmp_copy = dest_abs.with_name(f"{dest_abs.name}.{os.getpid()}.tmp")
    shutil.copy2(render_src, tmp_copy)
    os.replace(tmp_copy, dest_abs)

    cache = SegmentCache(store.project_cache_dir(pid, "segments"))
    invalidated_keys: list[str] = []
    if clip is not None:
        for u_orig in (False, True):
            old_key = compute_segment_cache_key(old_seg, clip, tl, clips_map, root, u_orig)
            if cache.invalidate(old_key):
                invalidated_keys.append(old_key)

    seg_data = old_seg.model_dump()
    seg_data["video_override"] = rel_override
    seg_data["video_override_offset_sec"] = float(old_seg.in_sec)
    seg_data["video_override_is_timeline_speed"] = True
    seg_data["bridge_span_id"] = span_id

    return seg_idx, seg_data, manifest, invalidated_keys, rel_override, actual_sha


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
    """Import a completed CelStudio BridgeSpan render into CutStudio as video_override & invalidate segment cache."""
    bstore = BridgeSpanStore(library_root)
    manifest = bstore.load_span(span_id)
    src = manifest.get("source") or {}

    pid = slugify(project_id or src.get("projectId") or "")
    tid = slugify(timeline_id or src.get("timelineId") or "")
    root = store.resolve_project_root(pid)
    prev_tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    clips_map = idx.by_id()

    seg_idx, seg_data, manifest, invalidated_keys, rel_override, actual_sha = _prepare_bridge_segment_import(
        store,
        bstore,
        pid,
        tid,
        root,
        prev_tl,
        clips_map,
        manifest,
        segment_id=segment_id,
        allow_fps_convert=allow_fps_convert,
    )

    data = prev_tl.model_dump()
    old_seg = prev_tl.v1_segments[seg_idx]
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
            "segmentId": seg_data["id"],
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
        "segmentId": seg_data["id"],
        "videoOverride": rel_override,
        "videoOverrideOffsetSec": float(old_seg.in_sec),
        "videoOverrideIsTimelineSpeed": True,
        "invalidatedCacheKeys": invalidated_keys,
        "diff": diff,
    }


def export_bridge_batch(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    segment_ids: list[str] | None = None,
    plan_id: str | None = None,
    library_root: str | Path | None = None,
    anchor_at: str = "in",
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Eksportér flere udpegede narrative beats/segmenter som én samlet BridgeSpan/1.0-batch mod CelStudio."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    prev_tl = store.load_timeline(pid, tid)

    beat_specs: dict[str, dict[str, Any]] = {}
    if plan_id:
        from cutstudio.narrative import load_narrative_plan

        plan = load_narrative_plan(store, pid, plan_id)
        for act in plan.acts:
            for beat in act.beats:
                if beat.bridge_insert and beat.bridge_insert.enabled:
                    base_id = f"{slugify(act.id)}_{slugify(beat.id)}"
                    beat_specs[base_id] = beat.bridge_insert.model_dump()
                    beat_specs[f"{base_id}_broll"] = beat.bridge_insert.model_dump()

    target_ids: list[str] = []
    if segment_ids:
        wanted = set(segment_ids)
        target_ids = [s.id for s in prev_tl.v1_segments if s.id in wanted]
    else:
        for s in prev_tl.v1_segments:
            if s.bridge_span_id or s.id in beat_specs:
                target_ids.append(s.id)

    if not target_ids:
        raise ValueError("Ingen segmenter udpeget til batch bridge export (angiv segment_ids eller beats med bridge_insert).")

    eff_batch_id = slugify_id(batch_id or f"batch_{pid}_{tid}_{int(time.time())}")
    exported_items: list[dict[str, Any]] = []
    span_by_seg: dict[str, str] = {}

    for seg in prev_tl.v1_segments:
        if seg.id not in target_ids:
            continue
        bspec = beat_specs.get(seg.id) or {}
        req_span_id = seg.bridge_span_id or bspec.get("span_id")
        eff_anchor = bspec.get("anchor_at") or anchor_at
        res = export_bridge_span(
            store,
            pid,
            tid,
            seg.id,
            span_id=req_span_id,
            library_root=library_root,
            anchor_at=eff_anchor,
            batch_id=eff_batch_id,
            prompt_note=bspec.get("prompt_note"),
        )
        span_by_seg[seg.id] = res["spanId"]
        exported_items.append(
            {
                "segmentId": seg.id,
                "spanId": res["spanId"],
                "fps": res["fps"],
                "speed": res["speed"],
                "durationSec": res["durationSec"],
                "status": "exported",
                "manifestPath": res["manifestPath"],
            }
        )

    # Atomisk opdatering af bridge_span_id på tidslinjens segmenter
    data = prev_tl.model_dump()
    for sdata in data["v1_segments"]:
        if sdata["id"] in span_by_seg:
            sdata["bridge_span_id"] = span_by_seg[sdata["id"]]
    new_tl = Timeline.model_validate(data)
    store.save_timeline(pid, tid, new_tl, snapshot=True)

    return {
        "ok": True,
        "batchId": eff_batch_id,
        "projectId": pid,
        "timelineId": tid,
        "exportedCount": len(exported_items),
        "spans": exported_items,
    }


def bridge_batch_status(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    library_root: str | Path | None = None,
) -> dict[str, Any]:
    """Spor status (exported/ingested/rendered/imported/missing) for alle BridgeSpans på en tidslinje."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    tl = store.load_timeline(pid, tid)
    bstore = BridgeSpanStore(library_root)

    items: list[dict[str, Any]] = []
    counts = {"pending": 0, "rendered": 0, "imported": 0, "missing": 0}
    seen_spans: set[str] = set()

    for seg in tl.v1_segments:
        if not seg.bridge_span_id:
            continue
        sid = seg.bridge_span_id
        seen_spans.add(sid)
        spath = bstore.span_path(sid)
        if not spath.exists():
            counts["missing"] += 1
            items.append(
                {
                    "segmentId": seg.id,
                    "spanId": sid,
                    "status": "missing",
                    "hasVideoOverride": bool(seg.video_override and (root / seg.video_override).exists()),
                    "speed": seg.speed,
                    "fps": tl.fps,
                }
            )
            continue
        manifest = bstore.load_span(sid)
        st = str(manifest.get("status") or "exported")
        has_ov = bool(seg.video_override and (root / seg.video_override).exists())
        if st == "imported" and has_ov:
            counts["imported"] += 1
        elif st == "rendered":
            counts["rendered"] += 1
        else:
            counts["pending"] += 1
        items.append(
            {
                "segmentId": seg.id,
                "spanId": sid,
                "status": st,
                "hasVideoOverride": has_ov,
                "speed": seg.speed,
                "fps": (manifest.get("spec") or {}).get("fps") or tl.fps,
                "renderPath": (manifest.get("delivery") or {}).get("renderPath"),
            }
        )

    total = len(items)
    all_imported = total > 0 and counts["imported"] == total and counts["missing"] == 0
    return {
        "ok": True,
        "projectId": pid,
        "timelineId": tid,
        "total": total,
        "counts": counts,
        "allImported": all_imported,
        "spans": items,
    }


def import_bridge_batch(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    span_ids: list[str] | None = None,
    library_root: str | Path | None = None,
    allow_partial: bool = True,
    allow_fps_convert: bool = False,
) -> dict[str, Any]:
    """Importér færdige BridgeSpan-renders tilbage til CutStudio (håndterer delvist færdige batches atomisk)."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    prev_tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    clips_map = idx.by_id()
    bstore = BridgeSpanStore(library_root)

    if span_ids:
        target_spans = list(dict.fromkeys(span_ids))
    else:
        target_spans = [s.bridge_span_id for s in prev_tl.v1_segments if s.bridge_span_id]

    if not target_spans:
        raise ValueError(f"Ingen BridgeSpans registreret på tidslinje '{tid}'.")

    manifests: dict[str, dict[str, Any]] = {}
    pending_list: list[str] = []
    ready_list: list[str] = []
    already_list: list[str] = []

    for sid in target_spans:
        spath = bstore.span_path(sid)
        if not spath.exists():
            pending_list.append(sid)
            continue
        m = bstore.load_span(sid)
        manifests[sid] = m
        st = str(m.get("status") or "exported")
        seg_match = next((s for s in prev_tl.v1_segments if s.bridge_span_id == sid), None)
        already_on_tl = bool(seg_match and seg_match.video_override and (root / seg_match.video_override).exists())
        if st == "imported" and already_on_tl:
            already_list.append(sid)
        elif st == "rendered" or ((m.get("delivery") or {}).get("renderPath") and os.path.exists(str((m.get("delivery") or {}).get("renderPath")))):
            ready_list.append(sid)
        else:
            pending_list.append(sid)

    if pending_list and not allow_partial:
        raise ValueError(
            f"Delvist batch blokeret (allow_partial=False); afventende/manglende BridgeSpans: {pending_list}"
        )

    data = prev_tl.model_dump()
    all_invalidated: list[str] = []
    results: list[dict[str, Any]] = []
    imported_manifests: list[tuple[dict[str, Any], str, str, str]] = []

    for sid in ready_list:
        m = manifests[sid]
        seg_idx, seg_data, m_upd, inv_keys, rel_ov, actual_sha = _prepare_bridge_segment_import(
            store,
            bstore,
            pid,
            tid,
            root,
            prev_tl,
            clips_map,
            m,
            allow_fps_convert=allow_fps_convert,
        )
        data["v1_segments"][seg_idx] = seg_data
        all_invalidated.extend(inv_keys)
        imported_manifests.append((m_upd, seg_data["id"], rel_ov, actual_sha))
        results.append(
            {
                "spanId": sid,
                "segmentId": seg_data["id"],
                "status": "imported",
                "videoOverride": rel_ov,
                "invalidatedCacheKeys": inv_keys,
            }
        )

    for sid in already_list:
        results.append({"spanId": sid, "status": "already_imported"})
    for sid in pending_list:
        st = str((manifests.get(sid) or {}).get("status") or "missing")
        results.append({"spanId": sid, "status": f"skipped_{st}"})

    diff = None
    if imported_manifests:
        new_tl = Timeline.model_validate(data)
        store.save_timeline(pid, tid, new_tl, snapshot=True)
        diff = store.diff_timelines(prev_tl, new_tl, prev_tl.version, new_tl.version).model_dump()
        for m_upd, seg_id, rel_ov, actual_sha in imported_manifests:
            m_upd["status"] = "imported"
            bstore.append_history(
                m_upd,
                "imported",
                {
                    "studio": "cutstudio",
                    "projectId": pid,
                    "timelineId": tid,
                    "segmentId": seg_id,
                    "localOverridePath": rel_ov,
                    "renderSha256": actual_sha,
                },
            )
            bstore.save_span(m_upd)

    return {
        "ok": True,
        "projectId": pid,
        "timelineId": tid,
        "importedCount": len(imported_manifests),
        "alreadyImportedCount": len(already_list),
        "skippedPendingCount": len(pending_list),
        "invalidatedCacheKeys": all_invalidated,
        "results": results,
        "diff": diff,
    }
