"""Tekstbaseret interview-klipning, deterministisk dialogudtræk & B-roll-dækning med J/L-cut."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

from cutstudio.inspect import resolve_project_path
from cutstudio.media_bin import get_ffmpeg_bin
from cutstudio.project_store import ProjectStore, safe_subpath, slugify
from cutstudio.schema import (
    AudioClip,
    ClipEntry,
    ClipsIndex,
    Timeline,
    VideoSegment,
    quantize_to_fps,
)


def _atempo_chain(speed: float) -> list[str]:
    """Build ffmpeg-valid atempo filter chain (each stage within [0.5, 2.0])."""
    filters: list[str] = []
    rem = float(speed)
    while rem < 0.5 - 1e-6:
        filters.append("atempo=0.5")
        rem /= 0.5
    while rem > 2.0 + 1e-6:
        filters.append("atempo=2.0")
        rem /= 2.0
    if abs(rem - 1.0) > 1e-4:
        filters.append(f"atempo={rem:.5f}")
    return filters


def search_soundbites(
    index: ClipsIndex,
    *,
    query: str | None = None,
    clip_id: str | None = None,
    min_duration: float = 0.25,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Søg efter transskriberede replikker/soundbites på tværs af råklip i ClipsIndex."""
    q = (query or "").strip().lower()
    clips = [index.by_id()[clip_id]] if clip_id and clip_id in index.by_id() else index.clips
    hits: list[dict[str, Any]] = []
    for clip in clips:
        if clip.media_type != "video" or not clip.transcript:
            continue
        for idx_t, tseg in enumerate(clip.transcript):
            dur = round(max(0.0, float(tseg.end_sec) - float(tseg.start_sec)), 3)
            if dur < float(min_duration):
                continue
            txt = tseg.text.strip()
            if q and q not in txt.lower():
                continue
            hits.append(
                {
                    "clip_id": clip.clip_id,
                    "transcript_index": idx_t,
                    "start_sec": round(float(tseg.start_sec), 3),
                    "end_sec": round(float(tseg.end_sec), 3),
                    "duration_sec": dur,
                    "text": txt,
                    "has_audio": bool(clip.has_audio),
                    "fps": clip.fps,
                }
            )
            if len(hits) >= max(1, int(limit)):
                return hits
    return hits


def extract_dialogue_wav(
    project_root: Path,
    clip: ClipEntry,
    in_sec: float,
    out_sec: float,
    *,
    speed: float = 1.0,
    micro_fade_sec: float = 0.025,
    store: ProjectStore | None = None,
    project_id: str | None = None,
) -> tuple[str, float]:
    """Udtræk deterministisk 48 kHz stereo PCM WAV til processed/dialogue/ med klik-fri micro-fade."""
    src_p = resolve_project_path(project_root, clip.source_path)
    if not src_p.exists():
        raise FileNotFoundError(f"Råklip mangler til dialogudtræk: {src_p}")

    src_in = max(0.0, float(in_sec))
    src_out = min(float(clip.duration_sec), max(src_in + 0.08, float(out_sec)))
    spd = max(0.1, float(speed))
    dur_timeline = max(0.08, (src_out - src_in) / spd)
    mf = max(0.0, min(float(micro_fade_sec), dur_timeline * 0.35))

    in_ms = int(round(src_in * 1000))
    out_ms = int(round(src_out * 1000))
    spd_pct = int(round(spd * 100))
    sig_raw = f"{clip.clip_id}|{clip.source_path}|{in_ms}|{out_ms}|{spd_pct}|{int(round(mf * 1000))}"
    digest = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:10]
    fname = f"dlg_{slugify(clip.clip_id)}_{in_ms}_{out_ms}_spd{spd_pct}_{digest}.wav"
    rel_out = f"processed/dialogue/{fname}"
    out_abs = safe_subpath(project_root, rel_out)

    if store is not None and project_id:
        store.assert_writable(project_id, out_abs, is_edit=False)
    else:
        raw_abs = (project_root / "raw").resolve()
        if str(out_abs.resolve()).startswith(str(raw_abs) + os.sep):
            raise PermissionError(f"Skriveforbud brudt: {out_abs}")

    if out_abs.exists() and out_abs.stat().st_size > 128:
        return rel_out, round(dur_timeline, 4)

    out_abs.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_abs.with_name(f".{out_abs.name}.{os.getpid()}.tmp.wav")

    af_parts: list[str] = []
    if abs(spd - 1.0) > 0.005:
        af_parts.extend(_atempo_chain(spd))
    if mf > 0.002 and dur_timeline > 0.06:
        out_fade_start = max(0.0, dur_timeline - mf)
        af_parts.append(f"afade=t=in:st=0:d={mf:.4f}")
        af_parts.append(f"afade=t=out:st={out_fade_start:.4f}:d={mf:.4f}")

    cmd = [
        get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{src_in:.4f}",
        "-t", f"{(src_out - src_in):.4f}",
        "-i", str(src_p),
        "-vn",
    ]
    if af_parts:
        cmd += ["-af", ",".join(af_parts)]
    cmd += ["-ac", "2", "-ar", "48000", str(tmp_wav)]
    subprocess.run(cmd, check=True)
    os.replace(tmp_wav, out_abs)
    return rel_out, round(dur_timeline, 4)


def build_interview_segments(
    index: ClipsIndex,
    selections: list[dict],
    fps: float = 25.0,
    pad_in_sec: float = 0.12,
    pad_out_sec: float = 0.28,
    j_cut_sec: float = -0.35,
    layout_mode: str = "postcard",
    scene_name: str = "Interview",
) -> list[VideoSegment]:
    """Konvertér transskript-søgninger eller eksplicitte tidsspand til stramme J-cut V1-segmenter."""
    clips_map = index.by_id()
    raw_spans: list[dict] = []

    for sel in selections:
        cid = sel.get("clip_id")
        query = (sel.get("query") or "").strip().lower()
        if cid and "start_sec" in sel and "end_sec" in sel:
            clip = clips_map.get(cid)
            if clip is None:
                raise KeyError(f"Ukendt clip_id: '{cid}'")
            raw_spans.append({
                "clip": clip,
                "start": max(0.0, float(sel["start_sec"]) - pad_in_sec),
                "end": min(clip.duration_sec, float(sel["end_sec"]) + pad_out_sec),
                "note": sel.get("note") or f"Valgt span {sel['start_sec']:.2f}-{sel['end_sec']:.2f}s",
            })
        elif query:
            cands = [clips_map[cid]] if cid and cid in clips_map else index.clips
            for clip in cands:
                for tseg in clip.transcript:
                    if query in tseg.text.lower():
                        raw_spans.append({
                            "clip": clip,
                            "start": max(0.0, tseg.start_sec - pad_in_sec),
                            "end": min(clip.duration_sec, tseg.end_sec + pad_out_sec),
                            "note": tseg.text.strip(),
                        })
        else:
            raise ValueError("Hver selection skal have enten (clip_id + start_sec + end_sec) eller query.")

    if not raw_spans:
        return []

    # Flet tætte spand inden for samme clip_id (< 0.45s gap) for roligt interviewflow
    merged: list[dict] = []
    for sp in raw_spans:
        if (
            merged
            and merged[-1]["clip"].clip_id == sp["clip"].clip_id
            and sp["start"] <= merged[-1]["end"] + 0.45
            and sp["start"] >= merged[-1]["start"]
        ):
            merged[-1]["end"] = max(merged[-1]["end"], sp["end"])
            merged[-1]["note"] = f"{merged[-1]['note']} / {sp['note']}"
        else:
            merged.append(sp)

    segments: list[VideoSegment] = []
    for i, sp in enumerate(merged, start=1):
        clip = sp["clip"]
        in_s = quantize_to_fps(max(0.0, sp["start"]), fps)
        out_s = quantize_to_fps(min(clip.duration_sec, max(in_s + 0.24, sp["end"])), fps)
        # J-cut må aldrig række før 0.0 i kilden
        safe_j = max(-in_s, j_cut_sec) if i > 1 else 0.0
        segments.append(
            VideoSegment(
                id=f"iv_{i:02d}",
                clip_id=clip.clip_id,
                scene=scene_name,
                in_sec=in_s,
                out_sec=out_s,
                speed=1.0,
                layout_mode=layout_mode,  # type: ignore[arg-type]
                bg_color="#F4EFE6",
                use_source_audio=True,
                audio_gain_db=1.5,
                audio_in_offset=round(safe_j, 2),
                audio_out_offset=0.15,
                transition_in="cut",
                note=sp["note"][:180],
            )
        )
    return segments


def build_broll_covered_pieces(
    project_root: Path,
    base_seg: VideoSegment,
    source_clip: ClipEntry,
    broll_clip: ClipEntry,
    timeline_start_sec: float,
    fps: float,
    *,
    broll_in_sec: float = 0.0,
    cover_offset_sec: float = 0.6,
    cover_duration_sec: float | None = None,
    broll_layout_mode: str | None = None,
    micro_fade_sec: float = 0.025,
    store: ProjectStore | None = None,
    project_id: str | None = None,
    bridge_map: dict[str, VideoSegment] | None = None,
) -> tuple[list[VideoSegment], AudioClip | None]:
    """Del ét A-roll-segment op med B-roll-dækning og ubrudt A1-dialog (0 dobbeltlyd på V1)."""
    tl_dur = quantize_to_fps(base_seg.timeline_duration_sec, fps)
    min_piece = max(4.0 / max(1.0, fps), 0.24)
    if tl_dur < min_piece * 1.5:
        raise ValueError(
            f"Segment '{base_seg.id}' ({tl_dur:.2f}s) er for kort til sikker B-roll-dækning."
        )

    dialogue_clip: AudioClip | None = None
    if base_seg.use_source_audio and source_clip.has_audio:
        dlg_rel, dlg_dur = extract_dialogue_wav(
            project_root,
            source_clip,
            base_seg.in_sec,
            base_seg.out_sec,
            speed=base_seg.speed,
            micro_fade_sec=micro_fade_sec,
            store=store,
            project_id=project_id,
        )
        dialogue_clip = AudioClip(
            id=f"dlg_{slugify(base_seg.id)}",
            source_path=dlg_rel,
            timeline_start_sec=round(max(0.0, timeline_start_sec), 3),
            in_sec=0.0,
            out_sec=round(min(dlg_dur, tl_dur), 3),
            gain_db=base_seg.audio_gain_db,
            fade_in_sec=micro_fade_sec,
            fade_out_sec=micro_fade_sec,
            note=f"Udtrukket dialog for {base_seg.id}",
        )

    intro_dur = quantize_to_fps(max(0.0, min(float(cover_offset_sec), tl_dur * 0.5)), fps)
    if 0.0 < intro_dur < min_piece:
        intro_dur = quantize_to_fps(min_piece, fps)

    max_cover = max(min_piece, tl_dur - intro_dur)
    if cover_duration_sec is not None:
        raw_cover = min(max_cover, max(min_piece, float(cover_duration_sec)))
    else:
        raw_cover = max(min_piece, tl_dur - intro_dur - min_piece if tl_dur - intro_dur > min_piece * 2 else max_cover)
    cover_dur = quantize_to_fps(raw_cover, fps)
    tail_dur = quantize_to_fps(max(0.0, tl_dur - intro_dur - cover_dur), fps)
    if 0.0 < tail_dur < min_piece:
        cover_dur = quantize_to_fps(tl_dur - intro_dur, fps)
        tail_dur = 0.0

    max_broll_avail = max(min_piece, broll_clip.duration_sec - float(broll_in_sec)) if broll_clip.media_type != "image" else cover_dur
    if cover_dur > max_broll_avail:
        cover_dur = quantize_to_fps(max_broll_avail, fps)
        tail_dur = quantize_to_fps(max(0.0, tl_dur - intro_dur - cover_dur), fps)

    def _apply_preserved_bridge(seg: VideoSegment) -> VideoSegment:
        if bridge_map and seg.id in bridge_map:
            prev = bridge_map[seg.id]
            return seg.model_copy(
                update={
                    "bridge_span_id": prev.bridge_span_id,
                    "video_override": prev.video_override,
                    "video_override_offset_sec": prev.video_override_offset_sec,
                    "video_override_is_timeline_speed": prev.video_override_is_timeline_speed,
                }
            )
        return seg

    pieces: list[VideoSegment] = []
    src_cursor = base_seg.in_sec

    if intro_dur >= min_piece:
        src_intro_end = quantize_to_fps(min(base_seg.out_sec, src_cursor + intro_dur * base_seg.speed), fps)
        if src_intro_end > src_cursor + 0.08:
            pieces.append(
                _apply_preserved_bridge(
                    VideoSegment(
                        id=f"{base_seg.id}_a",
                        clip_id=base_seg.clip_id,
                        scene=base_seg.scene,
                        in_sec=src_cursor,
                        out_sec=src_intro_end,
                        speed=base_seg.speed,
                        layout_mode=base_seg.layout_mode,
                        bg_color=base_seg.bg_color,
                        crop=base_seg.crop,
                        use_source_audio=False,
                        library_refs=list(base_seg.library_refs),
                        transition_in=base_seg.transition_in,
                        note=base_seg.note,
                    )
                )
            )
            src_cursor = src_intro_end

    b_in = quantize_to_fps(max(0.0, float(broll_in_sec)), fps)
    b_out = quantize_to_fps(b_in + cover_dur, fps)
    if broll_clip.media_type != "image":
        b_out = min(broll_clip.duration_sec, b_out)
    pieces.append(
        _apply_preserved_bridge(
            VideoSegment(
                id=f"{base_seg.id}_broll",
                clip_id=broll_clip.clip_id,
                scene=f"{base_seg.scene} · B-roll",
                in_sec=b_in,
                out_sec=max(b_in + 0.16, b_out),
                speed=1.0,
                layout_mode=(broll_layout_mode or base_seg.layout_mode),  # type: ignore[arg-type]
                bg_color=base_seg.bg_color,
                use_source_audio=False,
                library_refs=list(base_seg.library_refs),
                transition_in="cut",
                note=f"B-roll dækning over {base_seg.id}",
            )
        )
    )
    src_cursor = quantize_to_fps(min(base_seg.out_sec, src_cursor + cover_dur * base_seg.speed), fps)

    if tail_dur >= min_piece and base_seg.out_sec - src_cursor >= min_piece * base_seg.speed:
        pieces.append(
            _apply_preserved_bridge(
                VideoSegment(
                    id=f"{base_seg.id}_tail",
                    clip_id=base_seg.clip_id,
                    scene=base_seg.scene,
                    in_sec=src_cursor,
                    out_sec=base_seg.out_sec,
                    speed=base_seg.speed,
                    layout_mode=base_seg.layout_mode,
                    bg_color=base_seg.bg_color,
                    crop=base_seg.crop,
                    use_source_audio=False,
                    library_refs=list(base_seg.library_refs),
                    transition_in="cut",
                    note=base_seg.note,
                )
            )
        )

    return pieces, dialogue_clip


def cover_segment_with_broll(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    target_segment_id: str,
    broll_clip_id: str,
    *,
    broll_in_sec: float = 0.0,
    cover_offset_sec: float = 0.6,
    cover_duration_sec: float | None = None,
    layout_mode: str | None = None,
    micro_fade_sec: float = 0.025,
) -> dict[str, Any]:
    """Dæk et V1 A-roll-klip med B-roll, mens kildedialogen flyttes sikkert til A1 uden dobbelt-lyd."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    prev_tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    clips_map = idx.by_id()

    if broll_clip_id not in clips_map:
        raise KeyError(f"Ukendt broll_clip_id: '{broll_clip_id}'")
    broll_clip = clips_map[broll_clip_id]

    layout = prev_tl.computed_v1_layout()
    target_item = next((it for it in layout if it["segment"].id == target_segment_id), None)
    if target_item is None:
        raise KeyError(f"Segment '{target_segment_id}' ikke fundet på tidslinjen '{tid}'.")
    target_seg: VideoSegment = target_item["segment"]
    src_clip = clips_map.get(target_seg.clip_id)
    if src_clip is None:
        raise KeyError(f"Ukendt source clip_id: '{target_seg.clip_id}'")

    pieces, dlg_clip = build_broll_covered_pieces(
        root,
        target_seg,
        src_clip,
        broll_clip,
        float(target_item["timeline_start"]),
        prev_tl.fps,
        broll_in_sec=broll_in_sec,
        cover_offset_sec=cover_offset_sec,
        cover_duration_sec=cover_duration_sec,
        broll_layout_mode=layout_mode,
        micro_fade_sec=micro_fade_sec,
        store=store,
        project_id=pid,
    )

    new_v1: list[VideoSegment] = []
    for seg in prev_tl.v1_segments:
        if seg.id == target_segment_id:
            new_v1.extend(pieces)
        else:
            new_v1.append(seg)

    new_a1 = list(prev_tl.a1_voiceover)
    if dlg_clip is not None:
        new_a1 = [a for a in new_a1 if a.id != dlg_clip.id]
        new_a1.append(dlg_clip)

    new_tl = prev_tl.model_copy(update={"v1_segments": new_v1, "a1_voiceover": new_a1})
    store.save_timeline(pid, tid, new_tl, snapshot=True)
    diff = store.diff_timelines(prev_tl, new_tl, prev_tl.version, new_tl.version).model_dump()
    return {
        "ok": True,
        "project_id": pid,
        "timeline_id": tid,
        "target_segment_id": target_segment_id,
        "segments_created": [p.model_dump() for p in pieces],
        "dialogue_audio_clip": dlg_clip.model_dump() if dlg_clip else None,
        "v1_source_audio_disabled": all(not p.use_source_audio for p in pieces),
        "diff": diff,
    }


def assemble_dialogue_timeline(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    selections: list[dict],
    *,
    j_cut_sec: float = -0.25,
    layout_mode: str = "postcard",
    scene_name: str = "Dialogue",
    broll_covers: list[dict] | None = None,
    append: bool = False,
    micro_fade_sec: float = 0.025,
) -> dict[str, Any]:
    """Saml soundbites til stram J-cut dialogsekvens og påfør evt. B-roll-dækning."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    prev_tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)

    segs = build_interview_segments(
        idx,
        selections,
        fps=prev_tl.fps,
        j_cut_sec=j_cut_sec,
        layout_mode=layout_mode,
        scene_name=scene_name,
    )
    if not segs:
        raise ValueError("Ingen matchende soundbites/transskriptioner fundet for selections.")

    existing_ids = {s.id for s in prev_tl.v1_segments} if append else set()
    final_segs: list[VideoSegment] = []
    for i, seg in enumerate(segs, start=1):
        sid = seg.id
        if sid in existing_ids:
            n = i
            while f"dlg_{n:02d}" in existing_ids:
                n += 1
            sid = f"dlg_{n:02d}"
        existing_ids.add(sid)
        final_segs.append(seg.model_copy(update={"id": sid}))

    base_v1 = [*prev_tl.v1_segments, *final_segs] if append else final_segs
    tl_tmp = prev_tl.model_copy(update={"v1_segments": base_v1})
    store.save_timeline(pid, tid, tl_tmp, snapshot=True)

    cover_results: list[dict] = []
    for cov in broll_covers or []:
        target_id = cov.get("segment_id")
        if not target_id and "segment_index" in cov:
            s_idx = int(cov["segment_index"])
            if 0 <= s_idx < len(final_segs):
                target_id = final_segs[s_idx].id
        if target_id:
            res = cover_segment_with_broll(
                store,
                pid,
                tid,
                target_id,
                str(cov["broll_clip_id"]),
                broll_in_sec=float(cov.get("broll_in_sec", 0.0)),
                cover_offset_sec=float(cov.get("cover_offset_sec", 0.6)),
                cover_duration_sec=cov.get("cover_duration_sec"),
                layout_mode=cov.get("layout_mode"),
                micro_fade_sec=micro_fade_sec,
            )
            cover_results.append(res)

    final_tl = store.load_timeline(pid, tid)
    return {
        "ok": True,
        "project_id": pid,
        "timeline_id": tid,
        "dialogue_segments": len(final_segs),
        "broll_covers_applied": len(cover_results),
        "timeline_segment_count": len(final_tl.v1_segments),
        "a1_dialogue_clips": len(final_tl.a1_voiceover),
    }
