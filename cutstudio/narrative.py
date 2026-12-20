"""CutStudio v2.0 Narrativ struktur, akt-/beat-planlægning og idempotent tidslinjekompiler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from cutstudio.audio_mix import generate_auto_duck_keyframes
from cutstudio.project_store import ProjectStore, atomic_write_text, safe_subpath, slugify
from cutstudio.schema import (
    AudioClip,
    ClipsIndex,
    Marker,
    Timeline,
    TitleCard,
    VideoSegment,
    aspect_dimensions,
    quantize_to_fps,
)
from cutstudio.studio_fabric import validate_fps
from cutstudio.transcript_edit import build_broll_covered_pieces, search_soundbites

NARRATIVE_SCHEMA_VERSION = "narrative_plan/1.0"

PACING_CAP_SEC = {
    "tight": 4.0,
    "measured": 8.0,
    "breath": 16.0,
}


class BridgeInsertSpec(BaseModel):
    enabled: bool = True
    style_preset_ref: str | None = None
    anchor_at: Literal["in", "mid", "out"] = "in"
    prompt_note: str = ""
    span_id: str | None = None


class BRollCoverSpec(BaseModel):
    clip_id: str
    in_sec: float = Field(default=0.0, ge=0.0)
    cover_offset_sec: float = Field(default=0.6, ge=0.0)
    cover_duration_sec: float | None = Field(default=None, gt=0.1)
    layout_mode: Literal["fill", "postcard", "fit"] = "postcard"


class NarrativeBeat(BaseModel):
    id: str
    title: str = ""
    role: Literal["setup", "build", "contrast", "turn", "payoff", "stinger"] = "build"
    pacing: Literal["tight", "measured", "breath"] = "measured"
    target_duration_sec: float | None = Field(default=None, gt=0.1)
    clip_id: str | None = None
    in_sec: float | None = Field(default=None, ge=0.0)
    out_sec: float | None = Field(default=None, gt=0.0)
    speed: float = Field(default=1.0, gt=0.05, le=8.0)
    transcript_query: str | None = None
    layout_mode: Literal["fill", "postcard", "fit", "diptych", "triptych"] = "postcard"
    bg_color: str = "#F4EFE6"
    use_source_audio: bool = True
    audio_gain_db: float = 0.0
    j_cut_sec: float = Field(default=0.0, ge=-3.0, le=0.0)
    l_cut_sec: float = Field(default=0.0, ge=0.0, le=3.0)
    b_roll: BRollCoverSpec | None = None
    bridge_insert: BridgeInsertSpec | None = None
    library_refs: list[str] = Field(default_factory=list)
    sfx_preset: str | None = None
    title_card: dict[str, Any] | None = None
    note: str = ""


class NarrativeAct(BaseModel):
    id: str
    title: str
    beats: list[NarrativeBeat] = Field(default_factory=list)


class NarrativePlan(BaseModel):
    schema_version: str = NARRATIVE_SCHEMA_VERSION
    id: str
    project_id: str
    title: str
    description: str = ""
    fps: float = Field(default=25.0, gt=0.0)
    aspect_ratio: Literal["16:9", "9:16", "4:5"] = "16:9"
    music_source_path: str | None = None
    music_in_sec: float = Field(default=0.0, ge=0.0)
    music_gain_db: float = -8.0
    audio_start_offset_ms: int = Field(default=0, ge=0)
    mute_music_track_on_export: bool = False
    planned_silent_tail_sec: float = Field(default=0.0, ge=0.0)
    auto_duck_music_db: float = -8.5
    library_refs: list[str] = Field(default_factory=list)
    acts: list[NarrativeAct] = Field(default_factory=list)

    @field_validator("fps")
    @classmethod
    def check_fps(cls, v: float) -> float:
        return float(validate_fps(v, default=25))


def plan_path(store: ProjectStore, project_id: str, plan_id: str) -> Path:
    root = store.resolve_project_root(slugify(project_id))
    return safe_subpath(root / "edits", f"narrative_{slugify(plan_id)}.json")


def save_narrative_plan(store: ProjectStore, plan: NarrativePlan) -> Path:
    pid = slugify(plan.project_id)
    p = plan_path(store, pid, plan.id)
    store.assert_writable(pid, p, is_edit=True)
    atomic_write_text(p, plan.model_dump_json(indent=2) + "\n")
    return p


def load_narrative_plan(store: ProjectStore, project_id: str, plan_id: str) -> NarrativePlan:
    p = plan_path(store, project_id, plan_id)
    if not p.exists():
        raise FileNotFoundError(f"Narrativ plan '{plan_id}' findes ikke i projekt '{project_id}'.")
    return NarrativePlan.model_validate_json(p.read_text(encoding="utf-8"))


def list_narrative_plans(store: ProjectStore, project_id: str) -> list[dict[str, Any]]:
    root = store.resolve_project_root(slugify(project_id))
    edits_dir = root / "edits"
    if not edits_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for f in sorted(edits_dir.glob("narrative_*.json")):
        try:
            pl = NarrativePlan.model_validate_json(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append(
            {
                "id": pl.id,
                "title": pl.title,
                "fps": pl.fps,
                "aspect_ratio": pl.aspect_ratio,
                "act_count": len(pl.acts),
                "beat_count": sum(len(a.beats) for a in pl.acts),
            }
        )
    return out


def upsert_narrative_beat(
    store: ProjectStore,
    project_id: str,
    plan_id: str,
    act_id: str,
    beat_data: dict[str, Any],
    *,
    act_title: str | None = None,
) -> dict[str, Any]:
    plan = load_narrative_plan(store, project_id, plan_id)
    aid = slugify(act_id)
    beat = NarrativeBeat.model_validate(beat_data)
    act = next((a for a in plan.acts if a.id == aid), None)
    if act is None:
        act = NarrativeAct(id=aid, title=str(act_title or aid.title()), beats=[beat])
        plan.acts.append(act)
    else:
        if act_title:
            act.title = str(act_title)
        idx = next((i for i, b in enumerate(act.beats) if b.id == beat.id), None)
        if idx is not None:
            act.beats[idx] = beat
        else:
            act.beats.append(beat)
    p = save_narrative_plan(store, plan)
    return {"ok": True, "plan_id": plan.id, "act_id": aid, "beat_id": beat.id, "plan_path": str(p)}


def _resolve_beat_source_span(
    beat: NarrativeBeat,
    index: ClipsIndex,
    fps: float,
) -> tuple[str, float, float, str]:
    clips_map = index.by_id()
    note_txt = beat.note or beat.title or beat.role

    if beat.clip_id and beat.clip_id in clips_map:
        clip = clips_map[beat.clip_id]
        in_s = float(beat.in_sec or 0.0)
        if beat.out_sec is not None:
            out_s = float(beat.out_sec)
        elif beat.target_duration_sec is not None:
            out_s = in_s + float(beat.target_duration_sec) * float(beat.speed)
        else:
            cap_tl = PACING_CAP_SEC.get(beat.pacing, 8.0)
            out_s = in_s + min(clip.duration_sec - in_s, cap_tl * float(beat.speed))
        if beat.transcript_query and beat.in_sec is None and beat.out_sec is None:
            hits = search_soundbites(index, query=beat.transcript_query, clip_id=clip.clip_id, limit=1)
            if hits:
                in_s = max(0.0, hits[0]["start_sec"] - 0.12)
                out_s = min(clip.duration_sec, hits[0]["end_sec"] + 0.24)
                note_txt = hits[0]["text"]
    elif beat.transcript_query:
        hits = search_soundbites(index, query=beat.transcript_query, limit=1)
        if not hits:
            raise ValueError(
                f"Beat '{beat.id}' fandt ingen soundbites for query '{beat.transcript_query}'."
            )
        h = hits[0]
        clip = clips_map[h["clip_id"]]
        in_s = max(0.0, h["start_sec"] - 0.12)
        out_s = min(clip.duration_sec, h["end_sec"] + 0.24)
        note_txt = h["text"]
    else:
        raise ValueError(f"Beat '{beat.id}' mangler gyldig clip_id eller transcript_query.")

    in_q = quantize_to_fps(max(0.0, in_s), fps)
    min_src = max(0.24, (4.0 / max(1.0, fps)) * beat.speed)
    if clip.media_type != "image":
        out_s = min(clip.duration_sec, max(in_q + min_src, out_s))
    else:
        out_s = max(in_q + min_src, out_s)
    out_q = quantize_to_fps(out_s, fps)
    if out_q <= in_q:
        out_q = quantize_to_fps(in_q + min_src, fps)
    return clip.clip_id, in_q, out_q, note_txt


def compile_narrative_timeline(
    store: ProjectStore,
    project_id: str,
    plan_id: str,
    timeline_id: str,
    *,
    preserve_bridges: bool = True,
    auto_duck: bool = True,
    micro_fade_sec: float = 0.025,
) -> dict[str, Any]:
    """Kompilér en NarrativePlan til en redigerbar Timeline med bevarede BridgeSpans og Undo-snapshot."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    plan = load_narrative_plan(store, pid, plan_id)
    idx = store.load_index(pid)
    clips_map = idx.by_id()
    fps = validate_fps(plan.fps, default=25)

    # Idempotent bridge preservation & diff tracking if target timeline exists
    prev_tl: Timeline | None = None
    prev_bridges: dict[str, VideoSegment] = {}
    tl_file = store.timeline_path(pid, tid)
    if tl_file.exists():
        prev_tl = store.load_timeline(pid, tid)
        if preserve_bridges:
            for s in prev_tl.v1_segments:
                if s.bridge_span_id or s.video_override:
                    prev_bridges[s.id] = s

    v1_segments: list[VideoSegment] = []
    v2_titles: list[TitleCard] = []
    a1_voiceover: list[AudioClip] = []
    a2_sfx: list[AudioClip] = []
    markers: list[Marker] = []

    cursor = 0.0
    preserved_count = 0

    for act in plan.acts:
        markers.append(
            Marker(
                id=f"act_{slugify(act.id)}",
                time_sec=round(cursor, 3),
                label=f"ACT: {act.title}",
                kind="chapter",
                color="#6E5075",
            )
        )
        for beat in act.beats:
            seg_base_id = f"{slugify(act.id)}_{slugify(beat.id)}"
            cid, in_q, out_q, beat_note = _resolve_beat_source_span(beat, idx, float(fps))
            src_clip = clips_map[cid]

            merged_refs = list(plan.library_refs)
            for ref in beat.library_refs:
                if ref not in merged_refs:
                    merged_refs.append(ref)
            if beat.bridge_insert and beat.bridge_insert.style_preset_ref:
                sref = beat.bridge_insert.style_preset_ref
                if sref not in merged_refs:
                    merged_refs.append(sref)

            safe_j = max(-in_q, float(beat.j_cut_sec)) if (cursor > 0.0 and src_clip.media_type != "image") else 0.0
            safe_l = min(max(0.0, src_clip.duration_sec - out_q), float(beat.l_cut_sec)) if src_clip.media_type != "image" else 0.0

            base_seg = VideoSegment(
                id=seg_base_id,
                clip_id=cid,
                scene=f"{act.title} · {beat.title or beat.role}",
                in_sec=in_q,
                out_sec=out_q,
                speed=float(beat.speed),
                layout_mode=beat.layout_mode,
                bg_color=beat.bg_color,
                use_source_audio=bool(beat.use_source_audio),
                audio_gain_db=float(beat.audio_gain_db),
                audio_in_offset=round(safe_j, 3),
                audio_out_offset=round(safe_l, 3),
                library_refs=merged_refs,
                transition_in="cut",
                note=beat_note[:180],
            )

            if beat.role in ("turn", "payoff", "stinger") or (beat.bridge_insert and beat.bridge_insert.enabled):
                markers.append(
                    Marker(
                        id=f"mk_{seg_base_id}",
                        time_sec=round(cursor, 3),
                        label=f"{beat.role.upper()}: {beat.title or beat.id}",
                        kind="beat",
                        color="#B5382A",
                    )
                )

            if beat.title_card:
                tc_dur = float(beat.title_card.get("duration_sec") or min(3.0, base_seg.timeline_duration_sec))
                v2_titles.append(
                    TitleCard(
                        id=f"tc_{seg_base_id}",
                        start_sec=round(cursor, 3),
                        duration_sec=max(0.5, tc_dur),
                        title=str(beat.title_card.get("title") or beat.title or beat.role),
                        subtitle=beat.title_card.get("subtitle"),
                        transparent_overlay=bool(beat.title_card.get("transparent_overlay", False)),
                    )
                )

            if beat.sfx_preset:
                a2_sfx.append(
                    AudioClip(
                        id=f"sfx_{seg_base_id}",
                        source_path=f"preset:{beat.sfx_preset}",
                        timeline_start_sec=round(cursor, 3),
                        gain_db=-3.0,
                        note=f"Beat SFX for {seg_base_id}",
                    )
                )

            if beat.b_roll is not None:
                if beat.b_roll.clip_id not in clips_map:
                    raise KeyError(
                        f"Beat '{beat.id}' refererer til ukendt b_roll clip_id '{beat.b_roll.clip_id}'."
                    )
                broll_clip = clips_map[beat.b_roll.clip_id]
                pieces, dlg_clip = build_broll_covered_pieces(
                    root,
                    base_seg,
                    src_clip,
                    broll_clip,
                    cursor,
                    float(fps),
                    broll_in_sec=beat.b_roll.in_sec,
                    cover_offset_sec=beat.b_roll.cover_offset_sec,
                    cover_duration_sec=beat.b_roll.cover_duration_sec,
                    broll_layout_mode=beat.b_roll.layout_mode,
                    micro_fade_sec=micro_fade_sec,
                    store=store,
                    project_id=pid,
                    bridge_map=prev_bridges if preserve_bridges else None,
                )
                for p in pieces:
                    if p.id in prev_bridges:
                        preserved_count += 1
                    v1_segments.append(p)
                    cursor = quantize_to_fps(cursor + p.timeline_duration_sec, float(fps))
                if dlg_clip is not None:
                    a1_voiceover.append(dlg_clip)
            else:
                init_span_id = (
                    beat.bridge_insert.span_id
                    if (beat.bridge_insert and beat.bridge_insert.enabled and beat.bridge_insert.span_id)
                    else None
                )
                if init_span_id and not base_seg.bridge_span_id:
                    base_seg = base_seg.model_copy(update={"bridge_span_id": init_span_id})
                if preserve_bridges and base_seg.id in prev_bridges:
                    prev = prev_bridges[base_seg.id]
                    base_seg = base_seg.model_copy(
                        update={
                            "bridge_span_id": prev.bridge_span_id or base_seg.bridge_span_id,
                            "video_override": prev.video_override,
                            "video_override_offset_sec": prev.video_override_offset_sec,
                            "video_override_is_timeline_speed": prev.video_override_is_timeline_speed,
                        }
                    )
                    preserved_count += 1
                v1_segments.append(base_seg)
                cursor = quantize_to_fps(cursor + base_seg.timeline_duration_sec, float(fps))

    a3_music: list[AudioClip] = []
    if plan.music_source_path:
        music_end = max(0.2, cursor - max(0.0, plan.planned_silent_tail_sec))
        a3_music.append(
            AudioClip(
                id="narrative_music",
                source_path=plan.music_source_path,
                timeline_start_sec=0.0,
                in_sec=float(plan.music_in_sec),
                out_sec=round(float(plan.music_in_sec) + music_end, 3) if plan.planned_silent_tail_sec > 0.0 else None,
                gain_db=float(plan.music_gain_db),
                fade_in_sec=0.15,
                fade_out_sec=0.35 if plan.planned_silent_tail_sec > 0.0 else 0.0,
                note=f"Music for narrative plan {plan.id}",
            )
        )

    w, h = aspect_dimensions(plan.aspect_ratio)
    new_tl = Timeline(
        name=plan.title,
        version=tid,
        description=plan.description or f"Compiled from narrative plan '{plan.id}'",
        fps=float(fps),
        aspect_ratio=plan.aspect_ratio,
        width=w,
        height=h,
        v1_segments=v1_segments,
        v2_titles=v2_titles,
        a1_voiceover=a1_voiceover,
        a2_sfx=a2_sfx,
        a3_music=a3_music,
        markers=markers,
        auto_duck_music_db=float(plan.auto_duck_music_db),
        audio_start_offset_ms=int(plan.audio_start_offset_ms),
        mute_music_track_on_export=bool(plan.mute_music_track_on_export),
        planned_silent_tail_sec=float(plan.planned_silent_tail_sec),
    )

    if auto_duck and new_tl.a3_music and not new_tl.mute_music_track_on_export:
        kfs = generate_auto_duck_keyframes(new_tl, duck_db=float(plan.auto_duck_music_db))
        if len(kfs) > 1:
            new_tl.a3_music[0].volume_keyframes = kfs

    store.save_timeline(pid, tid, new_tl, snapshot=True)
    diff = (
        store.diff_timelines(prev_tl, new_tl, prev_tl.version, new_tl.version).model_dump()
        if prev_tl is not None
        else None
    )

    return {
        "ok": True,
        "project_id": pid,
        "plan_id": plan.id,
        "timeline_id": tid,
        "fps": new_tl.fps,
        "aspect_ratio": new_tl.aspect_ratio,
        "duration_sec": round(new_tl.total_duration_sec, 3),
        "segment_count": len(new_tl.v1_segments),
        "preserved_bridges": preserved_count,
        "dialogue_clips": len(new_tl.a1_voiceover),
        "markers_count": len(new_tl.markers),
        "snapshot_saved": prev_tl is not None,
        "diff": diff,
    }
