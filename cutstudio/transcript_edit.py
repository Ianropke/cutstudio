"""Tekstbaseret interview-klipning ud fra Whisper word/segment-timestamps med automatisk J-cut & sammensmeltning."""

from __future__ import annotations

from cutstudio.schema import ClipsIndex, VideoSegment, quantize_to_fps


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
