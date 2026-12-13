"""Multimodal søgning over indekserede klip (tags, Gemini-analyse, transskription, orientering, lydtoppe)."""

from __future__ import annotations

from cutstudio.schema import ClipsIndex


def search_clips(
    index: ClipsIndex,
    query: str | None = None,
    orientation: str | None = None,
    media_type: str | None = None,
    min_duration: float | None = None,
    max_duration: float | None = None,
    has_audio: bool | None = None,
    min_peaks: int | None = None,
    limit: int = 25,
) -> list[dict]:
    """Søg og rangér råklip fra clips_index.json med transskript- og analyse-snippets."""
    tokens = [t.strip().lower() for t in (query or "").split() if t.strip()]
    results: list[tuple[float, dict]] = []

    for clip in index.clips:
        if orientation and clip.orientation != orientation:
            continue
        if media_type and clip.media_type != media_type:
            continue
        if min_duration is not None and clip.duration_sec < min_duration:
            continue
        if max_duration is not None and clip.duration_sec > max_duration:
            continue
        if has_audio is not None and clip.has_audio != has_audio:
            continue
        if min_peaks is not None and len(clip.audio_peaks) < min_peaks:
            continue

        score = 1.0
        transcript_hits: list[dict] = []
        if tokens:
            hay_fields = [
                (clip.clip_id.lower(), 4.0),
                (clip.source_path.lower(), 2.0),
                ((clip.analysis.location or "").lower(), 3.0),
                ((clip.analysis.scene_guess or "").lower(), 3.0),
                (" ".join(clip.analysis.people).lower(), 3.5),
                (" ".join(clip.analysis.tags).lower(), 3.0),
                (clip.analysis.summary.lower(), 2.5),
                (" ".join(clip.analysis.best_moments).lower(), 2.0),
                ((clip.analysis.editorial_notes or "").lower(), 1.5),
                (" ".join(r.description for r in clip.analysis.reactions).lower(), 2.5),
                (" ".join(f"{m.subject} {m.direction_or_color}" for m in clip.analysis.motion_anchors).lower(), 2.5),
            ]
            score = 0.0
            for tok in tokens:
                tok_score = 0.0
                for text_val, weight in hay_fields:
                    if tok in text_val:
                        tok_score += weight
                for seg in clip.transcript:
                    if tok in seg.text.lower():
                        tok_score += 4.0
                        transcript_hits.append(
                            {"start_sec": seg.start_sec, "end_sec": seg.end_sec, "text": seg.text}
                        )
                if tok_score == 0.0:
                    score = -1.0
                    break
                score += tok_score
            if score <= 0.0:
                continue

        results.append(
            (
                score,
                {
                    "clip_id": clip.clip_id,
                    "media_type": clip.media_type,
                    "orientation": clip.orientation,
                    "duration_sec": round(clip.duration_sec, 2),
                    "fps": round(clip.fps, 2),
                    "has_audio": clip.has_audio,
                    "audio_peaks": len(clip.audio_peaks),
                    "location": clip.analysis.location,
                    "people": clip.analysis.people,
                    "summary": clip.analysis.summary[:220],
                    "transcript_hits": transcript_hits[:5],
                    "source_path": clip.source_path,
                    "score": round(score, 2),
                },
            )
        )

    results.sort(key=lambda item: (-item[0], item[1]["clip_id"]))
    return [item[1] for item in results[: max(1, limit)]]
