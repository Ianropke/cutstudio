"""Tests for Horizon 2 Item 6: Semantisk Story-Søgemaskine & Person-Hukommelse (story_memory/1.0)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from PIL import Image, ImageDraw

from cutstudio.schema import AudioPeak, ClipEntry, ClipsIndex, GeminiAnalysis, TranscriptSegment
from cutstudio.story_memory import (
    STORY_MEMORY_SCHEMA_VERSION,
    assemble_story_outline,
    assign_person_name,
    index_project_story_memory,
    list_story_persons,
    mcp_story_memory,
    search_story_memory,
    story_memory_path,
)


def _make_colored_img(path: Path, rgb: tuple[int, int, int], circle_rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (320, 240), rgb)
    d = ImageDraw.Draw(im)
    d.ellipse([100, 40, 220, 180], fill=circle_rgb)
    im.save(path)
    return path


def _sample_index(proj: Path) -> ClipsIndex:
    img1 = _make_colored_img(proj / "raw" / "toast.png", (240, 190, 120), (215, 165, 130))
    img2 = _make_colored_img(proj / "raw" / "vows.png", (215, 175, 135), (215, 165, 130))
    img3 = _make_colored_img(proj / "raw" / "night.png", (20, 24, 48), (60, 68, 95))
    return ClipsIndex(
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        clips=[
            ClipEntry(
                clip_id="clip_toast",
                media_type="image",
                source_path=str(img1),
                duration_sec=5.0,
                width=320,
                height=240,
                display_width=320,
                display_height=240,
                orientation="horizontal",
                fps=25.0,
                avg_fps=25.0,
                audio_peaks=[AudioPeak(time_sec=1.0, level_db=-4.0), AudioPeak(time_sec=2.0, level_db=-3.0), AudioPeak(time_sec=3.0, level_db=-2.0)],
                transcript=[TranscriptSegment(start_sec=0.5, end_sec=3.5, text="Skål for det smukke par og festen")],
                analysis=GeminiAnalysis(location="Haven", people=["Pooja"], summary="Glad skål i gyldent sollys", tags=["toast", "party"]),
            ),
            ClipEntry(
                clip_id="clip_vows",
                media_type="image",
                source_path=str(img2),
                duration_sec=6.0,
                width=320,
                height=240,
                display_width=320,
                display_height=240,
                orientation="horizontal",
                fps=25.0,
                avg_fps=25.0,
                transcript=[TranscriptSegment(start_sec=1.0, end_sec=4.0, text="Jeg elsker dig for altid")],
                analysis=GeminiAnalysis(location="Kirken", summary="Intimt løfte og kram med tåre", tags=["vow", "love"]),
            ),
            ClipEntry(
                clip_id="clip_night",
                media_type="image",
                source_path=str(img3),
                duration_sec=4.0,
                width=320,
                height=240,
                display_width=320,
                display_height=240,
                orientation="horizontal",
                fps=25.0,
                avg_fps=25.0,
                analysis=GeminiAnalysis(location="Gaden", summary="Dramatisk nat med regn og skygger", tags=["night", "rain"]),
            ),
        ],
    )


def test_story_memory_index_search_person_and_outline(tmp_path: Path) -> None:
    import pytest
    from cutstudio.mcp_envelope import StudioToolError

    idx = _sample_index(tmp_path)
    doc = index_project_story_memory(tmp_path, idx, run_whisper=False, run_vision=True)
    assert doc["schema_version"] == STORY_MEMORY_SCHEMA_VERSION
    assert doc["clip_count"] == 3
    assert doc["person_count"] == 0
    assert doc["backends"]["persons"] == "not_supported"
    assert story_memory_path(tmp_path).is_file()

    # Person clustering/search based on color histograms is removed and reports NOT_SUPPORTED
    with pytest.raises(StudioToolError) as ei:
        list_story_persons(tmp_path)
    assert ei.value.code == "NOT_SUPPORTED"

    with pytest.raises(StudioToolError) as ei:
        assign_person_name(tmp_path, "person_001", "Ian", role="groom")
    assert ei.value.code == "NOT_SUPPORTED"

    with pytest.raises(StudioToolError) as ei:
        search_story_memory(tmp_path, person="Ian")
    assert ei.value.code == "NOT_SUPPORTED"

    # Search by quote
    q_hits = search_story_memory(tmp_path, quote="elsker dig")
    assert len(q_hits) == 1
    assert q_hits[0]["clip_id"] == "clip_vows"
    assert "elsker dig" in q_hits[0]["quote_snippet"].lower()

    # Search by mood
    m_hits = search_story_memory(tmp_path, mood="dramatic")
    assert any(h["clip_id"] == "clip_night" for h in m_hits)

    # Assemble outline + contact sheet
    outline, sheet = assemble_story_outline(tmp_path, prompt="kærlighed og skål", target_duration_sec=12.0)
    assert outline["beat_count"] >= 1
    assert outline["actual_duration_sec"] <= 12.01
    assert sheet.size[0] > 0 and sheet.size[1] > 0


def test_mcp_story_memory_roundtrip(tmp_path: Path) -> None:
    idx = _sample_index(tmp_path)
    env_idx, img_idx = mcp_story_memory({"action": "index"}, project_root=tmp_path, media_index=idx)
    assert env_idx["ok"] is True
    assert env_idx["data"]["clip_count"] == 3
    assert img_idx is None

    env_s, img_s = mcp_story_memory({"action": "search", "query": "skål"}, project_root=tmp_path)
    assert env_s["ok"] is True
    assert env_s["data"]["count"] >= 1
    assert img_s is not None

    env_err, _ = mcp_story_memory({"action": "unknown"}, project_root=tmp_path)
    assert env_err["ok"] is False
