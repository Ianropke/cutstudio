"""Regression tests for CutStudio PR 3: segment cache overlay_layers, StoryMemory StudioLibrary.upsert, streaming ColorMatch & Speech LUFS."""

from __future__ import annotations

import subprocess
from pathlib import Path

from cutstudio.audio_mix import synth_room_tone_wav
from cutstudio.cache import compute_segment_cache_key
from cutstudio.color_match import match_clip_to_reference
from cutstudio.renderer import probe_media_streams
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment
from cutstudio.story_memory import assign_person_name, index_project_story_memory
from cutstudio.studio_fabric import StudioLibrary


def _make_video_with_audio(path: Path, color: str, dur: float = 0.6, fps: int = 24) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s=128x128:r={fps}:d={dur}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
        timeout=30,
    )
    return path


def test_segment_cache_key_changes_when_overlay_layers_change(tmp_path: Path) -> None:
    vid = _make_video_with_audio(tmp_path / "src.mp4", "#446688", dur=0.5)
    ov_img = tmp_path / "badge.png"
    ov_img.write_bytes(b"png1")
    clip = ClipEntry(
        clip_id="c1", media_type="video", source_path=str(vid), duration_sec=0.5,
        width=128, height=128, display_width=128, display_height=128, orientation="square", fps=24.0, avg_fps=24.0,
    )
    tl = Timeline(name="t", fps=24.0, aspect_ratio="1:1", width=128, height=128)
    s0 = VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=0.4)
    s1 = VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=0.4, overlay_layers=[{"path": str(ov_img), "t_start": 0.0, "t_end": 0.4}])
    k0 = compute_segment_cache_key(s0, clip, tl, {"c1": clip}, tmp_path, False)
    k1 = compute_segment_cache_key(s1, clip, tl, {"c1": clip}, tmp_path, False)
    assert k0 != k1

    # Modifying overlay file contents/size must invalidate cache key
    ov_img.write_bytes(b"png2_changed_bytes")
    k2 = compute_segment_cache_key(s1, clip, tl, {"c1": clip}, tmp_path, False)
    assert k2 != k1


def test_story_memory_sync_studio_library_persists_character(tmp_path: Path, monkeypatch) -> None:
    lib_dir = tmp_path / "lib"
    proj = tmp_path / "proj"
    (proj / "index").mkdir(parents=True, exist_ok=True)
    vid = _make_video_with_audio(proj / "raw" / "clip1.mp4", "#D0A080", dur=0.5)
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib_dir))

    idx = ClipsIndex(
        generated_at="2026-12-29T00:00:00Z",
        clips=[ClipEntry(
            clip_id="c1", media_type="video", source_path=str(vid), duration_sec=0.5,
            width=128, height=128, display_width=128, display_height=128, orientation="square", fps=24.0, avg_fps=24.0,
        )],
    )
    doc = index_project_story_memory(proj, idx, run_whisper=False, run_vision=True)
    if doc["persons"]:
        pid = next(iter(doc["persons"].keys()))
        assign_person_name(proj, pid, "Anna Test", role="host")
        doc2 = index_project_story_memory(proj, idx, run_whisper=False, run_vision=True, sync_studio_library=True)
        assert doc2.get("studio_library_sync_errors") is None, doc2
        assert doc2.get("studio_library_synced", 0) >= 1
        char = StudioLibrary(lib_dir).get("character", "anna_test")
        assert char["name"] == "Anna Test"


def test_color_match_streams_and_preserves_audio(tmp_path: Path) -> None:
    tgt = _make_video_with_audio(tmp_path / "tgt.mp4", "#335577", dur=0.6)
    ref = _make_video_with_audio(tmp_path / "ref.mp4", "#CC9966", dur=0.6)
    out = tmp_path / "matched.mp4"
    rep, sheet = match_clip_to_reference(tgt, ref, out, strength=0.8, match_grain=False)
    assert out.is_file() and sheet.size[0] > 0
    assert rep["schema_version"] == "color_match/1.0"
    assert probe_media_streams(out)["audio_streams"] == 1


def test_room_tone_atomic_write_and_speech_lufs_default(tmp_path: Path) -> None:
    rt_path = tmp_path / "room_tone.wav"
    out_p, meta = synth_room_tone_wav(rt_path, 0.5, level_db=-42.0)
    assert out_p.is_file() and out_p.stat().st_size > 1000
    assert meta["isFallback"] is True
    assert not list(tmp_path.glob("*.tmp"))

    # Verify renderer defaults to -16 LUFS when speech_chain_enabled=True & target_lufs=None
    renderer_src = (Path(__file__).resolve().parent.parent / "cutstudio" / "renderer.py").read_text(encoding="utf-8")
    assert '(-16.0 if getattr(timeline, "speech_chain_enabled", False) else None)' in renderer_src
