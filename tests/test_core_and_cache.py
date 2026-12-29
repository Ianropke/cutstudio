"""Tier 1 & 2 tests: ProjectStore, Schema, bryllupsvideo-kompatibilitet, snapshot/undo, raw-lås & SegmentCache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutstudio.cache import SegmentCache, compute_segment_cache_key
from cutstudio.ingest import ingest_directory
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import render_timeline
from cutstudio.schema import ClipsIndex, Marker, Timeline, VideoSegment, validate_timeline_against_index
from tests.conftest import make_synthetic_video


def test_project_store_crud_raw_protection_and_undo(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    cfg = store.create_project("Test Film", project_id="test_film")
    root = store.resolve_project_root("test_film")

    assert cfg.id == "test_film"
    assert (root / "raw").is_dir()

    # Skriveforbud i raw/
    with pytest.raises(PermissionError, match="read-only"):
        store.assert_writable("test_film", root / "raw" / "hack.mov", is_edit=False)

    # Path traversal blokering
    from cutstudio.project_store import safe_subpath

    with pytest.raises(ValueError, match="uden for projektgrænsen"):
        safe_subpath(root / "edits", "../../outside.json")

    tl_v1 = Timeline(
        name="demo",
        version="v01",
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=2.0),
        ],
        markers=[Marker(id="m1", time_sec=1.0, label="Beat", kind="beat")],
    )
    store.save_timeline("test_film", "demo_v01", tl_v1, snapshot=True)

    tl_v2 = Timeline(
        name="demo",
        version="v02",
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=2.0),
            VideoSegment(id="s2", clip_id="c1", in_sec=0.5, out_sec=1.5),
        ],
    )
    store.save_timeline("test_film", "demo_v01", tl_v2, snapshot=True)
    assert len(store.load_timeline("test_film", "demo_v01").v1_segments) == 2

    diff = store.diff_timelines(tl_v1, tl_v2, "v01", "v02")
    assert diff.added_segments == ["s2"]
    assert abs(diff.duration_delta_sec - 1.0) < 0.01

    restored = store.undo_timeline("test_film", "demo_v01")
    assert len(restored.v1_segments) == 1
    assert restored.markers[0].label == "Beat"


def test_segment_cache_hit_miss_and_lru_eviction(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project("Cache Film", project_id="cache_film")
    root = store.resolve_project_root("cache_film")
    make_synthetic_video(root / "raw" / "clip_a.mov", 320, 180, 25, 2.0, 440)
    make_synthetic_video(root / "raw" / "clip_b.mov", 320, 180, 25, 2.0, 550)

    idx = ingest_directory(
        root / "raw", root / "proxies", root / "index" / "clips_index.json",
        skip_whisper=True, skip_gemini=True, detect_shots=False,
    )
    tl = Timeline(
        name="cache_demo",
        v1_segments=[
            VideoSegment(id="s1", clip_id="clip_a", in_sec=0.0, out_sec=1.2, layout_mode="postcard"),
            VideoSegment(id="s2", clip_id="clip_b", in_sec=0.0, out_sec=1.2, layout_mode="postcard"),
        ],
    )
    res1 = render_timeline(tl, idx, root, root / "exports" / "out1.mp4", use_cache=True, workers=2)
    assert res1.segments_total == 2
    assert res1.cache_hits == 0
    assert res1.cache_misses == 2

    # Kun juster lydgain på s2 -> begge visuelle segmenter i V1 skal stadig ramme cache!
    tl_audio_only = tl.model_copy(
        update={
            "v1_segments": [
                tl.v1_segments[0],
                tl.v1_segments[1].model_copy(update={"audio_gain_db": 4.0}),
            ]
        }
    )
    res2 = render_timeline(tl_audio_only, idx, root, root / "exports" / "out2.mp4", use_cache=True, workers=2)
    assert res2.cache_hits == 2
    assert res2.cache_misses == 0

    # Test LRU eviction ved stramt loft
    cache = SegmentCache(store.project_cache_dir("cache_film", "segments"), max_bytes=100)
    removed = cache.evict_if_needed()
    assert removed >= 1


def test_bryllupsvideo_schema_compatibility_readonly() -> None:
    bryllup_root = Path("/Users/ianropke/Downloads/bryllupsvideo")
    if not (bryllup_root / "edits" / "trailer_v02.json").exists():
        pytest.skip("bryllupsvideo/edits/trailer_v02.json ikke til stede")

    idx = ClipsIndex.model_validate_json((bryllup_root / "index" / "clips_index.json").read_text(encoding="utf-8"))
    tl = Timeline.model_validate_json((bryllup_root / "edits" / "trailer_v02.json").read_text(encoding="utf-8"))
    assert len(tl.v1_segments) == 34
    assert len(tl.a3_music) == 1
    assert validate_timeline_against_index(tl, idx) == []


def test_loudnorm_render_pipeline(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project("Loudnorm Film", project_id="loudnorm_film")
    root = store.resolve_project_root("loudnorm_film")
    make_synthetic_video(root / "raw" / "clip_l.mov", 320, 180, 25, 1.8, 440)
    idx = ingest_directory(
        root / "raw", root / "proxies", root / "index" / "clips_index.json",
        skip_whisper=True, skip_gemini=True, detect_shots=False,
    )
    tl = Timeline(
        name="loud_demo",
        target_lufs=-14.0,
        v1_segments=[VideoSegment(id="s1", clip_id="clip_l", in_sec=0.0, out_sec=1.6)],
    )
    res = render_timeline(tl, idx, root, root / "exports" / "loud.mp4", use_cache=True, workers=1)
    assert Path(res.out_mp4).exists() and Path(res.out_mp4).stat().st_size > 2000
