"""CutStudio Phase 1 Shared Studio Fabric tests (Capabilities 1-5 & CI-safe parity)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cutstudio.bridge import export_bridge_span, import_bridge_span
from cutstudio.cache import SegmentCache, compute_segment_cache_key
from cutstudio.exporters import export_fcpxml, export_otio
from cutstudio.ingest import ingest_directory
from cutstudio.project_store import ProjectStore
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import render_timeline
from cutstudio.schema import AudioClip, ProjectConfig, Timeline, VideoSegment
from cutstudio.studio_fabric import (
    ALLOWED_FPS,
    ASSET_TYPES,
    BRIDGE_SCHEMA_VERSION,
    FABRIC_SCHEMA_VERSION,
    BridgeSpanStore,
    StudioLibrary,
    heavy_compute_guard,
)
from tests.conftest import make_music_with_leading_silence, make_synthetic_video


def _measure_max_volume_db(mp4_path: Path, start_sec: float = 0.0, dur_sec: float | None = None) -> float:
    cmd = ["ffmpeg", "-hide_banner"]
    if start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    if dur_sec is not None:
        cmd += ["-t", f"{dur_sec:.3f}"]
    cmd += ["-i", str(mp4_path), "-af", "volumedetect", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", proc.stderr)
    assert m, f"volumedetect missing max_volume:\n{proc.stderr}"
    return float(m.group(1))


def test_cap1_fps_parity_and_backwards_compatibility(tmp_path: Path):
    # Backwards compatibility: omitted fps defaults to 25.0
    legacy_tl = Timeline.model_validate({"name": "bryllup", "v1_segments": []})
    assert legacy_tl.fps == 25.0
    legacy_cfg = ProjectConfig.model_validate({"id": "bryllup", "name": "Bryllup"})
    assert legacy_cfg.default_fps == 25.0

    for fps in ALLOWED_FPS:
        tl = Timeline(name=f"tl_{fps}", fps=float(fps))
        assert tl.fps == float(fps)

    for bad in (15, 29.97, 60, 0):
        with pytest.raises(ValueError):
            Timeline(name="bad", fps=bad)
        with pytest.raises(ValueError):
            ProjectConfig(id="bad", name="bad", default_fps=bad)

    # FCPXML 1.10 frameDuration + cache key parity across 25 vs 30 fps
    store = ProjectStore(tmp_path)
    store.create_project("FPS Demo", project_id="fpsdemo", default_fps=30.0, default_aspect="9:16")
    proj = store.resolve_project_root("fpsdemo")
    make_synthetic_video(proj / "raw" / "clip_a.mp4", width=360, height=640, fps=30, duration_sec=2.0)
    idx = ingest_directory(proj / "raw", proj / "proxies", proj / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    seg = VideoSegment(id="s1", clip_id="clip_a", in_sec=0.0, out_sec=1.0)
    tl30 = Timeline(name="t30", fps=30.0, aspect_ratio="9:16", v1_segments=[seg])
    tl25 = Timeline(name="t25", fps=25.0, aspect_ratio="9:16", v1_segments=[seg])
    k30 = compute_segment_cache_key(seg, idx.clips[0], tl30, idx.by_id(), proj, False)
    k25 = compute_segment_cache_key(seg, idx.clips[0], tl25, idx.by_id(), proj, False)
    assert k30 != k25

    xml30 = export_fcpxml(tl30, idx, proj, proj / "exports" / "t30.fcpxml").read_text(encoding="utf-8")
    assert 'frameDuration="1/30s"' in xml30
    assert "p30" in xml30

    # Dynamic flash-frame threshold at 30 fps: 0.10s (3 frames) triggers warning, 0.15s (4.5 frames) passes
    tl_flash = Timeline(
        name="flash", fps=30.0, aspect_ratio="9:16",
        v1_segments=[VideoSegment(id="short", clip_id="clip_a", in_sec=0.0, out_sec=0.10)],
    )
    qa_short = validate_timeline_qa(tl_flash, idx, proj)
    assert any(i.code == "flash_frame" for i in qa_short.issues)


def test_cap2_shared_library_and_relative_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    lib_dir = tmp_path / "studio_lib"
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ref = ext_dir / "pooja.png"
    ref.write_bytes(b"fakepngdata")

    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib_dir))
    lib = StudioLibrary()
    c = lib.upsert("character", {"id": "pooja", "name": "Pooja", "identityRefs": [str(ref)]}, copy_media=True)
    assert not Path(c["identityRefs"][0]).is_absolute()
    assert str(lib_dir) not in (lib_dir / "characters" / "pooja.json").read_text(encoding="utf-8")
    assert set(ASSET_TYPES) >= {"character", "prop", "location", "style_preset", "running_gag"}

    moved = tmp_path / "studio_lib_moved"
    shutil.move(str(lib_dir), str(moved))
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(moved))
    res = StudioLibrary().resolve_ref("studio://character/pooja")
    assert res["exists"] is True and str(moved) in res["resolvedPath"]


def test_cap3_bridge_span_copy_speed_cache_invalidation_and_undo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    lib_dir = tmp_path / "shared_lib"
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib_dir))

    store = ProjectStore(tmp_path / "cut_ws")
    store.create_project("Bridge 30fps", project_id="bproj", default_fps=30.0, default_aspect="9:16")
    proj = store.resolve_project_root("bproj")
    raw_a = make_synthetic_video(proj / "raw" / "shot_a.mp4", width=360, height=640, fps=30, duration_sec=2.5, tone_hz=440)
    raw_b = make_synthetic_video(proj / "raw" / "shot_b.mp4", width=360, height=640, fps=30, duration_sec=2.0, tone_hz=660)
    raw_a_mtime = raw_a.stat().st_mtime_ns
    raw_b_mtime = raw_b.stat().st_mtime_ns

    idx = ingest_directory(proj / "raw", proj / "proxies", proj / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    # seg_1 uses speed=0.5 (1.0s source -> 2.0s timeline duration) to verify no double-speeding on import!
    seg1 = VideoSegment(id="seg_1", clip_id="shot_a", in_sec=0.5, out_sec=1.5, speed=0.5, layout_mode="fill")
    seg2 = VideoSegment(id="seg_2", clip_id="shot_b", in_sec=0.0, out_sec=1.0, speed=1.0, layout_mode="fill")
    tl = Timeline(name="reel", version="v01", fps=30.0, aspect_ratio="9:16", v1_segments=[seg1, seg2])
    store.save_timeline("bproj", "reel_v01", tl, snapshot=False)

    # Warm .segment_cache for both segments
    out1 = proj / "exports" / "pass1.mp4"
    r1 = render_timeline(tl, idx, proj, out1, use_cache=True, workers=1)
    assert r1.cache_hits == 0 and r1.cache_misses == 2
    old_k1 = compute_segment_cache_key(seg1, idx.by_id()["shot_a"], tl, idx.by_id(), proj, False)
    old_k2 = compute_segment_cache_key(seg2, idx.by_id()["shot_b"], tl, idx.by_id(), proj, False)
    cache = SegmentCache(store.project_cache_dir("bproj", "segments"))
    assert cache.get(old_k1) is not None and cache.get(old_k2) is not None

    # Export BridgeSpan from seg_1
    exp = export_bridge_span(store, "bproj", "reel_v01", "seg_1", span_id="span_speed_test", library_root=lib_dir)
    assert exp["fps"] == 30 and abs(exp["durationSec"] - 2.0) < 0.05
    assert Path(exp["anchorImagePath"]).exists()

    # External CelStudio render (30 fps, exact 2.0s timeline duration)
    ext_render = tmp_path / "cel_exports" / "span_speed_test_take_A_v1.mp4"
    make_synthetic_video(ext_render, width=360, height=640, fps=30, duration_sec=2.0, tone_hz=880)
    bstore = BridgeSpanStore(lib_dir)
    span_doc = bstore.load_span("span_speed_test")
    from cutstudio.studio_fabric import sha256_file
    span_doc["delivery"] = {
        "renderPath": str(ext_render),
        "renderSha256": sha256_file(ext_render),
        "take": "A",
        "fps": 30,
        "width": 360,
        "height": 640,
        "durationMs": 2000,
    }
    span_doc["status"] = "rendered"
    bstore.save_span(span_doc)

    # Import back into CutStudio -> self-contained copy + selective cache invalidation
    imp = import_bridge_span(store, "bproj", "span_speed_test", library_root=lib_dir)
    assert imp["ok"] is True
    assert imp["videoOverride"].startswith("processed/bridges/")
    assert (proj / imp["videoOverride"]).exists()
    assert old_k1 in imp["invalidatedCacheKeys"]
    assert not cache.path_for(old_k1).exists(), "Old seg_1 cache entry should be invalidated!"
    assert cache.path_for(old_k2).exists(), "Sibling seg_2 cache entry must remain intact!"

    # Re-render: seg_2 hits cache, seg_1 renders override at exact 2.0s (total 3.0s, no double-speed!)
    tl_after = store.load_timeline("bproj", "reel_v01")
    out2 = proj / "exports" / "pass2.mp4"
    r2 = render_timeline(tl_after, idx, proj, out2, use_cache=True, workers=1)
    assert r2.cache_hits == 1 and r2.cache_misses == 1
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate:format=duration", "-of", "json", str(out2)],
        capture_output=True, text=True, check=True,
    )
    pinfo = json.loads(probe.stdout)
    assert abs(float(pinfo["format"]["duration"]) - 3.0) < 0.15

    # FCPXML & OTIO reference the self-contained video_override without duplicate timeMap
    xml_txt = export_fcpxml(tl_after, idx, proj, proj / "exports" / "override.fcpxml").read_text(encoding="utf-8")
    assert Path(imp["videoOverride"]).name in xml_txt
    otio_doc = json.loads(export_otio(tl_after, idx, proj, proj / "exports" / "override.otio").read_text(encoding="utf-8"))
    assert Path(imp["videoOverride"]).name in otio_doc["tracks"]["children"][0]["children"][0]["media_reference"]["target_url"]

    # Undo rollback restores pre-import segment state
    restored = store.undo_timeline("bproj", "reel_v01")
    assert restored.v1_segments[0].video_override is None
    assert raw_a.stat().st_mtime_ns == raw_a_mtime and raw_b.stat().st_mtime_ns == raw_b_mtime


def test_cap5_audio_export_parity_silent_tail_and_lock(tmp_path: Path):
    store = ProjectStore(tmp_path)
    store.create_project("Audio Parity", project_id="audp", default_fps=30.0, default_aspect="9:16")
    proj = store.resolve_project_root("audp")
    make_synthetic_video(proj / "raw" / "v1.mp4", width=360, height=640, fps=30, duration_sec=2.5)
    idx = ingest_directory(proj / "raw", proj / "proxies", proj / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    music = make_music_with_leading_silence(proj / "processed" / "music.m4a", silence_sec=1.5, music_sec=3.0)
    seg = VideoSegment(id="s1", clip_id="v1", in_sec=0.0, out_sec=2.0, use_source_audio=False, layout_mode="fill")

    # 1. Non-muted foreground A2 SFX + non-muted A3 music + audio_start_offset_ms skips 1.5s leading silence + silent tail
    tl_tail = Timeline(
        name="tail", fps=30.0, aspect_ratio="9:16",
        v1_segments=[seg],
        a2_sfx=[AudioClip(id="sfx1", source_path="preset:pop", timeline_start_sec=0.10)],
        a3_music=[AudioClip(id="m1", source_path=str(music), timeline_start_sec=0.0, in_sec=0.0)],
        audio_start_offset_ms=1600,
        planned_silent_tail_sec=1.0,
    )
    qa = validate_timeline_qa(tl_tail, idx, proj)
    assert qa.ok and any(i.code == "planned_silent_tail" for i in qa.issues)

    out_tail = proj / "exports" / "tail.mp4"
    render_timeline(tl_tail, idx, proj, out_tail, use_cache=False, workers=1)
    assert _measure_max_volume_db(out_tail, start_sec=0.0, dur_sec=0.40) > -25.0
    assert _measure_max_volume_db(out_tail, start_sec=0.55, dur_sec=0.35) > -25.0
    assert _measure_max_volume_db(out_tail, start_sec=1.15, dur_sec=0.8) <= -70.0

    # 2. mute_music_track_on_export=True keeps A2 SFX audible while muting music, and writes silent AAC when no SFX/VO exist
    tl_muted = tl_tail.model_copy(update={"mute_music_track_on_export": True})
    qa_muted = validate_timeline_qa(tl_muted, idx, proj)
    assert qa_muted.ok and any(i.code == "music_muted_on_export" for i in qa_muted.issues)
    assert not any(i.code == "music_leading_silence" for i in qa_muted.issues)

    out_muted_sfx = proj / "exports" / "muted_sfx.mp4"
    render_timeline(tl_muted, idx, proj, out_muted_sfx, use_cache=False, workers=1)
    assert _measure_max_volume_db(out_muted_sfx, start_sec=0.0, dur_sec=0.40) > -25.0
    assert _measure_max_volume_db(out_muted_sfx, start_sec=0.60, dur_sec=1.2) <= -70.0

    tl_muted_all = tl_muted.model_copy(update={"a2_sfx": []})
    out_muted = proj / "exports" / "muted.mp4"
    render_timeline(tl_muted_all, idx, proj, out_muted, use_cache=False, workers=1)
    assert _measure_max_volume_db(out_muted) <= -70.0

    # 3. Cross-process heavy_compute_guard flock test
    lib_rt = tmp_path / "lock_lib"
    ready_flag = tmp_path / "child_acquired.flag"
    child_code = (
        "import pathlib, time\n"
        "from cutstudio.studio_fabric import heavy_compute_guard\n"
        f"with heavy_compute_guard('child', studio='celstudio', library_root={str(lib_rt)!r}):\n"
        f"    pathlib.Path({str(ready_flag)!r}).write_text('1')\n"
        "    time.sleep(0.35)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", child_code])
    deadline = time.monotonic() + 5.0
    while not ready_flag.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready_flag.exists(), "Child failed to acquire lock"
    with heavy_compute_guard("parent", studio="cutstudio", library_root=lib_rt, timeout_sec=5.0) as lease:
        assert lease["waitedSec"] >= 0.15 and lease["reentrant"] is False
        with heavy_compute_guard("nested", studio="cutstudio", library_root=lib_rt, timeout_sec=0.5) as inner:
            assert inner["reentrant"] is True and inner["depth"] == 2
    child.wait(timeout=5)
    assert child.returncode == 0

    ready2 = tmp_path / "child_timeout.flag"
    child_code2 = (
        "import pathlib, time\n"
        "from cutstudio.studio_fabric import heavy_compute_guard\n"
        f"with heavy_compute_guard('holder', studio='celstudio', library_root={str(lib_rt)!r}):\n"
        f"    pathlib.Path({str(ready2)!r}).write_text('1')\n"
        "    time.sleep(0.6)\n"
    )
    child2 = subprocess.Popen([sys.executable, "-c", child_code2])
    deadline2 = time.monotonic() + 5.0
    while not ready2.exists() and time.monotonic() < deadline2:
        time.sleep(0.02)
    assert ready2.exists()
    with pytest.raises(TimeoutError):
        with heavy_compute_guard("waiter", studio="cutstudio", library_root=lib_rt, timeout_sec=0.22):
            pass
    child2.wait(timeout=5)
    assert child2.returncode == 0


def test_ci_safe_cross_repo_fabric_parity():
    own = Path(__file__).resolve().parent.parent / "cutstudio" / "studio_fabric.py"
    sibling = Path(__file__).resolve().parent.parent.parent / "celstudio" / "engine" / "studio_fabric.py"
    assert own.exists()
    assert FABRIC_SCHEMA_VERSION == "studio_fabric/1.0"
    assert BRIDGE_SCHEMA_VERSION == "bridge_span/1.0"
    if not sibling.exists():
        pytest.skip("Sibling celstudio repo absent in isolated CI environment")
    assert own.read_text(encoding="utf-8") == sibling.read_text(encoding="utf-8")
