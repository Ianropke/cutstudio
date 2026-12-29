"""CutStudio v2.5 tests: beat_map v1.1 kick/snare, beat-stutters, whip-pan blur, flash_invert, 9:16 splits & direction."""

from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import mcp_server
from cutstudio.beat_reel import build_beat_synced_timeline
from cutstudio.beats import build_beat_map
from cutstudio.cache import compute_segment_cache_key
from cutstudio.direction import evaluate_beat_context, validate_direction
from cutstudio.project_store import ProjectStore
from cutstudio.media_bin import get_ffmpeg_bin, h264_encode_args
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    CompanionPanel,
    ProjectConfig,
    StutterEvent,
    Timeline,
    VideoSegment,
)


def _make_moving_mp4(path: Path, w: int = 360, h: int = 640, fps: int = 30, n_frames: int = 60) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            get_ffmpeg_bin(), "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            *h264_encode_args(bitrate="4M", crf=20, preset="ultrafast"), str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fi in range(n_frames):
        im = Image.new("RGB", (w, h), (18, 22, 28))
        d = ImageDraw.Draw(im)
        x = int((fi / max(1, n_frames - 1)) * (w - 60))
        d.rectangle((x, 120, x + 60, 520), fill=(240, int(40 + fi * 3), 65))
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def _make_drum_wav(path: Path, dur: float = 5.0, sr: int = 22050) -> Path:
    n = int(sr * dur)
    sig = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(23)
    for b in range(int(dur * 2)):
        i0 = int(b * 0.5 * sr)
        if b % 2 == 0:
            L = min(int(0.12 * sr), n - i0)
            tt = np.arange(L, dtype=np.float32) / sr
            sig[i0 : i0 + L] += 0.85 * np.sin(2.0 * math.pi * 65.0 * tt) * np.exp(-tt * 28.0)
        else:
            L = min(int(0.09 * sr), n - i0)
            tt = np.arange(L, dtype=np.float32) / sr
            hp = np.diff(rng.normal(0, 1, L).astype(np.float32), prepend=0.0)
            sig[i0 : i0 + L] += 0.55 * hp * np.exp(-tt * 35.0)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_beat_map_v11_kick_snare_and_direction(tmp_path: Path) -> None:
    wav_p = _make_drum_wav(tmp_path / "drums.wav")
    bm = build_beat_map(wav_p, target_bpm=120.0, auto_anchor=False, max_duration_sec=5.0)
    assert bm["beat_map_version"] == "1.0"
    assert bm["beat_map_schema_revision"] == "1.1"
    assert len(bm["kick_hits_sec"]) >= 3
    assert len(bm["snare_hits_sec"]) >= 3
    assert len(bm["band_energy_curve"]) == len(bm["energy_curve"])
    ctx = evaluate_beat_context(bm, bm["snare_hits_sec"][1] + 0.01)
    assert ctx["isSnareHit"] is True

    d = validate_direction({"film_id": "cs_mv", "aspect": "9:16", "fps": 30, "acts": [{"id": "a1"}]})
    assert d["direction_version"] == "1.0"


def test_stutter_whip_flash_invert_and_9x16_splits(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    w, h = 360, 640
    _make_moving_mp4(proj / "raw" / "mov.mp4", w=w, h=h)
    Image.new("RGB", (w, h), (30, 180, 220)).save(proj / "raw" / "c2.png")

    idx = ClipsIndex(
        generated_at="2026-12-21T00:00:00Z",
        clips=[
            ClipEntry(clip_id="mov", media_type="video", source_path="raw/mov.mp4", duration_sec=2.0, width=w, height=h, display_width=w, display_height=h, orientation="vertical", fps=30.0, avg_fps=30.0),
            ClipEntry(clip_id="c2", media_type="image", source_path="raw/c2.png", duration_sec=5.0, width=w, height=h, display_width=w, display_height=h, orientation="vertical", fps=30.0, avg_fps=30.0),
        ],
    )
    seg1 = VideoSegment(
        id="s1", clip_id="mov", in_sec=0.0, out_sec=1.5, layout_mode="fill",
        stutter_events=[StutterEvent(at_sec=0.3, window_frames=3, repeats=3)],
        use_source_audio=False, transition_in="cut",
    )
    seg2 = VideoSegment(
        id="s2", clip_id="mov", in_sec=0.0, out_sec=1.0, layout_mode="split_2v", bg_color="#101012",
        companion_panels=[CompanionPanel(clip_id="c2")],
        use_source_audio=False, transition_in="whip_left", transition_duration_sec=0.16,
    )
    seg3 = VideoSegment(
        id="s3", clip_id="mov", in_sec=0.0, out_sec=1.0, layout_mode="frame_4x3", bg_color="#0A0A0C",
        output_stepped_fps=10.0, use_source_audio=False, transition_in="flash_invert", transition_duration_sec=0.10,
    )
    tl = Timeline(name="mv25", fps=30.0, aspect_ratio="9:16", width=w, height=h, v1_segments=[seg1, seg2, seg3])

    k_st = compute_segment_cache_key(seg1, idx.clips[0], tl, idx.by_id(), proj, True)
    k_no = compute_segment_cache_key(seg1.model_copy(update={"stutter_events": []}), idx.clips[0], tl, idx.by_id(), proj, True)
    assert k_st != k_no

    out_mp4 = proj / "exports" / "mv25.mp4"
    render_timeline(tl, idx, proj, out_mp4, use_originals=True, use_cache=True, workers=2, strip_audio=True)
    info = probe_media_streams(out_mp4)
    assert info["width"] == w and info["height"] == h
    assert abs(info["duration_sec"] - tl.total_duration_sec) < 0.12

    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out_mp4), "-frames:v", "18", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=True,
    )
    frames = np.frombuffer(dec.stdout, dtype=np.uint8).reshape((-1, h, w, 3)).astype(np.float32)
    assert float(np.abs(frames[9] - frames[12]).mean()) < 3.5
    assert float(np.abs(frames[9] - frames[10]).mean()) > 2.0


def test_beat_reel_consumes_cel_manifest_v11_cut_fx(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project(name="MV", project_id="p_mv", default_fps=30, default_aspect="9:16")

    clip_mp4 = _make_moving_mp4(tmp_path / "cel_out" / "clip_01.mp4", w=360, h=640, n_frames=90)
    manifest = {
        "manifest_version": "1.0",
        "manifest_schema_revision": "1.1",
        "film_id": "mv_demo",
        "fps": 30,
        "width": 360,
        "height": 640,
        "clips": [
            {
                "clip_index": 0, "mp4_path": str(clip_mp4), "fps": 30, "width": 360, "height": 640,
                "active_duration_ms": 1500, "handle_pre_ms": 250, "handle_post_ms": 500, "total_duration_ms": 2250,
                "cut_fx": {"stutter_events": [{"at_beat_offset": 1, "window_frames": 3, "repeats": 3}]},
            },
            {
                "clip_index": 1, "mp4_path": str(clip_mp4), "fps": 30, "width": 360, "height": 640,
                "active_duration_ms": 1500, "handle_pre_ms": 250, "handle_post_ms": 500, "total_duration_ms": 2250,
                "cut_fx": {"transition_in": "whip_left", "output_stepped_fps": 10},
            },
        ],
    }
    mf_path = tmp_path / "cel_clips_manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    bmap = {
        "beat_map_version": "1.0",
        "duration_sec": 3.0,
        "bpm": 120.0,
        "beats_sec": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        "downbeats_sec": [0.0, 2.0],
        "kick_hits_sec": [0.0, 1.0, 2.0],
        "snare_hits_sec": [0.5, 1.5, 2.5],
        "sections": [{"label": "chorus", "energy_tier": "peak", "start_sec": 0.0, "end_sec": 3.0, "mean_energy": 0.85}],
        "segments": [
            {"index": 0, "start_sec": 0.0, "end_sec": 1.5, "energy_tier": "peak", "section_label": "chorus"},
            {"index": 1, "start_sec": 1.5, "end_sec": 3.0, "energy_tier": "peak", "section_label": "chorus"},
        ],
    }
    res = build_beat_synced_timeline(store, "p_mv", "mv_tl", beat_map=bmap, cel_manifest_path=mf_path, fps=30)
    assert res["ok"]
    tl = store.load_timeline("p_mv", "mv_tl")
    assert len(tl.v1_segments) == 2
    assert len(tl.v1_segments[0].stutter_events) == 1
    assert tl.v1_segments[1].transition_in == "whip_left"
    assert tl.v1_segments[1].output_stepped_fps == 10.0

    # MCP tool count is 40 (incl. portal_chain) with direction/directionPath support on build_beat_synced_reel
    import os
    prev_prof = os.environ.get("STUDIO_MCP_PROFILE")
    os.environ["STUDIO_MCP_PROFILE"] = "full"
    try:
        tlist = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})["result"]["tools"]
    finally:
        if prev_prof is None:
            os.environ.pop("STUDIO_MCP_PROFILE", None)
        else:
            os.environ["STUDIO_MCP_PROFILE"] = prev_prof
    assert len(tlist) == 41
    by_name = {t["name"]: t for t in tlist}
    assert "direction" in by_name["build_beat_synced_reel"]["inputSchema"]["properties"]
