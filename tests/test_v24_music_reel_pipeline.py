"""CutStudio v2.4 tests: beat_map.json v1.0, exponential zoompan, speed ramps, drift-free xfade & dual export."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import mcp_server
from cutstudio.beat_reel import build_beat_synced_timeline, export_dual_reel
from cutstudio.beats import build_beat_map
from cutstudio.ingest import ingest_directory
from cutstudio.media_bin import get_ffmpeg_bin, h264_encode_args
from cutstudio.project_store import ProjectStore
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import Timeline, VideoSegment
from cutstudio import song_resolver
from cutstudio.song_resolver import (
    _score_ytdlp_candidate,
    parse_timecode_or_sec,
    resolve_song_guide,
    scout_full_song_structure,
)
from tests.conftest import make_synthetic_video

CUT_ROOT = Path(__file__).resolve().parent.parent


def _write_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> Path:
    pcm = np.clip(samples, -1.0, 1.0)
    data = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())
    return path


def _make_multisection_track(path: Path, bpm: float = 96.0, sr: int = 22050) -> Path:
    total_s = 14.0
    n = int(round(total_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    y = np.zeros(n, dtype=np.float32)

    fade_n = int(round(1.2 * sr))
    y[:fade_n] = np.sin(2.0 * np.pi * 110.0 * t[:fade_n]) * np.linspace(0.002, 0.035, fade_n, dtype=np.float32)

    period = 60.0 / bpm
    rng = np.random.default_rng(7)
    k_dur = int(round(0.18 * sr))
    tk = np.arange(k_dur, dtype=np.float32) / float(sr)
    kick = np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk * 24.0)) * tk) * np.exp(-tk * 14.0)
    click = rng.normal(0.0, 1.0, int(round(0.04 * sr))).astype(np.float32) * np.exp(-np.arange(int(round(0.04 * sr)), dtype=np.float32) / (sr * 0.012))

    b_t, idx = 1.2, 0
    while b_t < 7.2:
        i0 = int(round(b_t * sr))
        i1 = min(n, i0 + k_dur)
        y[i0:i1] += kick[: i1 - i0] * (0.24 if idx % 4 == 0 else 0.16)
        c1 = min(n, i0 + click.size)
        y[i0:c1] += click[: c1 - i0] * 0.08
        b_t += period
        idx += 1
    pm = (t >= 1.2) & (t < 7.2)
    y[pm] += 0.045 * (np.sin(2.0 * np.pi * 110.0 * t[pm]) + np.sin(2.0 * np.pi * 165.0 * t[pm]))

    b_t, idx = 7.2, 0
    while b_t < total_s - 0.1:
        i0 = int(round(b_t * sr))
        i1 = min(n, i0 + k_dur)
        y[i0:i1] += kick[: i1 - i0] * (0.65 if idx % 4 == 0 else 0.48)
        c1 = min(n, i0 + click.size)
        y[i0:c1] += click[: c1 - i0] * 0.24
        b_t += period
        idx += 1
    dm = t >= 7.2
    y[dm] += 0.14 * (
        np.sin(2.0 * np.pi * 110.0 * t[dm])
        + np.sin(2.0 * np.pi * 165.0 * t[dm])
        + 0.7 * np.sin(2.0 * np.pi * 220.0 * t[dm])
    )
    return _write_wav(path, y, sr=sr)


def _make_click_track(path: Path, bpm: float = 128.0, duration_s: float = 10.0, sr: int = 22050) -> Path:
    n = int(round(duration_s * sr))
    y = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm
    rng = np.random.default_rng(13)
    c_len = int(round(0.05 * sr))
    tc = np.arange(c_len, dtype=np.float32) / float(sr)
    tone = (np.sin(2.0 * np.pi * 90.0 * tc) * 0.65 + rng.normal(0.0, 0.3, c_len).astype(np.float32)) * np.exp(-tc * 38.0)
    b_t, idx = 0.0, 0
    while b_t < duration_s - 0.05:
        i0 = int(round(b_t * sr))
        i1 = min(n, i0 + c_len)
        y[i0:i1] += tone[: i1 - i0] * (0.9 if idx % 4 == 0 else 0.6)
        b_t += period
        idx += 1
    return _write_wav(path, y, sr=sr)


def _make_patterned_9x16_clip(out_mp4: Path, width: int = 1080, height: int = 1920, fps: int = 30, duration_s: float = 4.5, idx: int = 0) -> Path:
    """Create a moving patterned 9:16 silent clip using Pillow (sharp concentric squares + moving marker)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(duration_s * fps))
    bg_colors = [(16, 48, 72), (56, 22, 68), (22, 62, 74), (66, 24, 52)]
    fg_colors = [(0, 220, 255), (255, 80, 200), (80, 245, 220), (255, 130, 190)]
    bg = bg_colors[idx % len(bg_colors)]
    fg = fg_colors[idx % len(fg_colors)]

    cmd = [
        get_ffmpeg_bin(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-an", *h264_encode_args(bitrate="6M", crf=20, preset="ultrafast"), str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in range(n_frames):
        im = Image.new("RGB", (width, height), bg)
        d = ImageDraw.Draw(im)
        # Concentric target rings around center so zoom change is unmistakably measurable
        cx, cy = width // 2, height // 2
        for r in (120, 240, 360, 480):
            d.rectangle((cx - r, cy - r, cx + r, cy + r), outline=fg, width=14)
        mx = int(width * (0.15 + 0.7 * (f / max(1, n_frames - 1))))
        d.ellipse((mx - 50, cy - 680, mx + 50, cy - 580), fill=(255, 235, 120))
        d.rectangle((100, height - 420, width - 100, height - 300), fill=(240, 190, 255))
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    rc = proc.wait(timeout=60)
    assert rc == 0, proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else "ffmpeg failed"
    return out_mp4


def _grab_frame(mp4: Path, t_sec: float, w: int, h: int) -> np.ndarray:
    pr = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t_sec):.3f}", "-i", str(mp4),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        capture_output=True, check=True, timeout=15,
    )
    arr = np.frombuffer(pr.stdout, dtype=np.uint8)
    return arr.reshape((h, w, 3))


def test_beat_map_auto_bpm_anchor_and_sync_landmark(tmp_path: Path) -> None:
    w96 = _make_multisection_track(tmp_path / "song_96.wav", bpm=96.0)
    bm96 = build_beat_map(w96, target_bpm=None, auto_anchor=True, fps=30, out_path=tmp_path / "beat_map.json")
    assert bm96["beat_map_version"] == "1.0"
    assert abs(bm96["bpm"] - 96.0) <= 2.5
    assert bm96["original_start_sec"] > 0.8
    lm = bm96["instagram_sync_guide"]["first_sync_landmark_sec"]
    assert 1.0 <= lm <= 2.0
    tiers = {s["energy_tier"] for s in bm96["sections"]}
    assert "low" in tiers and "peak" in tiers

    w128 = _make_click_track(tmp_path / "song_128.wav", bpm=128.0)
    bm128 = build_beat_map(w128, target_bpm=None, auto_anchor=False, fps=30)
    assert abs(bm128["bpm"] - 128.0) <= 2.5


def test_zoom_and_speed_ramps_render_accurately(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_patterned_9x16_clip(raw / "pattern.mp4", 540, 960, 30, 3.0, idx=0)
    idx = ingest_directory(raw, tmp_path / "proxies", tmp_path / "idx.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    # 1) Punch-in zoom vs static
    tl_zoom = Timeline(
        name="zoom_test", fps=30.0, aspect_ratio="9:16", width=540, height=960,
        v1_segments=[VideoSegment(id="z1", clip_id="pattern", in_sec=0.0, out_sec=1.5, layout_mode="fill", zoom_start=1.0, zoom_end=1.35, zoom_ease="punch_in", use_source_audio=False)],
    )
    out_z = tmp_path / "zoom.mp4"
    render_timeline(tl_zoom, idx, tmp_path, out_z, use_originals=True, use_cache=False, workers=1)
    f0 = _grab_frame(out_z, 0.0, 540, 960)
    f1 = _grab_frame(out_z, 1.4, 540, 960)
    # Compare inner box difference (excluding top moving yellow dot)
    diff_zoom = float(np.mean(np.abs(f0[280:680, 120:420].astype(np.float32) - f1[280:680, 120:420].astype(np.float32))))
    assert diff_zoom > 15.0, f"Expected strong zoom pixel difference, got {diff_zoom:.2f}"

    tl_static = Timeline(
        name="static_test", fps=30.0, aspect_ratio="9:16", width=540, height=960,
        v1_segments=[VideoSegment(id="z0", clip_id="pattern", in_sec=0.0, out_sec=1.5, layout_mode="fill", zoom_start=1.0, zoom_end=1.0, use_source_audio=False)],
    )
    out_s = tmp_path / "static.mp4"
    render_timeline(tl_static, idx, tmp_path, out_s, use_originals=True, use_cache=False, workers=1)
    s0 = _grab_frame(out_s, 0.0, 540, 960)
    s1 = _grab_frame(out_s, 1.4, 540, 960)
    diff_static = float(np.mean(np.abs(s0[280:680, 120:420].astype(np.float32) - s1[280:680, 120:420].astype(np.float32))))
    assert diff_static < 3.0, f"Static inner box should barely change, got {diff_static:.2f}"

    # 2) All 4 speed ramps render cleanly with duration within +/- 1 frame
    for ramp in ("ramp_in", "ramp_out", "pulse_dip", "burst_mid"):
        tl_r = Timeline(
            name=f"ramp_{ramp}", fps=30.0, aspect_ratio="9:16", width=540, height=960,
            v1_segments=[VideoSegment(id=f"r_{ramp}", clip_id="pattern", in_sec=0.2, out_sec=1.7, layout_mode="fill", speed_ramp=ramp, speed_ramp_strength=0.5, use_source_audio=False)],
        )
        out_r = tmp_path / f"ramp_{ramp}.mp4"
        render_timeline(tl_r, idx, tmp_path, out_r, use_originals=True, use_cache=False, workers=1)
        st = probe_media_streams(out_r)
        assert abs(st["duration_sec"] - 1.5) <= 0.06, f"Speed ramp {ramp} duration drift: {st['duration_sec']}"


def test_e2e_beat_synced_reel_dual_export_and_mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(tmp_path))
    store = ProjectStore(tmp_path)
    store.create_project("IG Reel Test", project_id="reel_proj", default_fps=30, default_aspect="9:16")
    proj_root = store.resolve_project_root("reel_proj")

    song = _make_multisection_track(proj_root / "guide_song.wav", bpm=96.0)
    bmap_path = proj_root / "beat_map.json"
    bmap = build_beat_map(song, target_bpm=None, auto_anchor=True, fps=30, out_path=bmap_path, export_excerpt_path=proj_root / "excerpt.wav")

    # Simulate CelStudio handle-padded 1080x1920 30fps clips manifest (4 unique clips cycled cleanly)
    cel_dir = tmp_path / "cel_out"
    cel_clips = []
    for i in range(4):
        cp = _make_patterned_9x16_clip(cel_dir / f"clip_{i + 1:02d}.mp4", 1080, 1920, 30, 4.5, idx=i)
        cel_clips.append({
            "clip_index": i, "scene_id": f"s_{i + 1:02d}", "mp4_path": str(cp),
            "fps": 30, "width": 1080, "height": 1920,
            "active_duration_ms": 3750, "handle_pre_ms": 250, "handle_post_ms": 500, "total_duration_ms": 4500,
            "energy_tier": "low" if i < 2 else "peak",
        })
    manifest_p = cel_dir / "cel_clips_manifest.json"
    manifest_p.write_text(json.dumps({"film_id": "reel_e2e", "clips": cel_clips}), encoding="utf-8")

    # Verify MCP tool count (40) and call build_beat_synced_reel via JSON-RPC
    prev_prof = os.environ.get("STUDIO_MCP_PROFILE")
    os.environ["STUDIO_MCP_PROFILE"] = "full"
    try:
        tools_resp = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    finally:
        if prev_prof is None:
            os.environ.pop("STUDIO_MCP_PROFILE", None)
        else:
            os.environ["STUDIO_MCP_PROFILE"] = prev_prof
    tools = {t["name"]: t for t in tools_resp["result"]["tools"]}
    assert len(tools) == 42
    assert "build_beat_synced_reel" in tools
    assert "resolve_song_guide" in tools

    # Test analyze_music_track beat_map mode via MCP
    am_resp = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "analyze_music_track", "arguments": {
            "projectId": "reel_proj", "audioPath": "guide_song.wav", "autoBpm": True, "autoAnchor": True, "fps": 30,
            "outBeatMapPath": "beat_map_mcp.json",
        }},
    })
    assert not am_resp["result"].get("isError"), am_resp
    assert (proj_root / "beat_map_mcp.json").exists()

    res_build = build_beat_synced_timeline(
        store, "reel_proj", "reel_v01",
        beat_map_path=bmap_path,
        cel_manifest_path=manifest_p,
        fps=30,
        aspect="9:16",
    )
    assert res_build["ok"] is True
    assert res_build["qa"]["ok"] is True
    assert res_build["qa"]["error_count"] == 0

    # Zero cumulative xfade drift: every segment's timeline_end MUST match beat_map end_sec (+/- 1 frame)
    tl = store.load_timeline("reel_proj", "reel_v01")
    layout = tl.computed_v1_layout()
    for it, bseg in zip(layout, bmap["segments"]):
        assert abs(it["timeline_end"] - float(bseg["end_sec"])) <= (1.0 / 30.0) + 0.002, (
            f"Drift on {it['segment'].id}: tl_end={it['timeline_end']} vs beat_end={bseg['end_sec']}"
        )

    # Dual export via MCP render_timeline
    exp_resp = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "render_timeline", "arguments": {
            "projectId": "reel_proj", "timelineId": "reel_v01",
            "useOriginals": True, "useCache": False, "workers": 2,
            "dualExport": True,
            "outPath": "exports/reel_v01/preview_med_lyd.mp4",
            "silentOutPath": "exports/reel_v01/instagram_lydloes.mp4",
        }},
    })
    assert not exp_resp["result"].get("isError"), exp_resp
    exp_data = json.loads(exp_resp["result"]["content"][0]["text"])
    prev_p = Path(exp_data["out_mp4"])
    sil_p = Path(exp_data["silent_out_mp4"])
    assert prev_p.exists() and sil_p.exists()

    prev_st = probe_media_streams(prev_p)
    sil_st = probe_media_streams(sil_p)
    for st in (prev_st, sil_st):
        assert st["width"] == 1080 and st["height"] == 1920
        assert st["codec_name"] == "h264"
        assert st["r_frame_rate"] in ("30/1", "30000/1000")
    assert prev_st["audio_streams"] == 1
    assert sil_st["audio_streams"] == 0
    assert abs(prev_st["duration_sec"] - sil_st["duration_sec"]) <= 0.10


def test_song_resolver_hermetic_tiers_and_mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Timecode parsing
    assert parse_timecode_or_sec("01:30") == 90.0
    assert parse_timecode_or_sec("03:10.5") == 190.5
    assert parse_timecode_or_sec(42.25) == 42.25
    assert parse_timecode_or_sec("01:02:03.5") == 3723.5

    # 2) Scoring: official Topic studio master beats live concert and slowed+reverb remix
    topic = {"title": "Shadowplay", "uploader": "Joy Division - Topic", "description": "Provided to YouTube", "duration": 235}
    live = {"title": "Shadowplay (Live 1979)", "uploader": "Bootlegs", "description": "", "duration": 290}
    slowed = {"title": "Shadowplay (slowed + reverb)", "uploader": "LoFi", "description": "", "duration": 260}
    s_topic, r_topic = _score_ytdlp_candidate(topic, "Shadowplay Joy Division", 235.0)
    s_live, _ = _score_ytdlp_candidate(live, "Shadowplay Joy Division", 235.0)
    s_slow, _ = _score_ytdlp_candidate(slowed, "Shadowplay Joy Division", 235.0)
    assert s_topic > s_live and s_topic > s_slow and "official_topic_master" in r_topic

    # 3) Tier 1 local file match + full structure scout (measured_waveform)
    music_dir = tmp_path / "music"
    music_dir.mkdir()
    local_wav = _make_multisection_track(music_dir / "Joy Division - Shadowplay.wav", bpm=96.0)
    res_local = resolve_song_guide(
        "Shadowplay af Joy Division",
        cache_dir=tmp_path / "cache",
        local_search_dirs=[music_dir],
        scout_sections=True,
        build_map=True,
    )
    assert res_local["ok"] and res_local["source_tier"] == "local_file"
    assert res_local["audio_path"] == str(local_wav.resolve())
    assert res_local["bpm_source"] == "measured_waveform"
    assert abs(res_local["bpm"] - 96.0) <= 2.5
    assert len(res_local["structure"]["recommended_windows"]) >= 1

    # 4) Tier 2 mocked yt-dlp bot block -> clean Tier 3 preview fallback + refuses seek > 5s
    preview_wav = _make_click_track(tmp_path / "preview_src.wav", bpm=128.0, duration_s=10.0)
    fake_canon = {
        "provider": "deezer",
        "artist": "Joy Division",
        "title": "Shadowplay",
        "duration_sec": 235.0,
        "preview_url": "https://example.test/preview.mp3",
        "track_id": "123",
        "match_query": "Joy Division Shadowplay",
    }
    monkeypatch.setattr(song_resolver, "lookup_canonical_track", lambda q, timeout=10.0: fake_canon)
    monkeypatch.setattr(
        song_resolver,
        "_fetch_full_track_via_ytdlp",
        lambda q, c, d, yt_dlp_bin=None: (None, {"attempted": True, "errors": ["ytdlp_youtube blocked by bot check"]}),
    )
    monkeypatch.setattr(
        song_resolver,
        "_download_official_preview",
        lambda c, d: (preview_wav, {
            "source_tier": "deezer_preview_30s",
            "coverage": "preview_30s_only",
            "supports_arbitrary_section_seek": False,
            "resolved_title": "Joy Division - Shadowplay",
            "duration_sec": 10.0,
            "canonical_duration_sec": 235.0,
        }),
    )

    res_refuse = resolve_song_guide(
        "Shadowplay Joy Division",
        cache_dir=tmp_path / "cache2",
        local_search_dirs=[],
        start_sec="02:15",
    )
    assert res_refuse["ok"] is False and res_refuse.get("section_unavailable_in_preview") is True

    # Without out-of-range start_sec, Tier 3 succeeds transparently with measured BPM
    res_p3 = resolve_song_guide(
        "Shadowplay Joy Division",
        cache_dir=tmp_path / "cache2",
        local_search_dirs=[],
        scout_sections=True,
    )
    assert res_p3["ok"] is True and res_p3["coverage"] == "preview_30s_only"
    assert res_p3["supports_arbitrary_section_seek"] is False
    assert abs(res_p3["bpm"] - 128.0) <= 2.5

    # 5) Tier 2 mocked yt-dlp success (full_track)
    monkeypatch.setattr(
        song_resolver,
        "_fetch_full_track_via_ytdlp",
        lambda q, c, d, yt_dlp_bin=None: (local_wav, {
            "source_tier": "ytdlp_youtube",
            "coverage": "full_track",
            "supports_arbitrary_section_seek": True,
            "resolved_title": "Shadowplay",
            "uploader": "Joy Division - Topic",
            "duration_sec": 14.0,
            "canonical_duration_sec": 235.0,
        }),
    )
    res_t2 = resolve_song_guide(
        "Shadowplay Joy Division",
        cache_dir=tmp_path / "cache3",
        local_search_dirs=[],
        scout_sections=True,
    )
    assert res_t2["ok"] is True and res_t2["source_tier"] == "ytdlp_youtube" and res_t2["coverage"] == "full_track"

    # 6) MCP JSON-RPC resolve_song_guide & analyze_music_track with songQuery
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(tmp_path / "ws"))
    store = ProjectStore(tmp_path / "ws")
    store.create_project("Song Query Demo", project_id="sq_proj", default_fps=30, default_aspect="9:16")
    r_mcp = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "resolve_song_guide", "arguments": {
            "projectId": "sq_proj", "query": "Shadowplay Joy Division", "scoutSections": True, "buildBeatMap": True,
        }},
    })
    assert not r_mcp["result"].get("isError"), r_mcp
    rp = json.loads(r_mcp["result"]["content"][0]["text"])
    assert rp["ok"] and rp["bpm_source"] == "measured_waveform" and "beat_map" in rp

    a_mcp = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
        "params": {"name": "analyze_music_track", "arguments": {
            "projectId": "sq_proj", "songQuery": "Shadowplay Joy Division", "startSec": "00:02", "maxDurationSec": 10.0,
        }},
    })
    assert not a_mcp["result"].get("isError"), a_mcp
    ap = json.loads(a_mcp["result"]["content"][0]["text"])
    assert ap["beat_map_version"] == "1.0" and "song_resolution" in ap
