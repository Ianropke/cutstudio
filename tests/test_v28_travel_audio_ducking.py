"""CutStudio v2.8.0 tests (Milestone 3): Travel film scene_timed pacing, sidechaincompress ducking & travel cards."""

from __future__ import annotations

import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cutstudio.beat_reel import build_beat_synced_timeline, export_dual_reel
from cutstudio.direction import resolve_shot_plan, validate_direction
from cutstudio.ingest import ingest_directory
from cutstudio.project_store import ProjectStore
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment, WebOverlay
from cutstudio.web_overlay import render_web_overlay_sequence


def _make_sine_wav(path: Path, freq_hz: float, dur_sec: float, amp: float = 0.45, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * dur_sec)
    tt = np.arange(n, dtype=np.float32) / float(sr)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * tt)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_moving_mp4_with_audio(path: Path, w: int = 360, h: int = 640, fps: int = 24, dur_sec: float = 2.2, freq_hz: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vid_only = path.with_suffix(".vid.mp4")
    n_frames = max(2, int(round(fps * dur_sec)))
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", str(vid_only),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fi in range(n_frames):
        im = Image.new("RGB", (w, h), (26, 44, 68))
        d = ImageDraw.Draw(im)
        x = int((fi / max(1, n_frames - 1)) * (w - 80))
        d.rectangle((x, 150, x + 80, 480), fill=(215, 160, 75))
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    wav_tmp = path.with_suffix(".amb.wav")
    _make_sine_wav(wav_tmp, freq_hz, dur_sec, amp=0.25)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(vid_only), "-i", str(wav_tmp),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", str(path),
        ],
        check=True,
    )
    vid_only.unlink(missing_ok=True)
    wav_tmp.unlink(missing_ok=True)
    return path


def _volumedetect_band_db(media_path: Path, start_sec: float, end_sec: float, center_hz: float = 220.0) -> float:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-v", "info",
            "-i", str(media_path),
            "-af", f"atrim={start_sec}:{end_sec},asetpts=PTS-STARTPTS,bandpass=f={center_hz}:width_type=h:w=60,volumedetect",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", proc.stderr)
    assert m is not None, f"volumedetect missing mean_volume: {proc.stderr}"
    return float(m.group(1))


def test_cutstudio_scene_timed_direction_and_qa_travel_cards(tmp_path: Path) -> None:
    doc = {
        "direction_version": "2.0",
        "film_id": "cut_travel",
        "aspect": "9:16",
        "fps": 24,
        "pacing_mode": "scene_timed",
        "audio_mix": {
            "music_track": {"path": "/tmp/m.wav", "volume_db": -6.0},
            "ducking": {"enabled": True, "threshold_db": -28.0, "reduction_db": -12.0},
        },
        "acts": [{"id": "a1", "segment_range": [0, 2]}],
        "events": {
            "s01": {"act_id": "a1", "duration_sec": 2.0, "source_type": "video"},
            "s02": {"act_id": "a1", "duration_sec": 2.0, "source_type": "video"},
        },
        "event_order": ["s01", "s02"],
    }
    val = validate_direction(doc)
    assert val["pacing_mode"] == "scene_timed"
    plan = resolve_shot_plan(val, beat_map=None)
    assert len(plan) == 2 and abs(plan[0]["duration_sec"] - 2.0) < 1e-6

    with pytest.raises(ValueError):
        validate_direction({**doc, "pacing_mode": "unknown_mode"})

    # Verify builtin://location_card and builtin://chapter_card pass universal_ig_2026 QA (with pixel safe_box fix)
    v_stub = tmp_path / "stub.mp4"
    v_stub.write_bytes(b"stub")
    idx = ClipsIndex(
        generated_at="2026-12-25T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="c1",
                media_type="video",
                source_path="stub.mp4",
                duration_sec=4.0,
                width=1080,
                height=1920,
                display_width=1080,
                display_height=1920,
                orientation="vertical",
                fps=24.0,
                avg_fps=24.0,
            )
        ],
    )
    tl = Timeline(
        name="travel_qa",
        fps=24.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=2.0, layout_mode="fill")],
        v2_overlays=[
            WebOverlay(
                id="loc1",
                start_sec=0.0,
                duration_sec=1.0,
                template="builtin://location_card",
                props={"location": "Garmisch", "region": "Bavaria", "time_label": "09:15", "staticAtStart": True},
            ),
            WebOverlay(
                id="chap1",
                start_sec=1.0,
                duration_sec=1.0,
                template="builtin://chapter_card",
                props={"chapter_number": "ACT I", "title": "Alpenstrasse", "subtitle": "Morning", "staticAtStart": True},
            ),
        ],
    )
    qa = validate_timeline_qa(tl, idx, tmp_path, check_music_silence=False, safe_zone_profile="universal_ig_2026")
    assert qa.ok is True, f"Travel overlays failed universal_ig_2026 QA: {qa.issues}"
    assert not [i for i in qa.issues if "universal_ig_2026" in i.code or "web_overlay" in i.code], f"Unexpected overlay QA issues: {qa.issues}"

    # Verify offline 0 blocked URLs for both cards
    for tpl, props in (
        ("builtin://location_card", {"location": "Garmisch", "region": "Bavaria", "staticAtStart": True}),
        ("builtin://chapter_card", {"chapter_number": "ACT I", "title": "Alpenstrasse", "staticAtStart": True}),
    ):
        ov_res = render_web_overlay_sequence(
            tpl, 540, 960, 15, 250.0,
            props=props, cache_dir=tmp_path / "oc", aspect="9:16", frame_indices=[0], render_scale=1,
        )
        assert ov_res["blockedNetworkUrls"] == [] and ov_res["nonEmptyFrames"] == 1


def test_cutstudio_travel_audio_ducking_fallback_and_dual_export(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project(name="TravelCut", project_id="trv", default_fps=24, default_aspect="9:16")
    proj = store.resolve_project_root("trv")

    v1 = _make_moving_mp4_with_audio(proj / "raw" / "shot_01.mp4", dur_sec=2.2, freq_hz=440.0)
    v2 = _make_moving_mp4_with_audio(proj / "raw" / "shot_02.mp4", dur_sec=2.2, freq_hz=660.0)
    music_wav = _make_sine_wav(proj / "audio" / "music_220.wav", freq_hz=220.0, dur_sec=4.0, amp=0.50)
    vo_wav = _make_sine_wav(proj / "audio" / "vo_1760.wav", freq_hz=1760.0, dur_sec=1.4, amp=0.35)

    idx = ingest_directory(
        proj / "raw",
        proj / "proxies",
        proj / "index" / "clips_index.json",
        skip_whisper=True,
        skip_gemini=True,
        detect_shots=False,
    )
    clip_ids = [c.clip_id for c in idx.clips]
    assert len(clip_ids) == 2

    base_dir: dict[str, Any] = {
        "direction_version": "2.0",
        "film_id": "cut_travel_duck",
        "aspect": "9:16",
        "fps": 24,
        "pacing_mode": "scene_timed",
        "acts": [{"id": "a1", "segment_range": [0, 2]}],
        "events": {
            "s01": {
                "act_id": "a1",
                "duration_sec": 2.0,
                "source_type": "video",
                "source_video": str(v1),
                "trim_start_sec": 0.0,
                "trim_end_sec": 2.0,
                "keep_source_audio": False,
                "layout": {"type": "full"},
                "web_overlays": [{"template": "builtin://location_card", "props": {"location": "Zugspitze", "region": "Bavaria"}}],
            },
            "s02": {
                "act_id": "a1",
                "duration_sec": 2.0,
                "source_type": "video",
                "source_video": str(v2),
                "trim_start_sec": 0.0,
                "trim_end_sec": 2.0,
                "keep_source_audio": False,
                "layout": {"type": "full"},
                "web_overlays": [{"template": "builtin://chapter_card", "props": {"chapter_number": "ACT II", "title": "Summit"}}],
            },
        },
        "event_order": ["s01", "s02"],
    }

    # 1) Single-track fallback (music only, no voiceover) + single export with audio
    dir_single = {
        **base_dir,
        "audio_mix": {
            "music_track": {"path": str(music_wav), "volume_db": -3.0, "fade_in_sec": 0.05, "fade_out_sec": 0.05},
            "keep_clip_ambient": False,
            "ducking": {"enabled": True, "threshold_db": -28.0, "reduction_db": -12.0, "attack_ms": 40, "release_ms": 220},
        },
    }
    res_s = build_beat_synced_timeline(
        store, "trv", "travel_single", beat_map=None, direction=dir_single, clip_ids=clip_ids, fps=24, aspect="9:16", render_profile="proxy"
    )
    assert res_s["ok"]
    tl_s = store.load_timeline("trv", "travel_single")
    single_mp4 = proj / "exports" / "single_with_audio.mp4"
    rr_s = render_timeline(tl_s, idx, proj, single_mp4, use_originals=True, dual_export=False, render_profile="proxy")
    info_s = probe_media_streams(single_mp4)
    assert info_s["audio_streams"] == 1 and rr_s.silent_out_mp4 is None
    assert abs(info_s["duration_sec"] - 4.0) < 0.25

    # 2) Music + shorter voiceover (1.4s at start_sec=1.2) -> sidechaincompress ducking + dual export
    dir_duck = {
        **base_dir,
        "audio_mix": {
            "music_track": {"path": str(music_wav), "volume_db": -3.0, "fade_in_sec": 0.05, "fade_out_sec": 0.05},
            "voiceover_track": {"path": str(vo_wav), "volume_db": 0.0, "start_sec": 1.2, "fade_in_sec": 0.02, "fade_out_sec": 0.02},
            "keep_clip_ambient": False,
            "ducking": {"enabled": True, "threshold_db": -28.0, "reduction_db": -12.0, "attack_ms": 40, "release_ms": 220},
        },
    }
    res_d = build_beat_synced_timeline(
        store, "trv", "travel_duck", beat_map=None, direction=dir_duck, clip_ids=clip_ids, fps=24, aspect="9:16", render_profile="proxy"
    )
    assert res_d["ok"]
    dual_res = export_dual_reel(store, "trv", "travel_duck", render_profile="proxy")
    assert dual_res["ok"]
    prev_mp4 = Path(dual_res["previewMp4"])
    sil_mp4 = Path(dual_res["silentMp4"])
    info_prev = probe_media_streams(prev_mp4)
    info_sil = probe_media_streams(sil_mp4)
    assert info_prev["audio_streams"] == 1 and info_prev["video_streams"] == 1
    assert info_sil["audio_streams"] == 0 and info_sil["video_streams"] == 1
    assert abs(info_prev["duration_sec"] - 4.0) < 0.25, f"Short voiceover truncated mix: dur={info_prev['duration_sec']}"

    db_pre = _volumedetect_band_db(prev_mp4, 0.3, 1.0, center_hz=220.0)
    db_during = _volumedetect_band_db(prev_mp4, 1.5, 2.3, center_hz=220.0)
    db_after = _volumedetect_band_db(prev_mp4, 3.1, 3.7, center_hz=220.0)
    drop_db = db_pre - db_during
    recovery_diff = abs(db_pre - db_after)
    assert 7.5 <= drop_db <= 16.0, f"Expected ~10-12 dB ducking drop, got {drop_db:.2f} dB (pre={db_pre:.2f}, during={db_during:.2f})"
    if recovery_diff > 3.0:
        slices = {
            f"{a:.1f}-{b:.1f}": _volumedetect_band_db(prev_mp4, a, b, center_hz=220.0)
            for a, b in ((2.6, 3.0), (3.0, 3.4), (3.4, 3.8))
        }
        raise AssertionError(
            f"Expected recovery after VO, pre={db_pre:.2f}, during={db_during:.2f}, after={db_after:.2f}, "
            f"dur={info_prev['duration_sec']}, slices={slices}"
        )
