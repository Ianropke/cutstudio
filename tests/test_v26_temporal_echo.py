"""CutStudio v2.6 tests: temporal frame_echo (step-printing), cache v5 invalidation & version 2.6.0."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cutstudio import __version__
from cutstudio.beat_reel import build_beat_synced_timeline
from cutstudio.cache import compute_segment_cache_key
from cutstudio.direction import validate_direction
from cutstudio.media_bin import get_ffmpeg_bin, h264_encode_args
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    FrameEchoConfig,
    Timeline,
    VideoSegment,
)


def _make_moving_neon_mp4(path: Path, w: int = 360, h: int = 640, fps: int = 30, n_frames: int = 45) -> Path:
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
        im = Image.new("RGB", (w, h), (10, 12, 18))
        d = ImageDraw.Draw(im)
        # Bright moving neon bar leaving clear trails under step-printing
        x = int((fi / max(1, n_frames - 1)) * (w - 50))
        d.rectangle((x, 140, x + 46, 500), fill=(255, 50, 140))
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def test_frame_echo_render_and_cache_v5(tmp_path: Path) -> None:
    assert __version__ == "2.8.0"
    proj = tmp_path / "proj"
    w, h = 360, 640
    _make_moving_neon_mp4(proj / "raw" / "neon.mp4", w=w, h=h)

    idx = ClipsIndex(
        generated_at="2026-12-21T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="neon", media_type="video", source_path="raw/neon.mp4",
                duration_sec=1.5, width=w, height=h, display_width=w, display_height=h,
                orientation="vertical", fps=30.0, avg_fps=30.0,
            ),
        ],
    )

    seg_plain = VideoSegment(id="s1", clip_id="neon", in_sec=0.0, out_sec=1.2, layout_mode="fill", use_source_audio=False)
    seg_echo_screen = seg_plain.model_copy(update={"frame_echo": FrameEchoConfig(frames=5, decay=0.72, blend_mode="screen", step_frames=2)})
    seg_echo_alpha = seg_plain.model_copy(update={"frame_echo": FrameEchoConfig(frames=4, decay=0.65, blend_mode="alpha", step_frames=1)})

    tl_plain = Timeline(name="t_plain", fps=30.0, aspect_ratio="9:16", width=w, height=h, v1_segments=[seg_plain])
    tl_echo = Timeline(name="t_echo", fps=30.0, aspect_ratio="9:16", width=w, height=h, v1_segments=[seg_echo_screen])

    # Cache key must change when frame_echo is added or modified
    k_plain = compute_segment_cache_key(seg_plain, idx.clips[0], tl_plain, idx.by_id(), proj, True)
    k_screen = compute_segment_cache_key(seg_echo_screen, idx.clips[0], tl_echo, idx.by_id(), proj, True)
    k_alpha = compute_segment_cache_key(seg_echo_alpha, idx.clips[0], tl_echo, idx.by_id(), proj, True)
    assert len({k_plain, k_screen, k_alpha}) == 3

    out_plain = proj / "exports" / "plain.mp4"
    out_echo = proj / "exports" / "echo.mp4"
    render_timeline(tl_plain, idx, proj, out_plain, use_originals=True, use_cache=True, workers=1, strip_audio=True)
    render_timeline(tl_echo, idx, proj, out_echo, use_originals=True, use_cache=True, workers=1, strip_audio=True)

    info_e = probe_media_streams(out_echo)
    assert info_e["width"] == w and info_e["height"] == h
    assert abs(info_e["duration_sec"] - 1.2) < 0.12

    # Verify trailing ghost pixels exist behind the moving neon bar at frame 20!
    def _decode_frame(mp4: Path, fi: int) -> np.ndarray:
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(mp4), "-frames:v", str(fi + 1), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=True,
        )
        return np.frombuffer(dec.stdout, dtype=np.uint8).reshape((-1, h, w, 3))[fi].astype(np.float32)

    f_plain = _decode_frame(out_plain, 20)
    f_echo = _decode_frame(out_echo, 20)
    # Screen echo should brighten trailing pixels significantly relative to plain dark background
    bright_plain = int((f_plain[:, :, 0] > 60).sum())
    bright_echo = int((f_echo[:, :, 0] > 60).sum())
    assert bright_echo > bright_plain * 1.4, f"Expected frame_echo trail expansion: plain={bright_plain}, echo={bright_echo}"


def test_beat_reel_propagates_frame_echo_from_manifest(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project(name="EchoMV", project_id="emv", default_fps=30, default_aspect="9:16")

    clip_mp4 = _make_moving_neon_mp4(tmp_path / "cel" / "clip_01.mp4", w=360, h=640, n_frames=90)
    mf = {
        "manifest_version": "1.0",
        "manifest_schema_revision": "1.1",
        "film_id": "echo_demo",
        "fps": 30,
        "width": 360,
        "height": 640,
        "clips": [{
            "clip_index": 0, "mp4_path": str(clip_mp4), "fps": 30, "width": 360, "height": 640,
            "active_duration_ms": 1200, "handle_pre_ms": 250, "handle_post_ms": 500, "total_duration_ms": 1950,
            "cut_fx": {"frame_echo": {"frames": 5, "decay": 0.70, "blend_mode": "lighten", "step_frames": 2}},
        }],
    }
    mf_path = tmp_path / "cel_clips_manifest.json"
    mf_path.write_text(json.dumps(mf), encoding="utf-8")

    bmap = {
        "beat_map_version": "1.0", "duration_sec": 1.2, "bpm": 120.0,
        "beats_sec": [0.0, 0.5, 1.0], "downbeats_sec": [0.0],
        "sections": [{"label": "chorus", "energy_tier": "peak", "start_sec": 0.0, "end_sec": 1.2, "mean_energy": 0.85}],
        "segments": [{"index": 0, "start_sec": 0.0, "end_sec": 1.2, "energy_tier": "peak", "section_label": "chorus"}],
    }
    res = build_beat_synced_timeline(store, "emv", "tl1", beat_map=bmap, cel_manifest_path=mf_path, fps=30)
    assert res["ok"]
    tl = store.load_timeline("emv", "tl1")
    fe = tl.v1_segments[0].frame_echo
    assert fe is not None and fe.frames == 5 and fe.blend_mode == "lighten" and fe.step_frames == 2

    # Validate v10.6 direction ops accepted in CutStudio mirror
    d = validate_direction({
        "film_id": "v26_check", "aspect": "9:16", "fps": 30,
        "acts": [{
            "id": "a1",
            "fg_materials": [{"op": "silhouette", "color": "#000000"}],
            "global_materials": [{"op": "pixel_sort", "axis": "y"}, {"op": "thermal_flir"}],
            "shape_mask": {"type": "keyhole"},
            "frame_echo": {"frames": 4, "decay": 0.65, "blend_mode": "screen"},
            "beat_triggers": [{"on": "snare", "fx": "digital_glitch"}, {"on": "kick", "fx": "mask_pulse"}],
        }],
    })
    assert d["acts"][0]["frame_echo"]["frames"] == 4
