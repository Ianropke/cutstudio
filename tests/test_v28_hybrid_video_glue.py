"""CutStudio v2.8.0 tests (Milestone 2): Hybrid video compositing, overlay_layers & visual_glue."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cutstudio.beat_reel import build_beat_synced_timeline
from cutstudio.direction import resolve_shot_plan, validate_direction
from cutstudio.ingest import ingest_directory
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment


def _make_color_sweep_mp4(path: Path, w: int = 360, h: int = 640, fps: int = 24, dur_sec: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(2, int(round(fps * dur_sec)))
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fi in range(n_frames):
        # First half: cool blue-ish sweep; second half (>=0.8s): warm orange-green bar
        t_sec = fi / float(fps)
        bg = (70, 95, 130) if t_sec < 0.75 else (120, 145, 90)
        im = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(im)
        x = int((fi / max(1, n_frames - 1)) * (w - 80))
        d.rectangle((x, 100, x + 80, 500), fill=(210, 130, 75))
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def _make_rgba_overlay_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((20, 20, 220, 220), radius=30, fill=(240, 40, 60, 255), outline=(255, 255, 255, 255), width=6)
    im.save(path)
    return path


def _decode_rgb_frames(mp4_path: Path, w: int, h: int, count: int = 12) -> np.ndarray:
    dec = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4_path),
            "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(dec.stdout, dtype=np.uint8)
    n = len(arr) // (w * h * 3)
    return arr[: n * w * h * 3].reshape((n, h, w, 3)).astype(np.float32)


def test_cutstudio_direction_and_timeline_visual_glue_schema() -> None:
    doc = {
        "direction_version": "2.0",
        "film_id": "cut_hybrid_val",
        "aspect": "9:16",
        "fps": 24,
        "visual_glue": {"target_fps": 12, "grain_amount": 0.3, "grade_preset": "film_warm"},
        "acts": [{"id": "a1", "segment_range": [0, 1]}],
        "events": {
            "s01": {
                "act_id": "a1",
                "source_type": "video",
                "source_video": "/tmp/src.mp4",
                "trim_start_sec": 0.4,
                "trim_end_sec": 1.4,
                "keep_source_audio": True,
                "layout": {"type": "full"},
                "overlay_layers": [
                    {
                        "id": "ov1",
                        "source_type": "rgba_cutout",
                        "path": "/tmp/ov.png",
                        "z_band": "over_subject",
                        "t_start": 0.0,
                        "t_end": 1.0,
                        "transform_start": {"x": 0.5, "y": 0.4, "scale": 0.8, "rotation_deg": -5.0, "opacity": 0.5},
                        "transform_end": {"x": 0.5, "y": 0.4, "scale": 1.0, "rotation_deg": 0.0, "opacity": 1.0},
                    }
                ],
            }
        },
        "event_order": ["s01"],
    }
    val = validate_direction(doc)
    assert val["visual_glue"]["grade_preset"] == "film_warm"
    plan = resolve_shot_plan(val, {"bpm": 120.0, "segments": [{"start_sec": 0.0, "end_sec": 1.0, "energy_tier": "rising"}]})
    assert plan[0]["source_type"] == "video"
    assert abs(plan[0]["trim_start_sec"] - 0.4) < 1e-6
    assert abs(plan[0]["trim_end_sec"] - 1.4) < 1e-6
    assert len(plan[0]["overlay_layers"]) == 1

    with pytest.raises(ValueError):
        validate_direction({**doc, "events": {"s01": {**doc["events"]["s01"], "trim_start_sec": 1.5, "trim_end_sec": 1.0}}})

    tl = Timeline(
        name="vg_schema",
        fps=24.0,
        aspect_ratio="9:16",
        width=540,
        height=960,
        visual_glue={"target_fps": 12, "grain_amount": 0.35, "grade_preset": "cool_slate"},
    )
    assert tl.visual_glue is not None and tl.visual_glue["grade_preset"] == "cool_slate"


def test_cutstudio_visual_glue_grades_grain_and_target_fps(tmp_path: Path) -> None:
    vid = _make_color_sweep_mp4(tmp_path / "sweep.mp4", w=360, h=640, fps=24, dur_sec=1.5)
    idx = ClipsIndex(
        generated_at="2026-12-25T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="sweep",
                media_type="video",
                source_path=vid.name,
                duration_sec=1.5,
                width=360,
                height=640,
                display_width=360,
                display_height=640,
                orientation="vertical",
                fps=24.0,
                avg_fps=24.0,
            )
        ],
    )

    means: dict[str, tuple[float, float, float]] = {}
    for preset in ("none", "film_warm", "cool_slate", "mono_soft"):
        tl = Timeline(
            name=f"vg_{preset}",
            fps=24.0,
            aspect_ratio="9:16",
            width=540,
            height=960,
            v1_segments=[VideoSegment(id="s1", clip_id="sweep", in_sec=0.0, out_sec=0.8, layout_mode="fill")],
            visual_glue={"target_fps": 12, "grain_amount": 0.25 if preset != "none" else 0.0, "grade_preset": preset},
        )
        out_mp4 = tmp_path / f"out_{preset}.mp4"
        res = render_timeline(tl, idx, tmp_path, out_mp4, use_originals=True, use_cache=False, strip_audio=True, render_profile="proxy")
        info = probe_media_streams(out_mp4)
        assert info["width"] == 540 and info["height"] == 960
        assert res.duration_sec > 0.6
        frames = _decode_rgb_frames(out_mp4, 540, 960, count=8)
        means[preset] = (float(frames[:, :, :, 0].mean()), float(frames[:, :, :, 1].mean()), float(frames[:, :, :, 2].mean()))

    # Verify film_warm increases R-B vs none, cool_slate increases B-R vs none, mono_soft desaturates
    rb_none = means["none"][0] - means["none"][2]
    rb_warm = means["film_warm"][0] - means["film_warm"][2]
    rb_cool = means["cool_slate"][0] - means["cool_slate"][2]
    assert rb_warm > rb_none + 4.0, f"Expected film_warm R-B shift: warm={rb_warm:.2f}, none={rb_none:.2f}"
    assert rb_cool < rb_none - 4.0, f"Expected cool_slate B-R shift: cool={rb_cool:.2f}, none={rb_none:.2f}"

    mono_spread = max(abs(means["mono_soft"][0] - means["mono_soft"][1]), abs(means["mono_soft"][1] - means["mono_soft"][2]))
    none_spread = max(abs(means["none"][0] - means["none"][1]), abs(means["none"][1] - means["none"][2]))
    assert mono_spread < none_spread * 0.45, f"Expected mono_soft desaturation: mono={mono_spread:.2f}, none={none_spread:.2f}"

    # Verify target_fps=12 cadence holds adjacent 24fps frames (with grain_amount=0)
    tl_cadence = Timeline(
        name="vg_cadence",
        fps=24.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[VideoSegment(id="s1", clip_id="sweep", in_sec=0.0, out_sec=0.8, layout_mode="fill")],
        visual_glue={"target_fps": 12, "grain_amount": 0.0, "grade_preset": "none"},
    )
    cad_mp4 = tmp_path / "out_cadence.mp4"
    render_timeline(tl_cadence, idx, tmp_path, cad_mp4, use_originals=True, use_cache=False, strip_audio=True, render_profile="master")
    cad_frames = _decode_rgb_frames(cad_mp4, 1080, 1920, count=12)
    pair_diffs = [float(np.abs(cad_frames[i] - cad_frames[i + 1]).mean()) for i in range(0, len(cad_frames) - 1, 2)]
    assert min(pair_diffs) < 1.2, f"Expected 12fps stepped hold at 24fps output, pair_diffs={pair_diffs}"


def test_cutstudio_beat_reel_hybrid_video_trim_and_rgba_overlay(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project(name="HybridCut", project_id="hyb", default_fps=24, default_aspect="9:16")
    proj = store.resolve_project_root("hyb")

    src_vid = _make_color_sweep_mp4(proj / "raw" / "clip.mp4", w=360, h=640, fps=24, dur_sec=2.0)
    ov_png = _make_rgba_overlay_png(proj / "assets" / "badge.png")
    idx = ingest_directory(
        proj / "raw",
        proj / "proxies",
        proj / "index" / "clips_index.json",
        skip_whisper=True,
        skip_gemini=True,
        detect_shots=False,
    )
    clip_id = idx.clips[0].clip_id

    direction: dict[str, Any] = {
        "direction_version": "2.0",
        "film_id": "cut_hybrid_reel",
        "aspect": "9:16",
        "fps": 24,
        "visual_glue": {"target_fps": 24, "grain_amount": 0.15, "grade_preset": "film_warm"},
        "acts": [{"id": "a1", "segment_range": [0, 1]}],
        "events": {
            "s01": {
                "act_id": "a1",
                "source_type": "video",
                "source_video": str(src_vid),
                "trim_start_sec": 0.8,
                "trim_end_sec": 1.8,
                "layout": {"type": "full"},
                "overlay_layers": [
                    {
                        "id": "badge",
                        "source_type": "rgba_cutout",
                        "path": str(ov_png),
                        "z_band": "over_subject",
                        "t_start": 0.0,
                        "t_end": 1.0,
                        "transform_start": {"x": 0.5, "y": 0.5, "scale": 0.8, "rotation_deg": 0.0, "opacity": 0.9},
                        "transform_end": {"x": 0.5, "y": 0.5, "scale": 1.0, "rotation_deg": 0.0, "opacity": 1.0},
                    }
                ],
            }
        },
        "event_order": ["s01"],
    }
    bmap = {
        "beat_map_version": "1.0",
        "duration_sec": 1.0,
        "bpm": 120.0,
        "beats_sec": [0.0, 0.5],
        "downbeats_sec": [0.0],
        "segments": [{"start_sec": 0.0, "end_sec": 1.0, "energy_tier": "peak", "section_label": "drop"}],
    }

    res = build_beat_synced_timeline(
        store,
        "hyb",
        "hyb_tl",
        beat_map=bmap,
        direction=direction,
        clip_ids=[clip_id],
        fps=24,
        aspect="9:16",
        render_profile="proxy",
    )
    assert res["ok"]
    tl = store.load_timeline("hyb", "hyb_tl")
    assert tl.visual_glue is not None and tl.visual_glue["grade_preset"] == "film_warm"
    assert len(tl.v1_segments) == 1
    assert tl.v1_segments[0].in_sec >= 0.8 - 1e-3 and tl.v1_segments[0].out_sec <= 1.8 + 1e-3

    out_mp4 = proj / "exports" / "hybrid_cut.mp4"
    render_timeline(tl, idx, proj, out_mp4, use_originals=True, use_cache=False, strip_audio=True, render_profile="proxy")
    info = probe_media_streams(out_mp4)
    assert info["width"] == 540 and info["height"] == 960

    frames = _decode_rgb_frames(out_mp4, 540, 960, count=6)
    center = frames[-1, 380:580, 170:370]
    # Center should visibly show the bright red RGBA badge composited over the video
    red_dom = center[:, :, 0] - np.maximum(center[:, :, 1], center[:, :, 2])
    assert int(np.count_nonzero(red_dom > 80)) > 500, "Expected RGBA overlay composited visibly over center"
    # Outer edge should preserve video background (not wiped out to solid black/opaque box)
    edge = frames[-1, 20:80, 20:100]
    assert float(edge.mean()) > 40.0, f"Expected transparent alpha around overlay preserving video, edge mean={edge.mean():.1f}"
