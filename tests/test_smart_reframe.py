"""Tests for Phase 1 Item 10: Smart Face-Tracked 9:16 / 4:5 Auto-Reframe."""

from __future__ import annotations

import datetime as dt
import subprocess
from pathlib import Path

from cutstudio.presets import clone_aspect_variant
from cutstudio.reframe import compute_face_tracked_reframe
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment


def test_smart_reframe_and_clone_aspect(tmp_path: Path) -> None:
    vid = tmp_path / "wide.mp4"
    # Wide 16:9 video with a skin-toned box shifted right so smart crop tracks right
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=#202838:s=320x180:r=10:d=1.5",
            "-vf", "drawbox=x=210:y=40:w=70:h=90:color=#D8A880:t=fill",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(vid),
        ],
        check=True, timeout=30,
    )
    rf, sheet = compute_face_tracked_reframe(vid, "9:16", preview_png=tmp_path / "rf.png")
    assert rf["isFallback"] is True
    assert rf["center"]["cx"] > 0.55
    assert sheet is not None and (tmp_path / "rf.png").is_file()

    tl = Timeline(
        name="demo",
        aspect_ratio="16:9",
        v1_segments=[VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=1.2)],
    )
    idx = ClipsIndex(
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        clips=[
            ClipEntry(
                clip_id="c1", media_type="video", source_path=str(vid), proxy_path=str(vid),
                duration_sec=1.5, width=320, height=180, display_width=320, display_height=180,
                orientation="horizontal", fps=10.0, avg_fps=10.0,
            )
        ],
    )
    v916 = clone_aspect_variant(tl, "9:16", auto_reframe=True, media_index=idx, project_root=tmp_path)
    assert v916.aspect_ratio == "9:16"
    assert v916.v1_segments[0].crop is not None
    assert v916.v1_segments[0].crop.x > 0.35

    # Default auto_reframe=False keeps legacy behavior untouched
    v_plain = clone_aspect_variant(tl, "4:5")
    assert v_plain.v1_segments[0].crop is None
