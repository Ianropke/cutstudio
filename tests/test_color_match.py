"""Tests for Phase 1 Item 6: CIE LAB Reinhard color transfer + grain/FPS match."""

from __future__ import annotations

import subprocess
from pathlib import Path

from cutstudio.color_match import match_clip_to_reference, mcp_media_sync_color


def _make_clip(path: Path, color: str, dur: float = 0.4, fps: int = 25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s=128x96:r={fps}:d={dur}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(path),
        ],
        check=True, timeout=30,
    )
    return path


def test_color_match_reduces_delta_e(tmp_path: Path) -> None:
    ref = _make_clip(tmp_path / "ref.mp4", "#D8A878")
    tgt = _make_clip(tmp_path / "tgt.mp4", "#305890")
    out = tmp_path / "matched.mp4"
    prev = tmp_path / "preview.png"

    rep, sheet = match_clip_to_reference(tgt, ref, out, strength=0.9, match_grain=False, preview_png=prev)
    assert out.is_file()
    assert prev.is_file()
    assert rep["delta_e_after"] < rep["delta_e_before"]
    assert sheet.size[0] > 0

    env, im = mcp_media_sync_color(
        {"action": "color_match", "targetMp4": str(tgt), "referenceMp4": str(ref), "outMp4": str(tmp_path / "m2.mp4"), "matchGrain": False},
        root=tmp_path,
    )
    assert env["ok"] is True
    assert im is not None
