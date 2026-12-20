"""Fælles syntetiske test-fixtures for CutStudio (hermetisk isoleret i tmp_path)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from cutstudio.media_bin import get_ffmpeg_bin


def make_synthetic_video(
    dst: Path,
    width: int = 480,
    height: int = 270,
    fps: int = 25,
    duration_sec: float = 2.4,
    tone_hz: int = 440,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        get_ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={tone_hz}:sample_rate=48000:duration={duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-shortest",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def make_music_with_leading_silence(dst: Path, silence_sec: float = 2.0, music_sec: float = 3.0) -> Path:
    """Syntetisér lydfil med præcis indledende stilhed efterfulgt af tydelige 120 BPM-slag."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        get_ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r=48000:cl=stereo:d={silence_sec:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=523:sample_rate=48000:duration={music_sec:.2f}",
        "-filter_complex",
        "[0:a][1:a]concat=n=2:v=0:a=1[aout]",
        "-map",
        "[aout]",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst
