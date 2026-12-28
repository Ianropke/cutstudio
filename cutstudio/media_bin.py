"""Fælles opslag for FFmpeg/FFprobe-binære og filter-kapabiliteter (foretrækker Homebrew ffmpeg-full)."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

FFMPEG_FULL_BIN = Path("/opt/homebrew/opt/ffmpeg-full/bin")


@functools.lru_cache(maxsize=1)
def get_ffmpeg_bin() -> str:
    env_override = os.environ.get("FFMPEG_BIN")
    if env_override and Path(env_override).exists():
        return env_override
    full_candidate = FFMPEG_FULL_BIN / "ffmpeg"
    if full_candidate.exists():
        return str(full_candidate)
    return shutil.which("ffmpeg") or "ffmpeg"


@functools.lru_cache(maxsize=1)
def get_ffprobe_bin() -> str:
    env_override = os.environ.get("FFPROBE_BIN")
    if env_override and Path(env_override).exists():
        return env_override
    full_candidate = FFMPEG_FULL_BIN / "ffprobe"
    if full_candidate.exists():
        return str(full_candidate)
    return shutil.which("ffprobe") or "ffprobe"


@functools.lru_cache(maxsize=1)
def get_supported_filters() -> frozenset[str]:
    res = subprocess.run(
        [get_ffmpeg_bin(), "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return frozenset()
    names: set[str] = set()
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and len(parts[0]) <= 4 and "->" in parts[2]:
            names.add(parts[1])
    return frozenset(names)


def has_filter(name: str) -> bool:
    return name in get_supported_filters()


@functools.lru_cache(maxsize=1)
def has_videotoolbox() -> bool:
    """Returnér True kun på macOS når FFmpeg har h264_videotoolbox-encoderen tilgængelig."""
    if sys.platform != "darwin":
        return False
    res = subprocess.run(
        [get_ffmpeg_bin(), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and "h264_videotoolbox" in (res.stdout or "")


def h264_encode_args(
    bitrate: str = "8M",
    *,
    crf: int = 18,
    preset: str = "veryfast",
    allow_hw: bool = True,
) -> list[str]:
    """Returnér H.264-encoderargumenter med automatisk fallback til libx264 uden for macOS."""
    if allow_hw and has_videotoolbox():
        return ["-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", bitrate, "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]


def probe_media(path: Path) -> dict:
    """Kør ffprobe på en mediefil og returnér parset JSON med format + streams."""
    cmd = [
        get_ffprobe_bin(),
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def find_monospace_font() -> str | None:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            return fp
    return None


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    """Indlæs nøgler fra projektets .env-fil, hvis de ikke allerede findes i miljøet."""
    target = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
