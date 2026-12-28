"""Portable encoder fallback tests + native macOS Apple Silicon verification (@pytest.mark.macos_only)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from cutstudio.matting import default_vision_binary, segment_subject_mask
from cutstudio.media_bin import get_ffmpeg_bin, h264_encode_args, has_videotoolbox


def test_h264_encode_args_fallback_to_libx264_and_encodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verificér at h264_encode_args falder rent tilbage til libx264 når VideoToolbox ikke er tilgængelig."""
    args_sw = h264_encode_args(bitrate="6M", crf=22, preset="ultrafast", allow_hw=False)
    assert args_sw[:2] == ["-c:v", "libx264"]
    assert "-pix_fmt" in args_sw and "yuv420p" in args_sw

    # Simulér Linux/ikke-VideoToolbox miljø
    monkeypatch.setattr("cutstudio.media_bin.has_videotoolbox", lambda: False)
    args_linux = h264_encode_args(bitrate="8M", crf=20, preset="ultrafast")
    assert args_linux[:2] == ["-c:v", "libx264"]

    out_mp4 = tmp_path / "fallback_test.mp4"
    proc = subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=#224466:s=160x90:r=24:d=0.5",
            *args_linux, str(out_mp4),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000


@pytest.mark.macos_only
def test_macos_videotoolbox_encoder_available_and_works(tmp_path: Path) -> None:
    if sys.platform != "darwin":
        pytest.skip("Kræver macOS med VideoToolbox")
    assert has_videotoolbox(), "Forventede h264_videotoolbox på macOS FFmpeg"
    args = h264_encode_args(bitrate="4M")
    assert args[:2] == ["-c:v", "h264_videotoolbox"]

    out_mp4 = tmp_path / "vt_test.mp4"
    proc = subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=#335577:s=160x90:r=24:d=0.5",
            *args, str(out_mp4),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000


@pytest.mark.macos_only
def test_macos_apple_vision_foreground_matte_binary(tmp_path: Path) -> None:
    if sys.platform != "darwin":
        pytest.skip("Kræver macOS Apple Vision")
    vbin = default_vision_binary()
    if not vbin.exists():
        pytest.skip(f"bin/foreground_matte ikke kompileret: {vbin}")

    photo = tmp_path / "subject.png"
    im = Image.new("RGB", (320, 240), (205, 222, 242))
    d = ImageDraw.Draw(im)
    d.ellipse([110, 45, 210, 215], fill=(165, 55, 45))
    im.save(photo)

    mask_im, backend = segment_subject_mask(photo, out_mask_path=tmp_path / "mask.png")
    assert mask_im.size == (320, 240)
    assert backend in ("apple_vision:center", "apple_vision:all", "numpy_saliency")
