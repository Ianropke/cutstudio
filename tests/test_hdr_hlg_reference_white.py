"""Red-green test for Point 5: HLG 75% reference white (Y=721 in 10-bit) lands near 230/255 (not 193)."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from cutstudio.ingest import build_hdr_to_sdr_filter
from cutstudio.media_bin import get_ffmpeg_bin, has_filter


def _measure_hlg_y(y_10bit: int) -> float:
    hdr_vf = build_hdr_to_sdr_filter("")
    vf = f"{hdr_vf},format=rgb24"
    raw = subprocess.check_output(
        [
            get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
            "-f", "lavfi",
            "-i",
            (
                f"color=c=black:s=64x64:d=0.04,format=yuv420p10le,"
                f"geq=lum={y_10bit}:cb=512:cr=512,"
                "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=tv"
            ),
            "-vf", vf,
            "-frames:v", "1",
            "-f", "rawvideo", "-",
        ]
    )
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(64, 64, 3)
    return float(np.mean(arr))


def test_hlg_reference_white_lands_near_230() -> None:
    if not (has_filter("zscale") and has_filter("tonemap")):
        pytest.skip("FFmpeg zscale + tonemap not available on this host")
    ref_white_75 = _measure_hlg_y(721)
    peak_100 = _measure_hlg_y(940)
    assert 224.0 <= ref_white_75 <= 236.0, f"Expected HLG Y=721 (75% ref white) near 230/255, got {ref_white_75:.1f}"
    assert 245.0 <= peak_100 <= 255.0, f"Expected HLG Y=940 (100% peak) in [245, 255], got {peak_100:.1f}"


def test_hdr_filter_string_uses_mobius_and_npl130() -> None:
    vf = build_hdr_to_sdr_filter("")
    if has_filter("zscale") and has_filter("tonemap"):
        assert "npl=130" in vf
        assert "tonemap=mobius" in vf
    elif has_filter("tonemap"):
        assert "tonemap=mobius" in vf
