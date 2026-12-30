"""Tests for Phase 1 Item 7: Best Moments scoring at ingest."""

from __future__ import annotations

import subprocess
from pathlib import Path

from cutstudio.best_moments import format_best_moments_labels, score_best_moments


def test_score_best_moments_synthetic(tmp_path: Path) -> None:
    vid = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=#D8A880:s=160x120:r=10:d=3.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(vid),
        ],
        check=True, timeout=30,
    )
    rep = score_best_moments(vid, audio_peaks_sec=[1.0], max_moments=3)
    assert rep["backend"] in ("apple_vision_faces", "heuristic_expression_fallback")
    assert rep["isFallback"] is (rep["backend"] != "apple_vision_faces")
    assert len(rep["moments"]) >= 1
    assert any(m["audio_score"] >= 0.6 for m in rep["moments"])
    labels = format_best_moments_labels(rep)
    assert labels and labels[0].startswith("best@")
