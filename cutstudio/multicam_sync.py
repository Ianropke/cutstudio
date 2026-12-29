"""Flerkamera-lydsynk via NumPy FFT krydskorrelation med parabolisk sub-sample refinement."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from cutstudio.media_bin import get_ffmpeg_bin

MULTICAM_SYNC_SCHEMA_VERSION = "multicam_sync/1.0"


def extract_mono_pcm(
    media_path: str | Path,
    *,
    sample_rate: int = 16000,
    max_sec: float = 120.0,
) -> np.ndarray:
    """Decode audio stream to normalized float32 mono PCM via FFmpeg."""
    p = Path(media_path).resolve()
    cmd = [
        get_ffmpeg_bin(), "-v", "error", "-i", str(p),
        "-t", f"{float(max_sec):.2f}",
        "-vn", "-ac", "1", "-ar", str(int(sample_rate)),
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=45, check=True)
    if not res.stdout:
        return np.zeros(0, dtype=np.float32)
    pcm = np.frombuffer(res.stdout, dtype=np.float32).copy()
    pcm = pcm - float(np.mean(pcm))
    return pcm


def _parabolic_subsample(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return 0.0
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))


def compute_audio_offset_fft(
    ref_pcm: np.ndarray,
    target_pcm: np.ndarray,
    *,
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """Compute lag (seconds) so that `target(t - offset_sec)` aligns with `ref(t)`.

    Positive `offset_sec` means target started earlier than ref (or ref event appears later in target).
    Specifically, if `target[k] == ref[k - d]` (target delayed by `d` samples), returns `offset_sec = +d / sample_rate`.
    """
    r = np.asarray(ref_pcm, dtype=np.float32)
    t = np.asarray(target_pcm, dtype=np.float32)
    if r.size < 32 or t.size < 32:
        return {"offset_sec": 0.0, "offset_samples": 0.0, "confidence": 0.0, "peak_corr": 0.0}

    r = r - float(np.mean(r))
    t = t - float(np.mean(t))
    n_lin = r.size + t.size - 1
    n_fft = 1 << int(math.ceil(math.log2(max(2, n_lin))))

    fr = np.fft.rfft(r, n=n_fft)
    ft = np.fft.rfft(t, n=n_fft)
    # cross[k] peaks at k = lag where t[n + lag] aligns with r[n]
    cross = np.fft.irfft(ft * np.conj(fr), n=n_fft)
    abs_cross = np.abs(cross)

    peak_idx = int(np.argmax(abs_cross))
    sub = _parabolic_subsample(abs_cross, peak_idx)
    signed_idx = float(peak_idx) if peak_idx <= n_fft // 2 else float(peak_idx - n_fft)
    lag_samples = signed_idx + sub

    # Peak-to-sidelobe confidence excluding +/- 50 ms neighborhood around peak
    excl = max(8, int(0.05 * sample_rate))
    mask = np.ones(n_fft, dtype=bool)
    for off in range(-excl, excl + 1):
        mask[(peak_idx + off) % n_fft] = False
    noise_rms = float(np.sqrt(np.mean(abs_cross[mask] ** 2))) if np.any(mask) else 1e-6
    confidence = float(abs_cross[peak_idx]) / max(noise_rms, 1e-6)

    offset_sec = lag_samples / float(max(1, sample_rate))
    return {
        "offset_sec": round(float(offset_sec), 5),
        "offset_samples": round(float(lag_samples), 2),
        "confidence": round(float(confidence), 3),
        "peak_corr": round(float(cross[peak_idx]), 4),
    }


def sync_multicam_clips(
    reference_path: str | Path,
    camera_paths: list[str | Path],
    *,
    sample_rate: int = 16000,
    fps: float = 25.0,
    max_sec: float = 120.0,
) -> dict[str, Any]:
    """Align multiple camera clips against a reference audio/video track using FFT cross-correlation."""
    ref_p = Path(reference_path).resolve()
    ref_pcm = extract_mono_pcm(ref_p, sample_rate=sample_rate, max_sec=max_sec)
    results: list[dict[str, Any]] = []
    for cp in camera_paths:
        cam_p = Path(cp).resolve()
        cam_pcm = extract_mono_pcm(cam_p, sample_rate=sample_rate, max_sec=max_sec)
        res = compute_audio_offset_fft(ref_pcm, cam_pcm, sample_rate=sample_rate)
        results.append({
            "camera_path": str(cam_p),
            "offset_sec": res["offset_sec"],
            "offset_frames": round(res["offset_sec"] * float(fps), 2),
            "confidence": res["confidence"],
        })
    return {
        "schema_version": MULTICAM_SYNC_SCHEMA_VERSION,
        "reference_path": str(ref_p),
        "sample_rate": int(sample_rate),
        "fps": float(fps),
        "cameras": results,
    }
