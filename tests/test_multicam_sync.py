"""Tests for Phase 1 Item 5: Flerkamera-lydsynk via NumPy FFT krydskorrelation."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from cutstudio.multicam_sync import compute_audio_offset_fft, sync_multicam_clips


def _write_wav(path: Path, sig: np.ndarray, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_fft_audio_offset_positive_and_negative(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 0.25, int(sr * 5.0)).astype(np.float32)

    # Positive shift: +1.25s (target delayed relative to ref)
    delay_pos = int(1.25 * sr)
    cam_pos = np.concatenate([np.zeros(delay_pos, dtype=np.float32), base])[: int(sr * 5.0)]
    r_pos = compute_audio_offset_fft(base, cam_pos, sample_rate=sr)
    assert abs(r_pos["offset_sec"] - 1.25) < 0.015
    assert r_pos["confidence"] > 5.0

    # Negative shift: -0.75s (target ahead relative to ref)
    lead_neg = int(0.75 * sr)
    cam_neg = np.concatenate([base[lead_neg:], np.zeros(lead_neg, dtype=np.float32)])
    r_neg = compute_audio_offset_fft(base, cam_neg, sample_rate=sr)
    assert abs(r_neg["offset_sec"] - (-0.75)) < 0.015
    assert r_neg["confidence"] > 5.0

    ref_wav = _write_wav(tmp_path / "ref.wav", base, sr=sr)
    p_wav = _write_wav(tmp_path / "cam_pos.wav", cam_pos, sr=sr)
    n_wav = _write_wav(tmp_path / "cam_neg.wav", cam_neg, sr=sr)
    report = sync_multicam_clips(ref_wav, [p_wav, n_wav], sample_rate=sr, fps=25.0)
    assert len(report["cameras"]) == 2
    assert abs(report["cameras"][0]["offset_sec"] - 1.25) < 0.015
    assert abs(report["cameras"][1]["offset_sec"] - (-0.75)) < 0.015
