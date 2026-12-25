"""Procedurel SFX-syntese (48 kHz stereo) & intelligent auto-ducking kurveberegner."""

from __future__ import annotations

import math
import wave
from pathlib import Path

from typing import Any

import numpy as np

from cutstudio.schema import Timeline, VolumeKeyframe, quantize_to_fps

SFX_PRESETS = ("pop", "whoosh", "thud", "slam", "ding", "spark", "click")


def sidechain_compress_params(
    threshold_db: float = -28.0,
    reduction_db: float = -12.0,
    attack_ms: float = 80.0,
    release_ms: float = 450.0,
) -> dict[str, Any]:
    """Kalibrerede FFmpeg `sidechaincompress`-parametre for automatisk musik-ducking under tale/ambient."""
    thr = min(0.999, max(0.000977, 10.0 ** (float(threshold_db) / 20.0)))
    ratio = max(2.0, min(20.0, 1.0 + abs(float(reduction_db)) / 0.75))
    return {
        "threshold": round(thr, 6),
        "ratio": round(ratio, 3),
        "attack": round(max(1.0, float(attack_ms)), 2),
        "release": round(max(10.0, float(release_ms)), 2),
        "knee": 2.828,
        "detection": "rms",
    }


def synth_sfx_wav(preset: str, out_path: Path, sample_rate: int = 48000) -> Path:
    """Syntetisér ren lokal procedurel SFX WAV-fil i 48 kHz stereo uden eksterne afhængigheder."""
    p = str(preset or "pop").lower().strip()
    rng = np.random.default_rng(1337)

    if p == "whoosh":
        dur = 0.42
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        env = np.sin(math.pi * (t / dur)) ** 1.4
        noise = rng.normal(0.0, 1.0, n)
        k = np.clip((1.0 - np.abs(t / dur - 0.45) * 2.0), 0.1, 1.0)
        swoosh = np.sin(2.0 * math.pi * (140.0 + 480.0 * k) * t) * 0.25
        filt = np.convolve(noise, np.ones(18) / 18.0, mode="same")
        sig = (filt * 0.85 + swoosh) * env * 0.72
    elif p == "thud":
        dur = 0.30
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        freq = 125.0 * np.exp(-t * 9.0) + 42.0
        phase = np.cumsum(2.0 * math.pi * freq / sample_rate)
        env = np.exp(-t * 14.0)
        sig = (np.sin(phase) * 0.85 + rng.normal(0, 0.2, n) * np.exp(-t * 35.0)) * env * 0.85
    elif p == "slam":
        dur = 0.48
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        freq = 160.0 * np.exp(-t * 10.0) + 38.0
        phase = np.cumsum(2.0 * math.pi * freq / sample_rate)
        env = np.exp(-t * 7.5)
        punch = np.tanh(np.sin(phase) * 1.6)
        crunch = rng.normal(0, 0.45, n) * np.exp(-t * 22.0)
        sig = (punch * 0.8 + crunch) * env * 0.85
    elif p == "ding":
        dur = 0.55
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        env = np.exp(-t * 6.5)
        sig = (np.sin(2 * math.pi * 1046.5 * t) * 0.65 + np.sin(2 * math.pi * 1567.98 * t) * 0.30) * env * 0.70
    elif p == "spark":
        dur = 0.32
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        env = np.exp(-t * 11.0)
        crackle = rng.normal(0, 1.0, n)
        crackle[np.abs(crackle) < 1.2] *= 0.2
        zaps = np.sin(2 * math.pi * (880.0 + 1600.0 * np.exp(-t * 12.0)) * t) * 0.35
        sig = np.clip((crackle * 0.5 + zaps) * env, -1.0, 1.0) * 0.75
    elif p == "click":
        dur = 0.09
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        env = np.exp(-t * 65.0)
        sig = (np.sin(2 * math.pi * 1950.0 * t) * 0.5 + rng.normal(0, 0.4, n)) * env * 0.75
    else:  # "pop"
        dur = 0.14
        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        freq = 280.0 + 520.0 * (t / dur)
        phase = np.cumsum(2.0 * math.pi * freq / sample_rate)
        env = np.exp(-t * 26.0)
        sig = np.sin(phase) * env * 0.80

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype("<i2")
    stereo = np.column_stack([pcm, pcm]).tobytes()
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo)
    return out_path


def generate_auto_duck_keyframes(
    timeline: Timeline,
    duck_db: float = -5.5,
    ramp_sec: float = 0.35,
    min_source_gain_db: float = 1.5,
    windows: list[tuple[float, float, float]] | None = None,
) -> list[VolumeKeyframe]:
    """Beregn glatte ducking-keyframes omkring A1 voiceover, eksplicitte vinduer og fremhævede A2-klip."""
    raw_windows: list[tuple[float, float, float]] = []

    for vo in timeline.a1_voiceover:
        dur = (vo.out_sec - vo.in_sec) if vo.out_sec else 3.0
        raw_windows.append((vo.timeline_start_sec, vo.timeline_start_sec + max(0.2, dur), duck_db))

    for item in timeline.computed_v1_layout():
        seg = item["segment"]
        if seg.use_source_audio and seg.audio_gain_db >= min_source_gain_db:
            raw_windows.append((float(item["timeline_start"]), float(item["timeline_end"]), duck_db))

    if windows:
        for s, e, g in windows:
            if e > s:
                raw_windows.append((float(s), float(e), float(g)))

    if not raw_windows:
        return [VolumeKeyframe(time_sec=0.0, gain_db=0.0)]

    # Flet overlappende vinduer (bevar laveste/stærkeste ducking)
    raw_windows.sort(key=lambda w: w[0])
    merged: list[list[float]] = []
    for s, e, g in raw_windows:
        if not merged or s > merged[-1][1] + ramp_sec * 1.5:
            merged.append([s, e, g])
        else:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2] = min(merged[-1][2], g)

    kfs: list[VolumeKeyframe] = [VolumeKeyframe(time_sec=0.0, gain_db=0.0)]
    for s, e, g in merged:
        pre = quantize_to_fps(max(0.0, s - ramp_sec), timeline.fps)
        s_q = quantize_to_fps(s, timeline.fps)
        e_q = quantize_to_fps(e, timeline.fps)
        post = quantize_to_fps(e + ramp_sec, timeline.fps)
        if pre > kfs[-1].time_sec:
            kfs.append(VolumeKeyframe(time_sec=pre, gain_db=0.0))
        if s_q > kfs[-1].time_sec:
            kfs.append(VolumeKeyframe(time_sec=s_q, gain_db=round(g, 2)))
        else:
            kfs[-1] = VolumeKeyframe(time_sec=s_q, gain_db=round(g, 2))
        if e_q > kfs[-1].time_sec:
            kfs.append(VolumeKeyframe(time_sec=e_q, gain_db=round(g, 2)))
        kfs.append(VolumeKeyframe(time_sec=post, gain_db=0.0))
    return kfs
