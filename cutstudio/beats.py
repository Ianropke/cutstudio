"""Lokal lyd-, beat-, onset- og stilhedsanalyse til CutStudio (zero cloud dependencies)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin


def _probe_duration_sec(path: Path) -> float:
    try:
        proc = subprocess.run(
            [get_ffprobe_bin(), "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout:
            dur = (json.loads(proc.stdout).get("format") or {}).get("duration")
            if dur:
                return float(dur)
    except Exception:
        pass
    return 0.0


def decode_mono_pcm(audio_path: Path, sr: int = 22050, offset_sec: float = 0.0, max_duration_sec: float | None = None) -> np.ndarray:
    """Dekodér valgfri lyd-/videofil til mono float32 PCM via FFmpeg."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Lydfil ikke fundet: {audio_path}")
    cmd = [get_ffmpeg_bin(), "-v", "error"]
    if offset_sec > 0.0:
        cmd += ["-ss", f"{offset_sec:.3f}"]
    cmd += ["-i", str(audio_path)]
    if max_duration_sec is not None:
        cmd += ["-t", f"{max_duration_sec:.2f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, timeout=45)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg lyddekodning fejlede: {proc.stderr.decode('utf-8', 'ignore')[-250:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def detect_leading_silence(
    audio_path: Path,
    threshold_db: float = -34.0,
    step_sec: float = 0.04,
    max_scan_sec: float = 35.0,
) -> float:
    """Find første vedvarende musikalske onset (ignorerer korte <0.2s båndsus/knas i AI-musik)."""
    sr = 16000
    samples = decode_mono_pcm(audio_path, sr=sr, max_duration_sec=max_scan_sec)
    hop = max(64, int(round(step_sec * sr)))
    n_steps = len(samples) // hop
    if n_steps == 0:
        return 0.0
    blocks = samples[: n_steps * hop].reshape(n_steps, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)

    # Relativ tærskel: min. af threshold_db eller 18 dB under numrets typiske top-energi (90. percentil)
    p90 = float(np.percentile(db, 90)) if db.size else threshold_db
    eff_thresh = max(threshold_db, p90 - 18.0)

    # Kræv vedvarende energi i mindst 5 ud af 7 på hinanden følgende vinduer (~0.28s)
    active = (db >= eff_thresh).astype(np.int32)
    win = 7
    if active.size < win:
        hits = np.where(active > 0)[0]
        return round(int(hits[0]) * step_sec, 2) if hits.size else 0.0
    rolling = np.convolve(active, np.ones(win, dtype=np.int32), mode="valid")
    hits = np.where(rolling >= 4)[0]
    if hits.size == 0:
        raw_hits = np.where(db >= threshold_db)[0]
        return round(int(raw_hits[0]) * step_sec, 2) if raw_hits.size else 0.0
    start_window = int(hits[0])
    # Finjustér til første frame i det vindue som overstiger tærsklen
    sub_hits = np.where(active[start_window : start_window + win] > 0)[0]
    first_idx = start_window + (int(sub_hits[0]) if sub_hits.size else 0)
    return round(first_idx * step_sec, 2)


def analyze_audio_beats(
    audio_path: Path,
    target_bpm: float = 112.0,
    offset_ms: int = 0,
    max_duration_s: float = 120.0,
) -> dict:
    """Analysér lokal lyd/video og returnér beat-grid, taktslag (bars) og stærke accenter."""
    sr = 22050
    samples = decode_mono_pcm(audio_path, sr=sr, offset_sec=offset_ms / 1000.0, max_duration_sec=max_duration_s)
    total_ms = int(round(_probe_duration_sec(audio_path) * 1000))
    if samples.size < sr // 2:
        return {
            "bpm": float(target_bpm),
            "durationMs": total_ms,
            "offsetMs": int(offset_ms),
            "beats": [],
            "bars": [],
            "accents": [],
        }

    analyzed_ms = int(round((samples.size / sr) * 1000))
    if not total_ms:
        total_ms = analyzed_ms + int(offset_ms)

    hop = 256
    win = 512
    n_frames = max(1, (samples.size - win) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(samples[: n_frames * hop + win], win)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    frame_ms = (hop / sr) * 1000.0

    best_score = -1.0
    best_bpm = float(target_bpm)
    best_phase_ms = 0.0
    candidate_bpms = np.linspace(target_bpm * 0.96, target_bpm * 1.04, 15)
    for bpm in candidate_bpms:
        beat_ms = 60000.0 / bpm
        for p_idx in range(24):
            phase = (p_idx / 24.0) * beat_ms
            grid_ms = np.arange(phase, analyzed_ms, beat_ms)
            idxs = np.clip(np.round(grid_ms / frame_ms).astype(int), 0, onset.size - 1)
            score = float(
                np.sum(
                    np.maximum.reduce(
                        [
                            onset[idxs],
                            onset[np.maximum(0, idxs - 1)],
                            onset[np.minimum(onset.size - 1, idxs + 1)],
                        ]
                    )
                )
            )
            if score > best_score:
                best_score = score
                best_bpm = float(bpm)
                best_phase_ms = float(phase)

    beat_interval = 60000.0 / best_bpm
    beats: list[int] = []
    t = best_phase_ms
    while t <= analyzed_ms:
        beats.append(int(round(t + offset_ms)))
        t += beat_interval

    bar_offset = 0
    if len(beats) >= 4:
        phase_energies = []
        for k in range(4):
            idxs = [min(onset.size - 1, max(0, int(round((b - offset_ms) / frame_ms)))) for b in beats[k::4]]
            phase_energies.append(float(np.mean(onset[idxs])) if idxs else 0.0)
        bar_offset = int(np.argmax(phase_energies))
    bars = beats[bar_offset::4]

    beat_strengths = []
    for b in beats:
        idx = min(onset.size - 1, max(0, int(round((b - offset_ms) / frame_ms))))
        lo, hi = max(0, idx - 2), min(onset.size, idx + 3)
        beat_strengths.append(float(np.max(onset[lo:hi])))
    thresh = float(np.percentile(beat_strengths, 65)) if beat_strengths else 0.0
    accents = [b for b, s in zip(beats, beat_strengths) if s >= thresh]

    return {
        "bpm": round(best_bpm, 2),
        "durationMs": total_ms,
        "analyzedMs": analyzed_ms,
        "offsetMs": int(offset_ms),
        "beats": beats,
        "bars": bars,
        "accents": accents,
    }


def analyze_music_profile(
    audio_path: Path,
    target_bpm: float = 112.0,
    auto_skip_silence: bool = True,
    silence_threshold_db: float = -36.0,
) -> dict:
    """Komplet musikprofil til agentisk klipning: stilheds-skip, beats, bars, accenter & 2s RMS-kurve."""
    first_audible = detect_leading_silence(audio_path, threshold_db=silence_threshold_db)
    offset_ms = int(round(first_audible * 1000)) if auto_skip_silence and first_audible > 0.25 else 0
    beat_data = analyze_audio_beats(audio_path, target_bpm=target_bpm, offset_ms=offset_ms)

    # 2s RMS-profil over sporet
    sr = 16000
    samples = decode_mono_pcm(audio_path, sr=sr, max_duration_sec=240.0)
    win = 2 * sr
    rms_profile_db: list[dict] = []
    for i in range(0, len(samples) // win):
        seg = samples[i * win : (i + 1) * win]
        db = 20.0 * np.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
        rms_profile_db.append({"start_sec": i * 2, "end_sec": (i + 1) * 2, "rms_db": round(db, 1)})

    beats_sec = [round(b / 1000.0, 3) for b in beat_data["beats"]]
    bars_sec = [round(b / 1000.0, 3) for b in beat_data["bars"]]
    accents_sec = [round(b / 1000.0, 3) for b in beat_data["accents"]]

    return {
        "source_path": str(audio_path),
        "duration_sec": round(beat_data["durationMs"] / 1000.0, 3),
        "first_audible_sec": first_audible,
        "recommended_in_sec": first_audible if first_audible > 0.25 else 0.0,
        "bpm": beat_data["bpm"],
        "beats_sec": beats_sec,
        "bars_sec": bars_sec,
        "accents_sec": accents_sec,
        "rms_profile_db": rms_profile_db,
    }


def snap_to_nearest_beat(target_sec: float, beats_sec: list[float], max_shift_sec: float = 0.35) -> float:
    """Ret et klippepunkt mod nærmeste musikslag inden for max_shift_sec."""
    if not beats_sec:
        return target_sec
    nearest = min(beats_sec, key=lambda b: abs(b - target_sec))
    if abs(nearest - target_sec) <= max_shift_sec:
        return nearest
    return target_sec


def compute_waveform_envelope(
    audio_path: Path,
    offset_sec: float = 0.0,
    duration_sec: float | None = None,
    points: int = 220,
    include_beats: bool = True,
    target_bpm: float = 112.0,
) -> dict:
    """Beregn normaliseret amplitude-kurve og relative beat-tidspunkter til UI-tidslinjen."""
    pts = max(24, min(800, int(points)))
    sr = 11025
    samples = decode_mono_pcm(audio_path, sr=sr, offset_sec=max(0.0, offset_sec), max_duration_sec=duration_sec)
    eff_dur = float(samples.size / sr) if samples.size else float(duration_sec or 0.0)

    if samples.size == 0:
        peaks = [0.0] * pts
    else:
        bucket = max(1, samples.size // pts)
        usable = samples[: bucket * pts] if samples.size >= bucket * pts else samples
        actual_pts = max(1, usable.size // bucket)
        blocks = usable[: actual_pts * bucket].reshape(actual_pts, bucket)
        raw_peaks = np.max(np.abs(blocks), axis=1)
        max_val = float(np.max(raw_peaks)) if raw_peaks.size else 1.0
        norm = raw_peaks / max(max_val, 1e-6)
        peaks = [round(float(v), 3) for v in norm[:pts]]
        while len(peaks) < pts:
            peaks.append(0.0)

    bpm = float(target_bpm)
    beats_sec: list[float] = []
    if include_beats and samples.size >= sr // 2:
        max_b = min(180.0, duration_sec if duration_sec and duration_sec > 1.0 else 120.0)
        bdata = analyze_audio_beats(
            audio_path,
            target_bpm=target_bpm,
            offset_ms=int(round(max(0.0, offset_sec) * 1000)),
            max_duration_s=max_b,
        )
        bpm = float(bdata["bpm"])
        off_s = max(0.0, float(offset_sec))
        beats_sec = [
            round((b / 1000.0) - off_s, 3)
            for b in bdata["beats"]
            if (b / 1000.0) >= off_s - 0.01 and (duration_sec is None or (b / 1000.0) - off_s <= duration_sec + 0.05)
        ]

    return {
        "points": len(peaks),
        "duration_sec": round(eff_dur, 3),
        "offset_sec": round(max(0.0, offset_sec), 3),
        "peaks": peaks,
        "bpm": round(bpm, 2),
        "beats_sec": beats_sec,
    }
