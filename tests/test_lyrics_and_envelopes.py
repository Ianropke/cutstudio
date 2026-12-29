"""Tests for Phase 1 Items 8 & 9 (CutStudio): Lyrics Bridge + Audio Envelopes & Auto-Spotting SFX."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from cutstudio.audio_envelopes import auto_spot_sfx, extract_audio_envelopes
from cutstudio.lyrics_bridge import import_lyrics_to_timeline, parse_lyrics_lrc
from cutstudio.schema import Timeline


def test_lyrics_bridge_import_to_timeline(tmp_path: Path) -> None:
    lrc = "[00:00.50] <00:00.50>Vi <00:00.90>danser <00:01.40>sammen\n[00:02.50] <00:02.50>Hele <00:03.00>natten\n"
    parsed = parse_lyrics_lrc(lrc)
    assert parsed["lineCount"] == 2
    assert parsed["wordCount"] == 5

    tl = Timeline(name="music_demo", fps=25.0)
    updated, meta, sheet = import_lyrics_to_timeline(tl, lrc, overlay_id="lyr1", out_dir=tmp_path)
    assert len(updated.v2_overlays) == 1
    assert updated.v2_overlays[0].role == "lyrics"
    assert meta["html_path"] and Path(meta["html_path"]).is_file()
    assert sheet.size[0] > 0


def test_audio_envelopes_and_auto_spot(tmp_path: Path) -> None:
    wav = tmp_path / "beat.wav"
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    sig = 0.5 * np.sin(2.0 * math.pi * 80.0 * t) * (t < 1.0) + 0.5 * np.sin(2.0 * math.pi * 1500.0 * t) * np.exp(-((t - 1.0) ** 2) / 0.01)
    pcm = (np.clip(sig, -0.95, 0.95) * 32767.0).astype("<i2")
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    env = extract_audio_envelopes(wav, fps=25.0)
    assert max(env["bass"]) > 0.5
    spots = auto_spot_sfx([0.5, 1.0, 1.7], envelopes=env, duration_sec=3.0)
    assert len(spots) >= 1
