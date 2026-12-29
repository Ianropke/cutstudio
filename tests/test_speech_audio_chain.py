"""Tests for Phase 1 Item 3: Tale-lydkæde (highpass/afftdn/EQ/-16 LUFS), Room Tone & J/L-cuts."""

from __future__ import annotations

import wave
from pathlib import Path

from cutstudio.audio_mix import apply_jl_cuts, build_speech_filter_chain, synth_room_tone_wav
from cutstudio.schema import Timeline, VideoSegment


def test_speech_filter_chain_and_room_tone(tmp_path: Path) -> None:
    chain = build_speech_filter_chain(target_lufs=-16.0, highpass_hz=80, denoise=True, presence_db=2.5)
    assert "highpass=f=80" in chain
    assert "afftdn=nf=-25" in chain
    assert "equalizer=f=3200" in chain
    assert "loudnorm=I=-16.0" in chain

    rt_path, meta = synth_room_tone_wav(tmp_path / "rt.wav", 1.2, level_db=-42.0)
    assert rt_path.is_file()
    assert meta["isFallback"] is True
    with wave.open(str(rt_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 48000


def test_apply_jl_cuts_respects_bounds() -> None:
    tl = Timeline(
        name="jl_demo",
        fps=25.0,
        speech_chain_enabled=True,
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.1, out_sec=2.0, use_source_audio=True),
            VideoSegment(id="s2", clip_id="c2", in_sec=1.0, out_sec=3.0, use_source_audio=True),
        ],
    )
    updated_tl, ids = apply_jl_cuts(tl, default_j_sec=0.35, default_l_sec=0.25, clip_durations={"c1": 2.1, "c2": 5.0})
    assert ids == ["s1", "s2"]
    s1, s2 = updated_tl.v1_segments
    assert s1.audio_in_offset >= -0.101
    assert s1.audio_out_offset <= 0.121
    assert s2.audio_in_offset <= -0.32
    assert s2.audio_out_offset >= 0.24
    # Verify backwards compatibility when speech_chain_enabled omitted
    legacy = Timeline.model_validate({"name": "legacy", "fps": 25.0})
    assert legacy.speech_chain_enabled is False
    assert legacy.room_tone_path is None
