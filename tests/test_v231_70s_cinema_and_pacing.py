"""CutStudio v2.3.1 regression tests: 65s beat-map pacing, 1970s scrimmed TitleCard, Safe Zone QA & zero-drift render."""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from cutstudio.beats import build_beat_map
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import probe_media_streams, render_timeline, render_title_card_png
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, TitleCard, VideoSegment


def _write_pulse_wav(path: Path, bpm: float = 151.0, dur: float = 65.0, sr: int = 22050) -> None:
    n = int(sr * dur)
    beat_p = 60.0 / bpm
    sig = np.zeros(n, dtype=np.float32)
    b = 0.0
    while b < dur:
        idx = int(b * sr)
        amp = 0.25 if b < 15.0 else (0.55 if b < 32.0 else 0.95)
        L = min(int(0.08 * sr), n - idx)
        if L > 0:
            tt = np.arange(L, dtype=np.float32) / sr
            sig[idx : idx + L] += amp * np.exp(-tt * 35.0) * np.sin(2.0 * math.pi * 110.0 * tt)
        b += beat_p
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(sig, -1.0, 1.0) * 32000).astype(np.int16).tobytes())


def test_65s_beat_map_min_peak_pacing_and_default_30s_cap(tmp_path: Path):
    wav_p = tmp_path / "pulse_151bpm_65s.wav"
    _write_pulse_wav(wav_p, bpm=151.0, dur=65.0)

    bm_default = build_beat_map(wav_p, auto_anchor=False)
    assert bm_default["duration_sec"] <= 30.5

    bm_65 = build_beat_map(
        wav_p,
        start_sec=0.0,
        end_sec=62.0,
        max_duration_sec=65.0,
        target_bpm=151.0,
        auto_anchor=False,
        fps=30,
        pacing="auto",
        min_peak_clip_sec=0.75,
        allowed_transitions=["cut", "dip_black", "smooth_left"],
    )
    assert 60.0 <= bm_65["duration_sec"] <= 63.0
    peak_durs = [s["duration_sec"] for s in bm_65["segments"] if s["energy_tier"] == "peak"]
    assert peak_durs and min(peak_durs) >= 0.70
    assert all(s["recommended_transition"] in ("cut", "dip_black", "smooth_left") for s in bm_65["segments"])


def test_cinema_70s_title_card_scrim_qa_and_zero_drift_render(tmp_path: Path):
    img_p = tmp_path / "plate.png"
    Image.new("RGB", (1080, 1920), (42, 58, 44)).save(img_p)

    card = TitleCard(
        id="t70",
        start_sec=0.5,
        duration_sec=3.0,
        title="VANDRING 2026",
        subtitle="TRE ØER\nLOLLAND · AMAGER · SJÆLLAND",
        text_color="#F6EFE0",
        accent_color="#F5E2B3",
        transparent_overlay=True,
        style="cinema_70s",
        font_family="futura_bold",
        y_ratio=0.32,
        letter_spacing=0.18,
        title_size=68,
        subtitle_size=38,
        fade_in_sec=0.30,
        fade_out_sec=0.30,
        bloom=0.15,
        film_grain=0.026,
        shadow_opacity=0.85,
        scrim_opacity=0.45,
    )
    png_out = tmp_path / "title_70s.png"
    render_title_card_png(card, 1080, 1920, png_out)
    with Image.open(png_out) as im:
        assert im.mode == "RGBA" and im.size == (1080, 1920)
        assert float(np.asarray(im)[:, :, 3].max()) > 200

    idx = ClipsIndex(
        generated_at="2026-12-21T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="c1",
                media_type="image",
                source_path=str(img_p),
                duration_sec=10.0,
                width=1080,
                height=1920,
                display_width=1080,
                display_height=1920,
                orientation="vertical",
                fps=30.0,
                avg_fps=30.0,
            )
        ],
    )
    tl = Timeline(
        name="t70_drift",
        version="v01",
        fps=30.0,
        aspect_ratio="9:16",
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=1.8, layout_mode="fill", zoom_start=1.0, zoom_end=1.20, zoom_ease="linear", use_source_audio=False, transition_in="cut"),
            VideoSegment(id="s2", clip_id="c1", in_sec=0.0, out_sec=1.8, layout_mode="fill", zoom_start=1.0, zoom_end=1.68, zoom_ease="punch_in", zoom_anchor_x=0.38, zoom_anchor_y=0.35, use_source_audio=False, transition_in="dip_black", transition_duration_sec=0.4),
            VideoSegment(id="s3", clip_id="c1", in_sec=0.0, out_sec=1.8, layout_mode="fill", zoom_start=1.20, zoom_end=1.0, zoom_ease="ease_out", use_source_audio=False, transition_in="smooth_left", transition_duration_sec=0.3),
        ],
        v2_titles=[card],
    )
    qa = validate_timeline_qa(tl, idx, tmp_path, check_music_silence=False)
    assert qa.ok and qa.warning_count == 0, qa.issues

    out_mp4 = tmp_path / "out.mp4"
    render_timeline(tl, idx, tmp_path, out_mp4, use_cache=False, workers=1, strip_audio=True)
    probed = probe_media_streams(out_mp4)
    assert abs(probed["duration_sec"] - tl.total_duration_sec) <= 0.04
