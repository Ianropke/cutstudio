"""Tests for beats/leading-silence detektion, auto-ducking, QA-gate, FCPXML keyframes & OTIO eksport."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from cutstudio.audio_mix import generate_auto_duck_keyframes, synth_sfx_wav
from cutstudio.beats import analyze_music_profile, compute_waveform_envelope, detect_leading_silence
from cutstudio.exporters import export_fcpxml, export_otio, export_srt
from cutstudio.ingest import ingest_directory
from cutstudio.qa import validate_timeline_qa
from cutstudio.schema import AudioClip, Marker, Timeline, TitleCard, TranscriptSegment, VideoSegment
from tests.conftest import make_music_with_leading_silence, make_synthetic_video


def test_beats_silence_detection_auto_duck_and_fcpxml_otio_keyframes(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    make_synthetic_video(raw / "clip_a.mov", 320, 180, 25, 3.0, 440)
    music = make_music_with_leading_silence(tmp_path / "music.m4a", silence_sec=2.0, music_sec=3.0)

    lead = detect_leading_silence(music)
    assert 1.8 <= lead <= 2.2
    prof = analyze_music_profile(music, target_bpm=112.0, auto_skip_silence=True)
    assert prof["recommended_in_sec"] >= 1.8

    sfx_wav = synth_sfx_wav("whoosh", tmp_path / "whoosh.wav")
    assert sfx_wav.exists() and sfx_wav.stat().st_size > 4000

    idx = ingest_directory(raw, tmp_path / "proxies", tmp_path / "index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    # 1) Tidslinje med 3 fejl/advarsler for at teste QA-gaten
    bad_tl = Timeline(
        name="qa_check",
        aspect_ratio="9:16",
        v1_segments=[
            VideoSegment(id="s1", clip_id="clip_a", in_sec=0.0, out_sec=1.0),
            VideoSegment(id="s2", clip_id="clip_a", in_sec=1.2, out_sec=1.32),  # både jump_cut + flash_frame
        ],
        v2_titles=[
            TitleCard(id="t1", start_sec=0.0, duration_sec=0.8, title="Alt for mange ord på alt for kort tid her", transparent_overlay=True),
        ],
        a3_music=[
            AudioClip(id="bgm", source_path=str(music), timeline_start_sec=0.0, in_sec=0.0, out_sec=1.5),  # starter i stilhed!
        ],
    )
    qa = validate_timeline_qa(bad_tl, idx, tmp_path)
    codes = {i.code for i in qa.issues}
    assert "jump_cut" in codes
    assert "flash_frame" in codes
    assert "reading_speed" in codes
    assert "safe_zone" in codes
    assert "music_leading_silence" in codes

    # 2) Auto-ducking + FCPXML <keyframeAnimation> + <marker> + OTIO
    good_tl = Timeline(
        name="export_check",
        v1_segments=[
            VideoSegment(id="s1", clip_id="clip_a", in_sec=0.0, out_sec=2.6, audio_gain_db=0.0),
        ],
        a3_music=[
            AudioClip(id="bgm", source_path=str(music), timeline_start_sec=0.0, in_sec=lead, out_sec=lead + 2.6, gain_db=-6.0),
        ],
        markers=[Marker(id="m1", time_sec=1.2, label="Smil ved Rosenborg", kind="beat")],
    )
    kfs = generate_auto_duck_keyframes(good_tl, duck_db=-5.0, windows=[(0.8, 1.8, -5.0)])
    assert len(kfs) >= 4
    good_tl.a3_music[0].volume_keyframes = kfs

    xml_out = export_fcpxml(good_tl, idx, tmp_path, tmp_path / "out.fcpxml")
    xml_text = xml_out.read_text(encoding="utf-8")
    root = ET.fromstring(xml_text.split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert root.find(".//keyframeAnimation/keyframe") is not None
    assert root.find(".//marker") is not None

    otio_out = export_otio(good_tl, idx, tmp_path, tmp_path / "out.otio")
    otio_data = json.loads(otio_out.read_text(encoding="utf-8"))
    assert otio_data["OTIO_SCHEMA"] == "Timeline.1"
    assert len(otio_data["tracks"]["children"]) == 4

    # 3) v1.2 Waveform envelope, FCPXML <title> og SRT eksport
    wf = compute_waveform_envelope(music, offset_sec=lead, duration_sec=2.5, points=64, include_beats=True)
    assert wf["points"] == 64
    assert max(wf["peaks"]) > 0.1
    assert len(wf["beats_sec"]) >= 1

    idx.clips[0].transcript = [
        TranscriptSegment(start_sec=0.2, end_sec=1.6, text="Vi gifter os i Toscana"),
    ]
    title_tl = good_tl.model_copy(
        update={
            "v2_titles": [
                TitleCard(id="title_01", start_sec=0.5, duration_sec=2.0, title="ONE WEDDING", subtitle="MAY 16, 2027", text_color="#6E5075")
            ]
        }
    )
    xml2 = export_fcpxml(title_tl, idx, tmp_path, tmp_path / "out_titles.fcpxml").read_text(encoding="utf-8")
    root2 = ET.fromstring(xml2.split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert root2.find(".//effect[@id='r_title']") is not None
    assert root2.find(".//title[@name='title_01']") is not None

    srt_out = export_srt(title_tl, idx, tmp_path / "out.srt").read_text(encoding="utf-8")
    assert "00:00:00,200 --> 00:00:01,600" in srt_out
    assert "Vi gifter os i Toscana" in srt_out
    assert "ONE WEDDING" in srt_out
