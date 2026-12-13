"""Tests for VFX/mixed-media (tracking, lighting match, XDoG blæk, Freeze-Sketch, depth text) & transskript-klipning."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from cutstudio.matting import segment_subject_mask, slice_photo_depth_layers
from cutstudio.mixed_media import (
    build_depth_text_overlay_frame,
    build_freeze_sketch_clip,
    extract_ink_contours,
    match_layer_lighting,
    track_video_planar,
    track_video_point,
)
from cutstudio.schema import ClipEntry, ClipsIndex, TranscriptSegment
from cutstudio.transcript_edit import build_interview_segments
from tests.conftest import make_synthetic_video


def test_mixed_media_matting_tracking_and_freeze_sketch(tmp_path: Path) -> None:
    photo = tmp_path / "photo.jpg"
    im = Image.new("RGB", (320, 240), (210, 225, 240))
    d = ImageDraw.Draw(im)
    d.ellipse([110, 70, 210, 210], fill=(175, 45, 42))
    im.save(photo)

    mask_im, backend = segment_subject_mask(photo, out_mask_path=tmp_path / "mask.png")
    assert mask_im.size == (320, 240)
    assert (tmp_path / "mask.png").exists()
    assert "vision" in backend or backend == "numpy_saliency"

    layers = slice_photo_depth_layers(photo, tmp_path / "depth")
    assert Path(layers["layer_fg"]).exists()

    ink = extract_ink_contours(im)
    assert ink.mode == "RGBA" and ink.size == (320, 240)

    depth_comp = build_depth_text_overlay_frame(im, "ONE WEDDING", subtitle="TUSCANY")
    assert depth_comp.size == (320, 240)

    sprite = Image.new("RGBA", (60, 60), (20, 20, 20, 255))
    matched = match_layer_lighting(sprite, im, (160, 120), strength=0.6)
    assert matched.size == (60, 60)

    vid = make_synthetic_video(tmp_path / "track_src.mp4", 320, 180, 25, 1.2, 440)
    tr1 = track_video_point(vid, 0.5, 0.5, target_w=320, target_h=180, fps=10, max_frames=10)
    assert tr1["ok"] and tr1["frames_tracked"] >= 8
    tr2 = track_video_planar(vid, (0.3, 0.4), (0.7, 0.4), target_w=320, target_h=180, fps=10, max_frames=10)
    assert tr2["ok"] and "scale" in tr2["keyframes"][0]

    freeze_out = build_freeze_sketch_clip(vid, at_sec=0.4, hold_sec=1.0, out_mp4=tmp_path / "freeze.mp4", caption="København")
    assert freeze_out.exists() and freeze_out.stat().st_size > 2000


def test_transcript_interview_cut_generation() -> None:
    idx = ClipsIndex(
        generated_at="2026-12-13T12:00:00Z",
        clips=[
            ClipEntry(
                clip_id="pooja_iv",
                source_path="raw/pooja.mov",
                duration_sec=20.0,
                width=1920,
                height=1080,
                display_width=1920,
                display_height=1080,
                orientation="horizontal",
                fps=25.0,
                avg_fps=25.0,
                has_audio=True,
                transcript=[
                    TranscriptSegment(start_sec=1.2, end_sec=3.0, text="Vi griner hele tiden sammen."),
                    TranscriptSegment(start_sec=3.2, end_sec=5.5, text="Det er derfor jeg vil giftes med Ian."),
                    TranscriptSegment(start_sec=12.0, end_sec=14.0, text="Hvad skal vi have til aftensmad?"),
                ],
            )
        ],
    )
    segs = build_interview_segments(
        idx,
        selections=[{"query": "griner"}, {"query": "giftes"}],
        j_cut_sec=-0.35,
    )
    # Skal flette de to nære spand (gap 0.2s <= 0.45s) til ét sammenhængende J-cut segment!
    assert len(segs) == 1
    assert segs[0].in_sec < 1.2
    assert segs[0].out_sec > 5.5
