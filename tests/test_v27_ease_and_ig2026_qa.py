"""CutStudio v2.7.0 tests: EASE direction.json v2.0, RFC 6902 JSON Patch & Instagram 2026 Safe Zones."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutstudio.direction import (
    apply_direction_patch,
    downgrade_direction_to_v1_shots,
    resolve_shot_plan,
    upgrade_direction_to_v2,
    validate_direction,
)
from cutstudio.qa import SAFE_ZONE_PROFILES, check_universal_ig_2026_box, validate_timeline_qa
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment, WebOverlay


def _sample_v1_direction() -> dict:
    return {
        "direction_version": "1.0",
        "film_id": "test_ease",
        "aspect": "9:16",
        "fps": 30,
        "acts": [{"id": "act1", "segment_range": [0, 3]}],
        "shots": [
            {"segment_index": 0, "act_id": "act1", "layout": {"type": "full"}, "global_materials": [{"op": "pixel_sort", "target_layer": "inpainted_bg_only", "edge_randomness_pct": 25}]},
            {"segment_index": 1, "act_id": "act1", "layout": {"type": "split_2v", "orientation": "stacked"}},
        ],
    }


def _sample_beat_map() -> dict:
    return {
        "bpm": 120.0,
        "duration_sec": 4.0,
        "beats_sec": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        "downbeats_sec": [0.0, 2.0],
        "sections": [{"label": "verse", "energy_tier": "rising", "start_sec": 0.0, "end_sec": 4.0}],
        "segments": [
            {"start_sec": 0.0, "end_sec": 2.0, "energy_tier": "rising", "section_label": "verse"},
            {"start_sec": 2.0, "end_sec": 4.0, "energy_tier": "peak", "section_label": "verse"},
        ],
    }


def test_ease_v1_to_v2_roundtrip_and_resolve():
    v1 = _sample_v1_direction()
    v2 = upgrade_direction_to_v2(v1)
    assert v2["direction_version"] == "2.0"
    assert v2["event_order"] == ["s01", "s02"]
    assert set(v2["events"].keys()) == {"s01", "s02"}
    assert "shots" not in v2

    val_v2 = validate_direction(v2)
    assert val_v2["direction_version"] == "2.0"
    assert val_v2["event_order"] == ["s01", "s02"]
    assert len(val_v2["shots"]) == 2
    assert downgrade_direction_to_v1_shots(val_v2)[0]["id"] == "s01"

    # Both v1 and v2 resolve identically through resolve_shot_plan
    p1 = resolve_shot_plan(v1, _sample_beat_map(), fallback_images=["/tmp/a.jpg"])
    p2 = resolve_shot_plan(v2, _sample_beat_map(), fallback_images=["/tmp/a.jpg"])
    assert len(p1) == len(p2) == 2
    assert p1[0]["needs_subject_planes"] is True  # target_layer="inpainted_bg_only" triggers subject planes
    assert p2[0]["needs_subject_planes"] is True
    assert p2[0]["global_materials"][0]["target_layer"] == "inpainted_bg_only"


def test_rfc6902_direction_patch_dry_run_and_apply(tmp_path: Path):
    v2 = upgrade_direction_to_v2(_sample_v1_direction())
    p = tmp_path / "direction.json"
    p.write_text(json.dumps(v2, indent=2), encoding="utf-8")

    ops = [
        {"op": "test", "path": "/event_order/0", "value": "s01"},
        {"op": "add", "path": "/events/br_01", "value": {"act_id": "act1", "layout": {"type": "interlude_card"}}},
        {"op": "add", "path": "/event_order/-", "value": "br_01"},
        {"op": "replace", "path": "/events/s02/layout/orientation", "value": "side_by_side"},
        {"op": "copy", "from": "/events/s01/global_materials/0", "path": "/events/s02/global_materials"},
    ]
    # Note: copy to /events/s02/global_materials puts a single dict, which must fail validation!
    with pytest.raises(ValueError):
        apply_direction_patch(p, ops, dry_run=True, validate=True)

    # Valid surgical patch
    good_ops = [
        {"op": "test", "path": "/event_order/0", "value": "s01"},
        {"op": "add", "path": "/events/br_01", "value": {"act_id": "act1", "layout": {"type": "interlude_card"}}},
        {"op": "add", "path": "/event_order/-", "value": "br_01"},
        {"op": "replace", "path": "/events/s02/layout/orientation", "value": "side_by_side"},
    ]
    dry = apply_direction_patch(p, good_ops, dry_run=True, validate=True)
    assert dry["ok"] and dry["dryRun"] and dry["appliedOps"] == 4
    assert dry["direction"]["event_order"] == ["s01", "s02", "br_01"]
    # File on disk MUST be untouched after dry_run
    assert json.loads(p.read_text(encoding="utf-8"))["event_order"] == ["s01", "s02"]

    # Now apply for real
    applied = apply_direction_patch(p, good_ops, dry_run=False, validate=True)
    assert applied["ok"] and not applied["dryRun"]
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert on_disk["event_order"] == ["s01", "s02", "br_01"]
    assert on_disk["events"]["s02"]["layout"]["orientation"] == "side_by_side"


def test_universal_ig_2026_safe_zones_and_split_2v_qa(tmp_path: Path):
    prof = SAFE_ZONE_PROFILES["universal_ig_2026"]
    assert prof["universal_box"] == {"x_min": 0.056, "x_max": 0.880, "y_min": 0.148, "y_max": 0.781}
    assert prof["primary_text_y"] == (0.547, 0.703)
    assert prof["opening_hook_y_min"] == 0.156

    # Inside universal_ig_2026 primary text band -> 0 warnings
    assert check_universal_ig_2026_box([0.10, 0.56, 0.84, 0.68], role="lyrics") == []
    # Overflowing right 130px button column (x1 > 0.880) & bottom -> 2 warnings
    bad = check_universal_ig_2026_box([0.10, 0.56, 0.94, 0.85], role="lyrics")
    codes = {i["code"] for i in bad}
    assert "universal_ig_2026_x_overflow" in codes
    assert "universal_ig_2026_y_overflow" in codes
    # Hook above y=0.156 (300px) -> warning
    hook_bad = check_universal_ig_2026_box([0.10, 0.10, 0.80, 0.22], role="opening_hook")
    assert any(i["code"] == "universal_ig_2026_hook_top" for i in hook_bad)

    # Timeline QA: 9:16 split_2h (50/50 vertical) triggers divider warning; split_2v centered is clean
    clip_file = tmp_path / "c1.mp4"
    clip_file.write_bytes(b"stub")
    idx = ClipsIndex(
        generated_at="2026-12-25T00:00:00Z",
        clips=[
        ClipEntry(
            clip_id="c1",
            media_type="video",
            source_path="c1.mp4",
            duration_sec=4.0,
            width=1080,
            height=1920,
            display_width=1080,
            display_height=1920,
            orientation="vertical",
            fps=30.0,
            avg_fps=30.0,
        )
    ])
    tl_bad = Timeline(
        name="t_split_bad",
        fps=30.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=2.0, layout_mode="split_2h"),
            VideoSegment(id="s2", clip_id="c1", in_sec=0.0, out_sec=2.0, layout_mode="split_2v", zoom_anchor_x=0.90),
        ],
    )
    qa = validate_timeline_qa(tl_bad, idx, tmp_path, check_music_silence=False, safe_zone_profile="universal_ig_2026")
    wcodes = {i.code for i in qa.issues}
    assert "split_9x16_divider_risk" in wcodes
    assert "split_2v_anchor_edge" in wcodes

    tl_good = Timeline(
        name="t_split_good",
        fps=30.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=2.0, layout_mode="split_2v", zoom_anchor_x=0.50),
        ],
    )
    qa_good = validate_timeline_qa(tl_good, idx, tmp_path, check_music_silence=False, safe_zone_profile="universal_ig_2026")
    assert qa_good.ok and not any(i.code in ("split_9x16_divider_risk", "split_2v_anchor_edge") for i in qa_good.issues)


def test_blender_3d_ease_cutstudio_qa_and_otio_fcpxml(tmp_path: Path):
    from cutstudio.exporters import export_fcpxml, export_otio
    from cutstudio.schema import FrameEchoConfig, Marker, StutterEvent

    # 1. EASE v2.0 blender_3d validation + RFC 6902 dry-run patch
    v2 = {
        "direction_version": "2.0",
        "film_id": "cut_blender_test",
        "aspect": "9:16",
        "fps": 30,
        "acts": [{"id": "a1", "segment_range": [0, 1]}],
        "events": {
            "b01": {"act_id": "a1", "blender_3d": {"template": "style_atome_stage", "z_band": "full_clip", "max_batch_frames": 60}},
        },
        "event_order": ["b01"],
    }
    patched = apply_direction_patch(
        v2,
        [{"op": "replace", "path": "/events/b01/blender_3d/max_batch_frames", "value": 48}],
        dry_run=True,
        validate=True,
    )
    assert patched["ok"] and patched["direction"]["events"]["b01"]["blender_3d"]["max_batch_frames"] == 48

    # 2. CutStudio timeline mixing Blender 3D clip with StutterEvent, whip_left, FrameEchoConfig + Markers -> QA + OTIO + FCPXML
    clip_file = tmp_path / "blender_stage.mp4"
    clip_file.write_bytes(b"stub_bt709")
    idx = ClipsIndex(
        generated_at="2026-12-25T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="blender_stage",
                media_type="video",
                source_path="blender_stage.mp4",
                duration_sec=2.0,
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
        name="blender_mix_v271",
        fps=30.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[
            VideoSegment(
                id="bseg_01",
                clip_id="blender_stage",
                in_sec=0.0,
                out_sec=1.0,
                stutter_events=[StutterEvent(at_sec=0.25, window_frames=3, repeats=3)],
                frame_echo=FrameEchoConfig(frames=4, decay=0.65, blend_mode="screen"),
            ),
            VideoSegment(
                id="bseg_02",
                clip_id="blender_stage",
                in_sec=0.5,
                out_sec=1.5,
                transition_in="whip_left",
                transition_duration_sec=0.14,
            ),
        ],
        markers=[Marker(id="m1", time_sec=0.5, label="Blender Beat Hit", kind="beat", color="#FF3B30")],
    )
    qa = validate_timeline_qa(tl, idx, tmp_path, check_music_silence=False, safe_zone_profile="universal_ig_2026")
    assert qa.ok

    otio_p = tmp_path / "blender_mix.otio"
    fcpxml_p = tmp_path / "blender_mix.fcpxml"
    export_otio(tl, idx, tmp_path, otio_p)
    export_fcpxml(tl, idx, tmp_path, fcpxml_p)
    otio_txt = otio_p.read_text(encoding="utf-8")
    fcpxml_txt = fcpxml_p.read_text(encoding="utf-8")
    assert "Blender Beat Hit" in otio_txt and "blender_stage" in otio_txt
    assert "Blender Beat Hit" in fcpxml_txt and "blender_stage" in fcpxml_txt

