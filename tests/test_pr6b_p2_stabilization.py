"""Regression tests for CutStudio PR 6B: strict RFC 6902, StoryMemory word boundaries, MotionPack fallbackReason & StylePacks fail-closed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutstudio.design_critic import apply_json_patch, run_design_critique
from cutstudio.mcp_envelope import StudioToolError
from cutstudio.motion_pack import MOTION_PACK_PRESETS, render_motion_pack_sequence
from cutstudio.story_memory import MOOD_KEYWORDS, _derive_visual_mood, search_story_memory
from cutstudio.style_packs import mcp_style_pack, render_style_pack_contact_sheet


def test_design_critic_strict_rfc6902_and_box_validation() -> None:
    res = apply_json_patch({"items": [1, 2]}, [{"op": "add", "path": "/items/-", "value": 3}])
    assert res["items"] == [1, 2, 3]

    with pytest.raises(StudioToolError):
        apply_json_patch({"a": 1}, [{"op": "replace", "path": "/missing", "value": 99}])

    with pytest.raises(StudioToolError):
        run_design_critique({"overlays": [{"id": "o1", "box": [0.1, 0.2]}]})

    crit = run_design_critique({
        "overlays": [{"id": "o1", "box": [0.01, 0.2, 0.5, 0.4], "color": "#FFFFFF", "bg_color": "#000000", "requires_light_match": True}],
        "face_boxes": [{"box": [0.05, 0.2, 0.45, 0.4], "start_sec": 0.0, "end_sec": 5.0}],
        "plate_luma": 20.0,
    })
    assert len([p for p in crit["rfc6902_patches"] if p["path"] == "/overlays/0/box"]) == 1
    assert not any("luma_match_target" in p["path"] for p in crit["rfc6902_patches"])


def test_story_memory_word_boundary_moods_and_person_search(tmp_path: Path) -> None:
    # No duplicate keywords in MOOD_KEYWORDS["joyful"]
    joy = MOOD_KEYWORDS["joyful"]
    assert len(joy) == len(set(joy))

    # Substring false positives must NOT match
    m1, _ = _derive_visual_mood(None, 0, "Frokost i absolut stilhed")
    assert "warm" not in m1, m1
    m2, _ = _derive_visual_mood(None, 0, "Naturprogram i workshop")
    assert "dramatic" not in m2 and "energetic" not in m2, m2

    # Exact/word-boundary person matching: "ian" must NOT match "marianne"
    from cutstudio.story_memory import story_memory_path

    sm_p = story_memory_path(tmp_path)
    sm_p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": "story_memory/1.0",
        "persons": {
            "p1": {"name": "Marianne", "role": "guest", "clip_ids": ["c1"]},
            "p2": {"name": "Ian Røpke", "role": "host", "clip_ids": ["c2"]},
        },
        "clips": {
            "c1": {"clip_id": "c1", "person_ids": ["p1"], "moods": ["calm"], "quotes": [], "search_text": "marianne"},
            "c2": {"clip_id": "c2", "person_ids": ["p2"], "moods": ["warm"], "quotes": [], "search_text": "ian røpke"},
        },
    }
    sm_p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(StudioToolError) as ei:
        search_story_memory(tmp_path, person="ian")
    assert ei.value.code == "NOT_SUPPORTED"


def test_motion_pack_fallback_reason_and_style_packs_fail_closed() -> None:
    res = render_motion_pack_sequence(
        MOTION_PACK_PRESETS["editorial_kinetic_ribbon"],
        width=160,
        height=240,
        fps=12,
        duration_ms=300,
        prefer_chrome=True,
        motion_anchor={"id": "a1", "tracking": {"fps": 12, "points": []}},
    )
    assert res["backend"] == "software_compositor"
    assert res["fallbackReason"] == "anchor_bound_software_mode"

    with pytest.raises(StudioToolError) as ei:
        render_style_pack_contact_sheet("wedding_editorial", title="Test", plate_image="/nonexistent/plate.png")
    assert ei.value.code == "TARGET_NOT_FOUND"

    env, _ = mcp_style_pack({"action": "apply", "packId": "wedding_editorial", "targetSpec": {"name": "demo"}})
    assert env["ok"] is True and env["data"]["appliedSpec"]["name"] == "demo"
