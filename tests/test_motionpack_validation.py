"""Regression tests for motion_pack kinetic_type props.text validation."""

from __future__ import annotations

import pytest

from cutstudio.studio_fabric import validate_motion_pack


def test_validate_motion_pack_requires_kinetic_type_props_text() -> None:
    with pytest.raises(ValueError, match="props\\.text"):
        validate_motion_pack({
            "id": "bad_missing",
            "layers": [{"id": "t1", "type": "kinetic_type", "props": {}}],
        })

    with pytest.raises(ValueError, match="props\\.text"):
        validate_motion_pack({
            "id": "bad_toplevel",
            "layers": [{"id": "t2", "type": "kinetic_type", "text": "HELLO", "props": {}}],
        })

    with pytest.raises(ValueError, match="props\\.text"):
        validate_motion_pack({
            "id": "bad_blank",
            "layers": [{"id": "t3", "type": "kinetic_type", "props": {"text": "  "}}],
        })

    ok = validate_motion_pack({
        "id": "good_pack",
        "layers": [{"id": "t_ok", "type": "kinetic_type", "props": {"text": "HELLO"}}],
    })
    assert ok["layers"][0]["props"]["text"] == "HELLO"
