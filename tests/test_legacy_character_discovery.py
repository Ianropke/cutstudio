"""Regression tests for legacy top-level character discovery in StudioLibrary."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from cutstudio.studio_fabric import StudioLibrary


def test_legacy_character_list_and_get(tmp_path: Path) -> None:
    char_dir = tmp_path / "arthur"
    action_dir = char_dir / "actions" / "step_present"
    action_dir.mkdir(parents=True)
    master_png = char_dir / "master.png"
    action_png = action_dir / "frame_001.png"
    Image.new("RGBA", (64, 64), (200, 146, 88, 255)).save(master_png)
    Image.new("RGBA", (64, 64), (139, 38, 53, 255)).save(action_png)
    (char_dir / "character.json").write_text(
        json.dumps({"id": "arthur", "name": "Arthur", "palette": {"Coat": "#C89258"}}),
        encoding="utf-8",
    )

    reserved = tmp_path / "assets"
    reserved.mkdir()
    (reserved / "character.json").write_text(json.dumps({"id": "should_skip"}), encoding="utf-8")

    lib = StudioLibrary(tmp_path)
    items = lib.list_assets("character")
    assert [i["id"] for i in items] == ["arthur"]

    doc = lib.get("character", "arthur", resolve_paths=True)
    assert doc["legacyFormat"] is True
    assert doc["assetType"] == "character"
    assert doc["uri"] == "studio://character/arthur"
    assert Path(doc["poseBank"]["idle"]).resolve() == master_png.resolve()
    assert Path(doc["poseBank"]["step_present"]).resolve() == action_png.resolve()
