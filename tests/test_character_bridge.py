"""Tests for CutStudio Character Bridge (character_rig/1.0 -> Timeline overlay_layers)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

import mcp_server
from cutstudio.character_bridge import place_character_on_timeline
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment
from cutstudio.studio_fabric import CHARACTER_RIG_SCHEMA_VERSION, StudioLibrary, validate_character_rig


def _make_synthetic_video(dst: Path, w: int = 360, h: int = 640, fps: int = 24, dur_sec: float = 1.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x263445:s={w}x{h}:r={fps}:d={dur_sec}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(dst),
        ],
        check=True,
    )
    return dst


def _seed_character(lib_dir: Path, cid: str = "groom_01") -> dict:
    lib = StudioLibrary(lib_dir)
    lib.ensure_layout()
    cdir = lib.root / "characters" / cid / "poses"
    cdir.mkdir(parents=True, exist_ok=True)
    pose_bank: dict[str, str] = {}
    for pname, color in (("idle", (235, 195, 70, 255)), ("bounce", (90, 200, 140, 255)), ("celebrate", (220, 95, 110, 255))):
        im = Image.new("RGBA", (180, 320), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.ellipse((55, 25, 125, 95), fill=(230, 190, 160, 255), outline=(20, 20, 22, 255), width=3)
        dr.rounded_rectangle((40, 95, 140, 280), radius=18, fill=color, outline=(20, 20, 22, 255), width=3)
        fp = cdir / f"{pname}.png"
        im.save(fp)
        pose_bank[pname] = fp.relative_to(lib.root).as_posix()

    ref_p = lib.root / "characters" / cid / "refs" / "id_1.png"
    ref_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (180, 320), (40, 60, 90)).save(ref_p)
    rig = validate_character_rig({
        "schemaVersion": CHARACTER_RIG_SCHEMA_VERSION,
        "id": cid,
        "name": "Gom",
        "style": "editorial_ink",
        "identityRefs": [ref_p.relative_to(lib.root).as_posix()],
        "poseBank": pose_bank,
        "landmarks": {"eyes": [0.5, 0.2], "mouth": [0.5, 0.28]},
        "palette": ["#EBC346", "#202832"],
    })
    return lib.upsert("character", {
        "id": cid,
        "name": "Gom",
        "identityRefs": rig["identityRefs"],
        "poseBank": pose_bank,
        "palette": rig["palette"],
        "characterRig": rig,
    })


def test_place_character_and_render_timeline(tmp_path: Path) -> None:
    lib_dir = tmp_path / "lib"
    _seed_character(lib_dir, "groom_01")
    store = ProjectStore(tmp_path / "ws")
    store.create_project(name="Wedding Demo", project_id="wedding_demo", default_fps=24, default_aspect="9:16")
    proj_root = store.resolve_project_root("wedding_demo")
    src_mp4 = _make_synthetic_video(proj_root / "raw" / "clip1.mp4", 360, 640, 24, 1.0)

    idx = ClipsIndex(
        generated_at="2026-12-29T00:00:00Z",
        clips=[ClipEntry(
            clip_id="clip1",
            media_type="video",
            source_path=str(src_mp4),
            duration_sec=1.0,
            width=360,
            height=640,
            display_width=360,
            display_height=640,
            orientation="vertical",
            fps=24.0,
            avg_fps=24.0,
        )],
    )
    tl = Timeline(
        name="Main",
        fps=24.0,
        aspect_ratio="9:16",
        width=360,
        height=640,
        v1_segments=[
            VideoSegment(
                id="seg_01",
                clip_id="clip1",
                in_sec=0.0,
                out_sec=1.0,
            )
        ],
    )
    store.save_timeline("wedding_demo", "main", tl, snapshot=False)

    data, sheet = place_character_on_timeline(
        store,
        "wedding_demo",
        "main",
        "groom_01",
        pose="celebrate",
        duration_sec=1.0,
        scale=0.5,
        library_root=lib_dir,
    )
    assert data["overlayCount"] == 1
    assert sheet.size[0] >= 900

    reloaded = store.load_timeline("wedding_demo", "main")
    out_mp4 = tmp_path / "rendered.mp4"
    render_timeline(
        reloaded,
        idx,
        proj_root,
        out_mp4,
        render_profile="proxy",
        use_cache=False,
        workers=1,
        strip_audio=True,
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 2000


def test_mcp_character_studio_cutstudio(tmp_path: Path, monkeypatch) -> None:
    lib_dir = tmp_path / "lib"
    _seed_character(lib_dir, "host_a")
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib_dir))
    old_prof = os.environ.get("STUDIO_MCP_PROFILE")
    try:
        os.environ.pop("STUDIO_MCP_PROFILE", None)
        tools = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})["result"]["tools"]
        assert "character_studio" in {t["name"] for t in tools}

        def _call(args: dict) -> dict:
            return mcp_server.handle_request(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "character_studio", "arguments": args}}
            )["result"]

        r_list = _call({"action": "list", "libraryRoot": str(lib_dir)})
        assert json.loads(r_list["content"][0]["text"])["data"]["count"] == 1

        r_prev = _call({"action": "preview", "characterId": "host_a", "libraryRoot": str(lib_dir)})
        assert len(r_prev["content"]) == 2 and r_prev["content"][1]["type"] == "image"

        r_err = _call({"action": "get", "characterId": "missing_char", "libraryRoot": str(lib_dir)})
        assert json.loads(r_err["content"][0]["text"])["ok"] is False
    finally:
        if old_prof is None:
            os.environ.pop("STUDIO_MCP_PROFILE", None)
        else:
            os.environ["STUDIO_MCP_PROFILE"] = old_prof
