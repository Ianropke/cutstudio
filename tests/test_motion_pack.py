"""Tests for MotionPack 2.0 (motion_pack/2.0) in CutStudio including render_timeline integration."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import mcp_server
from cutstudio.motion_pack import MOTION_PACK_PRESETS
from cutstudio.renderer import render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment
from cutstudio.studio_fabric import MOTION_PACK_SCHEMA_VERSION, MotionPackStore
from cutstudio.web_overlay import eval_audio_envelopes


def _make_video(dst: Path, w: int = 360, h: int = 640, fps: int = 24, dur: float = 1.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x1e2836:s={w}x{h}:r={fps}:d={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(dst),
        ],
        check=True,
    )
    return dst


def test_shared_parity_and_render_timeline_motion_pack(tmp_path: Path) -> None:
    # Parity check against sibling CelStudio repo when present
    here = Path(__file__).resolve().parent.parent / "cutstudio"
    sib = Path.home() / "dev" / "celstudio" / "engine"
    for fn in ("studio_fabric.py", "web_overlay.py"):
        if (sib / fn).is_file():
            assert (here / fn).read_bytes() == (sib / fn).read_bytes(), f"{fn} drifted!"

    bm = {"bpm": 120.0, "beats_sec": [0.0, 0.5, 1.0], "kick_hits_sec": [0.0, 0.5], "snare_hits_sec": [0.25]}
    env = eval_audio_envelopes(bm, 0.25)
    assert env["snare"] > 0.7

    lib = tmp_path / "lib"
    store = MotionPackStore(lib)
    store.save(MOTION_PACK_PRESETS["editorial_kinetic_ribbon"])

    src_mp4 = _make_video(tmp_path / "plate.mp4", 360, 640, 24, 1.0)
    idx = ClipsIndex(
        generated_at="2026-12-29T00:00:00Z",
        clips=[ClipEntry(
            clip_id="p1", media_type="video", source_path=str(src_mp4), duration_sec=1.0,
            width=360, height=640, display_width=360, display_height=640,
            orientation="vertical", fps=24.0, avg_fps=24.0,
        )],
    )
    tl = Timeline(
        name="mp2_tl",
        fps=24.0,
        aspect_ratio="9:16",
        width=360,
        height=640,
        v1_segments=[VideoSegment(
            id="s1",
            clip_id="p1",
            in_sec=0.0,
            out_sec=0.8,
            overlay_layers=[{
                "type": "motion_pack",
                "motionPackId": "editorial_kinetic_ribbon",
                "libraryRoot": str(lib),
                "beatMap": bm,
                "t_start": 0.0,
                "t_end": 0.8,
                "full_canvas": True,
                "preferChrome": False,
            }],
        )],
    )
    out_mp4 = tmp_path / "mp2_out.mp4"
    render_timeline(tl, idx, tmp_path, out_mp4, render_profile="proxy", use_cache=False, workers=1, strip_audio=True)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 2000


def test_mcp_motion_pack_cutstudio(tmp_path: Path) -> None:
    lib = str(tmp_path / "lib")
    old_prof = os.environ.get("STUDIO_MCP_PROFILE")
    old_lib = os.environ.get("STUDIO_LIBRARY_DIR")
    try:
        os.environ.pop("STUDIO_MCP_PROFILE", None)
        os.environ["STUDIO_LIBRARY_DIR"] = lib
        tools = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})["result"]["tools"]
        assert "motion_pack" in {t["name"] for t in tools}

        def _call(args: dict) -> dict:
            return mcp_server.handle_request(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "motion_pack", "arguments": args}}
            )["result"]

        r_pre = json.loads(_call({"action": "presets"})["content"][0]["text"])
        assert r_pre["ok"] is True and r_pre["data"]["schemaVersion"] == MOTION_PACK_SCHEMA_VERSION
        r_pv = _call({"action": "preview", "packId": "music_shader_pulse", "width": 320, "height": 568, "libraryRoot": lib})
        assert len(r_pv["content"]) == 2 and r_pv["content"][1]["type"] == "image"
    finally:
        if old_prof is None:
            os.environ.pop("STUDIO_MCP_PROFILE", None)
        else:
            os.environ["STUDIO_MCP_PROFILE"] = old_prof
        if old_lib is None:
            os.environ.pop("STUDIO_LIBRARY_DIR", None)
        else:
            os.environ["STUDIO_LIBRARY_DIR"] = old_lib
