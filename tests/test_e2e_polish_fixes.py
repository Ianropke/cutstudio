"""Regression tests for PR 5 E2E polish fixes (design_critic, music_kinetic slash, mp4 sampling, production MCP)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from cutstudio.design_critic import run_design_critique
from cutstudio.studio_fabric import get_style_pack
from cutstudio.style_packs import build_style_pack_motion_spec


def test_design_critic_skips_dark_frame_for_contrast(tmp_path: Path) -> None:
    black_p = tmp_path / "black.png"
    bright_p = tmp_path / "bright.png"
    Image.new("RGB", (180, 320), (0, 0, 0)).save(black_p)
    Image.new("RGB", (180, 320), (245, 245, 245)).save(bright_p)

    report = run_design_critique(
        {
            "width": 1080,
            "height": 1920,
            "overlays": [{
                "id": "ov1",
                "text": "HELLO WORLD",
                "start_sec": 0.0,
                "end_sec": 3.0,
                "font_size": 56,
                "color": "#FFFFFF",
                "box": [0.1, 0.7, 0.9, 0.9],
            }],
        },
        preview_frames=[black_p, bright_p],
    )
    assert report["frames_sampled"] == 2
    assert any(i["dimension"] == "legibility_360px" and "Kontrastforhold" in i["message"] for i in report["issues"])


def test_music_kinetic_slash_and_subtitle_scrim() -> None:
    pack = get_style_pack("music_kinetic")
    spec = build_style_pack_motion_spec(pack, title="T", subtitle="S")
    by_id = {lay["id"]: lay for lay in spec["layers"]}
    assert by_id["style_shape"]["opacity"] <= 0.6
    assert by_id["style_shape"]["props"]["strokeWidth"] <= 6
    assert by_id["style_subtitle"]["props"].get("bgColor")
    assert by_id["style_subtitle"]["props"].get("yNorm") == 0.68


def test_tool_design_critic_mp4_path_samples_three_frames(tmp_path: Path) -> None:
    mp4 = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=white:s=160x280:d=2.0:r=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
        ],
        check=True,
    )
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "design_critic",
                "arguments": {
                    "action": "critique",
                    "mp4Path": str(mp4),
                    "targetSpec": {
                        "width": 1080,
                        "height": 1920,
                        "overlays": [{
                            "id": "ov1",
                            "text": "WHITE ON WHITE",
                            "start_sec": 0.0,
                            "end_sec": 2.0,
                            "font_size": 56,
                            "color": "#FFFFFF",
                            "box": [0.1, 0.7, 0.9, 0.9],
                        }],
                    },
                },
            },
        },
    ]
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "mcp_server.py")],
        input="\n".join(json.dumps(m) for m in msgs) + "\n",
        text=True,
        capture_output=True,
        env={"PATH": "/opt/homebrew/bin:/usr/bin:/bin", "CUTSTUDIO_WORKSPACE": str(tmp_path)},
        check=True,
    )
    resps = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    payload = json.loads(resps[1]["result"]["content"][0]["text"])
    assert payload["ok"] is True, payload
    report = payload["data"]["report"]
    assert report["frames_sampled"] == 3
    assert any("Kontrastforhold" in i["message"] for i in report["issues"])


def test_tool_design_critic_project_relative_mp4_path(tmp_path: Path, monkeypatch) -> None:
    import mcp_server
    from cutstudio.schema import Timeline
    from cutstudio.project_store import ProjectStore

    store = ProjectStore(tmp_path)
    cfg = store.create_project(name="Critic MP4 Test", project_id="critic_mp4")
    p_root = store.resolve_project_root(cfg.id)
    exports = p_root / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    mp4 = exports / "test.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=180x320:duration=1.5:rate=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
        ],
        check=True,
    )
    tl = Timeline(name="Critic Test", fps=24.0, aspect_ratio="9:16", width=1080, height=1920)
    store.save_timeline(cfg.id, "tl_critic", tl)

    monkeypatch.setattr(mcp_server, "_get_store", lambda: store)
    res = mcp_server.tool_design_critic({
        "action": "critique",
        "projectId": cfg.id,
        "timelineId": "tl_critic",
        "mp4Path": "exports/test.mp4",
    })
    payload = json.loads(res["content"][0]["text"])
    assert payload["ok"] is True, payload
    assert payload["data"]["report"]["frames_sampled"] == 3
