"""Tests for Universal MotionAnchor & Live-Action Occlusion (motion_anchor/1.0) in CutStudio."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import mcp_server
from cutstudio.media_bin import get_ffmpeg_bin
from cutstudio.motion_anchor import build_motion_anchor, composite_anchored_layer
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment
from cutstudio.studio_fabric import (
    MOTION_ANCHOR_SCHEMA_VERSION,
    MotionAnchorStore,
    interpolate_motion_anchor_pose,
    resolve_library_uri,
    validate_motion_anchor,
)


def _make_moving_square_video(dst: Path, width: int = 320, height: int = 180, fps: int = 12, frames: int = 14) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cut_ma_src_") as td:
        for i in range(frames):
            im = Image.new("RGB", (width, height), (36, 48, 62))
            dr = ImageDraw.Draw(im)
            cx = 70 + i * 10
            cy = height // 2
            dr.rectangle([cx - 24, cy - 24, cx + 24, cy + 24], fill=(235, 195, 65), outline=(20, 20, 20), width=4)
            dr.line([cx - 16, cy - 16, cx + 16, cy + 16], fill=(180, 45, 35), width=4)
            dr.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(250, 250, 250))
            im.save(Path(td) / f"f_{i:04d}.png")
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", str(fps), "-i", str(Path(td) / "f_%04d.png"),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
                str(dst),
            ],
            check=True,
        )
    return dst


def test_motion_anchor_contract_and_cross_repo_parity(tmp_path: Path) -> None:
    lib_dir = tmp_path / "lib"
    store = MotionAnchorStore(lib_dir)
    doc = validate_motion_anchor({
        "id": "Cut Anchor 01",
        "source": {"videoPath": "/tmp/a.mp4", "width": 1080, "height": 1920, "fps": 30, "durationSec": 2.0},
        "tracking": {
            "mode": "planar",
            "fps": 12,
            "keyframes": [
                {"tSec": 0.0, "x": 0.2, "y": 0.5, "scale": 1.0, "rotationDeg": 0.0, "confidence": 0.9},
                {"tSec": 1.0, "x": 0.6, "y": 0.5, "scale": 1.2, "rotationDeg": 10.0, "confidence": 0.8},
            ],
        },
        "occlusion": {"mode": "person_matte"},
    })
    assert doc["schemaVersion"] == MOTION_ANCHOR_SCHEMA_VERSION
    store.save(doc)
    assert resolve_library_uri("studio://motion_anchor/cut_anchor_01", library_root=lib_dir) is not None
    mid = interpolate_motion_anchor_pose(doc, 0.5)
    assert abs(mid["x"] - 0.4) < 1e-4 and abs(mid["scale"] - 1.1) < 1e-4

    # Byte parity with CelStudio when sibling checkout exists
    own = Path(__file__).resolve().parent.parent / "cutstudio" / "studio_fabric.py"
    sibling = Path.home() / "dev" / "celstudio" / "engine" / "studio_fabric.py"
    if sibling.is_file():
        assert own.read_bytes() == sibling.read_bytes(), "studio_fabric.py drifted between cutstudio and celstudio!"


def test_build_composite_and_render_timeline_with_motion_anchor(tmp_path: Path) -> None:
    lib_dir = tmp_path / "lib"
    vp = _make_moving_square_video(tmp_path / "plate.mp4")

    data, sheet = build_motion_anchor(
        vp,
        "render_ma",
        mode="point",
        x_norm=70 / 320.0,
        y_norm=0.5,
        occlusion_mode="person_and_depth",
        track_fps=12,
        max_frames=14,
        stride_frames=4,
        library_root=lib_dir,
    )
    kfs = data["anchor"]["tracking"]["keyframes"]
    assert kfs[-1]["x"] > kfs[0]["x"] + 0.15
    assert sheet.size[0] >= 1080 and len(data["anchor"]["occlusion"]["depthMap"]) >= 2

    # Pixel occlusion proof
    plate = Image.new("RGB", (200, 120), (20, 40, 180))
    overlay = Image.new("RGBA", (120, 60), (255, 0, 0, 255))
    m_dir = tmp_path / "custom_matte"
    m_dir.mkdir(parents=True, exist_ok=True)
    m_arr = np.zeros((120, 200), dtype=np.uint8)
    m_arr[:, 100:] = 255
    Image.fromarray(m_arr, mode="L").save(m_dir / "matte_0000.png")

    occ_anc = validate_motion_anchor({
        "id": "occ_px",
        "source": {"videoPath": str(vp), "width": 200, "height": 120, "fps": 12, "durationSec": 1.0},
        "tracking": {"mode": "point", "fps": 12, "keyframes": [{"tSec": 0.0, "x": 0.5, "y": 0.5, "scale": 1.0, "rotationDeg": 0.0, "confidence": 1.0}]},
        "occlusion": {"mode": "person_matte", "featherPx": 0.0, "frameMap": {"0": str(m_dir / "matte_0000.png")}},
        "lightWrap": {"enabled": True, "strength": 0.15, "sigmaPx": 6.0, "matchLighting": False},
    })
    comp, metrics = composite_anchored_layer(plate, overlay, occ_anc, 0.0)
    arr = np.asarray(comp, dtype=np.float32)
    assert arr[60, 75, 0] > 200 and arr[60, 75, 2] < 40
    assert arr[60, 125, 2] > 150 and arr[60, 125, 0] < 40
    assert metrics["lightWrapApplied"] is True

    # End-to-end render_timeline with overlay_layer bound via studio://motion_anchor/<id>
    badge_p = tmp_path / "badge.png"
    Image.new("RGBA", (80, 40), (255, 60, 60, 255)).save(badge_p)
    idx = ClipsIndex(
        generated_at="2026-12-29T00:00:00Z",
        clips=[ClipEntry(
            clip_id="p1", media_type="video", source_path=str(vp), duration_sec=1.1,
            width=320, height=180, display_width=320, display_height=180,
            orientation="horizontal", fps=12.0, avg_fps=12.0,
        )],
    )
    tl = Timeline(
        name="ma_render",
        fps=24.0,
        aspect_ratio="16:9",
        width=640,
        height=360,
        v1_segments=[VideoSegment(
            id="s1",
            clip_id="p1",
            in_sec=0.0,
            out_sec=0.8,
            layout_mode="fill",
            overlay_layers=[{
                "path": str(badge_p),
                "t_start": 0.0,
                "t_end": 0.8,
                "motion_anchor": "studio://motion_anchor/render_ma",
                "libraryRoot": str(lib_dir),
            }],
        )],
    )
    out_mp4 = tmp_path / "out_ma.mp4"
    render_timeline(tl, idx, tmp_path, out_mp4, use_cache=False, workers=1, strip_audio=True, render_profile="proxy")
    assert probe_media_streams(out_mp4)["video_streams"] == 1


def test_mcp_motion_anchor_default_profile(tmp_path: Path, monkeypatch) -> None:
    lib_dir = tmp_path / "lib"
    vp = _make_moving_square_video(tmp_path / "clip_mcp.mp4")
    monkeypatch.delenv("STUDIO_MCP_PROFILE", raising=False)
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib_dir))
    listed = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})["result"]["tools"]
    assert "motion_anchor" in {t["name"] for t in listed}

    res_create = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {
            "name": "motion_anchor",
            "arguments": {
                "action": "create",
                "anchorId": "cut_mcp_ma",
                "videoPath": str(vp),
                "xNorm": 70 / 320.0,
                "yNorm": 0.5,
                "occlusionMode": "person_matte",
                "maxFrames": 10,
                "strideFrames": 4,
                "libraryRoot": str(lib_dir),
            },
        },
    })["result"]
    assert any(c.get("type") == "image" for c in res_create["content"])
    env = json.loads(res_create["content"][0]["text"])
    assert env["ok"] is True and env["data"]["anchor"]["uri"] == "studio://motion_anchor/cut_mcp_ma"

    res_del = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "motion_anchor", "arguments": {"action": "delete", "anchorId": "cut_mcp_ma", "libraryRoot": str(lib_dir)}},
    })["result"]
    assert json.loads(res_del["content"][0]["text"])["data"]["deleted"] is True
