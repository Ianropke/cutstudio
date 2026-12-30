"""Red-green tests for Point 2: CutStudio design_critic rejects empty/unknown input & audits real timeline + frames."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import mcp_server
from cutstudio.design_critic import mcp_design_critic, run_design_critique
from cutstudio.mcp_envelope import StudioToolError
from cutstudio.project_store import ProjectStore
from cutstudio.schema import Timeline, TitleCard, VideoSegment


def test_empty_and_unknown_input_fail_instead_of_100() -> None:
    for bad in ({}, {"foo": "bar"}, {"overlays": [], "segments": []}):
        with pytest.raises(StudioToolError) as ei:
            run_design_critique(bad)
        assert ei.value.code == "INVALID_ARGUMENTS"

    env, _ = mcp_design_critic({"action": "critique", "targetSpec": {}})
    assert env["ok"] is False and env["error"]["code"] == "INVALID_ARGUMENTS"


def test_real_cutstudio_timeline_rendered_frame_and_vision_face_collision(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    old_ws = os.environ.get("CUTSTUDIO_WORKSPACE")
    old_lib = os.environ.get("STUDIO_LIBRARY_DIR")
    os.environ["CUTSTUDIO_WORKSPACE"] = str(ws)
    os.environ["STUDIO_LIBRARY_DIR"] = str(tmp_path / "lib")
    try:
        store = ProjectStore(ws)
        proj = store.create_project("Critic Test", project_id="critic_test")
        proot = store.resolve_project_root(proj.id)

        # Bright rendered frame -> white text fails contrast (< 4.5:1)
        frame_p = proot / "exports" / "preview_frame.png"
        frame_p.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (360, 640), (242, 242, 242))
        ImageDraw.Draw(im).rectangle([0, 0, 360, 640], fill=(242, 242, 242))
        im.save(frame_p)

        tl = Timeline(
            name="tl_critic",
            fps=24.0,
            aspect_ratio="9:16",
            width=1080,
            height=1920,
            v1_segments=[VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=10.0)],
            v2_titles=[
                TitleCard(
                    id="t1",
                    title="Dette er en meget lang titeltekst til mobil",
                    start_sec=0.0,
                    duration_sec=0.6,
                    title_size=22,
                    text_color="#FFFFFF",
                    position="center",
                )
            ],
        )
        store.save_timeline("critic_test", "tl_critic", tl)
        mcp_server._STORE = None

        resp = mcp_server.handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {
                "name": "design_critic",
                "arguments": {
                    "action": "critique",
                    "projectId": "critic_test",
                    "timelineId": "tl_critic",
                    "previewFrames": [str(frame_p)],
                    "mobileWidth": 360,
                },
            },
        })
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert payload["ok"] is True
        rep = payload["data"]["report"]
        assert rep["source_format"] == "cutstudio_timeline"
        dims = {i["dimension"] for i in rep["issues"]}
        assert "legibility_360px" in dims
        assert "reading_time" in dims
        assert "pacing" in dims
        assert any(i.get("measured_from_frame") is True for i in rep["issues"])
        assert len(rep["rfc6902_patches"]) >= 3
    finally:
        mcp_server._STORE = None
        if old_ws is None:
            os.environ.pop("CUTSTUDIO_WORKSPACE", None)
        else:
            os.environ["CUTSTUDIO_WORKSPACE"] = old_ws
        if old_lib is None:
            os.environ.pop("STUDIO_LIBRARY_DIR", None)
        else:
            os.environ["STUDIO_LIBRARY_DIR"] = old_lib


@pytest.mark.macos_only
def test_design_critic_detects_text_over_real_vision_face(tmp_path: Path) -> None:
    src = Path("/Users/ianropke/Downloads/50 år/IMG_1813.MOV")
    if not src.is_file():
        pytest.skip("Real iPhone clip IMG_1813.MOV not present")
    frame_p = tmp_path / "real_face.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "12.0", "-i", str(src), "-frames:v", "1", str(frame_p)],
        check=True,
    )
    from cutstudio.vision_faces import detect_faces_in_images

    vres = detect_faces_in_images([frame_p])
    faces = vres["results"][0]["faces"]
    assert faces, "Expected Vision faces in IMG_1813.MOV frame"
    fbox = faces[0]["box"]
    rep = run_design_critique(
        {
            "width": 1080,
            "overlays": [{"id": "over_face", "text": "Over ansigt", "start_sec": 0.0, "end_sec": 3.0, "font_size": 52, "color": "#FFFFFF", "box": fbox}],
        },
        preview_frames=[frame_p],
    )
    assert rep["face_box_count"] >= 1
    assert any(i["dimension"] == "face_collisions" for i in rep["issues"]), rep["issues"]
