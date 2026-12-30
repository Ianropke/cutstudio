"""Red-green tests for Point 4: configure_speech_chain MCP tool & project-root relative path resolution."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

import mcp_server
from cutstudio.project_store import ProjectStore
from cutstudio.schema import Timeline


def _call(name: str, args: dict) -> dict:
    res = mcp_server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": args},
    })["result"]
    return json.loads(res["content"][0]["text"])


def test_configure_speech_chain_in_production_profile_and_persists(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    old_ws = os.environ.get("CUTSTUDIO_WORKSPACE")
    old_prof = os.environ.get("STUDIO_MCP_PROFILE")
    old_lib = os.environ.get("STUDIO_LIBRARY_DIR")
    os.environ["CUTSTUDIO_WORKSPACE"] = str(ws)
    os.environ["STUDIO_MCP_PROFILE"] = "production"
    os.environ["STUDIO_LIBRARY_DIR"] = str(tmp_path / "lib")
    try:
        tools = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        names = [t["name"] for t in tools]
        assert "configure_speech_chain" in names, f"configure_speech_chain missing from production profile: {names}"

        store = ProjectStore(ws)
        proj = store.create_project("Speech Test", project_id="speech_test")
        store.save_timeline(proj.id, "tl1", Timeline(name="tl1", fps=25.0, aspect_ratio="16:9", width=1280, height=720))
        mcp_server._STORE = None

        env = _call("configure_speech_chain", {
            "projectId": "speech_test",
            "timelineId": "tl1",
            "enabled": True,
            "targetLufs": -16.0,
            "autoDuckMusicDb": -12.0,
            "roomToneGainDb": -32.0,
        })
        assert env["ok"] is True, env
        tl = store.load_timeline("speech_test", "tl1")
        assert tl.speech_chain_enabled is True
        assert tl.target_lufs == -16.0
        assert tl.auto_duck_music_db == -12.0
        assert tl.room_tone_gain_db == -32.0
    finally:
        mcp_server._STORE = None
        for k, v in (("CUTSTUDIO_WORKSPACE", old_ws), ("STUDIO_MCP_PROFILE", old_prof), ("STUDIO_LIBRARY_DIR", old_lib)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_new_tools_resolve_relative_paths_from_project_root(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    old_ws = os.environ.get("CUTSTUDIO_WORKSPACE")
    old_lib = os.environ.get("STUDIO_LIBRARY_DIR")
    os.environ["CUTSTUDIO_WORKSPACE"] = str(ws)
    os.environ["STUDIO_LIBRARY_DIR"] = str(tmp_path / "lib")
    try:
        store = ProjectStore(ws)
        proj = store.create_project("RelPath Test", project_id="rel_test")
        proot = store.resolve_project_root(proj.id)
        (proot / "exports").mkdir(parents=True, exist_ok=True)
        frame_p = proot / "exports" / "plate.png"
        Image.new("RGB", (240, 320), (30, 40, 50)).save(frame_p)
        mcp_server._STORE = None

        # Relative platePath & outPng must resolve against project_root, NOT workspace_root!
        env = _call("style_pack", {
            "action": "preview_sheet",
            "projectId": "rel_test",
            "packId": "wedding_editorial",
            "title": "Test",
            "platePath": "exports/plate.png",
            "outPng": "exports/sheet.png",
            "preferChrome": False,
        })
        assert env["ok"] is True, env
        assert (proot / "exports" / "sheet.png").is_file()
        assert not (ws / "exports" / "sheet.png").exists()

        # Relative previewFrames in design_critic must also resolve against project_root!
        env_dc = _call("design_critic", {
            "action": "critique",
            "projectId": "rel_test",
            "targetSpec": {"width": 1080, "overlays": [{"id": "o1", "text": "Hi", "font_size": 52, "color": "#FFFFFF"}]},
            "previewFrames": ["exports/plate.png"],
        })
        assert env_dc["ok"] is True, env_dc
        assert len(env_dc["data"]["report"]["frame_metrics"]) == 1
        assert Path(env_dc["data"]["report"]["frame_metrics"][0]["path"]).resolve() == frame_p.resolve()

        # Relative write inside project's raw/ must still be blocked!
        env_ro = _call("style_pack", {
            "action": "preview_sheet",
            "projectId": "rel_test",
            "packId": "wedding_editorial",
            "outPng": "raw/forbidden.png",
            "preferChrome": False,
        })
        assert env_ro["ok"] is False and env_ro["error"]["code"] == "READ_ONLY_TARGET", env_ro
    finally:
        mcp_server._STORE = None
        for k, v in (("CUTSTUDIO_WORKSPACE", old_ws), ("STUDIO_LIBRARY_DIR", old_lib)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
