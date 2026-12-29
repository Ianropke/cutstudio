"""Regression tests for CutStudio PR 1B: raw/ & read_only_edits guards, lyrics hook, HTML escaping, byte parity & media_bin."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import mcp_server
from cutstudio import audio_envelopes, flow_bridge, story_memory
from cutstudio.lyrics_bridge import build_lyrics_web_overlay, import_lyrics_to_timeline
from cutstudio.motion_pack import compile_motion_pack_html
from cutstudio.project_store import ProjectStore
from cutstudio.schema import Timeline


def test_mcp_blocks_raw_dir_read_only_edits_and_outside_library_root(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "ws"
    lib = tmp_path / "lib"
    outside = tmp_path / "outside"
    ws.mkdir()
    lib.mkdir()
    outside.mkdir()
    store = ProjectStore(ws)
    store.create_project(name="Demo", project_id="demo")
    proj = store.resolve_project_root("demo")
    raw_dir = proj / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib))
    monkeypatch.setattr(mcp_server, "_get_store", lambda: store)
    monkeypatch.delenv("STUDIO_MCP_PROFILE", raising=False)

    def _call(name: str, args: dict) -> dict:
        res = mcp_server.handle_request({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        })["result"]
        return json.loads(res["content"][0]["text"])

    # raw/ writes must be rejected even without projectId
    for name, args in (
        ("flow_bridge", {"action": "run_all", "outDir": str(raw_dir / "fb")}),
        ("media_sync_color", {"action": "color_match", "outMp4": str(raw_dir / "m.mp4")}),
        ("style_pack", {"action": "preview_sheet", "outPng": str(raw_dir / "p.png")}),
        ("design_critic", {"action": "autofix", "historyDir": str(raw_dir / "dc"), "targetSpec": {}}),
    ):
        env = _call(name, args)
        assert env["ok"] is False and env["error"]["code"] == "READ_ONLY_TARGET", (name, env)

    # Arbitrary libraryRoot outside STUDIO_LIBRARY_DIR / workspace / ROOT must be rejected
    env_lib = _call("motion_anchor", {"action": "delete", "anchorId": "x", "libraryRoot": str(outside)})
    assert env_lib["ok"] is False and env_lib["error"]["code"] == "PATH_OUTSIDE_ROOT", env_lib

    # read_only_edits=True must block story_memory indexing
    ro_dir = tmp_path / "ro_proj"
    (ro_dir / "index").mkdir(parents=True, exist_ok=True)
    store.register_external_project("demo_ro", ro_dir, read_only_edits=True)
    env_ro = _call("story_memory", {"action": "index", "projectId": "demo_ro"})
    assert env_ro["ok"] is False and env_ro["error"]["code"] == "READ_ONLY_TARGET", env_ro


def test_lyrics_bridge_hook_escaping_and_out_dir_required(tmp_path: Path) -> None:
    evil = "</script><script>alert(1)</script>"
    data = {
        "lines": [
            {
                "id": "l1",
                "text": evil,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "words": [{"word": evil, "start_sec": 0.0, "end_sec": 1.0}],
            }
        ]
    }
    html_lyr = build_lyrics_web_overlay(
        data,
        style='x" onmouseover="alert(1)',
        accent_color="red;background:url(x)",
        text_color="#AABBCC",
    )
    assert "window.__STUDIO_RENDER_FRAME__" in html_lyr
    assert "window.__setTime" in html_lyr
    assert "</script><script>alert(1)</script>" not in html_lyr
    assert 'onmouseover="' not in html_lyr
    assert "background:url" not in html_lyr

    tl = Timeline(name="t", fps=24.0, aspect_ratio="9:16", width=1080, height=1920)
    with pytest.raises(ValueError, match="out_dir"):
        import_lyrics_to_timeline(tl, data, out_dir=None)

    mp_html = compile_motion_pack_html({
        "schemaVersion": "motion_pack/2.0",
        "id": "sec",
        "name": evil,
        "layers": [{"id": "t1", "type": "kinetic_type", "props": {"text": evil}}],
    })
    assert "</script><script>alert(1)</script>" not in mp_html


def test_media_bin_used_instead_of_hardcoded_ffmpeg(tmp_path: Path, monkeypatch) -> None:
    called: list[str] = []

    def _fake_ff() -> str:
        called.append("ffmpeg")
        return "/nonexistent/custom_ffmpeg"

    def _fake_fp() -> str:
        called.append("ffprobe")
        return "/nonexistent/custom_ffprobe"

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(audio_envelopes, "get_ffmpeg_bin", _fake_ff)
    monkeypatch.setattr(flow_bridge, "get_ffprobe_bin", _fake_fp)
    monkeypatch.setattr(story_memory, "get_ffmpeg_bin", _fake_ff)

    dummy = tmp_path / "dummy.mp4"
    dummy.write_bytes(b"0")
    with pytest.raises(FileNotFoundError):
        audio_envelopes._decode_mono_pcm(dummy)
    with pytest.raises(Exception):
        flow_bridge._probe_video(dummy)
    story_memory._extract_sample_frame_rgb(dummy, 0.0)

    assert called.count("ffmpeg") >= 2
    assert called.count("ffprobe") >= 1


def test_shared_files_byte_parity_if_celstudio_present() -> None:
    cel = Path(os.path.expanduser("~/dev/celstudio/engine"))
    cut = Path(__file__).resolve().parent.parent / "cutstudio"
    if cel.is_dir():
        for name in ("web_overlay.py", "studio_fabric.py"):
            assert (cel / name).read_bytes() == (cut / name).read_bytes(), f"{name} diverged from CelStudio!"
