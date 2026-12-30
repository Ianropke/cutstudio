"""Tests for CutStudio MCP JSON-RPC 2.0 server & alle agent-first MCP tools."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

from tests.conftest import make_synthetic_video


def _rpc(stdin_msgs: list[dict], workspace: Path) -> list[dict]:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["CUTSTUDIO_ROOT"] = str(repo_root)
    env["CUTSTUDIO_WORKSPACE"] = str(workspace)
    env["STUDIO_MCP_PROFILE"] = "full"
    payload = "\n".join(json.dumps(m) for m in stdin_msgs) + "\n"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "mcp_server.py")],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    assert proc.returncode == 0, f"MCP stderr: {proc.stderr}"
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def test_mcp_stdio_handshake_search_edit_inspect_qa_render_and_export(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "demo"
    make_synthetic_video(proj_dir / "raw" / "rosenborg_walk.mov", 320, 180, 25, 2.2, 440)
    make_synthetic_video(proj_dir / "raw" / "cafe_smile.mov", 320, 180, 25, 2.2, 550)

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "demo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "search_clips",
            "arguments": {"projectId": "demo", "query": "rosenborg"},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01", "aspect": "16:9"},
        }},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01", "segment": {
                "id": "s1", "clip_id": "rosenborg_walk", "scene": "Rosenborg", "in_sec": 0.0, "out_sec": 1.6,
            }},
        }},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01", "segment": {
                "id": "s2", "clip_id": "cafe_smile", "scene": "Café", "in_sec": 0.2, "out_sec": 1.6,
            }},
        }},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
            "name": "inspect_cut_strip",
            "arguments": {"projectId": "demo", "clipId": "rosenborg_walk", "centerSec": 0.8},
        }},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
            "name": "compare_cut_transition",
            "arguments": {"projectId": "demo", "clipA": "rosenborg_walk", "timeA": 1.56, "clipB": "cafe_smile", "timeB": 0.20},
        }},
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {
            "name": "render_timeline_storyboard",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01"},
        }},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {
            "name": "validate_timeline_qa",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01"},
        }},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {
            "name": "render_timeline",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01", "useCache": True},
        }},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {
            "name": "export_interchange",
            "arguments": {"projectId": "demo", "timelineId": "cut_v01", "format": "both"},
        }},
    ]

    resps = {r["id"]: r for r in _rpc(msgs, tmp_path)}
    assert resps[1]["result"]["serverInfo"]["name"] == "cutstudio"
    from cutstudio import __version__
    assert resps[1]["result"]["serverInfo"]["version"] == __version__
    assert len(resps[2]["result"]["tools"]) == 49

    ingest_res = json.loads(resps[3]["result"]["content"][0]["text"])
    assert ingest_res["total_clips"] == 2

    search_res = json.loads(resps[4]["result"]["content"][0]["text"])
    assert search_res["count"] == 1
    assert search_res["clips"][0]["clip_id"] == "rosenborg_walk"

    # Inline PNG check på alle 3 visuelle inspektionstools
    for rid in (8, 9, 10):
        content = resps[rid]["result"]["content"]
        assert content[1]["type"] == "image"
        assert content[1]["mimeType"] == "image/png"
        png_bytes = base64.b64decode(content[1]["data"])
        assert png_bytes.startswith(b"\x89PNG")

    qa_res = json.loads(resps[11]["result"]["content"][0]["text"])
    assert qa_res["ok"] is True

    render_res = json.loads(resps[12]["result"]["content"][0]["text"])
    assert Path(render_res["out_mp4"]).exists()

    exp_res = json.loads(resps[13]["result"]["content"][0]["text"])
    assert Path(exp_res["exports"]["fcpxml"]).exists()
    assert Path(exp_res["exports"]["otio"]).exists()
