"""TDD tests for F1: Headless `timeline_history` MCP tool in compact profile with standard ok/error envelope."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tests.conftest import make_synthetic_video


def _rpc(stdin_msgs: list[dict[str, Any]], workspace: Path, *, profile: str | None = None) -> list[dict[str, Any]]:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["CUTSTUDIO_ROOT"] = str(repo_root)
    env["CUTSTUDIO_WORKSPACE"] = str(workspace)
    if profile is None:
        env.pop("STUDIO_MCP_PROFILE", None)
    else:
        env["STUDIO_MCP_PROFILE"] = profile
    payload = "\n".join(json.dumps(m) for m in stdin_msgs) + "\n"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "mcp_server.py")],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"MCP stderr: {proc.stderr}"
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def _parse_text(resp: dict[str, Any]) -> dict[str, Any]:
    assert "error" not in resp, f"Unexpected JSON-RPC error: {resp}"
    return json.loads(resp["result"]["content"][0]["text"])


def _seed_project_with_edits(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "histdemo"
    make_synthetic_video(proj_dir / "raw" / "clip_a.mov", 320, 180, 24, 1.5, 330)
    make_synthetic_video(proj_dir / "raw" / "clip_b.mov", 320, 180, 24, 1.5, 440)
    setup_msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "HistDemo", "projectId": "histdemo", "fps": 24, "aspect": "16:9"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "histdemo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "histdemo", "timelineId": "main", "name": "Main", "aspect": "16:9", "fps": 24},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {
                "projectId": "histdemo",
                "timelineId": "main",
                "segment": {"id": "s1", "clip_id": "clip_a", "in_sec": 0.0, "out_sec": 1.0},
            },
        }},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {
                "projectId": "histdemo",
                "timelineId": "main",
                "segment": {"id": "s2", "clip_id": "clip_b", "in_sec": 0.0, "out_sec": 1.0},
            },
        }},
    ]
    resps = _rpc(setup_msgs, tmp_path, profile="full")
    for r in resps[1:]:
        assert not r["result"].get("isError"), f"Setup call failed: {r}"


def test_timeline_history_visible_in_compact_and_full_lifecycle(tmp_path: Path) -> None:
    _seed_project_with_edits(tmp_path)

    # Call in default compact profile (STUDIO_MCP_PROFILE unset)
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "histdemo", "timelineId": "main", "action": "history"},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "histdemo", "timelineId": "main", "action": "undo"},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "get_timeline",
            "arguments": {"projectId": "histdemo", "timelineId": "main"},
        }},
    ]
    resps = _rpc(msgs, tmp_path, profile=None)
    tool_names = {t["name"] for t in resps[1]["result"]["tools"]}
    assert "timeline_history" in tool_names

    hist = _parse_text(resps[2])
    assert hist["ok"] is True
    data = hist["data"]
    assert data["project_id"] == "histdemo"
    assert data["timeline_id"] == "main"
    assert data["count"] >= 2
    entries = data["entries"]
    assert len(entries) >= 2
    # Newest first
    assert entries[0]["history_id"] >= entries[-1]["history_id"]
    for entry in entries:
        assert isinstance(entry["history_id"], str) and entry["history_id"]
        assert "timestamp_utc" in entry
        assert "source" in entry
        assert isinstance(entry["changed_keys"], list)
    # Latest snapshot (before adding s2) should differ from the empty-timeline snapshot
    assert any(entry["changed_keys"] for entry in entries)

    # Undo restores previous state (1 segment: s1) and records pre_rollback snapshot
    undo_env = _parse_text(resps[3])
    assert undo_env["ok"] is True
    ud = undo_env["data"]
    assert ud["action"] == "undo"
    assert ud["restored_from_history_id"] == entries[0]["history_id"]
    assert isinstance(ud["pre_rollback_history_id"], str) and ud["pre_rollback_history_id"]
    assert ud["history_count"] > data["count"]
    assert isinstance(ud["restored_keys_changed"], list) and ud["restored_keys_changed"]

    tl_after_undo = _parse_text(resps[4])
    seg_ids = [s["id"] for s in tl_after_undo["timeline"]["v1_segments"]]
    assert seg_ids == ["s1"]

    # Rollback to explicit snapshotId / historyId alias + visual_diff + error envelopes
    oldest_id = entries[-1]["history_id"]
    msgs2 = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "histdemo", "timelineId": "main", "action": "rollback"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "histdemo", "timelineId": "main", "action": "rollback", "historyId": "does_not_exist"},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "histdemo", "timelineId": "main", "action": "rollback", "historyId": oldest_id},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "get_timeline",
            "arguments": {"projectId": "histdemo", "timelineId": "main"},
        }},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {
                "projectId": "histdemo",
                "timelineId": "main",
                "action": "visual_diff",
                "fromSnapshotId": ud["pre_rollback_history_id"],
                "outPath": "exports/vdiff.png",
            },
        }},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {
                "projectId": "histdemo",
                "timelineId": "main",
                "action": "visual_diff",
                "fromSnapshotId": ud["pre_rollback_history_id"],
                "outPath": "../../escape.png",
            },
        }},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "missing_proj", "timelineId": "main", "action": "history"},
        }},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "histdemo", "timelineId": "missing_tl", "action": "history"},
        }},
    ]
    resps2 = _rpc(msgs2, tmp_path, profile=None)

    err_missing_id = _parse_text(resps2[1])
    assert err_missing_id["ok"] is False
    assert err_missing_id["error"]["code"] == "INVALID_ARGUMENTS"
    assert err_missing_id["error"]["retryable"] is False

    err_unknown_id = _parse_text(resps2[2])
    assert err_unknown_id["ok"] is False
    assert err_unknown_id["error"]["code"] == "HISTORY_ENTRY_NOT_FOUND"

    rb = _parse_text(resps2[3])
    assert rb["ok"] is True
    assert rb["data"]["action"] == "rollback"
    assert rb["data"]["restored_from_history_id"] == oldest_id

    tl_after_rb = _parse_text(resps2[4])
    assert tl_after_rb["timeline"]["v1_segments"] == []

    # visual_diff returns inline PNG + JSON envelope and writes exports/vdiff.png
    vdiff_content = resps2[5]["result"]["content"]
    assert len(vdiff_content) == 2
    assert vdiff_content[0]["type"] == "text"
    assert vdiff_content[1]["type"] == "image" and vdiff_content[1]["mimeType"] == "image/png"
    vdiff_env = json.loads(vdiff_content[0]["text"])
    assert vdiff_env["ok"] is True
    assert "structural_diff" in vdiff_env["data"]
    assert "visual_diff" in vdiff_env["data"]
    assert (tmp_path / "projects" / "histdemo" / "exports" / "vdiff.png").is_file()

    # Path traversal rejected with PATH_OUTSIDE_ROOT
    err_escape = _parse_text(resps2[6])
    assert err_escape["ok"] is False
    assert err_escape["error"]["code"] == "PATH_OUTSIDE_ROOT"
    assert not (tmp_path / "escape.png").exists()

    # Missing project / timeline return TARGET_NOT_FOUND
    err_proj = _parse_text(resps2[7])
    assert err_proj["ok"] is False
    assert err_proj["error"]["code"] == "TARGET_NOT_FOUND"

    err_tl = _parse_text(resps2[8])
    assert err_tl["ok"] is False
    assert err_tl["error"]["code"] == "TARGET_NOT_FOUND"
