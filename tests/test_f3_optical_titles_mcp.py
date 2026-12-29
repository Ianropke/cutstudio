"""TDD tests for F3: Headless `optical_title` MCP tool in compact profile with standard ok/error envelope."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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


def _seed_project(tmp_path: Path, project_id: str = "optdemo", *, width: int = 640, height: int = 360) -> None:
    proj_dir = tmp_path / "projects" / project_id
    make_synthetic_video(proj_dir / "raw" / "clip_a.mov", width, height, 24, 2.0, 220)
    setup_msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "OptDemo", "projectId": project_id, "fps": 24, "aspect": "16:9"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": project_id, "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": project_id, "timelineId": "main", "name": "Main", "aspect": "16:9", "fps": 24},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {
                "projectId": project_id,
                "timelineId": "main",
                "segment": {"id": "s1", "clip_id": "clip_a", "in_sec": 0.0, "out_sec": 1.6},
            },
        }},
    ]
    resps = _rpc(setup_msgs, tmp_path, profile="full")
    for r in resps[1:]:
        assert not r["result"].get("isError"), f"Setup call failed: {r}"


def test_optical_title_visible_in_compact_and_crud_lifecycle(tmp_path: Path) -> None:
    _seed_project(tmp_path)

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optdemo",
                "timelineId": "main",
                "action": "add",
                "title": {
                    "id": "ot_intro",
                    "text": "KØBENHAVN",
                    "start_sec": 0.2,
                    "duration_sec": 1.2,
                    "preset": "nfb_optical_print",
                    "occlusion_mode": "none",
                },
            },
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "get_timeline",
            "arguments": {"projectId": "optdemo", "timelineId": "main"},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "optdemo", "timelineId": "main", "action": "list"},
        }},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optdemo",
                "timelineId": "main",
                "action": "edit",
                "titleId": "ot_intro",
                "title": {"text": "AARHUS", "y_ratio": 0.35},
            },
        }},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optdemo",
                "timelineId": "main",
                "action": "delete",
                "titleId": "ot_intro",
            },
        }},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "optdemo", "timelineId": "main", "action": "list"},
        }},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
            "name": "timeline_history",
            "arguments": {"projectId": "optdemo", "timelineId": "main", "action": "history"},
        }},
    ]
    resps = _rpc(msgs, tmp_path, profile=None)

    tool_names = {t["name"] for t in resps[1]["result"]["tools"]}
    assert "optical_title" in tool_names

    r_add = _parse_text(resps[2])
    assert r_add["ok"] is True
    assert r_add["data"]["action"] == "add"
    assert r_add["data"]["title"]["id"] == "ot_intro"
    assert r_add["data"]["count"] == 1

    r_tl = _parse_text(resps[3])
    assert len(r_tl["timeline"]["v2_optical_titles"]) == 1
    assert r_tl["timeline"]["v2_optical_titles"][0]["id"] == "ot_intro"

    r_list = _parse_text(resps[4])
    assert r_list["ok"] is True
    assert r_list["data"]["count"] == 1
    assert r_list["data"]["optical_titles"][0]["id"] == "ot_intro"

    r_edit = _parse_text(resps[5])
    assert r_edit["ok"] is True
    assert r_edit["data"]["action"] == "edit"
    assert r_edit["data"]["title"]["text"] == "AARHUS"
    assert r_edit["data"]["title"]["y_ratio"] == 0.35
    assert r_edit["data"]["title"]["start_sec"] == 0.2
    assert r_edit["data"]["title"]["preset"] == "nfb_optical_print"
    assert "text" in r_edit["data"]["changed_keys"]
    assert "y_ratio" in r_edit["data"]["changed_keys"]

    r_del = _parse_text(resps[6])
    assert r_del["ok"] is True
    assert r_del["data"]["action"] == "delete"
    assert r_del["data"]["deleted_id"] == "ot_intro"
    assert r_del["data"]["count"] == 0

    r_list_after = _parse_text(resps[7])
    assert r_list_after["ok"] is True
    assert r_list_after["data"]["count"] == 0

    r_hist = _parse_text(resps[8])
    assert r_hist["ok"] is True
    sources = {e["source"] for e in r_hist["data"]["entries"]}
    assert {"optical_title_add", "optical_title_edit", "optical_title_delete"} <= sources


def test_optical_title_preview_frame_png_file_and_pixels(tmp_path: Path) -> None:
    _seed_project(tmp_path, project_id="optprev", width=640, height=360)

    # First render baseline without any optical title at t=0.6s
    msgs_base = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optprev",
                "timelineId": "main",
                "action": "preview",
                "timeSec": 0.6,
                "width": 480,
                "outPath": "renders/previews/base.png",
            },
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optprev",
                "timelineId": "main",
                "action": "add",
                "title": {
                    "id": "ot_vis",
                    "text": "OPTICAL TEST",
                    "start_sec": 0.0,
                    "duration_sec": 1.2,
                    "preset": "nfb_optical_print",
                    "occlusion_mode": "none",
                    "text_color": "#FFF8E8",
                    "opacity": 0.95,
                    "y_ratio": 0.50,
                },
            },
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optprev",
                "timelineId": "main",
                "action": "preview",
                "titleId": "ot_vis",
                "timeSec": 0.6,
                "width": 480,
                "outPath": "renders/previews/with_title.png",
            },
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "optprev",
                "timelineId": "main",
                "action": "preview",
                "titleId": "ot_vis",
            },
        }},
    ]
    resps = _rpc(msgs_base, tmp_path, profile=None)

    r_base = _parse_text(resps[1])
    assert r_base["ok"] is True
    assert r_base["data"]["titles_composited"] == []
    base_path = Path(r_base["data"]["preview_path"])
    assert base_path.is_file()

    r_add = _parse_text(resps[2])
    assert r_add["ok"] is True

    r_prev = _parse_text(resps[3])
    assert r_prev["ok"] is True
    pdata = r_prev["data"]
    assert pdata["preview_path"].endswith("with_title.png")
    assert pdata["titles_composited"] == ["ot_vis"]
    assert pdata["width"] == 480

    # Inline PNG must also be returned as content[1]
    content = resps[3]["result"]["content"]
    assert len(content) == 2
    assert content[1]["type"] == "image"
    assert content[1]["mimeType"] == "image/png"
    inline_bytes = base64.b64decode(content[1]["data"])
    with Image.open(io.BytesIO(inline_bytes)) as inline_im:
        assert inline_im.size == (pdata["width"], pdata["height"])

    with_title_path = Path(pdata["preview_path"])
    assert with_title_path.is_file()
    with Image.open(base_path) as im_b, Image.open(with_title_path) as im_t:
        assert im_t.mode == "RGB"
        assert im_t.size == (pdata["width"], pdata["height"])
        arr_b = np.asarray(im_b.convert("RGB"), dtype=np.float32)
        arr_t = np.asarray(im_t.convert("RGB"), dtype=np.float32)
        mean_abs_diff = float(np.abs(arr_t - arr_b).mean())
        assert mean_abs_diff > 0.5, f"Expected optical title to alter frame pixels, got diff={mean_abs_diff}"

    # Default outPath & omitted timeSec (midpoint of ot_vis -> 0.6s)
    r_def = _parse_text(resps[4])
    assert r_def["ok"] is True
    ddata = r_def["data"]
    assert ddata["time_sec"] == 0.6
    assert "renders/previews/" in ddata["preview_path"].replace("\\", "/")
    assert Path(ddata["preview_path"]).is_file()
    assert ddata["titles_composited"] == ["ot_vis"]


def test_optical_title_error_envelopes(tmp_path: Path) -> None:
    _seed_project(tmp_path, project_id="opterr")

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        # Path traversal
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "opterr",
                "timelineId": "main",
                "action": "preview",
                "outPath": "../../escape.png",
            },
        }},
        # Invalid action
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "opterr", "timelineId": "main", "action": "bogus"},
        }},
        # Seed one valid title for duplicate check
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "opterr",
                "timelineId": "main",
                "action": "add",
                "title": {"id": "dup_1", "text": "ONE", "start_sec": 0.0, "duration_sec": 1.0},
            },
        }},
        # Duplicate id
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "opterr",
                "timelineId": "main",
                "action": "add",
                "title": {"id": "dup_1", "text": "TWO", "start_sec": 0.0, "duration_sec": 1.0},
            },
        }},
        # Invalid spec (duration_sec < 0)
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "opterr",
                "timelineId": "main",
                "action": "add",
                "title": {"id": "bad_1", "text": "BAD", "start_sec": 0.0, "duration_sec": -1.0},
            },
        }},
        # Unknown titleId on edit, delete, preview
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {
                "projectId": "opterr",
                "timelineId": "main",
                "action": "edit",
                "titleId": "missing_id",
                "title": {"text": "X"},
            },
        }},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "opterr", "timelineId": "main", "action": "delete", "titleId": "missing_id"},
        }},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "opterr", "timelineId": "main", "action": "preview", "titleId": "missing_id"},
        }},
        # Unknown timelineId and projectId
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "opterr", "timelineId": "nope", "action": "list"},
        }},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {
            "name": "optical_title",
            "arguments": {"projectId": "no_such_proj", "timelineId": "main", "action": "list"},
        }},
    ]
    resps = _rpc(msgs, tmp_path, profile=None)

    def _err_code(resp: dict[str, Any]) -> str:
        env = _parse_text(resp)
        assert env["ok"] is False, f"Expected ok=False, got: {env}"
        return env["error"]["code"]

    assert _err_code(resps[1]) == "PATH_OUTSIDE_ROOT"
    assert _err_code(resps[2]) == "INVALID_ARGUMENTS"
    assert _parse_text(resps[3])["ok"] is True
    assert _err_code(resps[4]) == "INVALID_ARGUMENTS"
    assert _err_code(resps[5]) == "INVALID_ARGUMENTS"
    assert _err_code(resps[6]) == "TARGET_NOT_FOUND"
    assert _err_code(resps[7]) == "TARGET_NOT_FOUND"
    assert _err_code(resps[8]) == "TARGET_NOT_FOUND"
    assert _err_code(resps[9]) == "TARGET_NOT_FOUND"
    assert _err_code(resps[10]) == "TARGET_NOT_FOUND"
