"""TDD tests for F2: BT.709 seam QA for all V1 cuts, auto seam_metrics.json on render, and compact MCP tool."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from cutstudio.inspect import get_ffmpeg_bin
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import render_timeline
from cutstudio.schema import Timeline, VideoSegment


def _make_color_clip(path: Path, color: str, *, width: int = 180, height: int = 320, fps: int = 24, dur: float = 0.6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={dur}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path


def _concat_clips(clips: list[Path], out_mp4: Path) -> Path:
    lst = out_mp4.with_suffix(".concat.txt")
    lst.write_text("\n".join(f"file '{c}'" for c in clips) + "\n", encoding="utf-8")
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_mp4),
        ],
        check=True,
    )
    return out_mp4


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


def test_bt709_luma_detects_blue_to_green_jump_where_rgb_mean_fails(tmp_path: Path) -> None:
    from cutstudio.seam_qa import compute_transition_seam_metrics

    blue = _make_color_clip(tmp_path / "blue.mp4", "0x0000FF")
    green = _make_color_clip(tmp_path / "green.mp4", "0x00FF00")
    joined = _concat_clips([blue, green], tmp_path / "blue_green.mp4")

    metrics = compute_transition_seam_metrics(
        joined, 0.6, 24.0, 1.2, 180, 320, window_half_sec=0.4, intentional_cut=False,
    )
    assert metrics["abs_max_dluma"] > 140.0, f"Expected BT.709 jump > 140, got {metrics['abs_max_dluma']}"
    assert metrics["net_dl"] > 140.0
    assert metrics["luma_gate"] == "FAIL"


def test_strict_gates_for_non_intentional_transitions(tmp_path: Path) -> None:
    from cutstudio.seam_qa import compute_transition_seam_metrics

    dark = _make_color_clip(tmp_path / "dark.mp4", "0x323232")
    bright = _make_color_clip(tmp_path / "bright.mp4", "0x969696")
    jump = _concat_clips([dark, bright], tmp_path / "jump.mp4")
    flat = _make_color_clip(tmp_path / "flat.mp4", "0x646464", dur=1.2)

    m_jump = compute_transition_seam_metrics(jump, 0.6, 24.0, 1.2, 180, 320, window_half_sec=0.4, intentional_cut=False)
    assert m_jump["luma_gate"] == "FAIL"
    assert m_jump["step_bounce_gate"] == "FAIL"
    assert m_jump["intentional_cut"] is False

    m_flat = compute_transition_seam_metrics(flat, 0.6, 24.0, 1.2, 180, 320, window_half_sec=0.4, intentional_cut=False)
    assert m_flat["luma_gate"] == "PASS"
    assert m_flat["step_bounce_gate"] == "PASS"


def test_v1_render_writes_seam_metrics_and_mcp_reports_intentional_cuts_without_fail(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "seamdemo"
    _make_color_clip(proj_dir / "raw" / "dark.mov", "0x323232", width=320, height=180, fps=24, dur=1.0)
    _make_color_clip(proj_dir / "raw" / "bright.mov", "0x969696", width=320, height=180, fps=24, dur=1.0)

    setup = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "SeamDemo", "projectId": "seamdemo", "fps": 24, "aspect": "16:9"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "seamdemo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
    ]
    resps = _rpc(setup, tmp_path, profile="full")
    for r in resps[1:]:
        assert not r["result"].get("isError"), f"Setup failed: {r}"

    store = ProjectStore(tmp_path)
    idx = store.load_index("seamdemo")
    tl = Timeline(
        name="seam_v1",
        version="v01",
        fps=24.0,
        aspect_ratio="16:9",
        width=320,
        height=180,
        v1_segments=[
            VideoSegment(id="seg_dark", clip_id="dark", in_sec=0.0, out_sec=0.8, transition_in="cut"),
            VideoSegment(id="seg_bright", clip_id="bright", in_sec=0.0, out_sec=0.8, transition_in="cut"),
        ],
    )
    store.save_timeline("seamdemo", "main", tl, snapshot=False)
    out_mp4 = proj_dir / "exports" / "main.mp4"
    res = render_timeline(
        tl, idx, proj_dir, out_mp4,
        render_profile="proxy",
        cache_root=store.project_cache_root("seamdemo"),
    )
    assert res.seam_metrics_json is not None
    seam_path = Path(res.seam_metrics_json)
    assert seam_path.name == "seam_metrics.json"
    assert seam_path.is_file()
    assert seam_path.parent == out_mp4.parent

    # Call audit_timeline_seams via default compact MCP profile
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "audit_timeline_seams",
            "arguments": {"projectId": "seamdemo", "timelineId": "main"},
        }},
    ]
    mcp_resps = _rpc(msgs, tmp_path, profile=None)
    tool_names = {t["name"] for t in mcp_resps[1]["result"]["tools"]}
    assert "audit_timeline_seams" in tool_names

    env = _parse_text(mcp_resps[2])
    assert env["ok"] is True
    data = env["data"]
    assert data["luma_standard"] == "BT.709"
    assert data["mode"] == "v1_cuts"
    assert data["status"] == "pass"
    summary = data["summary"]
    assert summary["transition_count"] == 1
    assert summary["luma_fail_count"] == 0
    assert summary["step_bounce_fail_count"] == 0
    assert summary["intentional_cut_count"] == 1

    tr = data["transitions"][0]
    assert tr["intentional_cut"] is True
    assert tr["luma_gate"] == "INFO"
    assert tr["step_bounce_gate"] == "INFO"
    assert tr["abs_max_dluma"] > 50.0


def test_audit_timeline_seams_error_envelopes(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "errdemo"
    proj_dir.mkdir(parents=True)
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "audit_timeline_seams",
            "arguments": {"projectId": "missing_proj", "timelineId": "main"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "audit_timeline_seams",
            "arguments": {"projectId": "errdemo", "timelineId": "missing_tl"},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "audit_timeline_seams",
            "arguments": {"projectId": "errdemo", "mp4Path": "../../escape.mp4"},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "audit_timeline_seams",
            "arguments": {"projectId": "errdemo", "outDir": "../../escape_dir"},
        }},
    ]
    resps = _rpc(msgs, tmp_path, profile=None)
    assert _parse_text(resps[1])["error"]["code"] == "TARGET_NOT_FOUND"
    assert _parse_text(resps[2])["error"]["code"] == "TARGET_NOT_FOUND"
    assert _parse_text(resps[3])["error"]["code"] == "PATH_OUTSIDE_ROOT"
    assert _parse_text(resps[4])["error"]["code"] == "PATH_OUTSIDE_ROOT"
