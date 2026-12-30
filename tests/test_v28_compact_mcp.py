"""CutStudio v2.8.0 tests (Milestone 4): STUDIO_MCP_PROFILE=compact|full & compact tool dispatch."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

from tests.conftest import make_synthetic_video
from cutstudio.renderer import probe_media_streams


def _make_wav(path: Path, freq_hz: float = 220.0, dur_sec: float = 2.5, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * dur_sec)
    tt = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.4 * np.sin(2.0 * math.pi * freq_hz * tt)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _rpc(stdin_msgs: list[dict[str, Any]], workspace: Path, *, profile: str | None) -> list[dict[str, Any]]:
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


def test_cutstudio_compact_vs_full_profile_and_schema_size(tmp_path: Path) -> None:
    expected_compact = {
        "assemble_timeline",
        "validate_timeline_qa",
        "export_delivery",
        "timeline_history",
        "audit_timeline_seams",
        "motion_anchor",
        "character_studio",
        "motion_pack",
        "story_memory",
        "flow_bridge",
        "design_critic",
        "style_pack",
        "configure_speech_chain",
        "media_sync_color",
        "optical_title",
    }
    expected_production = expected_compact | {"create_project", "ingest_media"}
    base_msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]

    # 1) Unset STUDIO_MCP_PROFILE -> defaults to production (17 tools: compact 15 + create_project + ingest_media)
    r_unset = _rpc(base_msgs, tmp_path, profile=None)
    assert r_unset[0]["result"]["serverInfo"]["version"] == "2.8.0"
    tools_prod = r_unset[1]["result"]["tools"]
    assert {t["name"] for t in tools_prod} == expected_production
    assert len(tools_prod) == 17
    assert 12 <= len(tools_prod) <= 18

    # Explicit compact profile stays at 15 tools
    r_compact = _rpc(base_msgs, tmp_path, profile="compact")
    tools_compact = r_compact[1]["result"]["tools"]
    assert {t["name"] for t in tools_compact} == expected_compact
    assert len(tools_compact) == 15

    # 2) Unrecognized STUDIO_MCP_PROFILE -> falls back to production
    r_bogus = _rpc(base_msgs, tmp_path, profile="bogus")
    assert {t["name"] for t in r_bogus[1]["result"]["tools"]} == expected_production

    # 3) STUDIO_MCP_PROFILE=full -> >= 39 tools including legacy tools
    r_full = _rpc(base_msgs, tmp_path, profile="full")
    assert r_full[0]["result"]["serverInfo"]["version"] == "2.8.0"
    tools_full = r_full[1]["result"]["tools"]
    full_names = {t["name"] for t in tools_full}
    assert len(tools_full) >= 39, f"Expected >= 39 full tools, got {len(tools_full)}"
    assert {"ingest_media", "create_timeline", "render_timeline", "build_beat_synced_reel"} <= full_names

    compact_bytes = len(json.dumps(tools_compact, ensure_ascii=False).encode("utf-8"))
    full_bytes = len(json.dumps(tools_full, ensure_ascii=False).encode("utf-8"))
    assert compact_bytes < full_bytes * 0.45, f"Compact schema not compact enough: {compact_bytes} vs {full_bytes}"
    print(
        f"[INFO] CutStudio MCP schema: compact={len(tools_compact)} tools ({compact_bytes} bytes, ~{compact_bytes // 4} tok) "
        f"vs full={len(tools_full)} tools ({full_bytes} bytes, ~{full_bytes // 4} tok)"
    )


def test_cutstudio_compact_mcp_functional_calls(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "demo"
    v1 = make_synthetic_video(proj_dir / "raw" / "alps_01.mov", 360, 640, 24, 1.4, 440)
    v2 = make_synthetic_video(proj_dir / "raw" / "alps_02.mov", 360, 640, 24, 1.4, 550)
    music_wav = _make_wav(proj_dir / "audio" / "bed.wav", freq_hz=220.0, dur_sec=2.5)

    travel_dir = {
        "direction_version": "2.0",
        "film_id": "mcp_travel_compact",
        "aspect": "9:16",
        "fps": 24,
        "render_profile": "proxy",
        "pacing_mode": "scene_timed",
        "audio_mix": {
            "music_track": {"path": str(music_wav), "volume_db": -6.0, "fade_in_sec": 0.05, "fade_out_sec": 0.05},
            "keep_clip_ambient": False,
        },
        "acts": [{"id": "a1", "segment_range": [0, 2]}],
        "events": {
            "s01": {
                "act_id": "a1",
                "duration_sec": 1.0,
                "source_type": "video",
                "source_video": str(v1),
                "trim_start_sec": 0.0,
                "trim_end_sec": 1.0,
                "layout": {"type": "full"},
                "web_overlays": [{"template": "builtin://location_card", "props": {"location": "Mittenwald", "region": "DE"}}],
            },
            "s02": {
                "act_id": "a1",
                "duration_sec": 1.0,
                "source_type": "video",
                "source_video": str(v2),
                "trim_start_sec": 0.0,
                "trim_end_sec": 1.0,
                "layout": {"type": "full"},
                "web_overlays": [{"template": "builtin://chapter_card", "props": {"chapter_number": "02", "title": "Pass"}}],
            },
        },
        "event_order": ["s01", "s02"],
    }

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        # Legacy tool dispatch must still succeed while in compact mode (unset STUDIO_MCP_PROFILE)
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "demo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "assemble_timeline",
            "arguments": {
                "projectId": "demo",
                "timelineId": "travel_v1",
                "direction": travel_dir,
                "aspect": "9:16",
                "fps": 24,
                "renderProfile": "proxy",
            },
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "validate_timeline_qa",
            "arguments": {
                "projectId": "demo",
                "timelineId": "travel_v1",
                "safeZoneProfile": "universal_ig_2026",
                "renderProfile": "proxy",
            },
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "export_delivery",
            "arguments": {
                "projectId": "demo",
                "timelineId": "travel_v1",
                "renderProfile": "proxy",
                "dualExport": True,
            },
        }},
    ]
    resps = _rpc(msgs, tmp_path, profile=None)
    for r in resps[1:]:
        assert "error" not in r, f"MCP error: {r}"

    r_asm = json.loads(resps[2]["result"]["content"][0]["text"])
    assert r_asm.get("ok") is True

    r_qa = json.loads(resps[3]["result"]["content"][0]["text"])
    assert r_qa.get("ok") is True, f"validate_timeline_qa failed: {r_qa}"

    r_exp = json.loads(resps[4]["result"]["content"][0]["text"])
    assert r_exp.get("ok") is True, f"export_delivery failed: {r_exp}"
    prev_p = Path(r_exp["previewMp4"])
    sil_p = Path(r_exp["silentMp4"])
    p_info = probe_media_streams(prev_p)
    s_info = probe_media_streams(sil_p)
    assert p_info["width"] == 540 and p_info["height"] == 960 and p_info["r_frame_rate"] == "15/1"
    assert p_info["audio_streams"] == 1
    assert s_info["width"] == 540 and s_info["height"] == 960 and s_info["r_frame_rate"] == "15/1"
    assert s_info["audio_streams"] == 0
