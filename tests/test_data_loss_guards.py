"""TDD tests for PR 1 data-loss guards (D1-D5): overwrite-guard + snapshot, cross-process locking, unique tmp names, unique split IDs, atomic MP4/silent export."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from cutstudio.ingest import ingest_directory
from cutstudio.project_store import ProjectStore, atomic_write_text
from cutstudio.renderer import remux_silent_mp4, render_timeline
from cutstudio.schema import Timeline, VideoSegment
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


def test_d1_create_project_overwrite_guard_and_snapshot(tmp_path: Path) -> None:
    msgs_first = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "Alpha", "projectId": "alpha", "description": "Original desc", "fps": 25},
        }},
    ]
    r1 = {r["id"]: r for r in _rpc(msgs_first, tmp_path)}
    assert not r1[1]["result"].get("isError"), f"First create_project failed: {r1[1]}"

    # Duplicate create_project without overwrite=true MUST fail and preserve project.json
    msgs_dup = [
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "Alpha Overwrite", "projectId": "alpha", "description": "Wiped", "fps": 30},
        }},
    ]
    r2 = {r["id"]: r for r in _rpc(msgs_dup, tmp_path)}
    assert r2[2]["result"].get("isError") is True, f"Expected overwrite error, got: {r2[2]}"
    cfg_after_dup = json.loads((tmp_path / "projects" / "alpha" / "project.json").read_text(encoding="utf-8"))
    assert cfg_after_dup["description"] == "Original desc"
    assert cfg_after_dup["default_fps"] == 25.0

    # With overwrite=true it succeeds AND saves snapshot under .project_history/
    msgs_ow = [
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "Alpha v2", "projectId": "alpha", "description": "Updated desc", "fps": 30, "overwrite": True},
        }},
    ]
    r3 = {r["id"]: r for r in _rpc(msgs_ow, tmp_path)}
    assert not r3[3]["result"].get("isError"), f"overwrite=True failed: {r3[3]}"
    cfg_after_ow = json.loads((tmp_path / "projects" / "alpha" / "project.json").read_text(encoding="utf-8"))
    assert cfg_after_ow["description"] == "Updated desc"
    hist_dir = tmp_path / "projects" / "alpha" / ".project_history"
    snaps = sorted(hist_dir.glob("project_*.json"))
    assert len(snaps) >= 1, "Expected snapshot of previous project.json in .project_history/"
    snap_data = json.loads(snaps[-1].read_text(encoding="utf-8"))
    assert snap_data["description"] == "Original desc"


def test_d1_create_timeline_overwrite_guard_and_snapshot(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "demo"
    make_synthetic_video(proj_dir / "raw" / "clip_a.mov", 320, 180, 25, 2.0, 440)

    setup_msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "demo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "demo", "timelineId": "main_cut", "aspect": "16:9"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {"projectId": "demo", "timelineId": "main_cut", "segment": {
                "id": "s1", "clip_id": "clip_a", "in_sec": 0.0, "out_sec": 1.5,
            }},
        }},
    ]
    rs = {r["id"]: r for r in _rpc(setup_msgs, tmp_path)}
    assert not rs[3]["result"].get("isError")

    # Duplicate create_timeline without overwrite=true MUST fail and preserve s1
    dup_msgs = [
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "demo", "timelineId": "main_cut", "aspect": "9:16"},
        }},
    ]
    rd = {r["id"]: r for r in _rpc(dup_msgs, tmp_path)}
    assert rd[4]["result"].get("isError") is True, f"Expected overwrite error, got: {rd[4]}"
    store = ProjectStore(tmp_path)
    tl_after_dup = store.load_timeline("demo", "main_cut")
    assert [s.id for s in tl_after_dup.v1_segments] == ["s1"]

    # With overwrite=true it succeeds AND records snapshot so rollback restores s1
    ow_msgs = [
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "demo", "timelineId": "main_cut", "aspect": "9:16", "overwrite": True},
        }},
    ]
    ro = {r["id"]: r for r in _rpc(ow_msgs, tmp_path)}
    assert not ro[5]["result"].get("isError"), f"overwrite=True failed: {ro[5]}"
    tl_after_ow = store.load_timeline("demo", "main_cut")
    assert tl_after_ow.v1_segments == []
    assert tl_after_ow.aspect_ratio == "9:16"

    restored = store.rollback_timeline("demo", "main_cut")["restored"]
    assert [s.id for s in restored.v1_segments] == ["s1"]
    assert restored.aspect_ratio == "16:9"


def _concurrent_upsert_worker(args: tuple[str, str, str, list[str]]) -> list[str]:
    ws, pid, tid, seg_ids = args
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["CUTSTUDIO_ROOT"] = str(repo_root)
    env["CUTSTUDIO_WORKSPACE"] = ws
    env["STUDIO_MCP_PROFILE"] = "full"
    msgs = [
        {
            "jsonrpc": "2.0",
            "id": i + 1,
            "method": "tools/call",
            "params": {
                "name": "upsert_segment",
                "arguments": {
                    "projectId": pid,
                    "timelineId": tid,
                    "segment": {"id": sid, "clip_id": "clip_a", "in_sec": 0.0, "out_sec": 0.8},
                },
            },
        }
        for i, sid in enumerate(seg_ids)
    ]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "mcp_server.py")],
        input="\n".join(json.dumps(m) for m in msgs) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    assert proc.returncode == 0, f"Worker failed: {proc.stderr}"
    resps = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    errors = [r for r in resps if r["result"].get("isError")]
    assert not errors, f"Worker MCP errors: {errors}"
    return seg_ids


def test_d2_d3_cross_process_flock_no_lost_updates(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "conc"
    make_synthetic_video(proj_dir / "raw" / "clip_a.mov", 320, 180, 25, 2.0, 440)
    ingest_directory(proj_dir / "raw", proj_dir / "proxies", proj_dir / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)
    store = ProjectStore(tmp_path)
    store.save_timeline("conc", "tl", Timeline(name="tl", version="v01", fps=25.0), snapshot=False)

    batches = [
        [f"w{w}_s{i}" for i in range(6)]
        for w in range(4)
    ]
    expected_ids = {sid for b in batches for sid in b}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_concurrent_upsert_worker, [(str(tmp_path), "conc", "tl", b) for b in batches]))

    final_tl = store.load_timeline("conc", "tl")
    got_ids = {s.id for s in final_tl.v1_segments}
    assert got_ids == expected_ids, f"Lost updates! Missing: {sorted(expected_ids - got_ids)}"
    # No leftover .tmp files
    assert list((proj_dir / "edits").glob("*.tmp")) == []


def test_d3_atomic_write_text_unique_tmp_concurrent_threads(tmp_path: Path) -> None:
    target = tmp_path / "shared.json"

    def writer(idx: int) -> None:
        for j in range(25):
            payload = json.dumps({"writer": idx, "iter": j, "pad": "x" * 256})
            atomic_write_text(target, payload)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(writer, range(6)))

    data = json.loads(target.read_text(encoding="utf-8"))
    assert "writer" in data and "iter" in data
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == [], f"Leftover tmp files: {leftovers}"


def test_d4_repeated_split_produces_unique_segment_ids(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "split_demo"
    make_synthetic_video(proj_dir / "raw" / "long_clip.mov", 320, 180, 25, 6.0, 440)

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "split_demo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "split_demo", "timelineId": "cut"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {"projectId": "split_demo", "timelineId": "cut", "segment": {
                "id": "s1", "clip_id": "long_clip", "in_sec": 0.0, "out_sec": 5.0,
            }},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "split_segment",
            "arguments": {"projectId": "split_demo", "timelineId": "cut", "segmentId": "s1", "atTimelineSec": 3.0},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "split_segment",
            "arguments": {"projectId": "split_demo", "timelineId": "cut", "segmentId": "s1", "atTimelineSec": 1.5},
        }},
    ]
    resps = {r["id"]: r for r in _rpc(msgs, tmp_path)}
    for rid in (1, 2, 3, 4, 5):
        assert not resps[rid]["result"].get("isError"), f"Call {rid} failed: {resps[rid]}"

    tl = ProjectStore(tmp_path).load_timeline("split_demo", "cut")
    ids = [s.id for s in tl.v1_segments]
    assert len(ids) == 3
    assert len(set(ids)) == 3, f"Duplicate segment IDs after repeated split: {ids}"
    assert ids == ["s1", "s1_b2", "s1_b"]

    # Reorder must succeed because all segment IDs are unique
    reorder_msgs = [
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "reorder_segments",
            "arguments": {"projectId": "split_demo", "timelineId": "cut", "segmentIds": ["s1_b", "s1_b2", "s1"]},
        }},
    ]
    rr = {r["id"]: r for r in _rpc(reorder_msgs, tmp_path)}
    assert not rr[6]["result"].get("isError"), f"reorder_segments failed: {rr[6]}"


def test_d5_atomic_mp4_and_silent_export_preserve_existing_on_failure(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project("Atomic", project_id="atom", default_fps=25.0)
    proj = store.resolve_project_root("atom")
    make_synthetic_video(proj / "raw" / "c1.mov", 320, 180, 25, 1.5, 440)
    idx = ingest_directory(proj / "raw", proj / "proxies", proj / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)
    tl = Timeline(
        name="atom",
        version="v01",
        fps=25.0,
        v1_segments=[VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=1.0)],
    )
    out_mp4 = proj / "exports" / "final.mp4"
    silent_mp4 = proj / "exports" / "final_lydloes.mp4"

    # Happy path dual export creates both valid outputs with no leftover .tmp.mp4
    res = render_timeline(tl, idx, proj, out_mp4, use_cache=False, workers=1, dual_export=True, silent_out_mp4=silent_mp4)
    assert Path(res.out_mp4).exists() and Path(res.silent_out_mp4).exists()
    orig_main = out_mp4.read_bytes()
    orig_silent = silent_mp4.read_bytes()
    assert list((proj / "exports").glob("*.tmp.mp4")) == []

    # 1. Simulate failure during remux_silent_mp4 writing partial garbage to target arg
    real_run = subprocess.run

    def fail_on_remux(cmd, *args, **kwargs):
        if isinstance(cmd, list) and str(cmd[-1]).endswith(".mp4") and "-an" in cmd and "copy" in cmd:
            Path(cmd[-1]).write_bytes(b"CORRUPT_PARTIAL")
            raise subprocess.CalledProcessError(1, cmd)
        return real_run(cmd, *args, **kwargs)

    with patch("cutstudio.renderer.subprocess.run", side_effect=fail_on_remux):
        with pytest.raises(subprocess.CalledProcessError):
            remux_silent_mp4(out_mp4, silent_mp4)

    assert silent_mp4.read_bytes() == orig_silent, "Existing silent MP4 was corrupted on failed remux!"
    assert list((proj / "exports").glob("*tmp*.mp4")) == []

    # 2. Simulate failure during final render_timeline mux writing partial garbage to target arg
    def fail_on_final_mux(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "-filter_complex" in cmd and "+faststart" in cmd:
            Path(cmd[-1]).write_bytes(b"CORRUPT_PARTIAL_FINAL")
            raise subprocess.CalledProcessError(1, cmd)
        return real_run(cmd, *args, **kwargs)

    with patch("cutstudio.renderer.subprocess.run", side_effect=fail_on_final_mux):
        with pytest.raises(subprocess.CalledProcessError):
            render_timeline(tl, idx, proj, out_mp4, use_cache=False, workers=1)

    assert out_mp4.read_bytes() == orig_main, "Existing final MP4 was corrupted on failed render!"
    assert list((proj / "exports").glob("*tmp*.mp4")) == []
