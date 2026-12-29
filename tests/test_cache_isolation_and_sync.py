"""TDD tests for PR 2: content-addressed optical_titles cache + backend meta + LRU cap, render cache isolation under .thumb_cache/, and sync_live.sh hygiene."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cutstudio.optical_titles import (
    _scene_cache_key,
    apply_optical_titles_to_video,
    estimate_frame_depth_01,
    estimate_frame_matte_01,
)
from cutstudio.project_store import ProjectStore
from cutstudio.schema import OpticalTitleSpec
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
        timeout=120,
    )
    assert proc.returncode == 0, f"MCP stderr: {proc.stderr}"
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def test_optical_titles_scene_cache_key_is_content_addressed(tmp_path: Path) -> None:
    vid_a = tmp_path / "dir_a" / "shot_one.mp4"
    vid_b = tmp_path / "dir_b" / "renamed_shot.mp4"
    vid_c = tmp_path / "dir_c" / "different.mp4"
    make_synthetic_video(vid_a, 320, 180, 25, 1.0, 440)
    vid_b.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vid_a, vid_b)
    # Force distinct mtime on identical content
    now = time.time()
    os.utime(vid_b, (now + 3600, now + 3600))
    make_synthetic_video(vid_c, 320, 180, 25, 1.0, 660)

    k_a = _scene_cache_key(vid_a, 0.0, 1.0, 320, 180, 25.0)
    k_b = _scene_cache_key(vid_b, 0.0, 1.0, 320, 180, 25.0)
    k_c = _scene_cache_key(vid_c, 0.0, 1.0, 320, 180, 25.0)

    assert k_a == k_b, f"Identical content with different path/mtime must match: {k_a} != {k_b}"
    assert k_a != k_c, "Different video content must produce different scene cache keys"


def test_optical_titles_cached_backend_reports_actual_fallback_not_coreml(tmp_path: Path) -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[40:80, 60:100] = (200, 180, 160)

    d_png = tmp_path / "depth_00000.png"
    with patch("cutstudio.optical_titles.find_celstudio_depth_tools", return_value=(None, None)):
        _, bk1 = estimate_frame_depth_01(frame, cache_png=d_png)
    assert bk1 == "monocular_gradient_fallback"
    _, bk2 = estimate_frame_depth_01(frame, cache_png=d_png)
    assert bk2 == "monocular_gradient_fallback_cached", f"Expected honest fallback cached backend, got {bk2}"

    m_png = tmp_path / "matte_00000.png"
    fake_mask = Image.new("L", (160, 120), color=128)

    def _fake_seg(_in_p, out_mask_path=None, all_instances=False):
        if out_mask_path is not None:
            fake_mask.save(out_mask_path)
        return fake_mask, "heuristic_luminance_fallback"

    with patch("cutstudio.optical_titles.segment_subject_mask", side_effect=_fake_seg):
        _, mbk1 = estimate_frame_matte_01(frame, cache_png=m_png)
    assert mbk1 == "heuristic_luminance_fallback"
    _, mbk2 = estimate_frame_matte_01(frame, cache_png=m_png)
    assert mbk2 == "heuristic_luminance_fallback_cached", f"Expected honest matte cached backend, got {mbk2}"

    # Verify apply_optical_titles_to_video also reports honest cached backend on pass 2
    vid = tmp_path / "clip.mp4"
    make_synthetic_video(vid, 240, 136, 24, 0.8, 440)
    cache_dir = tmp_path / "opt_cache"
    spec = OpticalTitleSpec(
        id="t1",
        text="TEST",
        start_sec=0.0,
        duration_sec=0.5,
        occlusion_mode="depth",
        occlusion_stride=12,
        optical_flow_lock=False,
    )
    out1 = tmp_path / "out1.mp4"
    out2 = tmp_path / "out2.mp4"
    with patch("cutstudio.optical_titles.find_celstudio_depth_tools", return_value=(None, None)):
        res1 = apply_optical_titles_to_video(vid, out1, [spec], cache_dir=cache_dir, proxy_fast=True)
        res2 = apply_optical_titles_to_video(vid, out2, [spec], cache_dir=cache_dir, proxy_fast=True)
    assert res1["depth_backends"] == ["monocular_gradient_fallback"]
    assert res2["depth_backends"] == ["monocular_gradient_fallback_cached"], (
        f"Expected cached fallback backend in pipeline report, got {res2['depth_backends']}"
    )


def test_optical_titles_cache_lru_cap(tmp_path: Path) -> None:
    cache_dir = tmp_path / "opt_cache"
    vid1 = tmp_path / "v1.mp4"
    vid2 = tmp_path / "v2.mp4"
    vid3 = tmp_path / "v3.mp4"
    make_synthetic_video(vid1, 240, 136, 24, 0.5, 440)
    make_synthetic_video(vid2, 240, 136, 24, 0.5, 550)
    make_synthetic_video(vid3, 240, 136, 24, 0.5, 660)

    spec = OpticalTitleSpec(
        id="t1",
        text="CAP",
        start_sec=0.0,
        duration_sec=0.4,
        occlusion_mode="depth",
        occlusion_stride=6,
        optical_flow_lock=False,
    )
    # Seed a tiny max cap (1 byte) so older scene dirs are evicted after writing new ones
    with patch("cutstudio.optical_titles.find_celstudio_depth_tools", return_value=(None, None)):
        apply_optical_titles_to_video(vid1, tmp_path / "o1.mp4", [spec], cache_dir=cache_dir, proxy_fast=True, max_cache_bytes=1024)
        time.sleep(0.05)
        apply_optical_titles_to_video(vid2, tmp_path / "o2.mp4", [spec], cache_dir=cache_dir, proxy_fast=True, max_cache_bytes=1024)
        time.sleep(0.05)
        apply_optical_titles_to_video(vid3, tmp_path / "o3.mp4", [spec], cache_dir=cache_dir, proxy_fast=True, max_cache_bytes=1024)

    remaining_dirs = [p for p in cache_dir.iterdir() if p.is_dir()]
    assert len(remaining_dirs) <= 1, f"Expected LRU eviction to prune old optical cache dirs, got {remaining_dirs}"


def test_render_caches_isolated_in_thumb_cache_for_external_project(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ext_repo = tmp_path / "ext_repo"
    for sub in ("raw", "proxies", "processed", "index", "edits", "exports"):
        (ext_repo / sub).mkdir(parents=True, exist_ok=True)
    make_synthetic_video(ext_repo / "raw" / "shot_a.mov", 320, 180, 25, 1.5, 440)

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "create_project",
            "arguments": {"name": "Ext Demo", "projectId": "ext_demo", "externalPath": str(ext_repo)},
        }},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "ingest_media",
            "arguments": {"projectId": "ext_demo", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "create_timeline",
            "arguments": {"projectId": "ext_demo", "timelineId": "cut_v01", "aspect": "16:9"},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "upsert_segment",
            "arguments": {"projectId": "ext_demo", "timelineId": "cut_v01", "segment": {
                "id": "s1", "clip_id": "shot_a", "in_sec": 0.0, "out_sec": 1.0,
            }},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "render_timeline",
            "arguments": {"projectId": "ext_demo", "timelineId": "cut_v01", "useCache": True},
        }},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "get_project_state",
            "arguments": {"projectId": "ext_demo"},
        }},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "studio_library",
            "arguments": {"action": "prune_cache", "projectId": "ext_demo"},
        }},
    ]
    resps = {r["id"]: r for r in _rpc(msgs, ws)}
    for rid in range(1, 8):
        assert not resps[rid]["result"].get("isError"), f"Call {rid} failed: {resps[rid]}"

    # Zero dot-cache directories inside external repo!
    for forbidden in (".segment_cache", ".audio_cache", ".optical_title_cache", ".overlay_cache"):
        assert not (ext_repo / forbidden).exists(), f"External repo polluted with {forbidden}!"

    # Segment cache lives under workspace_root/.thumb_cache/<slug>/segments
    expected_seg_cache = ws / ".thumb_cache" / "ext_demo" / "segments"
    assert expected_seg_cache.is_dir(), f"Expected segment cache at {expected_seg_cache}"
    assert list(expected_seg_cache.glob("*.mp4")), "Expected cached segment MP4 in .thumb_cache/ext_demo/segments"

    state = json.loads(resps[6]["result"]["content"][0]["text"])
    assert state["segment_cache"]["cache_dir"] == str(expected_seg_cache)

    prune = json.loads(resps[7]["result"]["content"][0]["text"])
    assert "opticalTitleCache" in prune


def test_sync_live_script_syntax_swift_live_py_and_dep_check(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sync_sh = repo_root / "scripts" / "sync_live.sh"
    syn = subprocess.run(["bash", "-n", str(sync_sh)], capture_output=True, text=True)
    assert syn.returncode == 0, f"sync_live.sh syntax error: {syn.stderr}"

    txt = sync_sh.read_text(encoding="utf-8")
    assert '"$DEV/swift/" "$LIVE/swift/"' in txt, "sync_live.sh must rsync swift/"
    assert "for sub in cutstudio tests scripts static swift;" in txt, "rollback() must restore swift/"
    assert '"$LIVE_PY" -m pytest -q "$LIVE/tests"' in txt, "sync_live.sh must run live pytest with $LIVE_PY"
    assert "tomllib" in txt and "importlib.metadata" in txt, "sync_live.sh must verify live deps against pyproject.toml"

    # Negative test: fake LIVE_PY missing a dependency causes sync_live.sh --dry-run to exit non-zero
    fake_live = tmp_path / "fake_live"
    fake_live.mkdir()
    fake_py = tmp_path / "fake_py.sh"
    fake_py.write_text(
        f"""#!/usr/bin/env bash
exec "{sys.executable}" -c "
import sys
code = sys.argv[2] if len(sys.argv) > 2 else ''
if 'importlib.metadata' in code:
    print('MISSING: numpy>=1.26.0', file=sys.stderr)
    sys.exit(1)
sys.exit(0)
" "$@"
""",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    env = dict(os.environ)
    env["LIVE_DIR"] = str(fake_live)
    env["PY"] = str(fake_py)
    env["SIBLING"] = str(tmp_path / "no_sibling")
    proc = subprocess.run(["bash", str(sync_sh), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0, f"Expected sync_live.sh to fail when LIVE_PY misses dependencies! stdout={proc.stdout} stderr={proc.stderr}"
