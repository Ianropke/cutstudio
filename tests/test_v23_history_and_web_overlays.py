"""CutStudio v2.3 tests:
- Goal 1: Non-destructive reversible undo/rollback, history listing, retention cap & prune (raw/ untouched),
          multimodal visual diff & MCP undo_or_diff_timeline actions.
- Goal 2: Shared studio://overlay_template rendering post-grade/LUT with BT.709 exact hex preservation,
          content-addressed cache hit, QA validation (missing/JS error/empty/4:5 safe zone), and add_web_overlay MCP tool.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import mcp_server
from cutstudio.ingest import ingest_directory
from cutstudio.inspect import render_timeline_visual_diff
from cutstudio.project_store import ProjectStore
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import render_timeline
from cutstudio.schema import Timeline, VideoSegment, WebOverlay
from cutstudio.studio_fabric import OverlayTemplateStore
from cutstudio.web_overlay import find_chrome_bin, render_web_overlay_sequence
from tests.conftest import make_synthetic_video

CUT_ROOT = Path(__file__).resolve().parent.parent


def _call_mcp(name: str, args: dict) -> dict:
    resp = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
    assert resp is not None
    return resp["result"]


def _parse_text(res: dict) -> dict:
    assert not res.get("isError"), f"Unexpected CutStudio MCP error: {res}"
    return json.loads(res["content"][0]["text"])


def _write_identity_warm_lut(path: Path) -> Path:
    """Write a small 3D .cube LUT that heavily warms/shifts underlying video (blue down, red up)."""
    lines = ["TITLE \"WarmShift\"", "LUT_3D_SIZE 2"]
    for b in (0.0, 1.0):
        for g in (0.0, 1.0):
            for r in (0.0, 1.0):
                nr = min(1.0, r * 0.6 + 0.35)
                ng = min(1.0, g * 0.55 + 0.15)
                nb = min(1.0, b * 0.25)
                lines.append(f"{nr:.4f} {ng:.4f} {nb:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_goal1_nondestructive_history_rollback_visual_diff_and_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("CUTSTUDIO_MAX_TIMELINE_SNAPSHOTS", "5")
    store = ProjectStore(tmp_path)
    store.create_project("History Demo", project_id="hdemo", default_fps=25.0, default_aspect="4:5")
    proj = store.resolve_project_root("hdemo")
    raw_v = make_synthetic_video(proj / "raw" / "clip_a.mp4", width=360, height=450, fps=25, duration_sec=2.0, tone_hz=440)
    raw_mtime = raw_v.stat().st_mtime_ns
    idx = ingest_directory(proj / "raw", proj / "proxies", proj / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)
    cid = idx.clips[0].clip_id

    tl1 = Timeline(
        name="H", version="v1", fps=25.0, aspect_ratio="4:5", width=540, height=675,
        v1_segments=[VideoSegment(id="s1", clip_id=cid, in_sec=0.0, out_sec=1.0, layout_mode="fill")],
    )
    store.save_timeline("hdemo", "main", tl1, snapshot=False)

    tl2 = tl1.model_copy(update={
        "version": "v2",
        "v2_overlays": [
            WebOverlay(
                id="ov_title", start_sec=0.0, duration_sec=1.0,
                template="builtin://editorial_callout",
                props={"kicker": "CUTSTUDIO", "title": "Non-destructive Diff", "accentColor": "#D94F3D", "staticAtStart": True},
            )
        ],
    })
    store.save_timeline("hdemo", "main", tl2, snapshot=True, reason="add_overlay")

    # History via MCP
    hist = _parse_text(_call_mcp("undo_or_diff_timeline", {"projectId": "hdemo", "timelineId": "main", "action": "history"}))
    assert hist["count"] == 1

    # Visual diff via MCP (snapshot vs current)
    vdiff_path = proj / "exports" / "cut_vdiff.png"
    vdiff_res = _call_mcp("undo_or_diff_timeline", {
        "projectId": "hdemo", "timelineId": "main", "action": "visual_diff",
        "width": 320, "outPath": str(vdiff_path),
    })
    assert not vdiff_res.get("isError"), f"Visual diff failed: {vdiff_res}"
    assert any(c.get("type") == "image" and c.get("mimeType") == "image/png" for c in vdiff_res["content"])
    vdiff_json = json.loads(vdiff_res["content"][0]["text"])
    assert any("ov_title" in m for m in vdiff_json["structuralDiff"]["overlay_changes"])
    assert vdiff_json["visualDiff"]["any_pixel_changed"] is True
    assert vdiff_path.is_file()

    # Non-destructive undo (must NOT unlink previous snapshot!)
    u1 = _parse_text(_call_mcp("undo_or_diff_timeline", {"projectId": "hdemo", "timelineId": "main", "action": "undo"}))
    assert u1["ok"] is True and u1["preRollbackSnapshotId"]
    assert len(store.load_timeline("hdemo", "main").v2_overlays) == 0

    # Rollback to preRollbackSnapshotId recovers v2 WITH overlay!
    r2 = _parse_text(_call_mcp("undo_or_diff_timeline", {
        "projectId": "hdemo", "timelineId": "main", "action": "rollback", "snapshotId": u1["preRollbackSnapshotId"],
    }))
    assert r2["ok"] is True
    assert len(store.load_timeline("hdemo", "main").v2_overlays) == 1

    # Retention cap & prune_history never touches raw/
    for i in range(8):
        nxt = store.load_timeline("hdemo", "main").model_copy(update={"description": f"iter {i}"})
        store.save_timeline("hdemo", "main", nxt, snapshot=True, reason=f"iter_{i}")
    capped_hist = store.list_timeline_history("hdemo", "main", limit=50)
    assert len(capped_hist) <= 5
    pr = _parse_text(_call_mcp("undo_or_diff_timeline", {
        "projectId": "hdemo", "timelineId": "main", "action": "prune_history", "maxSnapshots": 3,
    }))
    assert pr["ok"] is True
    assert len(store.list_timeline_history("hdemo", "main", limit=50)) <= 3
    assert raw_v.stat().st_mtime_ns == raw_mtime


def test_goal2_shared_overlay_post_lut_bt709_cache_and_qa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_chrome_bin() is not None, "Expected local Google Chrome"
    lib_dir = tmp_path / "shared_lib"
    monkeypatch.setenv("STUDIO_LIBRARY_DIR", str(lib_dir))
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(tmp_path / "ws"))

    # Register starter overlay template in StudioLibrary
    tpl_src = CUT_ROOT / "cutstudio" / "templates" / "overlays" / "editorial_callout.html"
    OverlayTemplateStore(lib_dir).upsert("editorial_callout", "Editorial Callout", tpl_src)

    store = ProjectStore(tmp_path / "ws")
    store.create_project("Overlay Film", project_id="ovfilm", default_fps=25.0, default_aspect="4:5")
    proj = store.resolve_project_root("ovfilm")
    # Solid blue-ish clip so strong warm LUT shifts background dramatically
    make_synthetic_video(proj / "raw" / "base.mp4", width=544, height=680, fps=25, duration_sec=1.0, tone_hz=440)
    idx = ingest_directory(proj / "raw", proj / "proxies", proj / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)
    cid = idx.clips[0].clip_id
    lut_p = _write_identity_warm_lut(proj / "processed" / "warm_shift.cube")

    tl = Timeline(
        name="OV", version="v1", fps=25.0, aspect_ratio="4:5", width=544, height=680,
        look_lut=str(lut_p.relative_to(proj)),
        v1_segments=[VideoSegment(id="s1", clip_id=cid, in_sec=0.0, out_sec=0.6, layout_mode="fill")],
    )
    store.save_timeline("ovfilm", "main", tl, snapshot=False)

    # Add overlay via MCP tool `add_web_overlay`
    ov_props = {
        "kicker": "SHARED FABRIC",
        "title": "CutStudio + CelStudio",
        "subtitle": "Post-LUT exact BT.709 hex",
        "accentColor": "#E03A2E",
        "surfaceColor": "#141820",
        "textColor": "#F4F7FA",
        "staticAtStart": True,
        "solidAccentSwatch": True,
    }
    added = _parse_text(_call_mcp("add_web_overlay", {
        "projectId": "ovfilm", "timelineId": "main",
        "overlay": {
            "id": "callout_1", "start_sec": 0.0, "duration_sec": 0.4,
            "template": "studio://overlay_template/editorial_callout",
            "props": ov_props, "role": "overlay",
        },
    }))
    assert added["ok"] is True

    tl_loaded = store.load_timeline("ovfilm", "main")
    qa_ok = validate_timeline_qa(tl_loaded, idx, proj, timeline_id="main", check_music_silence=False)
    assert qa_ok.ok is True, f"Healthy overlay failed CutStudio QA: {qa_ok}"

    # Render MP4 (warms .overlay_cache) and verify BT.709 + post-LUT exact accent color
    out_mp4 = proj / "exports" / "ov_postlut.mp4"
    render_timeline(tl_loaded, idx, proj, out_mp4, use_originals=True, strip_audio=True, workers=1)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

    # Cache hit on second sequence call (zero Chrome launch)
    seq_hit = render_web_overlay_sequence(
        "studio://overlay_template/editorial_callout",
        544, 680, 25, 400.0, props=ov_props, cache_dir=store.project_cache_dir("ovfilm", "overlays"), aspect="4:5",
    )
    assert seq_hit["cacheHit"] is True

    # Probe output MP4 BT.709 tags & extract midpoint frame to verify accent color hex
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,color_space,color_primaries,color_transfer",
         "-of", "json", str(out_mp4)],
        capture_output=True, text=True, check=True,
    )
    vinfo = json.loads(probe.stdout)["streams"][0]
    assert vinfo["color_space"] == "bt709" and vinfo["width"] == 544 and vinfo["height"] == 680

    fr_png = proj / "exports" / "ov_mid.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", "0.20", "-i", str(out_mp4), "-frames:v", "1", str(fr_png)],
        check=True,
    )
    arr = np.asarray(Image.open(fr_png).convert("RGB"), dtype=np.int16)
    target = np.array([0xE0, 0x3A, 0x2E], dtype=np.int16)
    # H.264 yuv420p TV-range compression introduces ~2-6 LSB rounding; BT.601 matrix mismatch would be >20 LSB!
    min_dist = int(np.max(np.abs(arr - target), axis=2).min())
    assert min_dist <= 8, f"Post-LUT BT.709 accent hex drifted too far! min_dist={min_dist}"

    # QA failure & LinkedIn 4:5 Safe Zone detection
    bad_empty = tmp_path / "empty.html"
    bad_empty.write_text("<!doctype html><html><body style='background:transparent'><script>window.__STUDIO_RENDER_FRAME__=()=>({});</script></body></html>", encoding="utf-8")
    tl_bad = tl_loaded.model_copy(update={
        "v2_overlays": [
            WebOverlay(id="miss", start_sec=0.0, duration_sec=0.4, template="studio://overlay_template/missing_tpl"),
            WebOverlay(id="blank", start_sec=0.0, duration_sec=0.4, template=str(bad_empty), require_non_empty=True),
            WebOverlay(id="unsafe", start_sec=0.0, duration_sec=0.4, template="studio://overlay_template/editorial_callout",
                       role="caption", props={**ov_props, "topPx": 520}),
        ]
    })
    qa_bad = validate_timeline_qa(tl_bad, idx, proj, timeline_id="bad", check_music_silence=False)
    codes = {i.code for i in qa_bad.issues}
    assert qa_bad.ok is False
    assert {"missing_overlay_template", "web_overlay_empty_frame", "linkedin_4x5_safe_zone"} <= codes, f"Missing codes: {qa_bad}"

    # Save visual diff sample for inspection
    diff_im, _ = render_timeline_visual_diff(tl, tl_loaded, idx, proj, times_sec=[0.2], width=360)
    diff_im.save(CUT_ROOT / "tests" / "qa_v23_cut_visual_diff.png")
