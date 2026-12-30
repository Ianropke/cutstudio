"""Red-green tests for Point 1: style_pack unified renderer, real fonts, distinct layout/motion, and timeline apply/render."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

import mcp_server
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import build_look_filter, render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment
from cutstudio.style_packs import render_style_pack_contact_sheet


def _make_plate(dst: Path, w: int = 360, h: int = 640, fps: int = 24, dur: float = 1.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x808080:s={w}x{h}:r={fps}:d={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(dst),
        ],
        check=True,
    )
    return dst


def _extract_mid_frame_rgb(mp4: Path) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-ss", "0.25", "-i", str(mp4),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(960, 540, 3)


def _split_3_cells(sheet_img) -> list[np.ndarray]:
    arr = np.asarray(sheet_img.convert("RGB"), dtype=np.float32)
    # Exact panel geometry from render_style_pack_contact_sheet: header_h=44, pad=12, cell_w=300, cell_h=533
    header_h, pad, cell_w, cell_h = 44, 12, 300, 533
    y0, y1 = header_h + pad + 4, header_h + pad + cell_h - 4
    return [arr[y0:y1, pad + i * (cell_w + pad) + 4 : pad + i * (cell_w + pad) + cell_w - 4] for i in range(3)]


def _luma_centroid_y(cell: np.ndarray, bg: np.ndarray) -> float:
    diff = np.linalg.norm(cell - bg[None, None, :], axis=2)
    mask = diff > 25.0
    if not np.any(mask):
        return 0.5
    ys, _ = np.where(mask)
    return float(np.mean(ys) / max(1, cell.shape[0]))


def test_style_packs_use_shared_motion_pack_renderer_and_differ_in_layout_and_motion() -> None:
    meta_w, sheet_w = render_style_pack_contact_sheet(
        "wedding_editorial", title="IAN & POOJA", subtitle="2026"
    )
    meta_m, sheet_m = render_style_pack_contact_sheet(
        "music_kinetic", title="IAN & POOJA", subtitle="2026"
    )
    # Must report unified motion_pack renderer backend (not legacy PIL Arial stub)
    assert meta_w.get("renderer") == "motion_pack/2.0"
    assert meta_m.get("renderer") == "motion_pack/2.0"
    assert meta_w["pack"]["typography"]["fontFamily"] == "baskerville_bold"
    assert meta_m["pack"]["typography"]["fontFamily"] == "futura_bold"
    assert meta_w["pack"].get("layout") != meta_m["pack"].get("layout")
    assert meta_w["pack"].get("motionStyle") != meta_m["pack"].get("motionStyle")

    cw = _split_3_cells(sheet_w)
    cm = _split_3_cells(sheet_m)
    # Distinct color & content
    assert float(np.mean(np.abs(cw[1] - cm[1]))) > 20.0
    # Distinct layout geometry (vertical distribution of foreground energy differs)
    bg_w = cw[0][4, 4]
    bg_m = cm[0][4, 4]
    # Motion delta (intro->hold and hold->exit) differs significantly across packs
    dw_intro = float(np.mean(np.abs(cw[1] - cw[0])))
    dm_intro = float(np.mean(np.abs(cm[1] - cm[0])))
    assert dw_intro > 1.0 and dm_intro > 1.0
    assert abs(dw_intro - dm_intro) > 1.0 or abs(_luma_centroid_y(cw[1], bg_w) - _luma_centroid_y(cm[1], bg_m)) > 0.04

    # Also verify youtube_editorial lower-third layout sits significantly lower than wedding center
    _, sheet_y = render_style_pack_contact_sheet(
        "youtube_editorial", title="CHAPTER ONE", subtitle="Intro"
    )
    cy = _split_3_cells(sheet_y)
    bg_y = cy[0][4, 4]
    assert _luma_centroid_y(cy[1], bg_y) > _luma_centroid_y(cw[1], bg_w) + 0.08


def test_style_pack_apply_persists_on_timeline_and_affects_render(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    old_ws = os.environ.get("CUTSTUDIO_WORKSPACE")
    old_lib = os.environ.get("STUDIO_LIBRARY_DIR")
    os.environ["CUTSTUDIO_WORKSPACE"] = str(ws)
    os.environ["STUDIO_LIBRARY_DIR"] = str(tmp_path / "lib")
    try:
        store = ProjectStore(ws)
        proj = store.create_project("Style Test", project_id="style_test")
        proot = store.resolve_project_root(proj.id)
        plate = _make_plate(proot / "raw" / "gray.mp4", 360, 640, 24, 1.0)
        idx = ClipsIndex(
            generated_at="2026-12-30T00:00:00Z",
            clips=[ClipEntry(
                clip_id="c1", media_type="video", source_path=str(plate),
                duration_sec=1.0, width=360, height=640, display_width=360, display_height=640,
                orientation="vertical", fps=24.0, avg_fps=24.0,
            )],
        )
        store.save_index("style_test", idx)
        for tid in ("tl_wed", "tl_mus"):
            store.save_timeline("style_test", tid, Timeline(
                name=tid, fps=24.0, aspect_ratio="9:16", width=360, height=640,
                v1_segments=[VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=0.6)],
            ))
        # Reset singleton store inside mcp_server if cached
        mcp_server._STORE = None

        r1 = mcp_server.handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "style_pack", "arguments": {
                "action": "apply", "projectId": "style_test", "timelineId": "tl_wed", "packId": "wedding_editorial",
            }},
        })
        r2 = mcp_server.handle_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "style_pack", "arguments": {
                "action": "apply", "projectId": "style_test", "timelineId": "tl_mus", "packId": "music_kinetic",
            }},
        })
        import json
        p1 = json.loads(r1["result"]["content"][0]["text"])
        p2 = json.loads(r2["result"]["content"][0]["text"])
        assert p1["ok"] is True and p1["data"].get("persisted") is True
        assert p2["ok"] is True and p2["data"].get("persisted") is True

        tl_wed = store.load_timeline("style_test", "tl_wed")
        tl_mus = store.load_timeline("style_test", "tl_mus")
        assert tl_wed.style_pack == "wedding_editorial"
        assert tl_mus.style_pack == "music_kinetic"
        assert build_look_filter(tl_wed, proot) != build_look_filter(tl_mus, proot)

        out_wed = tmp_path / "wed.mp4"
        out_mus = tmp_path / "mus.mp4"
        render_timeline(tl_wed, idx, proot, out_wed, render_profile="proxy", use_cache=False, workers=1, strip_audio=True)
        render_timeline(tl_mus, idx, proot, out_mus, render_profile="proxy", use_cache=False, workers=1, strip_audio=True)
        f_wed = _extract_mid_frame_rgb(out_wed).astype(np.float32)
        f_mus = _extract_mid_frame_rgb(out_mus).astype(np.float32)
        diff = float(np.mean(np.abs(f_wed - f_mus)))
        assert diff > 4.0, f"Applying different style_packs produced nearly identical video frames: diff={diff:.2f}"
    finally:
        mcp_server._STORE = None
        if old_ws is None:
            os.environ.pop("CUTSTUDIO_WORKSPACE", None)
        else:
            os.environ["CUTSTUDIO_WORKSPACE"] = old_ws
        if old_lib is None:
            os.environ.pop("STUDIO_LIBRARY_DIR", None)
        else:
            os.environ["STUDIO_LIBRARY_DIR"] = old_lib
