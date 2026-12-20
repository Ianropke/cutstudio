"""CutStudio v2.2.0 tests: native 4:5 (1080x1350) aspect support & BT.709 H.264 mastering."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from cutstudio import __version__
from cutstudio.presets import assemble_timelines, clone_aspect_variant
from cutstudio.project_store import ProjectStore
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import render_timeline
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    ProjectConfig,
    Timeline,
    TitleCard,
    VideoSegment,
    aspect_dimensions,
)
from cutstudio.studio_fabric import BridgeSpanStore

ROOT = Path(__file__).resolve().parent.parent


def _rpc(messages: list[dict], workspace: Path) -> list[dict]:
    import os
    env = {**os.environ, "CUTSTUDIO_WORKSPACE": str(workspace)}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "mcp_server.py")],
        input="\n".join(json.dumps(m) for m in messages) + "\n",
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def test_schema_and_presets_4x5(tmp_path: Path):
    assert aspect_dimensions("4:5") == (1080, 1350)
    assert aspect_dimensions("9:16") == (1080, 1920)
    assert aspect_dimensions("16:9") == (1920, 1080)

    cfg = ProjectConfig(
        id="metro_li",
        name="Metro LI",
        default_fps=30,
        default_aspect="4:5",
        safe_zone_preset="linkedin_4x5",
    )
    assert cfg.default_aspect == "4:5" and cfg.safe_zone_preset == "linkedin_4x5"

    # Creating 4:5 timeline with default 1920x1080 auto-syncs to 1080x1350
    tl = Timeline(name="metro", version="v01", fps=30, aspect_ratio="4:5")
    assert tl.width == 1080 and tl.height == 1350

    tl_16x9 = Timeline(
        name="base",
        version="v01",
        fps=30,
        aspect_ratio="16:9",
        v1_segments=[VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=1.5, layout_mode="diptych")],
        v2_titles=[TitleCard(id="t1", start_sec=0.0, duration_sec=2.0, title="Test", transparent_overlay=True)],
    )
    tl_4x5 = clone_aspect_variant(tl_16x9, target_aspect="4:5")
    assert tl_4x5.aspect_ratio == "4:5" and tl_4x5.width == 1080 and tl_4x5.height == 1350
    assert tl_4x5.name == "base_4x5"
    assert tl_4x5.v1_segments[0].layout_mode == "fill"

    store = ProjectStore(tmp_path)
    store.create_project(name="Metro", project_id="metro", default_fps=30, default_aspect="4:5")
    store.save_timeline("metro", "sc1", tl_4x5, snapshot=False)
    assembled = assemble_timelines(
        store,
        "metro",
        [{"prefix": "a", "timeline_id": "sc1"}],
        name="master",
        version="v01",
        description="4:5 master",
        aspect_ratio="4:5",
    )
    assert assembled.width == 1080 and assembled.height == 1350 and assembled.aspect_ratio == "4:5"

    # QA warns on bottom-third transparent overlay in 4:5
    img_p = store.resolve_project_root("metro") / "raw" / "c1.png"
    img_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1080, 1350), (11, 26, 43)).save(img_p)
    idx = ClipsIndex(
        generated_at="2026-12-20T00:00:00Z",
        clips=[ClipEntry(
            clip_id="c1", media_type="image", source_path="raw/c1.png",
            duration_sec=5.0, width=1080, height=1350, display_width=1080, display_height=1350,
            orientation="vertical", fps=30.0, avg_fps=30.0,
        )],
    )
    qa = validate_timeline_qa(tl_4x5, idx, store.resolve_project_root("metro"))
    assert any(i.code == "linkedin_4x5_safe_zone" for i in qa.issues)


def test_render_4x5_bt709_and_mcp(tmp_path: Path):
    store = ProjectStore(tmp_path)
    store.create_project(name="Render45", project_id="r45", default_fps=30, default_aspect="4:5")
    proj_root = store.resolve_project_root("r45")
    raw_img = proj_root / "raw" / "frame.png"
    raw_img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1080, 1350), (11, 26, 43)).save(raw_img)

    idx = ClipsIndex(
        generated_at="2026-12-20T00:00:00Z",
        clips=[ClipEntry(
            clip_id="frame1", media_type="image", source_path="raw/frame.png",
            duration_sec=4.0, width=1080, height=1350, display_width=1080, display_height=1350,
            orientation="vertical", fps=30.0, avg_fps=30.0,
        )],
    )
    tl = Timeline(
        name="r45_tl",
        version="v01",
        fps=30,
        aspect_ratio="4:5",
        width=1080,
        height=1350,
        v1_segments=[VideoSegment(id="s1", clip_id="frame1", in_sec=0.0, out_sec=1.0, layout_mode="fill")],
    )
    out_mp4 = proj_root / "exports" / "out_4x5.mp4"
    res = render_timeline(tl, idx, proj_root, out_mp4, use_cache=False, workers=1)
    assert res.duration_sec > 0.9 and out_mp4.exists()

    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,pix_fmt,r_frame_rate,color_space,color_primaries,color_transfer", "-of", "json", str(out_mp4)],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(pr.stdout)["streams"][0]
    assert st["width"] == 1080 and st["height"] == 1350
    assert st["pix_fmt"] == "yuv420p"
    assert st.get("color_space") == "bt709", f"Unexpected color_space: {st}"
    assert st.get("color_primaries") == "bt709", f"Unexpected color_primaries: {st}"
    assert st.get("color_transfer") == "bt709", f"Unexpected color_transfer: {st}"

    # Verify BridgeSpan 4:5 manifest + MCP stdio create_timeline aspect=4:5
    bstore = BridgeSpanStore(tmp_path / "lib")
    sp = bstore.create_span(
        source={"studio": "cutstudio", "projectId": "r45", "timelineId": "r45_tl", "segmentId": "s1", "inSec": 0.0, "outSec": 1.0, "durationSec": 1.0},
        spec={"fps": 30, "aspectRatio": "4:5", "width": 1080, "height": 1350},
        span_id="cut_4x5_span",
    )
    assert sp["spec"]["aspectRatio"] == "4:5" and sp["spec"]["fps"] == 30

    resps = {
        r["id"]: r for r in _rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "create_timeline",
                "arguments": {"projectId": "r45", "timelineId": "mcp_4x5", "name": "mcp_4x5", "aspect": "4:5", "fps": 30},
            }},
        ], tmp_path)
    }
    assert resps[1]["result"]["serverInfo"]["version"] == __version__ == "2.2.0"
    created = json.loads(resps[2]["result"]["content"][0]["text"])
    assert created["ok"] is True
    loaded = store.load_timeline("r45", "mcp_4x5")
    assert loaded.aspect_ratio == "4:5" and loaded.width == 1080 and loaded.height == 1350 and loaded.fps == 30
