"""Reproduction & regression tests for CutStudio master export fixes (Punkt 1):
1. HDR -> BT.709 tonemapping in master (single-segment & multipanel) without double-tonemapping SDR proxies.
2. export_delivery(outPath) & render_timeline(render_profile="master") default to originals (not 720p proxy).
3. Canonical source-FPS (24/25/30) handling in ingest, detect_source_fps, render_timeline & export_delivery.
4. Optional 4K flag (uhd_4k / uhd4k) in master (and ignored in proxy).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

import cutstudio.ingest as ingest_mod
import cutstudio.renderer as renderer_mod
import mcp_server
from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, Timeline, VideoSegment


def _make_solid_mp4(
    dst: Path,
    *,
    color: str,
    width: int,
    height: int,
    fps: str = "30",
    duration_sec: float = 0.8,
    hdr: bool = False,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        get_ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_sec:.2f}",
    ]
    if hdr:
        cmd += [
            "-vf",
            "format=yuv420p10le",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-x265-params",
            "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:loglevel=error",
        ]
    else:
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
        ]
    cmd.append(str(dst))
    subprocess.run(cmd, check=True)
    return dst


def _probe_video_stream(mp4_path: Path) -> dict:
    proc = subprocess.run(
        [
            get_ffprobe_bin(),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,color_primaries,color_transfer,color_space,pix_fmt",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)["streams"][0]


def _sample_frame_rgb(mp4_path: Path, at_sec: float = 0.2) -> np.ndarray:
    png_path = mp4_path.with_suffix(".sample.png")
    subprocess.run(
        [
            get_ffmpeg_bin(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{at_sec:.3f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            str(png_path),
        ],
        check=True,
    )
    with Image.open(png_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def test_hdr_tonemap_filter_prefix_and_master_render(tmp_path: Path) -> None:
    hdr_src = _make_solid_mp4(
        tmp_path / "raw" / "iphone_hdr.mov",
        color="#d97706",
        width=640,
        height=360,
        fps="30",
        duration_sec=0.8,
        hdr=True,
    )
    sdr_proxy = _make_solid_mp4(
        tmp_path / "proxies" / "iphone_hdr.mp4",
        color="#d97706",
        width=640,
        height=360,
        fps="30",
        duration_sec=0.8,
        hdr=False,
    )
    clip = ClipEntry(
        clip_id="hdr1",
        media_type="video",
        source_path=str(hdr_src),
        proxy_path=str(sdr_proxy),
        duration_sec=0.8,
        width=640,
        height=360,
        display_width=640,
        display_height=360,
        orientation="horizontal",
        fps=30.0,
        avg_fps=30.0,
        is_hdr=True,
        color_transfer="smpte2084",
        color_primaries="bt2020",
    )
    sdr_clip = clip.model_copy(update={"clip_id": "sdr1", "is_hdr": False, "color_transfer": "bt709", "color_primaries": "bt709"})

    # Verify filter helper exists and applies ONLY to HDR video originals (never SDR proxies)
    prefix_orig = renderer_mod.hdr_tonemap_filter_prefix(clip, using_original=True)
    assert prefix_orig.endswith(",") and "tonemap" in prefix_orig
    assert renderer_mod.hdr_tonemap_filter_prefix(clip, using_original=False) == ""
    assert renderer_mod.hdr_tonemap_filter_prefix(sdr_clip, using_original=True) == ""

    # build_hdr_to_sdr_filter("") must not emit a leading comma
    assert not ingest_mod.build_hdr_to_sdr_filter("").startswith(",")

    # Master render of HDR original outputs clean BT.709 SDR yuv420p
    idx = ClipsIndex(generated_at="2026-12-29T00:00:00Z", clips=[clip])
    tl = Timeline(
        name="hdr_master",
        fps=30.0,
        aspect_ratio="16:9",
        width=640,
        height=360,
        v1_segments=[VideoSegment(id="s1", clip_id="hdr1", in_sec=0.0, out_sec=0.6, layout_mode="fill")],
    )
    out_mp4 = tmp_path / "exports" / "hdr_master.mp4"
    res = render_timeline(tl, idx, tmp_path, out_mp4, use_cache=False, workers=1, strip_audio=True, render_profile="master")
    assert res.used_originals is True
    st = _probe_video_stream(out_mp4)
    assert st["pix_fmt"] == "yuv420p"
    assert st["color_primaries"] == "bt709"
    assert st["color_transfer"] == "bt709"
    assert st["color_space"] == "bt709"
    rgb = _sample_frame_rgb(out_mp4)
    mean_rgb = rgb.mean(axis=(0, 1))
    assert mean_rgb.max() > 30.0 and (mean_rgb.max() - mean_rgb.min()) > 10.0


def test_master_render_and_export_delivery_use_originals_by_default(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path)
    store.create_project(name="OrigCheck", project_id="origchk", default_fps=30, default_aspect="16:9")
    proj_root = store.resolve_project_root("origchk")

    orig_green = _make_solid_mp4(proj_root / "raw" / "clip1.mp4", color="#00ff00", width=1920, height=1080, fps="30", duration_sec=0.6)
    proxy_red = _make_solid_mp4(proj_root / "proxies" / "clip1.mp4", color="#ff0000", width=1280, height=720, fps="30", duration_sec=0.6)

    idx = ClipsIndex(
        generated_at="2026-12-29T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="clip1",
                media_type="video",
                source_path=str(orig_green),
                proxy_path=str(proxy_red),
                duration_sec=0.6,
                width=1920,
                height=1080,
                display_width=1920,
                display_height=1080,
                orientation="horizontal",
                fps=30.0,
                avg_fps=30.0,
            )
        ],
    )
    (proj_root / "index").mkdir(parents=True, exist_ok=True)
    (proj_root / "index" / "clips_index.json").write_text(idx.model_dump_json(indent=2), encoding="utf-8")

    tl = Timeline(
        name="orig_tl",
        fps=30.0,
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        v1_segments=[VideoSegment(id="s1", clip_id="clip1", in_sec=0.0, out_sec=0.5, layout_mode="fill")],
    )
    store.save_timeline("origchk", "orig_tl", tl, snapshot=False)

    # 1) Direct render_timeline(render_profile="master") defaults to originals (GREEN)
    out_direct = proj_root / "exports" / "direct_master.mp4"
    res_direct = render_timeline(tl, idx, proj_root, out_direct, use_cache=False, workers=1, strip_audio=True, render_profile="master")
    assert res_direct.used_originals is True
    rgb_direct = _sample_frame_rgb(out_direct).mean(axis=(0, 1))
    assert rgb_direct[1] > rgb_direct[0] + 100, f"Master render used proxy instead of original! RGB={rgb_direct}"

    # 2) Direct render_timeline(render_profile="proxy") defaults to proxy (RED)
    out_px = proj_root / "exports" / "direct_proxy.mp4"
    res_px = render_timeline(tl, idx, proj_root, out_px, use_cache=False, workers=1, strip_audio=True, render_profile="proxy")
    assert res_px.used_originals is False
    rgb_px = _sample_frame_rgb(out_px).mean(axis=(0, 1))
    assert rgb_px[0] > rgb_px[1] + 100, f"Proxy render should use proxy! RGB={rgb_px}"

    # 3) MCP tool_export_delivery(outPath=...) in master must use original (GREEN), NOT 720p proxy (RED)
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(tmp_path))
    out_mcp_exp = proj_root / "exports" / "mcp_export_delivery.mp4"
    resp_exp = mcp_server.tool_export_delivery({
        "projectId": "origchk",
        "timelineId": "orig_tl",
        "outPath": str(out_mcp_exp),
        "renderProfile": "master",
        "dualExport": False,
        "useCache": False,
        "stripAudio": True,
        "workers": 1,
    })
    payload_exp = json.loads(resp_exp["content"][0]["text"])
    assert payload_exp["render"]["used_originals"] is True
    rgb_exp = _sample_frame_rgb(out_mcp_exp).mean(axis=(0, 1))
    assert rgb_exp[1] > rgb_exp[0] + 100, f"export_delivery(outPath) used 720p proxy! RGB={rgb_exp}"

    # 4) MCP tool_render_timeline(renderProfile="master") defaults to original (GREEN)
    out_mcp_rt = proj_root / "exports" / "mcp_render_timeline.mp4"
    resp_rt = mcp_server.tool_render_timeline({
        "projectId": "origchk",
        "timelineId": "orig_tl",
        "outPath": str(out_mcp_rt),
        "renderProfile": "master",
        "useCache": False,
        "stripAudio": True,
        "workers": 1,
    })
    payload_rt = json.loads(resp_rt["content"][0]["text"])
    assert payload_rt["used_originals"] is True
    rgb_rt = _sample_frame_rgb(out_mcp_rt).mean(axis=(0, 1))
    assert rgb_rt[1] > rgb_rt[0] + 100, f"render_timeline MCP used 720p proxy! RGB={rgb_rt}"


def test_source_fps_24_25_30_and_match_source_fps(tmp_path: Path) -> None:
    # 1) Canonical source FPS helper
    assert renderer_mod.canonical_source_fps(23.976) == 24
    assert renderer_mod.canonical_source_fps(24.0) == 24
    assert renderer_mod.canonical_source_fps(25.0) == 25
    assert renderer_mod.canonical_source_fps(29.97) == 30
    assert renderer_mod.canonical_source_fps(30.0) == 30
    assert renderer_mod.canonical_source_fps(59.94) == 30

    # 2) Ingest proxy FPS mapping must preserve 23.976/24 fps instead of snapping to 25 fps
    assert ingest_mod.choose_proxy_fps(23.976) == 24.0
    assert ingest_mod.choose_proxy_fps(24.0) == 24.0
    assert ingest_mod.choose_proxy_fps(25.0) == 25.0
    assert ingest_mod.choose_proxy_fps(29.97) == 30.0
    assert ingest_mod.choose_proxy_fps(30.0) == 30.0
    assert ingest_mod.choose_proxy_fps(60.0) == 60.0

    # 3) Render 30 fps timeline with match_source_fps=True against 24 fps source -> 24/1 output
    src_24 = _make_solid_mp4(tmp_path / "src_24.mp4", color="#2255aa", width=640, height=360, fps="24000/1001", duration_sec=0.8)
    clip_24 = ClipEntry(
        clip_id="c24",
        media_type="video",
        source_path=str(src_24),
        duration_sec=0.8,
        width=640,
        height=360,
        display_width=640,
        display_height=360,
        orientation="horizontal",
        fps=23.976,
        avg_fps=23.976,
    )
    idx = ClipsIndex(generated_at="2026-12-29T00:00:00Z", clips=[clip_24])
    tl = Timeline(
        name="fps_tl",
        fps=30.0,
        aspect_ratio="16:9",
        width=640,
        height=360,
        v1_segments=[VideoSegment(id="s1", clip_id="c24", in_sec=0.0, out_sec=0.6, layout_mode="fill")],
    )
    assert renderer_mod.detect_source_fps(tl, idx.by_id()) == 24

    out_match = tmp_path / "match_24.mp4"
    res_m = render_timeline(
        tl, idx, tmp_path, out_match, use_cache=False, workers=1, strip_audio=True,
        render_profile="master", match_source_fps=True,
    )
    assert res_m.fps == 24.0
    assert probe_media_streams(out_match)["r_frame_rate"] == "24/1"

    out_explicit = tmp_path / "explicit_25.mp4"
    res_e = render_timeline(
        tl, idx, tmp_path, out_explicit, use_cache=False, workers=1, strip_audio=True,
        render_profile="master", fps=25,
    )
    assert res_e.fps == 25.0
    assert probe_media_streams(out_explicit)["r_frame_rate"] == "25/1"


def test_optional_uhd_4k_flag_master_and_proxy(tmp_path: Path) -> None:
    src_16x9 = _make_solid_mp4(tmp_path / "s16.mp4", color="#336699", width=640, height=360, fps="24", duration_sec=0.5)
    src_9x16 = _make_solid_mp4(tmp_path / "s9.mp4", color="#996633", width=360, height=640, fps="24", duration_sec=0.5)
    idx = ClipsIndex(
        generated_at="2026-12-29T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="s16", media_type="video", source_path=str(src_16x9), duration_sec=0.5,
                width=640, height=360, display_width=640, display_height=360,
                orientation="horizontal", fps=24.0, avg_fps=24.0,
            ),
            ClipEntry(
                clip_id="s9", media_type="video", source_path=str(src_9x16), duration_sec=0.5,
                width=360, height=640, display_width=360, display_height=640,
                orientation="vertical", fps=24.0, avg_fps=24.0,
            ),
        ],
    )
    tl_16x9 = Timeline(
        name="uhd16", fps=24.0, aspect_ratio="16:9", width=1920, height=1080,
        v1_segments=[VideoSegment(id="s1", clip_id="s16", in_sec=0.0, out_sec=0.4, layout_mode="fill")],
    )
    out_4k_16 = tmp_path / "uhd_16x9.mp4"
    res_16 = render_timeline(
        tl_16x9, idx, tmp_path, out_4k_16, use_cache=False, workers=1, strip_audio=True,
        render_profile="master", uhd_4k=True,
    )
    assert res_16.uhd_4k is True and res_16.width == 3840 and res_16.height == 2160
    p16 = probe_media_streams(out_4k_16)
    assert p16["width"] == 3840 and p16["height"] == 2160

    tl_9x16 = Timeline(
        name="uhd9", fps=24.0, aspect_ratio="9:16", width=1080, height=1920,
        v1_segments=[VideoSegment(id="s1", clip_id="s9", in_sec=0.0, out_sec=0.4, layout_mode="fill")],
    )
    out_4k_9 = tmp_path / "uhd_9x16.mp4"
    res_9 = render_timeline(
        tl_9x16, idx, tmp_path, out_4k_9, use_cache=False, workers=1, strip_audio=True,
        render_profile="master", uhd_4k=True,
    )
    assert res_9.uhd_4k is True and res_9.width == 2160 and res_9.height == 3840
    p9 = probe_media_streams(out_4k_9)
    assert p9["width"] == 2160 and p9["height"] == 3840

    # Proxy ignores uhd_4k flag
    out_px = tmp_path / "uhd_proxy.mp4"
    res_px = render_timeline(
        tl_16x9, idx, tmp_path, out_px, use_cache=False, workers=1, strip_audio=True,
        render_profile="proxy", uhd_4k=True,
    )
    assert res_px.uhd_4k is False and res_px.width == 960 and res_px.height == 540
    ppx = probe_media_streams(out_px)
    assert ppx["width"] == 960 and ppx["height"] == 540
