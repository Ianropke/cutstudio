"""CutStudio v2.8.0 tests (Milestone 1): render_profile ('proxy' | 'master') & cutstudio_seg_v6_profile."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import make_synthetic_video
import cutstudio.cache as cache_mod
import cutstudio.renderer as renderer_mod
from cutstudio.cache import compute_segment_cache_key
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    RenderResult,
    Timeline,
    TitleCard,
    VideoSegment,
    WebOverlay,
)
from cutstudio.studio_fabric import ALLOWED_FPS


def test_schema_defaults_and_allowed_fps() -> None:
    assert ALLOWED_FPS == (24, 25, 30)

    rr = RenderResult(
        out_mp4="out.mp4",
        duration_sec=1.0,
        segments_total=1,
        cache_hits=0,
        cache_misses=1,
        elapsed_sec=0.2,
    )
    assert rr.render_profile == "master"

    ov = WebOverlay(id="ov1", start_sec=0.0, duration_sec=1.0, template="builtin://editorial_callout")
    assert ov.render_scale == 2


def test_cache_key_isolation_cutstudio_seg_v6_profile(tmp_path: Path) -> None:
    assert "cutstudio_seg_v7_master_hdr" in inspect.getsource(cache_mod.compute_segment_cache_key)

    vid = make_synthetic_video(tmp_path / "c1.mp4", width=540, height=960, fps=30, duration_sec=1.2)
    clip = ClipEntry(
        clip_id="c1",
        media_type="video",
        source_path="c1.mp4",
        duration_sec=1.2,
        width=540,
        height=960,
        display_width=540,
        display_height=960,
        orientation="vertical",
        fps=30.0,
        avg_fps=30.0,
    )
    idx = ClipsIndex(generated_at="2026-12-25T00:00:00Z", clips=[clip])
    seg = VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=0.8)
    tl = Timeline(
        name="cache_iso",
        fps=30.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[seg],
    )

    k_proxy = compute_segment_cache_key(seg, clip, tl, {"c1": clip}, tmp_path, False, render_profile="proxy")
    k_master = compute_segment_cache_key(seg, clip, tl, {"c1": clip}, tmp_path, False, render_profile="master")
    assert k_proxy != k_master

    # Behavioral cache isolation across render_timeline calls
    r_px1 = render_timeline(tl, idx, tmp_path, tmp_path / "px1.mp4", use_cache=True, render_profile="proxy")
    assert r_px1.render_profile == "proxy" and r_px1.cache_misses == 1

    r_px2 = render_timeline(tl, idx, tmp_path, tmp_path / "px2.mp4", use_cache=True, render_profile="proxy")
    assert r_px2.render_profile == "proxy" and r_px2.cache_hits == 1 and r_px2.cache_misses == 0

    r_ma1 = render_timeline(tl, idx, tmp_path, tmp_path / "ma1.mp4", use_cache=True, render_profile="master")
    assert r_ma1.render_profile == "master" and r_ma1.cache_misses == 1


def test_render_timeline_proxy_9x16_master_and_16x9(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vid_9x16 = make_synthetic_video(tmp_path / "v_9x16.mp4", width=540, height=960, fps=30, duration_sec=1.2)
    vid_16x9 = make_synthetic_video(tmp_path / "v_16x9.mp4", width=640, height=360, fps=24, duration_sec=1.2)
    idx = ClipsIndex(
        generated_at="2026-12-25T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="v_9x16",
                media_type="video",
                source_path=vid_9x16.name,
                duration_sec=1.2,
                width=540,
                height=960,
                display_width=540,
                display_height=960,
                orientation="vertical",
                fps=30.0,
                avg_fps=30.0,
            ),
            ClipEntry(
                clip_id="v_16x9",
                media_type="video",
                source_path=vid_16x9.name,
                duration_sec=1.2,
                width=640,
                height=360,
                display_width=640,
                display_height=360,
                orientation="horizontal",
                fps=24.0,
                avg_fps=24.0,
            ),
        ],
    )

    tl_9x16 = Timeline(
        name="proxy_9x16",
        fps=30.0,
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        v1_segments=[VideoSegment(id="s1", clip_id="v_9x16", in_sec=0.0, out_sec=0.8)],
        v2_titles=[
            TitleCard(
                id="tc1",
                start_sec=0.0,
                duration_sec=0.5,
                title="PROXY CARD",
                subtitle="Sub Line",
                title_size=72,
                subtitle_size=36,
                transparent_overlay=True,
            )
        ],
        v2_overlays=[
            WebOverlay(
                id="ov1",
                start_sec=0.0,
                duration_sec=0.5,
                template="builtin://editorial_callout",
                props={"kicker": "CUT", "title": "Proxy Overlay", "staticAtStart": True},
                safe_box=[80, 300, 950, 1450],
                render_scale=2,
            )
        ],
    )

    ov_calls: list[dict[str, Any]] = []
    title_calls: list[dict[str, Any]] = []
    orig_ov = renderer_mod.render_web_overlay_sequence
    orig_title = renderer_mod.render_title_card_png

    def _spy_ov(*args: Any, **kwargs: Any) -> dict[str, Any]:
        ov_calls.append({"args": args, "kwargs": kwargs})
        return orig_ov(*args, **kwargs)

    def _spy_title(card: TitleCard, width: int, height: int, out_png: Path) -> Path:
        title_calls.append(
            {
                "width": width,
                "height": height,
                "title_size": card.title_size,
                "subtitle_size": card.subtitle_size,
            }
        )
        return orig_title(card, width, height, out_png)

    monkeypatch.setattr(renderer_mod, "render_web_overlay_sequence", _spy_ov)
    monkeypatch.setattr(renderer_mod, "render_title_card_png", _spy_title)

    # 1) 9:16 Proxy -> 540x960 @ 15 fps, render_scale=1, TitleCard scaled proportionally
    proxy_mp4 = tmp_path / "out_9x16_proxy.mp4"
    res_px = render_timeline(tl_9x16, idx, tmp_path, proxy_mp4, render_profile="proxy")
    assert res_px.render_profile == "proxy"
    probe_px = probe_media_streams(proxy_mp4)
    assert probe_px["width"] == 540 and probe_px["height"] == 960
    assert probe_px["r_frame_rate"] == "15/1"

    assert len(ov_calls) == 1
    assert ov_calls[0]["kwargs"].get("width") == 540 and ov_calls[0]["kwargs"].get("height") == 960
    assert int(ov_calls[0]["kwargs"].get("fps", 0)) == 15
    assert ov_calls[0]["kwargs"].get("render_scale") == 1

    assert len(title_calls) == 1
    assert title_calls[0]["width"] == 540 and title_calls[0]["height"] == 960
    assert title_calls[0]["title_size"] == 36 and title_calls[0]["subtitle_size"] == 18

    # Input Timeline object must remain unmutated in authoring coordinates
    assert tl_9x16.width == 1080 and tl_9x16.height == 1920 and tl_9x16.fps == 30.0
    assert tl_9x16.v2_titles[0].title_size == 72 and tl_9x16.v2_overlays[0].safe_box == [80, 300, 950, 1450]

    # 2) 9:16 Master -> 1080x1920 @ 30 fps, render_scale=2
    master_mp4 = tmp_path / "out_9x16_master.mp4"
    res_ma = render_timeline(tl_9x16, idx, tmp_path, master_mp4, render_profile="master")
    assert res_ma.render_profile == "master"
    probe_ma = probe_media_streams(master_mp4)
    assert probe_ma["width"] == 1080 and probe_ma["height"] == 1920
    assert probe_ma["r_frame_rate"] == "30/1"

    assert len(ov_calls) == 2
    assert ov_calls[1]["kwargs"].get("width") == 1080 and ov_calls[1]["kwargs"].get("height") == 1920
    assert int(ov_calls[1]["kwargs"].get("fps", 0)) == 30
    assert ov_calls[1]["kwargs"].get("render_scale") == 2

    assert len(title_calls) == 2
    assert title_calls[1]["width"] == 1080 and title_calls[1]["height"] == 1920
    assert title_calls[1]["title_size"] == 72 and title_calls[1]["subtitle_size"] == 36

    # 3) 16:9 Proxy -> 960x540 @ 15 fps
    tl_16x9 = Timeline(
        name="proxy_16x9",
        fps=24.0,
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        v1_segments=[VideoSegment(id="s1", clip_id="v_16x9", in_sec=0.0, out_sec=0.8)],
    )
    proxy_16x9_mp4 = tmp_path / "out_16x9_proxy.mp4"
    res_16x9 = render_timeline(tl_16x9, idx, tmp_path, proxy_16x9_mp4, render_profile="proxy")
    assert res_16x9.render_profile == "proxy"
    probe_16x9 = probe_media_streams(proxy_16x9_mp4)
    assert probe_16x9["width"] == 960 and probe_16x9["height"] == 540
    assert probe_16x9["r_frame_rate"] == "15/1"
