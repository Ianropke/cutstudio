"""Tier 1 & Tier 2 hermetiske tests for CutStudio portal_chain (Infinite Portal Zoom)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from cutstudio.portal_chain import (
    SlidingWindowImageCache,
    VideoNodeReader,
    apply_depth_parallax_25d,
    apply_portal_post_fx,
    check_portal_cover_bounds,
    composite_portal_frame,
    composite_portal_frame_at_depth,
    compute_child_fade_window,
    compute_effective_node_depths,
    compute_node_depths,
    compute_node_times,
    compute_parent_view_and_portal_screen,
    eval_depth_at_time,
    eval_depth_velocity_at_time,
    eval_video_tail_warp,
    extract_gate3_transition_strips,
    project_portal_to_cover_frame,
    render_portal_preflight_sheet,
    render_portal_transition_strip,
    resolve_active_nodes,
)
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    PortalBeatPulse,
    PortalChainConfig,
    PortalDepthCurve,
    PortalMemoryConfig,
    PortalNode,
    PortalPostFxConfig,
    PortalReflectionConfig,
    PortalSpec,
    Timeline,
)


def _make_photo(path: Path, size: tuple[int, int], bg: tuple[int, int, int], accent: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(im)
    w, h = size
    # Tydeligt geometrisk mønster så zoom, retlinethed og refleksion kan verificeres kvantitativt
    draw.rectangle((w * 0.1, h * 0.1, w * 0.9, h * 0.9), outline=accent, width=6)
    draw.ellipse((w * 0.35, h * 0.35, w * 0.65, h * 0.65), fill=accent)
    im.save(path)
    return path


def _make_index(project_root: Path, photos: list[tuple[str, Path, tuple[int, int]]]) -> ClipsIndex:
    clips = []
    for cid, p, (w, h) in photos:
        rel = str(p.relative_to(project_root))
        clips.append(
            ClipEntry(
                clip_id=cid,
                media_type="image",
                source_path=rel,
                duration_sec=10.0,
                width=w,
                height=h,
                display_width=w,
                display_height=h,
                orientation="horizontal" if w >= h else "vertical",
                fps=24.0,
                avg_fps=24.0,
            )
        )
    return ClipsIndex(generated_at="2026-12-27T11:00:00Z", clips=clips)


def test_exponential_depth_and_beat_pulse_monotonic() -> None:
    nodes = [
        PortalNode(id="n1", clip_id="c1", portal=PortalSpec(portal_scale=0.25)),
        PortalNode(id="n2", clip_id="c2", portal=PortalSpec(portal_scale=0.25)),
        PortalNode(id="n3", clip_id="c3", portal=None),
    ]
    depths = compute_node_depths(nodes)
    assert depths == pytest.approx([0.0, 2.0, 4.0], abs=1e-6)

    curve = PortalDepthCurve(
        easing="linear_log",
        intro_hold_sec=0.5,
        outro_ma_hold_sec=0.5,
        beat_pulse=PortalBeatPulse(enabled=True, bpm=84.0, amplitude=0.10),
    )
    times = compute_node_times(nodes, depths, 11.0, curve)
    assert times == pytest.approx([0.5, 5.5, 10.5], abs=1e-6)

    # Intro hold & outro Ma-hold
    assert eval_depth_at_time(0.0, times, depths, curve) == pytest.approx(0.0)
    assert eval_depth_at_time(0.4, times, depths, curve) == pytest.approx(0.0)
    assert eval_depth_at_time(10.6, times, depths, curve) == pytest.approx(4.0)
    assert eval_depth_at_time(11.0, times, depths, curve) == pytest.approx(4.0)

    # Monoton fremdrift trods beat-puls (kameraet stopper aldrig eller går baglæns)
    ts = np.linspace(0.5, 10.5, 241)
    zs = [eval_depth_at_time(float(t), times, depths, curve) for t in ts]
    diffs = np.diff(zs)
    assert float(diffs.min()) > 0.0, f"Dybdekurve faldt baglæns under beat-puls: min diff={diffs.min()}"


def test_off_center_pivot_collinear_and_no_black_borders() -> None:
    ax, ay, p_scale = 0.22, 0.78, 0.20
    s_target = 1.0 / p_scale
    vx = 0.5 - ax
    vy = 0.5 - ay
    v_len = math.hypot(vx, vy)

    for u in np.linspace(0.0, 1.0, 50):
        s = 2.0 ** (u * math.log2(s_target))
        cx, cy, px, py = compute_parent_view_and_portal_screen(ax, ay, p_scale, s)
        # 1. Ingen sorte kanter: udsnittet forbliver strengt inden for [0, 1]^2
        half = 0.5 / s
        assert cx - half >= -1e-6 and cx + half <= 1.0 + 1e-6
        assert cy - half >= -1e-6 and cy + half <= 1.0 + 1e-6

        # 2. Retlinet bevægelse mod (0.5, 0.5): vinkelret afstand til linjen < 0.0005 (~< 0.5 px ved 1080p)
        cross = abs((px - ax) * vy - (py - ay) * vx) / v_len
        assert cross < 5e-4, f"Portal svingede i en bue (afvigelse={cross:.6f}) ved s={s:.3f}"

    # Ved slutzoom sidder portalen præcis i centrum (0.5, 0.5)
    _, _, px_end, py_end = compute_parent_view_and_portal_screen(ax, ay, p_scale, s_target)
    assert px_end == pytest.approx(0.5, abs=1e-4)
    assert py_end == pytest.approx(0.5, abs=1e-4)


def test_sliding_window_cache_enforces_max_3_resident_layers(tmp_path: Path) -> None:
    photos = []
    for i in range(8):
        p = _make_photo(tmp_path / f"p{i}.png", (640, 360), (20 * i, 40, 120), (240, 180, 60))
        photos.append((f"n{i}", p))

    cache = SlidingWindowImageCache(max_resident=3, max_long_edge=640, target_aspect=(320, 180))
    try:
        for k in range(len(photos) - 1):
            cache.get(photos[k][0], photos[k][1])
            cache.get(photos[k + 1][0], photos[k + 1][1])
            if k + 2 < len(photos):
                cache.get(photos[k + 2][0], photos[k + 2][1])
            assert len(cache.current_keys()) <= 3
        stats = cache.stats()
        assert stats["peak_resident"] <= 3
        assert stats["evictions"] >= 5
    finally:
        cache.close_all()
        assert cache.stats()["current_resident"] == 0


def test_macro_bridge_skipped_in_animatic_and_reflection_fx(tmp_path: Path) -> None:
    p1 = _make_photo(tmp_path / "raw" / "p1.png", (640, 360), (20, 20, 40), (220, 50, 50))
    p_macro = _make_photo(tmp_path / "raw" / "p_macro.png", (640, 360), (40, 80, 40), (255, 255, 255))
    p2 = _make_photo(tmp_path / "raw" / "p2.png", (640, 360), (200, 160, 40), (40, 90, 220))
    idx = _make_index(tmp_path, [("c1", p1, (640, 360)), ("cm", p_macro, (640, 360)), ("c2", p2, (640, 360))])

    cfg = PortalChainConfig(
        duration_sec=2.0,
        skip_macro_bridges_in_proxy=True,
        post_fx=PortalPostFxConfig(grain_amount=0.04, halation_amount=0.25, vignette_amount=0.20, color_bridge_strength=0.3),
        nodes=[
            PortalNode(
                id="p1",
                clip_id="c1",
                role="photo",
                portal=PortalSpec(
                    anchor_x=0.35,
                    anchor_y=0.45,
                    portal_scale=0.25,
                    reflection_blend=PortalReflectionConfig(enabled=True, mode="screen", min_opacity=0.35),
                ),
            ),
            PortalNode(
                id="m1",
                clip_id="cm",
                role="macro_bridge",
                optional_in_animatic=True,
                portal=PortalSpec(anchor_x=0.5, anchor_y=0.5, portal_scale=0.25),
            ),
            PortalNode(id="p2", clip_id="c2", role="photo", portal=None),
        ],
    )

    full_nodes = resolve_active_nodes(cfg, skip_macro_bridges=False)
    animatic_nodes = resolve_active_nodes(cfg, skip_macro_bridges=True)
    assert [n.id for n in full_nodes] == ["p1", "m1", "p2"]
    assert [n.id for n in animatic_nodes] == ["p1", "p2"]

    # Verificér at post-FX (halation + korn + vignet) ændrer billedet deterministisk
    cache = SlidingWindowImageCache(max_resident=3, max_long_edge=640, target_aspect=(320, 180))
    try:
        depths = compute_node_depths(animatic_nodes)
        times = compute_node_times(animatic_nodes, depths, 2.0, cfg.depth_curve)
        f_a = composite_portal_frame(1.0, 12, animatic_nodes, times, depths, cfg, idx.by_id(), tmp_path, cache, 320, 180, proxy_fast=False)
        f_b = composite_portal_frame(1.0, 12, animatic_nodes, times, depths, cfg, idx.by_id(), tmp_path, cache, 320, 180, proxy_fast=False)
        assert f_a.shape == (180, 320, 3)
        assert np.array_equal(f_a, f_b), "Skærmrums-FX skal være deterministisk for samme frame_idx"
        f_clean = apply_portal_post_fx(np.full((64, 64, 3), 240, dtype=np.uint8), 1, cfg.post_fx, proxy_fast=True)
        f_fx = apply_portal_post_fx(np.full((64, 64, 3), 240, dtype=np.uint8), 1, cfg.post_fx, proxy_fast=False)
        assert not np.array_equal(f_clean, f_fx)
    finally:
        cache.close_all()


def test_render_timeline_portal_chain_dual_aspect_qa_and_sheets(tmp_path: Path) -> None:
    p1 = _make_photo(tmp_path / "raw" / "p1.png", (800, 600), (30, 40, 70), (240, 190, 90))
    p2 = _make_photo(tmp_path / "raw" / "p2.png", (800, 600), (70, 30, 50), (120, 230, 180))
    p3 = _make_photo(tmp_path / "raw" / "p3.png", (800, 600), (25, 65, 45), (240, 110, 110))
    idx = _make_index(
        tmp_path,
        [("c1", p1, (800, 600)), ("c2", p2, (800, 600)), ("c3", p3, (800, 600))],
    )

    # Projektion fra 4:3 til 9:16 skal bevare centrerede portaler og skalere bredde-fraktion korrekt
    ax_p, ay_p, sc_p = project_portal_to_cover_frame(800, 600, 1080, 1920, 0.5, 0.5, 0.20)
    assert ax_p == pytest.approx(0.5, abs=1e-4)
    assert ay_p == pytest.approx(0.5, abs=1e-4)
    assert sc_p > 0.20

    cfg = PortalChainConfig(
        duration_sec=1.5,
        memory=PortalMemoryConfig(max_resident_layers=3, max_source_long_edge_px=1280),
        nodes=[
            PortalNode(id="p1", clip_id="c1", portal=PortalSpec(anchor_x=0.05, anchor_y=0.5, portal_scale=0.15)),
            PortalNode(id="p2", clip_id="c2", portal=PortalSpec(anchor_x=0.55, anchor_y=0.45, portal_scale=0.25)),
            PortalNode(id="p3", clip_id="c3", portal=None),
        ],
    )

    tl_16x9 = Timeline(name="portal_demo", version="v01", fps=24.0, aspect_ratio="16:9", portal_chain=cfg)
    tl_9x16 = Timeline(name="portal_demo_9x16", version="v01", fps=24.0, aspect_ratio="9:16", portal_chain=cfg)

    # QA fanger både høj opskalering (>5x) og kant-nærhed (<8%)
    qa = validate_timeline_qa(tl_16x9, idx, tmp_path)
    codes = {i.code for i in qa.issues}
    assert "portal_high_upscale" in codes
    assert "portal_edge_proximity" in codes
    assert qa.error_count == 0

    # 0-credit Proxy Animatic i både 16:9 og 9:16
    out_16 = tmp_path / "exports" / "demo_16x9.mp4"
    out_9 = tmp_path / "exports" / "demo_9x16.mp4"
    res_16 = render_timeline(tl_16x9, idx, tmp_path, out_16, render_profile="proxy", strip_audio=True)
    res_9 = render_timeline(tl_9x16, idx, tmp_path, out_9, render_profile="proxy", strip_audio=True)
    assert out_16.exists() and out_16.stat().st_size > 1000
    assert out_9.exists() and out_9.stat().st_size > 1000
    assert res_16.width is not None and res_16.height is not None and res_16.width > res_16.height
    assert res_9.width is not None and res_9.height is not None and res_9.height > res_9.width
    info_16 = probe_media_streams(out_16)
    assert info_16["video_streams"] == 1

    # Preflight-sigtekornsark & overgangs-kontaktark
    pre_png = render_portal_preflight_sheet(tl_16x9, idx.by_id(), tmp_path, tmp_path / "exports" / "preflight.png", tile_w=240)
    strip_png = render_portal_transition_strip(tl_16x9, idx.by_id(), tmp_path, tmp_path / "exports" / "transitions.png", tile_w=200)
    assert pre_png.exists() and pre_png.stat().st_size > 500
    assert strip_png.exists() and strip_png.stat().st_size > 500

    # Gate 3 tætte 3 fps overgangs-strips + native-fps seam_metrics.json direkte fra den renderede MP4
    g3 = extract_gate3_transition_strips(out_9, tl_9x16, tmp_path / "exports" / "gate3_strips", sample_fps=3.0, window_sec=0.5, tile_w=144)
    assert g3["transition_count"] == 2
    assert Path(g3["combined_png"]).exists() and Path(g3["combined_png"]).stat().st_size > 500
    seam_json_path = Path(g3["seam_metrics_json"])
    assert seam_json_path.exists()
    seam_data = json.loads(seam_json_path.read_text(encoding="utf-8"))
    assert seam_data["summary"]["transition_count"] == 2
    assert len(seam_data["transitions"]) == 2
    for tr in seam_data["transitions"]:
        assert {"max_abs_dluma", "net_dl", "max_step_mae", "step_bounce_ratio", "luma_gate", "step_bounce_gate", "frames"} <= set(tr.keys())
        assert len(tr["frames"]) >= 4
    for st in g3["strips"]:
        assert Path(st["strip_png"]).exists()
        assert "max_abs_dluma" in st and "max_step_mae" in st


def _make_textured_photo(path: Path, size: tuple[int, int], seed: int) -> Path:
    """Generér høj-kontrast tekstureret foto (striber + cirkler + gradient) så edge-motion og boundary-diff er målbare."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base_c = rng.integers(40, 200, size=3, dtype=np.int32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = (base_c[0] + 60.0 * np.sin(xx * 0.07) + 40.0 * np.cos(yy * 0.05))
    img[:, :, 1] = (base_c[1] + 55.0 * np.cos(xx * 0.05 + yy * 0.04))
    img[:, :, 2] = (base_c[2] + 60.0 * np.sin((xx - yy) * 0.06))
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.rectangle((w * 0.04, h * 0.04, w * 0.96, h * 0.96), outline=(255, 240, 80), width=5)
    draw.ellipse((w * 0.42, h * 0.42, w * 0.58, h * 0.58), fill=(15, 15, 20), outline=(230, 120, 40), width=4)
    im.save(path)
    return path


@pytest.mark.parametrize("aspect,dims", [("9:16", (270, 480)), ("16:9", (480, 270))])
def test_boundary_continuity_and_strict_monotonicity_both_aspects(
    tmp_path: Path, aspect: str, dims: tuple[int, int]
) -> None:
    """Hård regressionstest: 0 snap-back, 0 pop-in, 0 80%-clip og strengt monoton skala i både 9:16 og 16:9."""
    out_w, out_h = dims
    p1 = _make_textured_photo(tmp_path / "raw" / "p1_4x3.png", (800, 600), seed=11)
    m1 = _make_textured_photo(tmp_path / "raw" / "m1_9x16.png", (540, 960), seed=22)
    p2 = _make_textured_photo(tmp_path / "raw" / "p2_3x4.png", (600, 800), seed=33)
    p3 = _make_textured_photo(tmp_path / "raw" / "p3_9x16.png", (540, 960), seed=44)
    idx = _make_index(
        tmp_path,
        [("p1", p1, (800, 600)), ("m1", m1, (540, 960)), ("p2", p2, (600, 800)), ("p3", p3, (540, 960))],
    )
    clips_map = idx.by_id()

    cfg = PortalChainConfig(
        duration_sec=12.0,
        allow_nested_grandchild=False,
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0),
        nodes=[
            PortalNode(
                id="p1", clip_id="p1", role="photo",
                portal=PortalSpec(anchor_x=0.32, anchor_y=0.45, portal_scale=0.14, rotation_deg=8.0, mask_shape="full_dissolve"),
            ),
            PortalNode(
                id="m1", clip_id="m1", role="macro_bridge",
                portal=PortalSpec(
                    anchor_x=0.50, anchor_y=0.50, portal_scale=0.24, mask_shape="circle", feather_px=18.0,
                    reflection_blend=PortalReflectionConfig(enabled=True, mode="screen", min_opacity=0.25),
                ),
            ),
            PortalNode(
                id="p2", clip_id="p2", role="photo",
                portal=PortalSpec(anchor_x=0.55, anchor_y=0.48, portal_scale=0.22, mask_shape="rect", feather_px=14.0),
            ),
            PortalNode(id="p3", clip_id="p3", role="photo", portal=None),
        ],
    )
    nodes = resolve_active_nodes(cfg, skip_macro_bridges=False)
    eff_depths = compute_effective_node_depths(nodes, clips_map, out_w, out_h)

    # 1. Strict monotonicity på projected child_screen_frac i hvert segment (aldrig overshoot > 1.0!)
    for k in range(len(nodes) - 1):
        portal = nodes[k].portal
        assert portal is not None
        clip = clips_map[nodes[k].clip_id]
        _, _, p_scale_eff = project_portal_to_cover_frame(
            clip.display_width, clip.display_height, out_w, out_h,
            portal.anchor_x, portal.anchor_y, portal.portal_scale,
            focus_x=portal.anchor_x, focus_y=portal.anchor_y,
        )
        prev_frac = 0.0
        for u in np.linspace(0.0, 1.0, 25):
            z = eff_depths[k] + float(u) * (eff_depths[k + 1] - eff_depths[k])
            s_k = 2.0 ** (z - eff_depths[k])
            frac = s_k * p_scale_eff
            assert frac >= prev_frac - 1e-6, f"Ikke-monoton portal-skala i {aspect} seg {k}"
            assert frac <= 1.0 + 1e-5, f"Overshoot ({frac:.4f} > 1.0) i {aspect} seg {k} — ville give snap-back!"
            prev_frac = frac
        assert prev_frac == pytest.approx(1.0, abs=1e-4)

    # 2. Boundary continuity over SAMTLIGE node-grænser: Z = z_k - 1e-4 vs Z = z_k + 1e-4
    cache = SlidingWindowImageCache(max_resident=3, max_long_edge=1280, target_aspect=(out_w, out_h))
    try:
        for k in range(1, len(nodes)):
            z_b = eff_depths[k]
            f_before = composite_portal_frame_at_depth(
                z_b - 1e-4, 0, nodes, eff_depths, cfg, clips_map, tmp_path, cache, out_w, out_h, proxy_fast=True
            )
            f_after = composite_portal_frame_at_depth(
                z_b + (0.0 if k == len(nodes) - 1 else 1e-4),
                0, nodes, eff_depths, cfg, clips_map, tmp_path, cache, out_w, out_h, proxy_fast=True
            )
            mean_diff = float(np.abs(f_before.astype(np.float32) - f_after.astype(np.float32)).mean())
            assert mean_diff < 2.5, (
                f"Diskontinuitet/snap-back/pop-in ved node-grænse k={k} ({nodes[k].id}) i {aspect}: "
                f"mean_diff={mean_diff:.2f} (krav < 2.5)"
            )
    finally:
        cache.close_all()


def test_no_freeze_outer_border_during_full_dissolve_and_outro_ease_out(tmp_path: Path) -> None:
    """Verificér ikke-nul bevægelse i ydre billedkant under HELE full_dissolve-vinduet samt ease-out på slutbilledet."""
    out_w, out_h = 270, 480
    p1 = _make_textured_photo(tmp_path / "raw" / "p1.png", (800, 600), seed=101)
    m1 = _make_textured_photo(tmp_path / "raw" / "m1.png", (540, 960), seed=202)
    idx = _make_index(tmp_path, [("p1", p1, (800, 600)), ("m1", m1, (540, 960))])
    clips_map = idx.by_id()

    cfg = PortalChainConfig(
        duration_sec=6.0,
        allow_nested_grandchild=False,
        depth_curve=PortalDepthCurve(outro_ma_hold_sec=1.5, outro_ease_out_scale=0.06),
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0),
        nodes=[
            PortalNode(
                id="p1", clip_id="p1", role="photo",
                portal=PortalSpec(anchor_x=0.35, anchor_y=0.45, portal_scale=0.14, rotation_deg=6.0, mask_shape="full_dissolve"),
            ),
            PortalNode(id="m1", clip_id="m1", role="macro_bridge", portal=None),
        ],
    )
    nodes = resolve_active_nodes(cfg)
    eff_depths = compute_effective_node_depths(nodes, clips_map, out_w, out_h)

    # Maske for ydre 15 % billedkant (skal bevæge sig kontinuerligt under hele full_dissolve!)
    border_mask = np.zeros((out_h, out_w), dtype=bool)
    bh, bw = int(out_h * 0.15), int(out_w * 0.15)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    cache = SlidingWindowImageCache(max_resident=3, max_long_edge=1280, target_aspect=(out_w, out_h))
    try:
        us = np.linspace(0.45, 0.95, 11)
        prev_f = None
        for u in us:
            z = eff_depths[0] + float(u) * (eff_depths[1] - eff_depths[0])
            cur_f = composite_portal_frame_at_depth(
                z, 0, nodes, eff_depths, cfg, clips_map, tmp_path, cache, out_w, out_h, proxy_fast=True
            )
            if prev_f is not None:
                border_diff = float(np.abs(cur_f[border_mask].astype(np.float32) - prev_f[border_mask].astype(np.float32)).mean())
                assert border_diff > 0.5, f"Ydre billedkant frøs under full_dissolve ved u={u:.2f} (diff={border_diff:.3f})"
            prev_f = cur_f

        # Slutbillede har blød ease-out bevægelse (ikke frosset still)
        f_out0 = composite_portal_frame_at_depth(
            eff_depths[-1], 0, nodes, eff_depths, cfg, clips_map, tmp_path, cache, out_w, out_h, proxy_fast=True, outro_progress=0.0
        )
        f_out1 = composite_portal_frame_at_depth(
            eff_depths[-1], 0, nodes, eff_depths, cfg, clips_map, tmp_path, cache, out_w, out_h, proxy_fast=True, outro_progress=1.0
        )
        assert float(np.abs(f_out1.astype(np.float32) - f_out0.astype(np.float32)).mean()) > 1.0
    finally:
        cache.close_all()


def test_dual_aspect_beat_sync_and_strict_bounds_check(tmp_path: Path) -> None:
    """Verificér identiske node-tidskoder på tværs af 16:9 og 9:16 samt bounds-check på 4:3 -> 9:16."""
    nodes = [
        PortalNode(id="n1", clip_id="c1", portal=PortalSpec(anchor_x=0.5, anchor_y=0.5, portal_scale=0.14)),
        PortalNode(id="n2", clip_id="c2", portal=PortalSpec(anchor_x=0.5, anchor_y=0.5, portal_scale=0.22)),
        PortalNode(id="n3", clip_id="c3", portal=None),
    ]
    curve = PortalDepthCurve(intro_hold_sec=1.0, outro_ma_hold_sec=2.0)
    ref_depths = compute_node_depths(nodes)
    times_16 = compute_node_times(nodes, ref_depths, 30.0, curve)
    times_9 = compute_node_times(nodes, ref_depths, 30.0, curve)
    assert times_16 == pytest.approx(times_9, abs=1e-9)

    # 4:3-portal helt ude i kanten med center-focus (focus_x=0.5) falder uden for 9:16 -> fejl!
    oob = check_portal_cover_bounds(4032, 3024, 1080, 1920, ax=0.05, ay=0.5, portal_scale=0.12, focus_x=0.5, focus_y=0.5)
    assert oob is not None
    with pytest.raises(ValueError):
        project_portal_to_cover_frame(
            4032, 3024, 1080, 1920, ax=0.05, ay=0.5, portal_scale=0.12, focus_x=0.5, focus_y=0.5, strict_bounds=True
        )

    # For bred 4:3-portal (0.45 -> > 0.85 i 9:16) fanges også selv med motiv-centrering!
    too_wide = check_portal_cover_bounds(4032, 3024, 1080, 1920, ax=0.5, ay=0.5, portal_scale=0.45)
    assert too_wide is not None


def test_two_layer_fade_gate_bounds_and_occlusion_mask(tmp_path: Path) -> None:
    """Verificér 2-lags-gate (loft <= 0.40, mindst 0.7s blød rampe) samt forgrunds-okklusionsmaske (gelænder)."""
    nodes = [
        PortalNode(id="n1", clip_id="c1", portal=PortalSpec(anchor_x=0.5, anchor_y=0.5, portal_scale=0.33, mask_shape="rect")),
        PortalNode(id="n2", clip_id="c2", portal=PortalSpec(anchor_x=0.5, anchor_y=0.5, portal_scale=0.33, mask_shape="rect")),
        PortalNode(id="n3", clip_id="c3", portal=None),
    ]
    # Selv ved kort dybdespring (store portaler, dz = 1.2) må fade_start aldrig overstige 0.40
    fade_start, fade_span = compute_child_fade_window(1, nodes, dz_seg=1.2, seg_dur_sec=5.0)
    assert fade_start <= 0.40 + 1e-6
    assert fade_span * 5.0 >= 0.70, f"Fade-rampe for kort: {fade_span * 5.0:.2f}s"
    assert fade_start + fade_span <= 0.85 + 1e-6

    # Test forgrunds-okklusionsmaske (hvid horisontal sølvstang midt gennem en blå baggrund over en rød child)
    p_bg = tmp_path / "raw" / "bg.png"
    p_fg = tmp_path / "raw" / "fg.png"
    p_occ = tmp_path / "raw" / "occ.png"
    p_bg.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (270, 480), (20, 40, 220)).save(p_bg)  # Blå forgrund/gelænder
    Image.new("RGB", (270, 480), (230, 30, 30)).save(p_fg)  # Rød child bag gelænder
    occ_im = Image.new("L", (270, 480), 0)
    ImageDraw.Draw(occ_im).rectangle((0, 230, 270, 250), fill=255)  # Horisontal stang ved y=230..250
    occ_im.save(p_occ)

    idx = _make_index(tmp_path, [("c1", p_bg, (270, 480)), ("c2", p_fg, (270, 480))])
    cfg = PortalChainConfig(
        duration_sec=4.0,
        allow_nested_grandchild=False,
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0, tunnel_depth_shadow=0.0),
        nodes=[
            PortalNode(
                id="n1", clip_id="c1",
                portal=PortalSpec(
                    anchor_x=0.5, anchor_y=0.5, portal_scale=0.40, mask_shape="rect", feather_px=2.0,
                    occlusion_mask_path="raw/occ.png",
                ),
            ),
            PortalNode(id="n2", clip_id="c2", portal=None),
        ],
    )
    active = resolve_active_nodes(cfg)
    eff_d = compute_effective_node_depths(active, idx.by_id(), 270, 480)
    cache = SlidingWindowImageCache(max_resident=2, max_long_edge=640, target_aspect=(270, 480))
    try:
        z_mid = 0.5 * (eff_d[0] + eff_d[1])
        frame = composite_portal_frame_at_depth(
            z_mid, 0, active, eff_d, cfg, idx.by_id(), tmp_path, cache, 270, 480, proxy_fast=True
        )
        # På selve stangen (y=240, x=135) skal blå forgrund (B > 180) stadig være synlig FORAN den røde child!
        bar_px = frame[240, 135]
        above_px = frame[210, 135]
        assert bar_px[2] > 180 and bar_px[0] < 60, f"Gelænder-okklusion fejlede på stangen: {bar_px}"
        assert above_px[0] > 180 and above_px[2] < 60, f"Child-portal over stangen burde være rød: {above_px}"
    finally:
        cache.close_all()

    # Test exit_alpha_fade=False: k-1 bevarer 100% fast opacity i hjørnerne ved s_mult=1.8 (ingen tidlig gennemsigtighed)
    cfg_solid = PortalChainConfig(
        duration_sec=4.0,
        allow_nested_grandchild=False,
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0, tunnel_depth_shadow=0.0, foreground_exit_blur_px=0.0),
        nodes=[
            PortalNode(
                id="n1", clip_id="c1",
                portal=PortalSpec(anchor_x=0.5, anchor_y=0.5, portal_scale=0.50, mask_shape="circle", feather_px=2.0, exit_alpha_fade=False),
            ),
            PortalNode(id="n2", clip_id="c2", portal=None),
        ],
    )
    act_s = resolve_active_nodes(cfg_solid)
    eff_s = compute_effective_node_depths(act_s, idx.by_id(), 270, 480)
    cache2 = SlidingWindowImageCache(max_resident=2, max_long_edge=640, target_aspect=(270, 480))
    try:
        # Ved outro_progress=0.15 er s_mult ~ 1.45 -> cirkel-hjørnet ved (5, 5) skal stadig være 100% solid blå forgrund!
        f_exit = composite_portal_frame_at_depth(
            eff_s[-1], 0, act_s, eff_s, cfg_solid, idx.by_id(), tmp_path, cache2, 270, 480, proxy_fast=True, outro_progress=0.15
        )
        corner_px = f_exit[5, 5]
        assert corner_px[2] > 200 and corner_px[0] < 40, f"exit_alpha_fade=False burde holde 100% solid hjørne-opacity: {corner_px}"
    finally:
        cache2.close_all()


def test_c1_hermite_velocity_continuity_and_depth_parallax_25d() -> None:
    """Verificér C1 monoton kubisk Hermite (0 hastighedsknæk ved node-grænser) samt 2.5D dybdeparallakse."""
    times = [0.0, 2.5, 5.5, 8.0]
    depths = [0.0, 2.8, 4.0, 5.0]
    curve = PortalDepthCurve(easing="c1_hermite")

    ts = np.linspace(0.0, 8.0, 401)
    zs = [eval_depth_at_time(float(t), times, depths, curve) for t in ts]
    assert float(np.diff(zs).min()) > 0.0, "c1_hermite skal være strengt monoton"

    # Hastigheds-kontinuitet hen over knudepunkt t=2.5 og t=5.5 (fjerner knækket fra stykkevis lineær!)
    for t_knot in (2.5, 5.5):
        v_left = eval_depth_velocity_at_time(t_knot - 0.005, times, depths, curve)
        v_right = eval_depth_velocity_at_time(t_knot + 0.005, times, depths, curve)
        assert abs(v_left - v_right) < 0.05, f"Hastighedsknæk ved t={t_knot}: {v_left:.3f} vs {v_right:.3f}"

    # 2.5D dybdeparallakse: forgrund (nederst, depth=1.0) skal flytte sig tydeligt mere end baggrund/himmel (øverst, depth=0.0)
    h, w = 160, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(128 + 100 * np.sin(xx * 0.25), 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(128 + 100 * np.cos(yy * 0.25), 0, 255).astype(np.uint8)
    img[:, :, 2] = 90
    depth_01 = np.zeros((h, w), dtype=np.float32)
    depth_01[h // 2 :, :] = 1.0  # Nederste halvdel = nær forgrund, øverste = fjern himmel

    warped = apply_depth_parallax_25d(img, depth_01, progress=1.0, strength=0.04, sway_x=0.01)
    far_diff = float(np.abs(warped[: h // 3].astype(np.float32) - img[: h // 3].astype(np.float32)).mean())
    near_diff = float(np.abs(warped[2 * h // 3 :].astype(np.float32) - img[2 * h // 3 :].astype(np.float32)).mean())
    assert near_diff > far_diff * 1.4, f"2.5D forgrund ({near_diff:.2f}) bør adskille sig mere end fjern himmel ({far_diff:.2f})"


def test_model_a_hybrid_video_bridge_and_post_fx_render(tmp_path: Path) -> None:
    """Hermetisk Tier 2 integrationstest for Model A: live_photo -> video_bridge (crossfade) -> 2.5D depth photo + 16mm grade."""
    import subprocess
    from cutstudio.inspect import get_ffmpeg_bin

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Syntetisk 1.0s live_photo MP4 + 1.0s video_bridge MP4 via FFmpeg testsrc2
    live_mp4 = raw_dir / "live.mp4"
    bridge_mp4 = raw_dir / "bridge.mp4"
    for out_p, src_expr in [
        (live_mp4, "color=c=0x224466:s=270x480:r=24:d=1.2"),
        (bridge_mp4, "testsrc2=size=270x480:rate=24:duration=1.2"),
    ]:
        subprocess.run(
            [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", src_expr,
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_p)],
            check=True,
        )

    photo_p = _make_textured_photo(raw_dir / "finale.png", (270, 480), seed=77)
    depth_p = raw_dir / "finale_depth.png"
    d_arr = np.linspace(0, 255, 480, dtype=np.uint8)[:, None] * np.ones((1, 270), dtype=np.uint8)
    Image.fromarray(d_arr, mode="L").save(depth_p)

    idx = ClipsIndex(
        generated_at="2026-12-27T14:00:00Z",
        clips=[
            ClipEntry(clip_id="c_live", media_type="video", source_path="raw/live.mp4", duration_sec=1.2, width=270, height=480, display_width=270, display_height=480, orientation="vertical", fps=24.0, avg_fps=24.0),
            ClipEntry(clip_id="c_bridge", media_type="video", source_path="raw/bridge.mp4", duration_sec=1.2, width=270, height=480, display_width=270, display_height=480, orientation="vertical", fps=24.0, avg_fps=24.0),
            ClipEntry(clip_id="c_photo", media_type="image", source_path="raw/finale.png", duration_sec=10.0, width=270, height=480, display_width=270, display_height=480, orientation="vertical", fps=24.0, avg_fps=24.0),
        ],
    )

    cfg = PortalChainConfig(
        duration_sec=2.4,
        depth_curve=PortalDepthCurve(easing="c1_hermite", outro_match_velocity=True),
        post_fx=PortalPostFxConfig(
            resample_quality="lanczos",
            radial_motion_blur=0.6,
            camera_micro_float=0.5,
            film_grade_preset="boc_16mm",
            chromatic_aberration_px=1.2,
            halation_amount=0.14,
            grain_amount=0.025,
            vignette_amount=0.14,
        ),
        nodes=[
            PortalNode(
                id="n_live", clip_id="c_live", role="live_photo", target_time_sec=0.0,
                video_in_sec=0.0, video_out_sec=1.0, video_speed=1.0,
                entry_zoom_scale=1.0, exit_zoom_scale=1.08, zoom_ease="ease_in",
            ),
            PortalNode(
                id="n_bridge", clip_id="c_bridge", role="video_bridge", target_time_sec=0.8,
                video_in_sec=0.0, video_out_sec=1.0, video_speed=1.0, crossfade_in_sec=0.16,
            ),
            PortalNode(
                id="n_finale", clip_id="c_photo", role="photo", target_time_sec=1.6,
                depth_map_path="raw/finale_depth.png", depth_parallax_strength=0.035,
                entry_zoom_scale=1.0, exit_zoom_scale=1.06, zoom_ease="ease_out", crossfade_in_sec=0.18,
            ),
        ],
    )
    tl = Timeline(name="model_a_hybrid_test", version="v01", fps=24.0, aspect_ratio="9:16", width=270, height=480, portal_chain=cfg)

    qa = validate_timeline_qa(tl, idx, tmp_path)
    assert qa.error_count == 0, f"Uventede QA-fejl i Model A hybrid-tidslinje: {qa.issues}"

    out_mp4 = tmp_path / "exports" / "model_a_hybrid.mp4"
    res = render_timeline(tl, idx, tmp_path, out_mp4, render_profile="master", strip_audio=True)
    assert out_mp4.exists() and out_mp4.stat().st_size > 2000
    assert res.width == 270 and res.height == 480
    info = probe_media_streams(out_mp4)
    assert info["video_streams"] == 1
    assert info["audio_streams"] == 0
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=pix_fmt,color_space,color_transfer,color_primaries",
            "-of", "default=noprint_wrappers=1", str(out_mp4),
        ],
        capture_output=True, text=True, check=True,
    )
    tags = dict(line.split("=", 1) for line in probe.stdout.strip().splitlines() if "=" in line)
    assert tags.get("pix_fmt") == "yuv420p"
    assert tags.get("color_space") == "bt709"
    assert tags.get("color_transfer") == "bt709"
    assert tags.get("color_primaries") == "bt709"


def test_tail_warp_monotonic_and_zoom_pivot_y_preserves_top_headroom() -> None:
    """Verificér monoton Flow-hale-acceleration (eval_video_tail_warp) og top-forankret zoom_pivot_y."""
    us = np.linspace(0.0, 1.0, 101)
    ws = [eval_video_tail_warp(float(u), tail_speed_mult=2.2, tail_start_frac=0.65) for u in us]
    assert ws[0] == pytest.approx(0.0, abs=1e-6)
    assert ws[-1] == pytest.approx(1.0, abs=1e-6)
    diffs = np.diff(ws)
    assert float(diffs.min()) > 0.0, "Hale-tidskurven skal være strengt monoton"
    # Sluthastigheden skal være tydeligt højere end starthastigheden (~2.2x)
    assert diffs[-1] > diffs[0] * 1.9

    # Top-forankret 2.5D depth-parallax (pivot_y=0.10): top-linjen flytter sig langt mindre end bunden
    h, w = 200, 120
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[10:20, :, :] = 255  # Hvidt "spir" tæt ved toppen (y=10..20)
    img[160:180, :, :] = 200  # Forgrund i bunden
    depth_01 = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)

    w_top = apply_depth_parallax_25d(img, depth_01, progress=1.0, strength=0.03, pivot_y=0.10)
    # Top-spiret (y=10..20) må stadig være fuldt synligt og uberørt af topkanten (y=0..4 forbliver sort!)
    assert float(w_top[0:4, :, :].mean()) < 5.0, "Top-forankret pivot_y=0.10 må bevare ren top-margin over spiret"
    assert float(w_top[8:22, :, :].max()) > 200.0


def test_video_node_reader_display_p3_and_hdr_color_management(tmp_path: Path) -> None:
    """Verificér at VideoNodeReader konverterer Display P3 (smpte432) -> BT.709 men IKKE mørkner standard SDR smpte170m."""
    import subprocess
    from cutstudio.inspect import get_ffmpeg_bin

    p3_mp4 = tmp_path / "live_p3.mp4"
    sdr_mp4 = tmp_path / "flow_sdr.mp4"
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0xCC6633:s=240x320:r=30:d=0.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-bsf:v", "h264_metadata=colour_primaries=12:transfer_characteristics=1:matrix_coefficients=1",
            str(p3_mp4),
        ],
        check=True,
    )
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x808080:s=240x320:r=24:d=0.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-color_trc", "iec61966-2-1", "-colorspace", "smpte170m",
            str(sdr_mp4),
        ],
        check=True,
    )
    reader = VideoNodeReader()
    try:
        prefix_p3 = reader._probe_color_prefix_vf(p3_mp4)
        assert "colorspace=all=bt709:iprimaries=smpte432" in prefix_p3
        frame = reader.get_frame(p3_mp4, 240, 320, 180, 320, 0.1, sequential=False)
        assert frame.shape == (320, 180, 3)
        assert float(frame.mean()) > 40.0

        # Standard SDR (fx Google Flow smpte170m + iec61966-2-1 uden wide-gamut primaries) må IKKE gamma-crushes
        prefix_sdr = reader._probe_color_prefix_vf(sdr_mp4)
        assert prefix_sdr == ""
        sdr_frame = reader.get_frame(sdr_mp4, 240, 320, 180, 320, 0.1, sequential=False)
        assert abs(float(sdr_frame.mean()) - 128.0) < 4.0
    finally:
        reader.close()


def test_crossfade_follow_motion_no_double_zoom_when_entry_gt_one(tmp_path: Path) -> None:
    """Verificér at crossfade_follow_motion bruger relativ zoom (1.0 -> exit/entry) så entry_zoom_scale > 1.0 ikke dobbelt-zoomer."""
    import subprocess
    from cutstudio.inspect import get_ffmpeg_bin
    from cutstudio.portal_chain import composite_portal_frame, compute_effective_node_depths, compute_node_depths, compute_node_times, resolve_active_nodes

    p_img = _make_textured_photo(tmp_path / "raw" / "still.png", (270, 480), seed=55)
    live_mp4 = tmp_path / "raw" / "live.mp4"
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-i", str(p_img), "-t", "1.2", "-r", "24",
            "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(live_mp4),
        ],
        check=True,
    )
    idx = ClipsIndex(
        generated_at="2026-12-28T00:00:00Z",
        clips=[
            ClipEntry(clip_id="v0", media_type="video", source_path="raw/live.mp4", duration_sec=1.2, width=270, height=480, display_width=270, display_height=480, orientation="vertical", fps=24.0, avg_fps=24.0),
            ClipEntry(clip_id="s1", media_type="image", source_path="raw/still.png", duration_sec=10.0, width=270, height=480, display_width=270, display_height=480, orientation="vertical", fps=24.0, avg_fps=24.0),
        ],
    )
    clips_map = idx.by_id()
    cfg = PortalChainConfig(
        duration_sec=2.0,
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0, camera_micro_float=0.0),
        nodes=[
            PortalNode(
                id="n0", clip_id="v0", role="live_photo", target_time_sec=0.0,
                video_in_sec=0.0, video_out_sec=0.8, video_speed=0.8,
                entry_zoom_scale=1.0, exit_zoom_scale=1.12, zoom_ease="linear", crossfade_in_sec=0.0,
            ),
            PortalNode(
                id="n1", clip_id="s1", role="photo", target_time_sec=1.0,
                entry_zoom_scale=1.12, exit_zoom_scale=1.20, zoom_ease="linear",
                crossfade_in_sec=0.10, crossfade_follow_motion=True,
            ),
        ],
    )
    nodes = resolve_active_nodes(cfg)
    times = compute_node_times(nodes, compute_node_depths(nodes), 2.0, cfg.depth_curve)
    eff_depths = compute_effective_node_depths(nodes, clips_map, 270, 480)
    cache = SlidingWindowImageCache(max_resident=3, max_long_edge=1080, target_aspect=(270, 480))
    vr = VideoNodeReader()
    try:
        f_before = composite_portal_frame(0.999, 23, nodes, times, eff_depths, cfg, clips_map, tmp_path, cache, 270, 480, proxy_fast=True, video_reader=vr, sequential_video=False)
        f_at = composite_portal_frame(1.000, 24, nodes, times, eff_depths, cfg, clips_map, tmp_path, cache, 270, 480, proxy_fast=True, video_reader=vr, sequential_video=False)
        diff = float(np.abs(f_before.astype(np.float32) - f_at.astype(np.float32)).mean())
        assert diff < 3.5, f"Dobbelt-zoom hop ved crossfade_follow_motion (entry=1.12): diff={diff:.2f}"
    finally:
        vr.close()
        cache.close_all()


def test_video_node_reader_slowmo_sequential_not_truncated_by_input_t(tmp_path: Path) -> None:
    """Verificér at slow-mo sekventiel pipe placerer -t FØR -i, så hele video_out_sec-intervallet når frem uden tidligt freeze."""
    import subprocess
    from cutstudio.inspect import get_ffmpeg_bin

    # 1.0s video hvor første 0.5s er mørk (rgb=30) og sidste 0.5s er lys (rgb=210)
    dark = tmp_path / "dark.mp4"
    bright = tmp_path / "bright.mp4"
    joined = tmp_path / "joined.mp4"
    lst = tmp_path / "list.txt"
    for out_p, col in [(dark, "0x1E1E1E"), (bright, "0xD2D2D2")]:
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={col}:s=160x160:r=24:d=0.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_p),
            ],
            check=True,
        )
    lst.write_text(f"file '{dark}'\nfile '{bright}'\n", encoding="utf-8")
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined),
        ],
        check=True,
    )

    vr = VideoNodeReader()
    try:
        # 1.0s kildemateriale afspillet ved 0.5x = 2.0s udgangslængde; ved t=1.6s (kilde t=0.8s) SKAL den lyse halvdel (luma>180) være nået!
        # Med -t efter -i ville pipen klippe ved output t=1.08s (kilde t=0.54s) og fryse alt for tidligt.
        last = None
        for idx in range(42):  # 0..1.71s ved 24fps
            last = vr.get_frame(
                joined, 160, 160, 160, 160,
                local_t_sec=idx / 24.0,
                video_in_sec=0.0,
                video_out_sec=1.0,
                video_speed=0.5,
                out_fps=24.0,
                sequential=True,
            )
        assert last is not None and float(last.mean()) > 180.0, f"Slow-mo sekventiel pipe blev afskåret for tidligt (luma={float(last.mean()):.1f})"
    finally:
        vr.close()


def test_per_node_tone_matching_and_symmetric_micro_float_exit(tmp_path: Path) -> None:
    """Verificér per-node luma_offset/contrast_scale samt at camera_micro_float returnerer til 0 px ved u=1.0."""
    from cutstudio.portal_chain import composite_portal_frame, compute_effective_node_depths, compute_node_depths, compute_node_times, resolve_active_nodes

    p1 = tmp_path / "raw" / "mid.png"
    p1.parent.mkdir(parents=True, exist_ok=True)
    # 50% top=90, 50% bund=170 -> mean=130, std=40
    arr = np.zeros((240, 160, 3), dtype=np.uint8)
    arr[:120, :, :] = 90
    arr[120:, :, :] = 170
    Image.fromarray(arr, mode="RGB").save(p1)

    idx = ClipsIndex(
        generated_at="2026-12-28T01:00:00Z",
        clips=[
            ClipEntry(clip_id="s1", media_type="image", source_path="raw/mid.png", duration_sec=5.0, width=160, height=240, display_width=160, display_height=240, orientation="vertical", fps=24.0, avg_fps=24.0),
            ClipEntry(clip_id="s2", media_type="image", source_path="raw/mid.png", duration_sec=5.0, width=160, height=240, display_width=160, display_height=240, orientation="vertical", fps=24.0, avg_fps=24.0),
        ],
    )
    clips_map = idx.by_id()
    cfg = PortalChainConfig(
        duration_sec=2.0,
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0, camera_micro_float=0.8),
        nodes=[
            PortalNode(id="n0", clip_id="s1", role="photo", target_time_sec=0.0, luma_offset=-10.0, contrast_scale=1.20),
            PortalNode(id="n1", clip_id="s2", role="photo", target_time_sec=1.0),
        ],
    )
    nodes = resolve_active_nodes(cfg)
    times = compute_node_times(nodes, compute_node_depths(nodes), 2.0, cfg.depth_curve)
    eff_depths = compute_effective_node_depths(nodes, clips_map, 160, 240)
    cache = SlidingWindowImageCache(max_resident=2, max_long_edge=640, target_aspect=(160, 240))
    try:
        f_end_n0 = composite_portal_frame(0.9999, 23, nodes, times, eff_depths, cfg, clips_map, tmp_path, cache, 160, 240, proxy_fast=True)
        # mean ≈ (130 - 127.5)*1.2 + 127.5 - 10 = 120.5; std ≈ 40 * 1.2 = 48.0
        assert abs(float(f_end_n0.mean()) - 120.5) < 1.5
        assert abs(float(f_end_n0.std()) - 48.0) < 1.5
        # Symmetrisk micro-float exit: grænsen ved y=119/120 må ikke være forskudt ved u=1.0
        assert float(f_end_n0[118].mean()) < 100.0 and float(f_end_n0[122].mean()) > 150.0
    finally:
        cache.close_all()


def test_extract_sequential_node_end_frame_zero_ss_drift(tmp_path: Path) -> None:
    """Verificér at extract_sequential_node_end_frame udtrækker eksakt 0.00-MAE overgangsframe sekventielt uden -ss drift."""
    import subprocess
    from cutstudio.inspect import get_ffmpeg_bin
    from cutstudio.portal_chain import (
        composite_portal_frame,
        compute_effective_node_depths,
        compute_node_depths,
        compute_node_times,
        extract_sequential_node_end_frame,
        resolve_active_nodes,
    )

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # 1.5s bevægelig kildevideo (testsrc2) afspillet ved 0.80x over 1.0s
    live_mp4 = raw_dir / "vfr_like_live.mp4"
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=180x320:rate=30:duration=1.5",
            "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(live_mp4),
        ],
        check=True,
    )
    clip = ClipEntry(
        clip_id="v_live", media_type="video", source_path="raw/vfr_like_live.mp4",
        duration_sec=1.5, width=180, height=320, display_width=180, display_height=320,
        orientation="vertical", fps=30.0, avg_fps=30.0,
    )
    node_live = PortalNode(
        id="n_live", clip_id="v_live", role="live_photo", target_time_sec=0.0,
        video_in_sec=0.1, video_out_sec=1.4, video_speed=0.80,
        entry_zoom_scale=1.0, exit_zoom_scale=1.0,
    )
    anchor_png = raw_dir / "n_live_end_seq.png"
    extracted = extract_sequential_node_end_frame(node_live, clip, 1.0, tmp_path, 180, 320, fps=24.0, out_path=anchor_png)
    assert anchor_png.exists()

    idx = ClipsIndex(
        generated_at="2026-12-28T09:00:00Z",
        clips=[
            clip,
            ClipEntry(
                clip_id="s_ext", media_type="image", source_path="raw/n_live_end_seq.png",
                duration_sec=5.0, width=180, height=320, display_width=180, display_height=320,
                orientation="vertical", fps=24.0, avg_fps=24.0,
            ),
        ],
    )
    clips_map = idx.by_id()
    cfg = PortalChainConfig(
        duration_sec=1.5,
        post_fx=PortalPostFxConfig(grain_amount=0.0, halation_amount=0.0, vignette_amount=0.0, camera_micro_float=0.0),
        nodes=[
            node_live,
            PortalNode(id="n_ext", clip_id="s_ext", role="photo", target_time_sec=1.0, crossfade_in_sec=0.08),
        ],
    )
    nodes = resolve_active_nodes(cfg)
    times = compute_node_times(nodes, compute_node_depths(nodes), 1.5, cfg.depth_curve)
    eff_depths = compute_effective_node_depths(nodes, clips_map, 180, 320)
    cache = SlidingWindowImageCache(max_resident=2, max_long_edge=640, target_aspect=(180, 320))
    vr = VideoNodeReader()
    try:
        # Kør sekventielt hele vejen frem til overgangen ved f=24 (t=1.000s) og f=25 (t=1.0417s)
        f_handoff = None
        for i in range(26):
            fr = composite_portal_frame(
                i / 24.0, i, nodes, times, eff_depths, cfg, clips_map, tmp_path, cache,
                180, 320, proxy_fast=True, video_reader=vr, sequential_video=True,
            )
            if i == 24:
                f_handoff = fr
        assert f_handoff is not None
        mae = float(np.abs(f_handoff.astype(np.float32) - extracted.astype(np.float32)).mean())
        assert mae < 0.01, f"Sekventiel 2.5D-ankerframe burde matche med 0.00 MAE uden -ss drift, fik MAE={mae:.3f}"
    finally:
        vr.close()
        cache.close_all()


def test_extract_gate3_seam_metrics_flags_luma_jump(tmp_path: Path) -> None:
    """Verificér at seam_metrics.json fanger eksponeringshop (luma_gate == FAIL) så film-critic ikke er blind på PNG-strips."""
    import subprocess
    from cutstudio.inspect import get_ffmpeg_bin

    dark = tmp_path / "dark.mp4"
    bright = tmp_path / "bright.mp4"
    joined = tmp_path / "jump.mp4"
    lst = tmp_path / "list.txt"
    for out_p, col in [(dark, "0x323232"), (bright, "0x969696")]:
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={col}:s=180x320:r=24:d=0.6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_p),
            ],
            check=True,
        )
    lst.write_text(f"file '{dark}'\nfile '{bright}'\n", encoding="utf-8")
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined),
        ],
        check=True,
    )
    tl = Timeline(
        name="seam_jump_test",
        version="v01",
        fps=24.0,
        aspect_ratio="9:16",
        width=180,
        height=320,
        portal_chain=PortalChainConfig(
            duration_sec=1.2,
            nodes=[
                PortalNode(id="n0", clip_id="c0", role="video_bridge", target_time_sec=0.0),
                PortalNode(id="n1", clip_id="c1", role="photo", target_time_sec=0.6),
            ],
        ),
    )
    res = extract_gate3_transition_strips(joined, tl, tmp_path / "g3", sample_fps=4.0, window_sec=0.4, tile_w=120)
    data = json.loads(Path(res["seam_metrics_json"]).read_text(encoding="utf-8"))
    assert data["summary"]["luma_fail_count"] == 1
    tr = data["transitions"][0]
    assert tr["luma_gate"] == "FAIL"
    assert tr["abs_max_dluma"] > 50.0
    assert tr["net_dl"] > 50.0
    assert tr["step_bounce_gate"] == "FAIL"
    assert tr["max_step_mae"] > 50.0








