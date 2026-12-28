"""Tier 1 & Tier 2 tests for CutStudio Cinematic Optical Title Engine (cutstudio/optical_titles.py)."""

from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from cutstudio.inspect import get_ffmpeg_bin
from cutstudio.optical_titles import (
    OPTICAL_TITLE_PRESETS,
    OpticalTitleInstance,
    apply_optical_titles_to_video,
    compute_camera_flow_trajectory,
    refine_depth_occlusion_mask,
    resolve_optical_params,
)
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import probe_media_streams, render_timeline
from cutstudio.schema import ClipEntry, ClipsIndex, OpticalTitleSpec, Timeline, VideoSegment


def test_presets_and_schema_backwards_compat():
    # Eksisterende tidslinje uden v2_optical_titles skal parse uden fejl
    tl_legacy = Timeline(name="legacy", version="v01")
    assert tl_legacy.v2_optical_titles == []

    for preset in ("nfb_optical_print", "emulsion_drift", "emulsion_drift_plus", "sub_luma_watermark"):
        assert preset in OPTICAL_TITLE_PRESETS
        spec = OpticalTitleSpec(
            id=f"ot_{preset}",
            text="still moving",
            start_sec=0.5,
            duration_sec=3.5,
            preset=preset,
        )
        p_full = resolve_optical_params(spec, width=1080)
        p_half = resolve_optical_params(spec, width=540)
        assert p_full.font_size > p_half.font_size
        assert p_full.fade_in_sec <= spec.duration_sec * 0.48 + 1e-6

    # Variant B+ skal have Optima Bold, emulsion_hybrid og bred lokal kontrast-dæmpning <= 0.18
    p_bplus = resolve_optical_params(
        OpticalTitleSpec(id="bp", text="still moving", start_sec=0.0, duration_sec=3.5, preset="emulsion_drift_plus"),
        width=1080,
    )
    assert p_bplus.font_family == "optima_bold"
    assert p_bplus.blend_mode == "emulsion_hybrid"
    assert 0.12 <= p_bplus.contrast_bed_strength <= 0.20
    assert p_bplus.contrast_bed_radius_px >= 40.0
    assert p_bplus.opacity >= 0.88

    # Verificér at bred kontrast-dæmpning i emulsion_hybrid øger lokal kontrast over lys baggrund uden hårde ROI-kanter
    bright_bg = np.full((360, 640, 3), 220, dtype=np.uint8)
    s_no_bed = OpticalTitleSpec(
        id="nobed", text="travel", start_sec=0.0, duration_sec=3.0, preset="emulsion_drift_plus",
        x_ratio=0.5, y_ratio=0.5, contrast_bed_strength=0.0, grain_amount=0.0, gate_weave_px=0.0,
    )
    s_bed = s_no_bed.model_copy(update={"id": "withbed", "contrast_bed_strength": 0.16, "contrast_bed_radius_px": 48.0})
    out_nobed = OpticalTitleInstance(s_no_bed, 640, 360).composite_on_frame(bright_bg, t_sec=1.5, frame_idx=36)
    out_bed = OpticalTitleInstance(s_bed, 640, 360).composite_on_frame(bright_bg, t_sec=1.5, frame_idx=36)
    # Omkring teksten (15 px fra centrum, uden for bogstavkernen) skal baggrunden være diskret dæmpet, men aldrig sort
    min_val = int(out_bed.min())
    assert min_val < 212 and min_val > 165, f"Forventede blid 14-18% kontrast-dæmpning på 220-baggrund, fik min={min_val}"
    assert int(out_nobed.min()) >= 216


def test_per_glyph_stagger_erosion_refraction_ca_and_clean_bounds():
    w, h = 640, 360
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = 32
    bg[:, :, 1] = 68
    bg[:, :, 2] = 128

    spec = OpticalTitleSpec(
        id="ot_stagger",
        text="still moving",
        start_sec=1.0,
        duration_sec=4.0,
        preset="nfb_optical_print",
        font_size=72,
        x_ratio=0.50,
        y_ratio=0.50,
        glyph_order="left_to_right",
        fade_in_sec=1.2,
        fade_out_sec=1.2,
        glyph_stagger_sec=0.75,
        erosion_strength=0.90,
        refraction_strength=4.0,
        chromatic_aberration_px=1.0,
        halation_strength=0.60,
        halation_anisotropy=3.0,
        gate_weave_px=0.4,
    )
    inst = OpticalTitleInstance(spec, w, h)

    # Uden for vinduet: 0.0 pixel-diff
    out_before = inst.composite_on_frame(bg, t_sec=0.95, frame_idx=22)
    out_after = inst.composite_on_frame(bg, t_sec=5.05, frame_idx=121)
    assert np.array_equal(out_before, bg)
    assert np.array_equal(out_after, bg)

    # Tidlig entry (left_to_right): venstre halvdel skal have markant mere energi end højre halvdel
    out_early = inst.composite_on_frame(bg, t_sec=1.28, frame_idx=31)
    diff_early = np.abs(out_early.astype(np.float32) - bg.astype(np.float32)).mean(axis=2)
    left_energy = float(diff_early[:, : w // 2].sum())
    right_energy = float(diff_early[:, w // 2 :].sum())
    assert left_energy > right_energy * 2.0 + 10.0, f"Forventede forskudt venstre->højre entry ({left_energy} vs {right_energy})"

    # Midt-hold: verificér synlig titel + R/B kromatisk aberration + erosion-forskelle
    out_hold = inst.composite_on_frame(bg, t_sec=3.0, frame_idx=72)
    diff_hold = out_hold.astype(np.float32) - bg.astype(np.float32)
    assert float(diff_hold.max()) > 45.0

    # Sammenlign kromatisk aberration > 0 vs 0 på R-B edge-asymmetri
    spec_noca = spec.model_copy(update={"chromatic_aberration_px": 0.0, "grain_amount": 0.0, "halation_strength": 0.0})
    spec_ca = spec.model_copy(update={"chromatic_aberration_px": 1.6, "grain_amount": 0.0, "halation_strength": 0.0})
    out_noca = OpticalTitleInstance(spec_noca, w, h).composite_on_frame(bg, t_sec=3.0, frame_idx=72)
    out_ca = OpticalTitleInstance(spec_ca, w, h).composite_on_frame(bg, t_sec=3.0, frame_idx=72)
    assert float(np.abs(out_ca.astype(np.float32) - out_noca.astype(np.float32)).max()) > 8.0

    # Sammenlign erosion vs flad fade ved delvis ind-fade
    spec_flat = spec.model_copy(update={"erosion_strength": 0.0, "refraction_strength": 0.0, "grain_amount": 0.0})
    spec_erode = spec.model_copy(update={"erosion_strength": 0.95, "refraction_strength": 0.0, "grain_amount": 0.0})
    out_flat = OpticalTitleInstance(spec_flat, w, h).composite_on_frame(bg, t_sec=1.35, frame_idx=32)
    out_erode = OpticalTitleInstance(spec_erode, w, h).composite_on_frame(bg, t_sec=1.35, frame_idx=32)
    assert float(np.abs(out_erode.astype(np.float32) - out_flat.astype(np.float32)).max()) > 12.0


def test_depth_occlusion_hides_title_behind_spire_pillar():
    w, h = 640, 360
    # Blå himmel med mørk kobber-spir-søjle i midten (x=290..350)
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (46, 94, 162)
    frame[:, 290:350] = (44, 88, 72)

    depth_01 = np.zeros((h, w), dtype=np.float32)
    depth_01[:, 290:350] = 0.25

    occ = refine_depth_occlusion_mask(
        depth_01,
        frame,
        threshold=0.06,
        softness=0.02,
        edge_refine=True,
        feather_px=1.0,
    )
    assert float(occ[180, 320]) > 0.92
    assert float(occ[180, 120]) < 0.05

    spec = OpticalTitleSpec(
        id="ot_spire",
        text="still moving",
        start_sec=0.0,
        duration_sec=4.0,
        preset="nfb_optical_print",
        font_size=88,
        x_ratio=0.50,
        y_ratio=0.50,
        occlusion_mode="depth",
        halation_light_wrap=0.0,
        halation_strength=0.0,
        grain_amount=0.0,
        gate_weave_px=0.0,
    )
    inst = OpticalTitleInstance(spec, w, h)
    comp = inst.composite_on_frame(frame, t_sec=2.0, frame_idx=48, occlusion_mask_full=occ)

    diff = np.abs(comp.astype(np.float32) - frame.astype(np.float32)).mean(axis=2)
    # Inde i spirets kerne (x=305..335) skal teksten være helt okkluderet
    spire_core_diff = float(diff[140:220, 305:335].max())
    # I den åbne himmel til venstre og højre for spiret skal teksten være tydeligt synlig
    open_sky_diff = float(max(diff[140:220, 120:260].max(), diff[140:220, 380:520].max()))
    assert spire_core_diff < 1.5, f"Spirets kerne burde okkludere teksten helt, fik max diff={spire_core_diff}"
    assert open_sky_diff > 40.0, f"Teksten burde være synlig i åben himmel, fik max diff={open_sky_diff}"


def test_optical_flow_camera_trajectory_tracks_known_pan():
    rng = np.random.default_rng(1234)
    # Tekstureret 200x320 baggrund der panorerer konstant (+2.0, -1.5) px/frame på 1/4-skala (= +8, -6 px fuld)
    canvas = rng.integers(30, 225, size=(420, 300), dtype=np.uint8)
    # Glat lidt så hjørner/tekstur er realistiske fotografiske detaljer
    pil_c = Image.fromarray(canvas, mode="L").resize((300, 420), Image.Resampling.BILINEAR)
    base = np.asarray(pil_c, dtype=np.uint8)

    frames: list[np.ndarray] = []
    for i in range(10):
        ox = int(round(40 - i * 2.0))
        oy = int(round(40 + i * 1.5))
        frames.append(base[oy : oy + 240, ox : ox + 160].copy())

    traj = compute_camera_flow_trajectory(frames, full_w=640, full_h=960, smooth_sigma=0.0)
    assert len(traj) == 10
    total_dx, total_dy = traj[-1]
    # Forventet ~ (+2 * 9 * 4 = +72 px, -1.5 * 9 * 4 = -54 px)
    assert abs(total_dx - 72.0) < 12.0, f"Optical flow dx afveg for meget: {total_dx}"
    assert abs(total_dy - (-54.0)) < 12.0, f"Optical flow dy afveg for meget: {total_dy}"

    # Centreret ren zoom (1.0 -> 1.15) må IKKE give falsk hjørne-pivot-drift (skal forblive ~0 px i centrum!)
    zoom_frames: list[np.ndarray] = []
    pil_base = Image.fromarray(base, mode="L")
    bw, bh = pil_base.size
    for i in range(10):
        s = 1.0 + 0.15 * (i / 9.0)
        cw, ch = bw / s, bh / s
        x0, y0 = (bw - cw) * 0.5, (bh - ch) * 0.5
        zf = pil_base.resize((160, 240), Image.Resampling.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))
        zoom_frames.append(np.asarray(zf, dtype=np.uint8))
    z_traj = compute_camera_flow_trajectory(zoom_frames, full_w=640, full_h=960, smooth_sigma=0.0)
    z_dx, z_dy = z_traj[-1]
    assert abs(z_dx) < 8.0 and abs(z_dy) < 8.0, f"Centreret zoom gav falsk drift: ({z_dx:.1f}, {z_dy:.1f})"


def test_apply_optical_titles_to_video_and_render_timeline(tmp_path: Path):
    # Opret 1.25s syntetisk 24fps 360x640 video + statisk dybdekort
    src_mp4 = tmp_path / "plate.mp4"
    img_p = tmp_path / "plate.png"
    depth_p = tmp_path / "depth.png"

    plate = np.zeros((640, 360, 3), dtype=np.uint8)
    plate[:, :] = (40, 82, 148)
    plate[:, 155:205] = (46, 90, 74)
    Image.fromarray(plate, mode="RGB").save(img_p)

    d_arr = np.zeros((640, 360), dtype=np.uint8)
    d_arr[:, 155:205] = 80
    Image.fromarray(d_arr, mode="L").save(depth_p)

    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", "24", "-t", "1.25", "-i", str(img_p),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
            str(src_mp4),
        ],
        check=True,
    )

    spec = OpticalTitleSpec(
        id="pilot_test",
        text="still moving",
        start_sec=0.15,
        duration_sec=0.95,
        preset="emulsion_drift",
        x_ratio=0.50,
        y_ratio=0.35,
        occlusion_mode="depth",
        depth_map_path=str(depth_p),
        depth_threshold=0.10,
        optical_flow_lock=True,
    )

    out_mp4 = tmp_path / "optical_out.mp4"
    res = apply_optical_titles_to_video(
        src_mp4,
        out_mp4,
        [spec],
        project_root=tmp_path,
        copy_audio=False,
        cache_dir=tmp_path / ".cache",
    )
    assert out_mp4.exists()
    assert res["frames"] == 30
    assert res["titles_rendered"] == ["pilot_test"]

    # Verificér også end-to-end Timeline + QA + render_timeline
    idx = ClipsIndex(
        generated_at="2026-12-28T00:00:00Z",
        clips=[
            ClipEntry(
                clip_id="c1",
                media_type="image",
                source_path=str(img_p),
                duration_sec=5.0,
                width=360,
                height=640,
                display_width=360,
                display_height=640,
                orientation="vertical",
                fps=24.0,
                avg_fps=24.0,
            )
        ],
    )
    tl = Timeline(
        name="opt_tl",
        version="v01",
        fps=24.0,
        aspect_ratio="9:16",
        width=360,
        height=640,
        v1_segments=[
            VideoSegment(id="s1", clip_id="c1", in_sec=0.0, out_sec=1.25, layout_mode="fill", use_source_audio=False)
        ],
        v2_optical_titles=[spec],
    )
    qa = validate_timeline_qa(tl, idx, tmp_path, check_music_silence=False)
    assert qa.ok and qa.error_count == 0, qa.issues

    tl_mp4 = tmp_path / "tl_out.mp4"
    render_timeline(tl, idx, tmp_path, tl_mp4, use_cache=False, workers=1, strip_audio=True, render_profile="proxy")
    probed = probe_media_streams(tl_mp4)
    assert abs(probed["duration_sec"] - 1.25) <= 0.08
