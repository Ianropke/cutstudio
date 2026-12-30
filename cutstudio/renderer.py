"""Kompilér Timeline -> deterministisk 25 fps MP4 via VideoToolbox, content-addressed cache & parallel rendering."""

from __future__ import annotations

import collections
import concurrent.futures
import glob
import hashlib
import json
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from cutstudio.audio_mix import build_speech_filter_chain, sidechain_compress_params, synth_room_tone_wav, synth_sfx_wav
from cutstudio.cache import SegmentCache, compute_segment_cache_key
from cutstudio.direction import normalize_render_profile, resolve_render_target
from cutstudio.ingest import build_hdr_to_sdr_filter
from cutstudio.inspect import resolve_project_path
from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin, h264_encode_args, has_filter
from cutstudio.project_store import resolve_render_cache_root
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    CropBox,
    RenderResult,
    Timeline,
    TitleCard,
    VideoSegment,
    VolumeKeyframe,
    uhd_4k_dimensions,
    validate_timeline_against_index,
)
from cutstudio.studio_fabric import recommended_render_workers, validate_fps
from cutstudio.web_overlay import render_web_overlay_sequence

XFADE_TRANSITION_MAP = {
    "whip_left": "slideleft",
    "whip_right": "slideright",
    "dip_cream": "fadewhite",
    "dissolve": "fade",
    "flash_white": "fadewhite",
    "flash_invert": "fade",
    "dip_black": "fadeblack",
    "zoom_in": "zoomin",
    "smooth_left": "smoothleft",
    "smooth_right": "smoothright",
    "hblur": "hblur",
}


def build_zoom_filter(seg: VideoSegment, tl_dur: float, width: int, height: int, fps: float) -> str:
    """Eksponentiel zoompan-kurve s(t) = s0 * (s1 / s0) ** ease(t) for 1:1 skarp beat-synced zoom."""
    if abs(seg.zoom_start - 1.0) <= 1e-3 and abs(seg.zoom_end - 1.0) <= 1e-3:
        return ""
    n_frames = max(2, int(round(max(0.05, tl_dur) * fps)))
    denom = max(1, n_frames - 1)
    u = f"min(1,on/{denom})"
    ease = seg.zoom_ease
    if ease == "linear":
        ease_expr = u
    elif ease == "ease_in":
        ease_expr = f"pow({u},2)"
    elif ease == "ease_out":
        ease_expr = f"(1-pow(1-{u},2))"
    elif ease in ("punch_in", "punch_out"):
        ease_expr = f"(1-pow(1-{u},4))"
    else:
        ease_expr = f"if(lt({u},0.5),2*pow({u},2),1-2*pow(1-{u},2))"
    ratio = seg.zoom_end / max(0.01, seg.zoom_start)
    z_expr = f"{seg.zoom_start:.4f}*pow({ratio:.6f},{ease_expr})"
    x_expr = f"(iw-iw/zoom)*{seg.zoom_anchor_x:.4f}"
    y_expr = f"(ih-ih/zoom)*{seg.zoom_anchor_y:.4f}"
    return f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={width}x{height}:fps={fps:.3f},setsar=1"


def _eval_zoom_ease(ease: str, u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    if ease == "linear":
        return u
    if ease == "ease_in":
        return u * u
    if ease == "ease_out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if ease in ("punch_in", "punch_out"):
        return 1.0 - ((1.0 - u) ** 4)
    return 2.0 * u * u if u < 0.5 else 1.0 - 2.0 * ((1.0 - u) ** 2)


def _video_encode_args(render_profile: str = "master", bitrate: str = "8M") -> list[str]:
    if normalize_render_profile(render_profile) == "proxy":
        return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p"]
    return h264_encode_args(bitrate=bitrate, crf=18, preset="veryfast")


def _scale_title_card_for_target(card: TitleCard, src_w: int, dst_w: int) -> TitleCard:
    if dst_w == src_w or src_w <= 0:
        return card
    ratio = dst_w / float(src_w)
    updates: dict[str, int] = {}
    if card.title_size is not None:
        updates["title_size"] = max(12, int(round(card.title_size * ratio)))
    if card.subtitle_size is not None:
        updates["subtitle_size"] = max(10, int(round(card.subtitle_size * ratio)))
    return card.model_copy(update=updates) if updates else card


def scale_web_overlay_safe_box(
    safe_box: list[int] | None,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> list[int] | None:
    if not safe_box or len(safe_box) != 4:
        return safe_box
    if (dst_w, dst_h) == (src_w, src_h) or src_w <= 0 or src_h <= 0:
        return list(safe_box)
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    return [
        int(round(safe_box[0] * sx)),
        int(round(safe_box[1] * sy)),
        int(round(safe_box[2] * sx)),
        int(round(safe_box[3] * sy)),
    ]


def _eval_overlay_ease(ease: str, u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    low = str(ease or "linear").strip().lower()
    if low in ("ease_out", "easeout"):
        return 1.0 - (1.0 - u) * (1.0 - u)
    if low in ("ease_in_out", "easeinout"):
        return 2.0 * u * u if u < 0.5 else 1.0 - 2.0 * ((1.0 - u) ** 2)
    return u


def _interp_overlay_transform(ov: dict[str, Any], t_sec: float, tl_dur: float, W: int, H: int) -> dict[str, float]:
    t_start = float(ov.get("t_start", 0.0) or 0.0)
    t_end = float(ov["t_end"]) if ov.get("t_end") is not None else tl_dur
    raw_kfs = ov.get("keyframes")
    pts: list[dict[str, float | str]] = []
    if isinstance(raw_kfs, list) and raw_kfs:
        for kf in raw_kfs:
            if not isinstance(kf, dict):
                continue
            kt = float(kf.get("t_sec", kf.get("t", 0.0)) or 0.0)
            pts.append({
                "t": kt,
                "x": float(kf.get("x", 0.5) if kf.get("x") is not None else 0.5),
                "y": float(kf.get("y", 0.5) if kf.get("y") is not None else 0.5),
                "scale": float(kf.get("scale", 1.0) or 1.0),
                "rot": float(kf.get("rotation_deg", kf.get("rot", 0.0)) or 0.0),
                "opacity": max(0.0, min(1.0, float(kf.get("opacity", 1.0) if kf.get("opacity") is not None else 1.0))),
                "ease": str(kf.get("ease") or ov.get("easing") or "linear"),
            })
        pts.sort(key=lambda p: float(p["t"]))
    else:
        ts = dict(ov.get("transform_start") or {})
        te = dict(ov.get("transform_end") or ts)
        ease_n = str(ov.get("easing") or "linear")
        pts = [
            {
                "t": t_start,
                "x": float(ts.get("x", 0.5) if ts.get("x") is not None else 0.5),
                "y": float(ts.get("y", 0.5) if ts.get("y") is not None else 0.5),
                "scale": float(ts.get("scale", 1.0) or 1.0),
                "rot": float(ts.get("rotation_deg", ts.get("rot", 0.0)) or 0.0),
                "opacity": max(0.0, min(1.0, float(ts.get("opacity", 1.0) if ts.get("opacity") is not None else 1.0))),
                "ease": "linear",
            },
            {
                "t": max(t_start, t_end),
                "x": float(te.get("x", 0.5) if te.get("x") is not None else 0.5),
                "y": float(te.get("y", 0.5) if te.get("y") is not None else 0.5),
                "scale": float(te.get("scale", 1.0) or 1.0),
                "rot": float(te.get("rotation_deg", te.get("rot", 0.0)) or 0.0),
                "opacity": max(0.0, min(1.0, float(te.get("opacity", 1.0) if te.get("opacity") is not None else 1.0))),
                "ease": ease_n,
            },
        ]

    if t_sec <= float(pts[0]["t"]):
        cur = pts[0]
    elif t_sec >= float(pts[-1]["t"]):
        cur = pts[-1]
    else:
        cur = pts[-1]
        for a, b in zip(pts, pts[1:]):
            ta, tb = float(a["t"]), float(b["t"])
            if ta <= t_sec <= tb:
                eu = _eval_overlay_ease(str(b["ease"]), (t_sec - ta) / max(1e-4, tb - ta))
                cur = {
                    "x": float(a["x"]) + (float(b["x"]) - float(a["x"])) * eu,
                    "y": float(a["y"]) + (float(b["y"]) - float(a["y"])) * eu,
                    "scale": float(a["scale"]) + (float(b["scale"]) - float(a["scale"])) * eu,
                    "rot": float(a["rot"]) + (float(b["rot"]) - float(a["rot"])) * eu,
                    "opacity": float(a["opacity"]) + (float(b["opacity"]) - float(a["opacity"])) * eu,
                }
                break

    xv, yv = float(cur["x"]), float(cur["y"])
    px = xv * W if -2.0 <= xv <= 2.0 else xv
    py = yv * H if -2.0 <= yv <= 2.0 else yv
    return {
        "px": px,
        "py": py,
        "scale": max(0.05, float(cur["scale"])),
        "rot": float(cur["rot"]),
        "opacity": max(0.0, min(1.0, float(cur["opacity"]))),
    }


def _resolve_cutstudio_overlay_frames(
    ov: dict[str, Any],
    idx_ov: int,
    project_root: Path,
    work_dir: Path,
    W: int,
    H: int,
    fps: float,
) -> list[Path]:
    raw_ref = str(ov.get("_resolved_frames_dir") or ov.get("path") or ov.get("file") or "").strip()
    if not raw_ref and (
        str(ov.get("type") or "").strip().lower() == "motion_pack"
        or ov.get("motionPackId")
        or ov.get("motion_pack")
    ):
        from cutstudio.motion_pack import render_motion_pack_sequence

        mp_target = ov.get("motion_pack") or ov.get("motionPackId") or ov.get("packId")
        mp_dir = work_dir / f"ov_mp2_{idx_ov:02d}"
        t_start = float(ov.get("t_start", 0.0) or 0.0)
        t_end = float(ov["t_end"]) if ov.get("t_end") is not None else (t_start + 2.0)
        dur_ms = max(100.0, (t_end - t_start) * 1000.0)
        res = render_motion_pack_sequence(
            mp_target,
            width=W,
            height=H,
            fps=max(1, int(round(fps))),
            duration_ms=dur_ms,
            beat_map=ov.get("beat_map") or ov.get("beatMap"),
            audio_envelopes=ov.get("audio_envelopes") or ov.get("audioEnvelopes"),
            motion_anchor=ov.get("motion_anchor") or ov.get("motionAnchor"),
            prefer_chrome=bool(ov.get("preferChrome", False)),
            out_dir=mp_dir,
            library_root=ov.get("libraryRoot") or ov.get("library_root"),
        )
        return [Path(p) for p in res.get("framePaths", [])]
    if not raw_ref:
        return []
    p = resolve_project_path(project_root, raw_ref)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".webp") and not f.name.startswith("."))
    if "%" in raw_ref:
        parent = resolve_project_path(project_root, str(Path(raw_ref).parent))
        return sorted(Path(f) for f in glob.glob(str(parent / "*.png")))
    if p.is_file():
        if p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
            return [p]
        ov_dir = work_dir / f"ov_rgba_{idx_ov:02d}"
        ov_dir.mkdir(parents=True, exist_ok=True)
        vf = (
            f"fps={fps:.3f},scale={W}:{H}:force_original_aspect_ratio=decrease,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x00000000,format=rgba"
        )
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(p), "-vf", vf, "-pix_fmt", "rgba", str(ov_dir / "frame_%05d.png"),
            ],
            check=True,
        )
        return sorted(ov_dir.glob("frame_*.png"))
    return []


def _composite_overlay_layers_on_rgb(
    base_rgb_bytes: bytes,
    ov_items: list[tuple[dict[str, Any], list[Path]]],
    t_sec: float,
    tl_dur: float,
    W: int,
    H: int,
    fps: float,
    anchor_cache: dict[tuple[str, str], dict[str, Any] | None] | None = None,
) -> bytes:
    if not ov_items:
        return base_rgb_bytes
    canvas = Image.frombytes("RGB", (W, H), base_rgb_bytes).convert("RGBA")
    for ov, frames in ov_items:
        if not frames:
            continue
        t_start = float(ov.get("t_start", 0.0) or 0.0)
        t_end = float(ov["t_end"]) if ov.get("t_end") is not None else tl_dur
        if t_sec < t_start - 1e-4 or t_sec > t_end + 1e-4:
            continue
        ma_ref = ov.get("motion_anchor") or ov.get("motionAnchor")
        if ma_ref:
            from cutstudio.motion_anchor import composite_anchored_layer, resolve_motion_anchor_ref

            lib_arg = ov.get("libraryRoot") or ov.get("library_root")
            cache_k = (str(ma_ref), str(lib_arg or ""))
            if anchor_cache is not None and cache_k in anchor_cache:
                anchor_doc = anchor_cache[cache_k]
            else:
                anchor_doc = resolve_motion_anchor_ref(ma_ref, library_root=lib_arg)
                if anchor_cache is not None:
                    anchor_cache[cache_k] = anchor_doc
            if anchor_doc is not None:
                ov_fps = float(ov.get("fps") or fps)
                f_idx = int(round(max(0.0, t_sec - t_start) * ov_fps))
                f_idx = (f_idx % len(frames)) if bool(ov.get("loop", True)) else min(f_idx, len(frames) - 1)
                with Image.open(frames[f_idx]) as raw_ov:
                    sp = raw_ov.convert("RGBA").copy()
                off_raw = ov.get("offset_xy") or ov.get("offsetXY") or (0.0, 0.0)
                off_xy = (float(off_raw[0]), float(off_raw[1])) if len(off_raw) == 2 else (0.0, 0.0)
                tr_op = float(ov.get("opacity", 1.0) if ov.get("opacity") is not None else 1.0)
                comp_rgb, _ = composite_anchored_layer(
                    canvas.convert("RGB"),
                    sp,
                    anchor_doc,
                    t_sec + float(ov.get("anchor_t_offset_sec", 0.0) or 0.0),
                    offset_xy=off_xy,
                    scale_mult=float(ov.get("scale", 1.0) or 1.0),
                    rotation_offset_deg=float(ov.get("rotation_deg", 0.0) or 0.0),
                    opacity=tr_op,
                )
                canvas = comp_rgb.convert("RGBA")
                continue
        tr = _interp_overlay_transform(ov, t_sec, tl_dur, W, H)
        if tr["opacity"] <= 0.005:
            continue
        ov_fps = float(ov.get("fps") or fps)
        f_idx = int(round(max(0.0, t_sec - t_start) * ov_fps))
        f_idx = (f_idx % len(frames)) if bool(ov.get("loop", True)) else min(f_idx, len(frames) - 1)
        with Image.open(frames[f_idx]) as raw_ov:
            sp = raw_ov.convert("RGBA")
        if bool(ov.get("full_canvas", False)) or (sp.size != (W, H) and abs(sp.size[0] / max(1, sp.size[1]) - W / max(1, H)) < 0.05):
            if sp.size != (W, H):
                sp = sp.resize((W, H), Image.Resampling.LANCZOS)
        sc = tr["scale"]
        if abs(sc - 1.0) > 1e-3:
            nw = max(2, int(round(sp.size[0] * sc)))
            nh = max(2, int(round(sp.size[1] * sc)))
            sp = sp.resize((nw, nh), Image.Resampling.BILINEAR)
        if abs(tr["rot"]) > 0.05:
            sp = sp.rotate(-tr["rot"], resample=Image.Resampling.BILINEAR, expand=True)
        if tr["opacity"] < 0.999:
            a_ch = sp.getchannel("A").point(lambda v: int(v * tr["opacity"]))
            sp.putalpha(a_ch)
        paste_x = int(round(tr["px"] - sp.size[0] * 0.5))
        paste_y = int(round(tr["py"] - sp.size[1] * 0.5))
        canvas.alpha_composite(sp, (paste_x, paste_y))
    return canvas.convert("RGB").tobytes()


def _render_subpixel_zoom_pipe(
    dec_cmd: list[str],
    seg: VideoSegment,
    n_frames: int,
    width: int,
    height: int,
    fps: float,
    seg_out: Path,
    *,
    render_profile: str = "master",
    ov_items: list[tuple[dict[str, Any], list[Path]]] | None = None,
    tl_dur: float = 1.0,
    post_look_filter: str = "",
    bitrate: str = "8M",
) -> None:
    """Frame-eksakt 2-vejs FFmpeg RGB24 pipe til sub-pixel eksponentiel zoom, overlay_layers, beat-stutters og stepped FPS."""
    frame_bytes = width * height * 3
    enc_cmd = [
        get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "pipe:0",
        "-an", "-frames:v", str(n_frames),
    ]
    if post_look_filter:
        enc_cmd += ["-vf", f"{post_look_filter},format=yuv420p"]
    enc_cmd += [*_video_encode_args(render_profile, bitrate), str(seg_out)]
    z0 = max(1.0, float(seg.zoom_start))
    z1 = max(1.0, float(seg.zoom_end))
    ratio = z1 / max(0.01, z0)
    ax = max(0.0, min(1.0, float(seg.zoom_anchor_x)))
    ay = max(0.0, min(1.0, float(seg.zoom_anchor_y)))
    denom = max(1, n_frames - 1)
    has_zoom = abs(z0 - 1.0) > 1e-3 or abs(z1 - 1.0) > 1e-3

    # Precompute stutter map: output frame index -> replay index inside captured stutter window
    stutters = sorted(getattr(seg, "stutter_events", []) or [], key=lambda s: float(s.at_sec))
    active_stutters: list[tuple[int, int, int]] = []
    for st in stutters:
        sf = max(0, min(n_frames - 1, int(round(float(st.at_sec) * fps))))
        wf = max(1, min(12, int(st.window_frames)))
        rp = max(2, min(8, int(st.repeats)))
        active_stutters.append((sf, wf, rp))

    stepped_fps = getattr(seg, "output_stepped_fps", None)
    step_hold = max(1, int(round(fps / float(stepped_fps)))) if (stepped_fps and float(stepped_fps) < fps - 0.5) else 1

    # Optional bounded temporal frame-echo ring buffer (N=2..6 frames, 8 GB RAM-safe)
    echo_cfg = getattr(seg, "frame_echo", None)
    echo_n = max(2, min(6, int(echo_cfg.frames))) if echo_cfg is not None else 0
    echo_decay = max(0.05, min(0.95, float(echo_cfg.decay))) if echo_cfg is not None else 0.65
    echo_mode = str(echo_cfg.blend_mode).lower() if echo_cfg is not None else "screen"
    echo_step = max(1, min(4, int(echo_cfg.step_frames))) if echo_cfg is not None else 1
    echo_ring: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, echo_n * echo_step))

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec.stdout is not None and enc.stdin is not None
    last_raw: bytes | None = None
    held_raw: bytes | None = None
    stutter_bufs: dict[int, list[bytes]] = {}
    anchor_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
    try:
        for i in range(n_frames):
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                if last_raw is None:
                    break
                buf = last_raw
            else:
                last_raw = buf

            # Optional beat-stutter override (captures first `wf` frames and repeats `rp` times deterministically)
            out_buf = buf
            for s_idx, (sf, wf, rp) in enumerate(active_stutters):
                end_f = sf + wf * rp
                if sf <= i < end_f:
                    rel = i - sf
                    cap = stutter_bufs.setdefault(s_idx, [])
                    if rel < wf:
                        cap.append(buf)
                        out_buf = buf
                    elif cap:
                        out_buf = cap[rel % len(cap)]
                    break

            # Optional output stepped FPS (e.g. 10 fps cadence inside 30 fps container)
            if step_hold > 1:
                if i % step_hold == 0 or held_raw is None:
                    held_raw = out_buf
                out_buf = held_raw

            # Apply sub-pixel zoom BEFORE temporal echo so zoom motion itself gets silky Wong Kar-wai trails
            if has_zoom:
                u = i / float(denom)
                e = _eval_zoom_ease(seg.zoom_ease, u)
                z = z0 * (ratio ** e)
                if abs(z - 1.0) > 1e-5:
                    cw = width / z
                    ch = height / z
                    x0 = (width - cw) * ax
                    y0 = (height - ch) * ay
                    im = Image.frombytes("RGB", (width, height), out_buf)
                    zoomed = im.resize((width, height), resample=Image.Resampling.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))
                    out_buf = zoomed.tobytes()

            # Composite hybrid overlay_layers BEFORE echo/look_filter so visual_glue unifies all layers
            if ov_items:
                out_buf = _composite_overlay_layers_on_rgb(
                    out_buf, ov_items, i / max(1.0, fps), tl_dur, width, height, fps, anchor_cache=anchor_cache
                )

            # Optional temporal frame-echo / step-printing blend over bounded ring buffer
            if echo_n >= 2:
                cur_arr = np.frombuffer(out_buf, dtype=np.uint8).reshape((height, width, 3)).astype(np.float32)
                if echo_ring:
                    # Pick every `echo_step`-th historical frame backwards up to `echo_n - 1` ghosts
                    ring_list = list(echo_ring)
                    ghosts: list[np.ndarray] = []
                    idx_back = len(ring_list) - echo_step
                    while idx_back >= 0 and len(ghosts) < (echo_n - 1):
                        ghosts.append(ring_list[idx_back])
                        idx_back -= echo_step
                    if ghosts:
                        if echo_mode == "alpha":
                            acc = cur_arr.copy()
                            w_sum = 1.0
                            for k_g, g_arr in enumerate(ghosts, start=1):
                                wk = echo_decay ** k_g
                                acc += g_arr * wk
                                w_sum += wk
                            blended = acc / w_sum
                        elif echo_mode == "lighten":
                            blended = cur_arr.copy()
                            for k_g, g_arr in enumerate(ghosts, start=1):
                                blended = np.maximum(blended, g_arr * (echo_decay ** k_g))
                        else:
                            # "screen"
                            b_norm = cur_arr / 255.0
                            for k_g, g_arr in enumerate(ghosts, start=1):
                                wk = (echo_decay ** k_g) * 0.72
                                b_norm = 1.0 - (1.0 - b_norm) * (1.0 - (g_arr / 255.0) * wk)
                            blended = b_norm * 255.0
                        out_buf = np.clip(blended, 0, 255).astype(np.uint8).tobytes()
                echo_ring.append(cur_arr)

            enc.stdin.write(out_buf)
    finally:
        try:
            enc.stdin.close()
        except Exception:
            pass
        try:
            dec.stdout.close()
        except Exception:
            pass
    dec_err = dec.stderr.read().decode("utf-8", "ignore") if dec.stderr else ""
    enc_err = enc.stderr.read().decode("utf-8", "ignore") if enc.stderr else ""
    dec_rc = dec.wait()
    enc_rc = enc.wait()
    if dec_rc != 0 or enc_rc != 0:
        raise RuntimeError(f"Frame-pipe rendering fejlede (dec={dec_rc}, enc={enc_rc}): {dec_err[-200:]} {enc_err[-200:]}")


def build_speed_ramp_pts_expr(seg: VideoSegment, src_dur: float, tl_dur: float, eff_speed: float) -> str:
    """Beregn deterministisk monoton setpts-udtryk med (PTS-STARTPTS)*TB (aldrig NaN ved -ss)."""
    ramp = getattr(seg, "speed_ramp", "none")
    strength = float(getattr(seg, "speed_ramp_strength", 0.5))
    if ramp == "none" or strength <= 0.01:
        return f"setpts=(PTS-STARTPTS)/{eff_speed:.6f}"
    s = max(0.05, min(0.85, strength))
    u = f"min(1,max(0,((PTS-STARTPTS)*TB)/{max(1e-4, src_dur):.6f}))"
    if ramp == "ramp_in":
        p = 1.0 + 1.4 * s
        g_expr = f"pow({u},{p:.4f})"
    elif ramp == "ramp_out":
        p = 1.0 + 1.4 * s
        g_expr = f"(1-pow(1-{u},{p:.4f}))"
    elif ramp == "pulse_dip":
        a = max(0.2, 1.0 - 0.85 * s)
        g_expr = f"({a:.4f}*{u}+{1.0 - a:.4f}*(3*pow({u},2)-2*pow({u},3)))"
    else:  # burst_mid
        k = min(0.75, 0.9 * s)
        g_expr = f"({u}+{k:.4f}*sin(2*PI*{u})/(2*PI))"
    return f"setpts='({max(0.04, tl_dur):.6f}*{g_expr})/TB'"


def probe_media_streams(mp4_path: Path) -> dict:
    """Probe MP4 video/audio streams and duration via ffprobe."""
    proc = subprocess.run(
        [
            get_ffprobe_bin(), "-v", "error",
            "-show_streams", "-show_format", "-of", "json", str(mp4_path),
        ],
        capture_output=True, text=True, timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout:
        return {"exists": mp4_path.exists(), "video_streams": 0, "audio_streams": 0, "duration_sec": 0.0}
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    fmt = data.get("format") or {}
    v0 = v_streams[0] if v_streams else {}
    return {
        "exists": mp4_path.exists(),
        "video_streams": len(v_streams),
        "audio_streams": len(a_streams),
        "width": int(v0.get("width") or 0),
        "height": int(v0.get("height") or 0),
        "codec_name": v0.get("codec_name"),
        "r_frame_rate": v0.get("r_frame_rate"),
        "duration_sec": round(float(fmt.get("duration") or 0.0), 4),
        "size_bytes": int(fmt.get("size") or (mp4_path.stat().st_size if mp4_path.exists() else 0)),
    }


def remux_silent_mp4(src_mp4: Path, dst_mp4: Path) -> dict:
    """Kopier videostream tabsfrit uden lydspor (-c:v copy -an), verificér 0 audio streams og erstat atomisk."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_mp4.parent / f".{dst_mp4.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.mp4"
    try:
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_mp4), "-c:v", "copy", "-an", "-movflags", "+faststart", str(tmp_dst),
            ],
            check=True,
        )
        info = probe_media_streams(tmp_dst)
        if not info.get("exists") or info.get("video_streams", 0) < 1 or info.get("audio_streams", 1) != 0:
            raise RuntimeError(f"Lydløs eksport-verifikation fejlede for {dst_mp4}: {info}")
        os.replace(tmp_dst, dst_mp4)
        return probe_media_streams(dst_mp4)
    finally:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass


def load_title_font(size: int, font_family: str = "futura_bold") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fam_map: dict[str, list[tuple[str, int]]] = {
        "futura_bold": [
            ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),  # Futura Bold
            ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),  # Futura Medium
            ("/System/Library/Fonts/Helvetica.ttc", 1),            # Helvetica Bold
        ],
        "futura_medium": [
            ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),  # Futura Medium
            ("/System/Library/Fonts/Helvetica.ttc", 0),
        ],
        "helvetica_bold": [
            ("/System/Library/Fonts/Helvetica.ttc", 1),            # Helvetica Bold
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
        ],
        "baskerville_bold": [
            ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 1),  # Baskerville Bold
            ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
            ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
        ],
    }
    candidates = fam_map.get(font_family, fam_map["futura_bold"]) + [
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ]
    for fp, idx in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size, index=idx)
            except Exception:
                continue
    return ImageFont.load_default()


def _parse_hex_rgb(color: str, fallback: tuple[int, int, int] = (242, 232, 207)) -> tuple[int, int, int]:
    h = str(color or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return fallback


def _measure_tracked_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, tracking_px: float) -> tuple[float, float]:
    if not text:
        return 0.0, 0.0
    total_w = 0.0
    max_h = 0.0
    for i, ch in enumerate(text):
        bb = draw.textbbox((0, 0), ch, font=font)
        cw = float(bb[2] - bb[0])
        ch_h = float(bb[3] - bb[1])
        # Use advance width for spaces
        if ch == " ":
            cw = max(cw, float(draw.textlength(" ", font=font)))
        total_w += cw + (tracking_px if i < len(text) - 1 else 0.0)
        max_h = max(max_h, ch_h)
    return total_w, max_h


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    top_y: float,
    text: str,
    font: ImageFont.ImageFont,
    tracking_px: float,
    fill: tuple[int, int, int, int],
) -> None:
    if not text:
        return
    total_w, _ = _measure_tracked_text(draw, text, font, tracking_px)
    x = center_x - total_w * 0.5
    for i, ch in enumerate(text):
        if ch == " ":
            x += max(1.0, float(draw.textlength(" ", font=font))) + (tracking_px if i < len(text) - 1 else 0.0)
            continue
        bb = draw.textbbox((0, 0), ch, font=font)
        draw.text((x - bb[0], top_y), ch, fill=fill, font=font)
        cw = float(bb[2] - bb[0])
        x += cw + (tracking_px if i < len(text) - 1 else 0.0)


def _render_cinema_70s_title_png(card: TitleCard, width: int, height: int, out_png: Path) -> Path:
    """Autentisk 1970'er-ekspeditionstitel (spærrede versaler, Safe Zones, diskret skygge, optisk bloom & 2x2 filmkorn)."""
    safe_margin_x = max(84, int(round(width * 0.09)))
    max_text_w = width - 2 * safe_margin_x

    # Opbyg linjer: hovedtitel + valgfri subtitle eller eksplicitte lines
    raw_lines: list[tuple[str, bool]] = []
    if card.lines:
        for i, ln in enumerate(card.lines):
            if ln.strip():
                raw_lines.append((ln.strip(), i == 0))
    else:
        if card.title and card.title.strip():
            raw_lines.append((card.title.strip(), True))
        if card.subtitle and card.subtitle.strip():
            for ln in card.subtitle.splitlines():
                if ln.strip():
                    raw_lines.append((ln.strip(), False))

    base_title_sz = int(card.title_size or max(44, round(width * 0.058)))
    base_sub_sz = int(card.subtitle_size or max(24, round(width * 0.027)))
    spacing_em = float(card.letter_spacing) if card.letter_spacing > 0.0 else 0.22

    probe_im = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe_im)

    # Auto-fit fontstørrelse så hver linje forbliver sikkert inden for 9:16 Safe Zones
    rendered_lines: list[tuple[str, ImageFont.ImageFont, float, float, bool]] = []
    for txt, is_primary in raw_lines:
        sz = base_title_sz if is_primary else base_sub_sz
        fam = card.font_family if is_primary else ("futura_medium" if card.font_family == "futura_bold" else card.font_family)
        font = load_title_font(sz, font_family=fam)
        tr_px = sz * spacing_em
        tw, th = _measure_tracked_text(probe_draw, txt, font, tr_px)
        while tw > max_text_w and sz > 16:
            sz = max(16, int(sz * 0.92))
            font = load_title_font(sz, font_family=fam)
            tr_px = sz * spacing_em
            tw, th = _measure_tracked_text(probe_draw, txt, font, tr_px)
        rendered_lines.append((txt, font, tr_px, max(float(sz) * 0.95, th), is_primary))

    line_gap = max(14.0, base_sub_sz * 0.72)
    total_h = sum(item[3] for item in rendered_lines) + line_gap * max(0, len(rendered_lines) - 1)
    y_ratio = float(card.y_ratio if card.y_ratio is not None else 0.44)
    center_y = max(height * 0.18 + total_h * 0.5, min(height * 0.70 - total_h * 0.5, height * y_ratio))
    start_y = center_y - total_h * 0.5
    cx = width * 0.5

    fg_rgb = _parse_hex_rgb(card.text_color, (242, 232, 207))
    acc_rgb = _parse_hex_rgb(card.accent_color, fg_rgb)

    # 1. Tekst-lag (ren RGBA)
    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(text_layer)

    # 2. Diskret mørk film-skygge + valgfri fjerlet 16mm-gradient-scrim bag tekstbåndet (nul hårde kanter)
    sh_alpha = int(round(max(0.0, min(1.0, card.shadow_opacity)) * 235))
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)

    y_cur = start_y
    for idx, (txt, font, tr_px, lh, is_primary) in enumerate(rendered_lines):
        col = fg_rgb if (is_primary or idx == 0) else acc_rgb
        _draw_tracked_text(sdraw, cx + 2.0, y_cur + 4.0, txt, font, tr_px, (10, 8, 6, sh_alpha))
        _draw_tracked_text(sdraw, cx, y_cur + 2.0, txt, font, tr_px, (10, 8, 6, int(sh_alpha * 0.75)))
        _draw_tracked_text(tdraw, cx, y_cur, txt, font, tr_px, (col[0], col[1], col[2], 255))
        y_cur += lh + line_gap

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=8.0))

    scrim_op = max(0.0, min(0.85, float(getattr(card, "scrim_opacity", 0.0))))
    if scrim_op > 0.01:
        yy = np.linspace(0.0, float(height - 1), height, dtype=np.float32)[:, None]
        # Bred, organisk Gaussisk 16mm-vignette omkring tekstbåndet (nul synlig båndkant)
        sigma_y = max(total_h * 1.45, height * 0.13)
        band = np.exp(-0.5 * ((yy - float(center_y)) / sigma_y) ** 2)
        scrim_a = np.clip(band * scrim_op * 255.0, 0.0, 255.0).astype(np.uint8)
        scrim_arr = np.zeros((height, width, 4), dtype=np.uint8)
        scrim_arr[:, :, 0] = 14
        scrim_arr[:, :, 1] = 13
        scrim_arr[:, :, 2] = 11
        scrim_arr[:, :, 3] = np.repeat(scrim_a, width, axis=1)
        scrim_im = Image.fromarray(scrim_arr, mode="RGBA")
        canvas = Image.alpha_composite(scrim_im, shadow_layer)
    else:
        canvas = shadow_layer

    # 3. Optisk 16mm-bloom / halation omkring lyse bogstaver
    bloom_amt = max(0.0, min(0.8, float(card.bloom)))
    if bloom_amt > 0.005:
        bw, bh = max(2, width // 4), max(2, height // 4)
        glow = text_layer.resize((bw, bh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=7.0))
        glow = glow.resize((width, height), Image.Resampling.BILINEAR)
        g_arr = np.asarray(glow, dtype=np.float32)
        g_arr[:, :, 3] = np.clip(g_arr[:, :, 3] * min(1.0, bloom_amt * 2.4), 0.0, 255.0)
        glow = Image.fromarray(g_arr.astype(np.uint8), mode="RGBA")
        canvas = Image.alpha_composite(canvas, glow)

    # Let 16mm-blødhed på tekstkanter (0.55 px sub-pixel optical softness)
    text_soft = text_layer.filter(ImageFilter.GaussianBlur(radius=0.55))
    canvas = Image.alpha_composite(canvas, text_soft)

    # 4. Integreret deterministisk 2x2 filmkorn direkte på titlen (matcher CelStudio's 2x2 grain)
    grain_amt = max(0.0, min(0.15, float(card.film_grain)))
    if grain_amt > 0.002:
        arr = np.asarray(canvas, dtype=np.float32)
        seed = sum(ord(c) for c in card.id) % 997
        rng = np.random.default_rng(seed)
        gh, gw = max(2, height // 2), max(2, width // 2)
        noise_half = rng.normal(0.0, 255.0 * grain_amt, size=(gh, gw, 1)).astype(np.float32)
        noise = np.repeat(np.repeat(noise_half, 2, axis=0), 2, axis=1)[:height, :width, :]
        alpha_mask = (arr[:, :, 3:4] / 255.0)
        arr[:, :, :3] = np.clip(arr[:, :, :3] + noise * np.clip(alpha_mask * 1.4, 0.0, 1.0), 0.0, 255.0)
        # Let organisk 16mm alpha-tekstur i bogstaverne
        arr[:, :, 3:4] = np.clip(arr[:, :, 3:4] + noise * 0.35 * alpha_mask, 0.0, 255.0)
        canvas = Image.fromarray(arr.astype(np.uint8), mode="RGBA")

    if not card.transparent_overlay:
        bg_im = Image.new("RGBA", (width, height), (*_parse_hex_rgb(card.bg_color, (14, 13, 11)), 255))
        canvas = Image.alpha_composite(bg_im, canvas).convert("RGB")

    canvas.save(out_png)
    return out_png


def render_title_card_png(card: TitleCard, width: int, height: int, out_png: Path) -> Path:
    if getattr(card, "style", "default") == "cinema_70s":
        return _render_cinema_70s_title_png(card, width, height, out_png)

    mode = "RGBA" if card.transparent_overlay else "RGB"
    bg = (0, 0, 0, 0) if card.transparent_overlay else card.bg_color
    im = Image.new(mode, (width, height), bg)
    draw = ImageDraw.Draw(im)

    title_font = load_title_font(max(36, width // 26))
    sub_font = load_title_font(max(20, width // 54))

    bbox = draw.textbbox((0, 0), card.title, font=title_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    cx, cy = width // 2, height // 2

    if card.transparent_overlay:
        box_w = min(width - 120, tw + 96)
        box_h = th + (76 if card.subtitle else 44)
        cy = int(height * 0.78)
        draw.rounded_rectangle(
            [cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2],
            radius=10,
            fill=(244, 239, 230, 225),
            outline=card.accent_color,
            width=3,
        )

    draw.text((cx - tw // 2, cy - th // 2 - (18 if card.subtitle else 0)), card.title, fill=card.text_color, font=title_font)

    if card.subtitle:
        line_w = min(220, max(90, tw // 2))
        line_y = cy + th // 2 - 4
        draw.line([(cx - line_w // 2, line_y), (cx + line_w // 2, line_y)], fill=card.accent_color, width=3)
        sb = draw.textbbox((0, 0), card.subtitle, font=sub_font)
        sw = sb[2] - sb[0]
        draw.text((cx - sw // 2, line_y + 14), card.subtitle, fill=card.text_color, font=sub_font)

    im.save(out_png)
    return out_png


def hex_to_ffmpeg_color(color: str) -> str:
    c = color.strip()
    return ("0x" + c[1:]) if c.startswith("#") else c


def source_media_path(clip: ClipEntry, project_root: Path, use_originals: bool, has_crop: bool = False) -> Path:
    if clip.media_type == "image":
        for cand in (clip.clean_path, clip.proxy_path, clip.source_path):
            if cand:
                p = resolve_project_path(project_root, cand)
                if p.exists():
                    return p
        return resolve_project_path(project_root, clip.source_path)
    src_p = resolve_project_path(project_root, clip.source_path)
    if (use_originals or has_crop) and src_p.exists():
        return src_p
    if clip.proxy_path:
        px_p = resolve_project_path(project_root, clip.proxy_path)
        if px_p.exists():
            return px_p
    return src_p


def crop_filter_prefix(crop: CropBox | None) -> str:
    if crop is None:
        return ""
    return f"crop=trunc(iw*{crop.w:.6f}/2)*2:trunc(ih*{crop.h:.6f}/2)*2:trunc(iw*{crop.x:.6f}/2)*2:trunc(ih*{crop.y:.6f}/2)*2,"


def hdr_tonemap_filter_prefix(clip: ClipEntry, using_original: bool) -> str:
    """Returnér HDR -> BT.709 SDR tonemapping-filter når rå HDR-originaler renderes i master (aldrig på SDR-proxyer)."""
    if not (clip.is_hdr and using_original and clip.media_type == "video"):
        return ""
    return f"{build_hdr_to_sdr_filter('')},"


def canonical_source_fps(raw_fps: float) -> int:
    """Map kilde-FPS (inkl. NTSC 23.976 / 29.97 / 59.94) til kanonisk 24, 25 eller 30 fps."""
    val = float(raw_fps or 0.0)
    if val <= 0.0:
        return 25
    if val <= 24.5:
        return 24
    if val < 27.5:
        return 25
    return 30


def detect_source_fps(timeline: Timeline, clips_map: dict[str, ClipEntry]) -> int:
    """Find varigheds-vægtet dominerende kanonisk FPS (24/25/30) på tværs af V1-videosegmenter."""
    weights: dict[int, float] = {}
    for seg in timeline.v1_segments:
        clip = clips_map.get(seg.clip_id)
        if clip is None or clip.media_type != "video":
            continue
        raw = float(clip.avg_fps or clip.fps or 0.0)
        if raw <= 0.0:
            continue
        cfps = canonical_source_fps(raw)
        weights[cfps] = weights.get(cfps, 0.0) + max(0.01, seg.timeline_duration_sec)
    if not weights:
        return canonical_source_fps(timeline.fps)
    return max(weights.items(), key=lambda kv: (kv[1], -abs(kv[0] - int(round(timeline.fps)))))[0]


def _is_using_original(clip: ClipEntry, media_path: Path, project_root: Path, video_override: str | None = None) -> bool:
    if video_override or clip.media_type != "video":
        return False
    try:
        src_p = resolve_project_path(project_root, clip.source_path)
        return media_path.resolve() == src_p.resolve()
    except OSError:
        return False


def _master_bitrates(eff_w: int, eff_h: int) -> tuple[str, str, str]:
    """Returnér (seg_mux_bitrate, merge_bitrate, stab_bitrate) skaleret til 4K."""
    if max(int(eff_w), int(eff_h)) >= 2160:
        return "24M", "28M", "28M"
    return "8M", "10M", "14M"


def rotate_filter_prefix(rotate_deg: int) -> str:
    if rotate_deg == 90:
        return "transpose=1,"
    if rotate_deg == 180:
        return "hflip,vflip,"
    if rotate_deg == 270:
        return "transpose=2,"
    return ""


def build_visual_glue_filter(
    vg_cfg: dict[str, Any] | None,
    eff_fps: float,
    *,
    proxy_fast: bool = False,
) -> tuple[str, float | None]:
    """Build FFmpeg filter string & optional target_fps cadence from global visual_glue config."""
    if not isinstance(vg_cfg, dict) or vg_cfg.get("enabled", True) is False:
        return "", None
    grade = str(vg_cfg.get("grade_preset") or "none").strip().lower()
    grain_amt = max(0.0, min(1.0, float(vg_cfg.get("grain_amount", 0.0) or 0.0)))
    target_fps = float(vg_cfg["target_fps"]) if vg_cfg.get("target_fps") else None

    parts: list[str] = []
    if grade == "film_warm":
        parts.append("eq=contrast=1.06:saturation=1.06")
        if has_filter("colorbalance"):
            parts.append("colorbalance=rs=0.03:bs=-0.04:rh=0.06:bh=-0.06")
    elif grade == "cool_slate":
        parts.append("eq=contrast=1.08:saturation=0.90")
        if has_filter("colorbalance"):
            parts.append("colorbalance=rs=-0.05:bs=0.06:rh=-0.03:bh=0.05")
    elif grade == "mono_soft":
        parts.append("hue=s=0,eq=contrast=1.08:brightness=0.02")

    if (not proxy_fast) and grain_amt > 0.001:
        strength = max(1, min(16, int(round(grain_amt * 14.0))))
        parts.append(f"noise=alls={strength}:allf=t")

    return ",".join(parts), target_fps


BUILTIN_GRADE_FILTERS: dict[str, str] = {
    "warm_editorial": "eq=contrast=1.04:brightness=0.02:saturation=0.90,colorbalance=rs=0.05:gs=0.01:bs=-0.05:rm=0.03:bm=-0.03",
    "high_contrast_punch": "eq=contrast=1.20:brightness=-0.03:saturation=1.25,colorbalance=rs=-0.02:bs=0.06:rh=0.02:bh=0.04",
    "clean_neutral": "eq=contrast=1.03:brightness=0.01:saturation=1.02",
}


def build_look_filter(
    timeline: Timeline,
    project_root: Path,
    *,
    proxy_fast: bool = False,
) -> str:
    parts: list[str] = []
    pack_grade: dict[str, Any] = {}
    if getattr(timeline, "style_pack", None):
        try:
            from cutstudio.studio_fabric import get_style_pack

            pack_grade = dict(get_style_pack(str(timeline.style_pack)).get("grade") or {})
        except Exception:
            pack_grade = {}

    lut_ref = str(timeline.look_lut).strip() if timeline.look_lut else str(pack_grade.get("lut") or "").strip()
    if lut_ref:
        if lut_ref.lower() in BUILTIN_GRADE_FILTERS:
            parts.append(BUILTIN_GRADE_FILTERS[lut_ref.lower()])
        else:
            lut_p = resolve_project_path(project_root, lut_ref)
            if not lut_p.exists():
                raise FileNotFoundError(f"LUT-fil ikke fundet: {lut_p}")
            if not has_filter("lut3d"):
                raise RuntimeError("FFmpeg mangler 'lut3d'-filteret til look_lut.")
            escaped = str(lut_p).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
            parts.append(f"lut3d=file='{escaped}'")

    grain_val = float(timeline.film_grain or 0.0)
    if grain_val <= 0.0 and pack_grade.get("filmGrain"):
        grain_val = float(pack_grade["filmGrain"])
    if grain_val > 0.0:
        strength = max(1, int(round(grain_val)))
        parts.append(f"noise=alls={strength}:allf=t")
    vg_flt, _ = build_visual_glue_filter(getattr(timeline, "visual_glue", None), timeline.fps, proxy_fast=proxy_fast)
    if vg_flt:
        parts.append(vg_flt)
    return ",".join(parts)


def exposure_filter_part(gamma: float, brightness: float) -> str:
    if abs(gamma - 1.0) < 0.005 and abs(brightness) < 0.002:
        return ""
    return f"eq=gamma={gamma:.3f}:brightness={brightness:.3f}"


def build_atempo_chain(speed: float) -> list[str]:
    if abs(speed - 1.0) <= 0.01:
        return []
    parts: list[str] = []
    rem = speed
    while rem < 0.5:
        parts.append("atempo=0.5000")
        rem /= 0.5
    while rem > 2.0:
        parts.append("atempo=2.0000")
        rem /= 2.0
    if abs(rem - 1.0) > 0.002:
        parts.append(f"atempo={rem:.4f}")
    return parts


def build_volume_keyframes_filter(keyframes: list[VolumeKeyframe]) -> str | None:
    """Konvertér sorterede VolumeKeyframes til en FFmpeg volume-filterstreng (piecewise-lineær ducking)."""
    if not keyframes:
        return None
    pts = sorted(keyframes, key=lambda k: k.time_sec)
    gains = [10.0 ** (k.gain_db / 20.0) for k in pts]
    if len(pts) == 1:
        return f"volume={gains[0]:.6f}"

    expr = f"{gains[-1]:.6f}"
    for i in range(len(pts) - 2, -1, -1):
        t0, t1 = pts[i].time_sec, pts[i + 1].time_sec
        g0, g1 = gains[i], gains[i + 1]
        dt = max(1e-4, t1 - t0)
        if abs(g1 - g0) < 1e-6:
            seg_expr = f"{g0:.6f}"
        else:
            seg_expr = f"({g0:.6f}+({g1 - g0:.6f})*(t-{t0:.3f})/{dt:.4f})"
        expr = f"if(lt(t,{t1:.3f}),{seg_expr},{expr})"
    expr = f"if(lt(t,{pts[0].time_sec:.3f}),{gains[0]:.6f},{expr})"
    return f"volume='{expr}':eval=frame"


def build_video_filter(
    layout_mode: str,
    width: int,
    height: int,
    bg_color: str,
    look_filter: str = "",
    exposure_filter: str = "",
    zoom_filter: str = "",
) -> str:
    ff_bg = hex_to_ffmpeg_color(bg_color)
    pre_pad = ",".join(x for x in [exposure_filter, look_filter] if x)
    look_suffix = f",{pre_pad}" if pre_pad else ""
    zoom_suffix = f",{zoom_filter}" if zoom_filter else ""
    if layout_mode == "fill":
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1{zoom_suffix}{look_suffix}"
        )
    if layout_mode == "frame_4x3":
        ap_w = (int(round(width * 0.90)) // 2) * 2
        ap_h = (min(int(round(height * 0.72)), int(round(ap_w * 0.75))) // 2) * 2
        return (
            f"scale={ap_w}:{ap_h}:force_original_aspect_ratio=increase,"
            f"crop={ap_w}:{ap_h}{look_suffix},"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={ff_bg},setsar=1{zoom_suffix}"
        )
    if layout_mode == "postcard":
        inner_w = int(round(width * 0.88)) // 2 * 2
        inner_h = int(round(height * 0.88)) // 2 * 2
        return (
            f"scale={inner_w}:{inner_h}:force_original_aspect_ratio=decrease"
            f"{look_suffix},"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={ff_bg},setsar=1{zoom_suffix}"
        )
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease"
        f"{look_suffix},"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={ff_bg},setsar=1{zoom_suffix}"
    )


def stabilize_segment_video(
    media_path: Path,
    in_sec: float,
    src_dur: float,
    smoothing: int,
    work_dir: Path,
    tag: str,
    *,
    render_profile: str = "master",
    hdr_prefix: str = "",
    bitrate: str = "14M",
) -> Path:
    ffmpeg = get_ffmpeg_bin()
    raw_trim = work_dir / f"{tag}_raw.mp4"
    trf_file = work_dir / f"{tag}_transforms.trf"
    stab_trim = work_dir / f"{tag}_stab.mp4"

    raw_cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{in_sec:.4f}", "-t", f"{src_dur:.4f}", "-i", str(media_path),
    ]
    if hdr_prefix:
        raw_cmd += ["-vf", hdr_prefix.rstrip(",")]
    raw_cmd += ["-an", *_video_encode_args(render_profile, bitrate), str(raw_trim)]
    subprocess.run(raw_cmd, check=True)
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_trim),
            "-vf", f"vidstabdetect=shakiness=5:accuracy=15:stepsize=6:mincontrast=0.25:result={trf_file.as_posix()}",
            "-f", "null", "-",
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_trim),
            "-vf", (
                f"vidstabtransform=input={trf_file.as_posix()}:smoothing={smoothing}"
                ":optzoom=1:zoomspeed=0.05:interpol=bicubic,unsharp=5:5:0.35:3:3:0.0,format=yuv420p"
            ),
            *_video_encode_args(render_profile, bitrate),
            str(stab_trim),
        ],
        check=True,
    )
    return stab_trim


def render_multipanel_segment(
    seg: VideoSegment,
    tl_dur: float,
    timeline: Timeline,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    use_originals: bool,
    look_filter: str,
    work_dir: Path,
    seg_out: Path,
    *,
    eff_w: int | None = None,
    eff_h: int | None = None,
    eff_fps: float | None = None,
    render_profile: str = "master",
    seg_bitrate: str = "8M",
    stab_bitrate: str = "14M",
) -> None:
    panels = [
        {"clip_id": seg.clip_id, "in_sec": seg.in_sec, "speed": seg.speed, "crop": seg.crop, "stabilize": seg.stabilize, "smoothing": seg.stabilize_smoothing},
        *[{"clip_id": p.clip_id, "in_sec": p.in_sec, "speed": p.speed, "crop": p.crop, "stabilize": p.stabilize, "smoothing": p.stabilize_smoothing} for p in seg.companion_panels],
    ]
    n_panels = len(panels)
    W = int(eff_w or timeline.width)
    H = int(eff_h or timeline.height)
    out_fps = float(eff_fps or timeline.fps)
    eff_prof = normalize_render_profile(render_profile)
    lm = seg.layout_mode
    gap = (7 if timeline.aspect_ratio == "9:16" else 12) if eff_prof == "proxy" else (14 if timeline.aspect_ratio == "9:16" else 24)

    # Compute exact (x, y, w, h) placement boxes supporting both 16:9 and 9:16 splits/grids
    boxes: list[tuple[int, int, int, int]] = []
    if lm == "split_2v" or (lm in ("diptych", "triptych") and timeline.aspect_ratio == "9:16"):
        # Vertical stack (2 or 3 horizontal strips across 9:16)
        ph = ((H - gap * (n_panels - 1)) // n_panels) // 2 * 2
        pw = W // 2 * 2
        for i in range(n_panels):
            boxes.append((0, i * (ph + gap), pw, ph))
    elif lm == "split_2h":
        pw = ((W - gap) // 2) // 2 * 2
        ph = H // 2 * 2
        boxes = [(0, 0, pw, ph), (pw + gap, 0, pw, ph)]
    elif lm == "grid_2x2":
        pw = ((W - gap) // 2) // 2 * 2
        ph = ((H - gap) // 2) // 2 * 2
        coords = [(0, 0), (pw + gap, 0), (0, ph + gap), (pw + gap, ph + gap)]
        boxes = [(cx, cy, pw, ph) for (cx, cy) in coords[:n_panels]]
    else:
        # Classic 16:9 diptych / triptych horizontal row
        margin_x = int(round(W * 0.04)) // 2 * 2
        avail_w = W - 2 * margin_x - gap * (n_panels - 1)
        panel_w = (avail_w // n_panels) // 2 * 2
        panel_h = int(round(H * 0.86)) // 2 * 2
        max_9_16_w = int(round(panel_h * 9 / 16)) // 2 * 2
        if n_panels == 2:
            panel_w = min(panel_w, int(round(panel_h * 0.72)) // 2 * 2)
        else:
            panel_w = min(panel_w, max_9_16_w)
        total_row_w = n_panels * panel_w + (n_panels - 1) * gap
        start_x = (W - total_row_w) // 2
        top_y = (H - panel_h) // 2
        for i in range(n_panels):
            boxes.append((start_x + i * (panel_w + gap), top_y, panel_w, panel_h))

    ff_bg = hex_to_ffmpeg_color(seg.bg_color)
    cmd: list[str] = [
        get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={ff_bg}:s={W}x{H}:r={out_fps:.3f}:d={tl_dur:.4f}",
    ]
    filter_parts: list[str] = []
    cur_lbl = "[0:v]"
    can_stab = has_filter("vidstabdetect") and has_filter("vidstabtransform")
    look_suffix = f",{look_filter}" if look_filter else ""

    for i, (p, (px, py, pw, ph)) in enumerate(zip(panels, boxes)):
        clip = clips_map[p["clip_id"]]
        mpath = source_media_path(clip, project_root, use_originals, has_crop=p["crop"] is not None)
        p_hdr_prefix = hdr_tonemap_filter_prefix(clip, _is_using_original(clip, mpath, project_root))
        if clip.media_type == "image":
            cmd += ["-loop", "1", "-framerate", f"{out_fps:.3f}", "-t", f"{tl_dur:.4f}", "-i", str(mpath)]
            pts_expr = ""
            p_hdr_inline = ""
        else:
            src_dur = max(0.08, tl_dur * p["speed"])
            do_stab = can_stab and (p["stabilize"] if p["stabilize"] is not None else timeline.default_stabilize)
            if do_stab:
                stab_path = stabilize_segment_video(
                    mpath, p["in_sec"], src_dur, p["smoothing"], work_dir, f"{seg.id}_p{i}",
                    render_profile=eff_prof, hdr_prefix=p_hdr_prefix, bitrate=stab_bitrate,
                )
                cmd += ["-i", str(stab_path)]
                p_hdr_inline = ""
            else:
                cmd += ["-ss", f"{p['in_sec']:.4f}", "-t", f"{src_dur:.4f}", "-i", str(mpath)]
                p_hdr_inline = p_hdr_prefix
            pts_expr = f"setpts=(PTS-STARTPTS)/{p['speed']:.6f},"

        in_idx = i + 1
        c_prefix = crop_filter_prefix(p["crop"])
        p_lbl = f"[pan_{i}]"
        filter_parts.append(
            f"[{in_idx}:v]{p_hdr_inline}{c_prefix}{pts_expr}fps={out_fps:.3f},"
            f"scale={pw}:{ph}:force_original_aspect_ratio=increase,"
            f"crop={pw}:{ph},setsar=1{look_suffix}{p_lbl}"
        )
        nxt_lbl = f"[ov_{i}]"
        filter_parts.append(f"{cur_lbl}{p_lbl}overlay={px}:{py}:shortest=1{nxt_lbl}")
        cur_lbl = nxt_lbl

    filter_parts.append(f"{cur_lbl}format=yuv420p[vout]")
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-an", "-t", f"{tl_dur:.4f}",
        *_video_encode_args(eff_prof, seg_bitrate), str(seg_out),
    ]
    subprocess.run(cmd, check=True)


def _render_single_v1_segment(
    idx_i: int,
    item: dict,
    timeline: Timeline,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    use_originals: bool,
    look_filter: str,
    can_stab: bool,
    work_dir: Path,
    seg_out: Path,
    *,
    eff_w: int | None = None,
    eff_h: int | None = None,
    eff_fps: float | None = None,
    render_profile: str = "master",
    seg_bitrate: str = "8M",
    stab_bitrate: str = "14M",
) -> None:
    seg = item["segment"]
    clip = clips_map[seg.clip_id]
    tl_dur = item["timeline_duration"]
    W = int(eff_w or timeline.width)
    H = int(eff_h or timeline.height)
    out_fps = float(eff_fps or timeline.fps)
    eff_prof = normalize_render_profile(render_profile)

    if seg.layout_mode in ("diptych", "triptych", "split_2h", "split_2v", "grid_2x2") and seg.companion_panels:
        render_multipanel_segment(
            seg, tl_dur, timeline, clips_map, project_root, use_originals, look_filter, work_dir, seg_out,
            eff_w=W, eff_h=H, eff_fps=out_fps, render_profile=eff_prof,
            seg_bitrate=seg_bitrate, stab_bitrate=stab_bitrate,
        )
        return

    media_path = source_media_path(clip, project_root, use_originals, has_crop=(seg.crop is not None or seg.rotate_deg != 0))
    ov_layers_cfg = list(getattr(seg, "overlay_layers", None) or [])
    ov_items: list[tuple[dict[str, Any], list[Path]]] = []
    if ov_layers_cfg:
        for oi, ov_cfg in enumerate(ov_layers_cfg):
            if isinstance(ov_cfg, dict):
                frames_ov = _resolve_cutstudio_overlay_frames(ov_cfg, oi, project_root, work_dir / f"seg_{idx_i:03d}", W, H, out_fps)
                if frames_ov:
                    ov_items.append((ov_cfg, frames_ov))

    use_subpixel_zoom = (
        abs(seg.zoom_start - 1.0) > 1e-3
        or abs(seg.zoom_end - 1.0) > 1e-3
        or bool(getattr(seg, "stutter_events", None))
        or bool(getattr(seg, "output_stepped_fps", None))
        or bool(getattr(seg, "frame_echo", None))
        or bool(ov_items)
    )
    _, vg_target_fps = build_visual_glue_filter(
        getattr(timeline, "visual_glue", None), out_fps, proxy_fast=(eff_prof == "proxy")
    )
    vg_cadence_flt = ""
    if vg_target_fps and vg_target_fps > 0.0 and vg_target_fps < out_fps - 0.1:
        vg_cadence_flt = f"fps={vg_target_fps:.3f},fps={out_fps:.3f}"

    # When hybrid overlay_layers exist, defer look_filter (incl. visual_glue) until AFTER overlay compositing
    dec_look = "" if ov_items else look_filter
    vf_layout = build_video_filter(
        seg.layout_mode,
        W,
        H,
        seg.bg_color,
        look_filter=dec_look,
        exposure_filter=exposure_filter_part(seg.gamma, seg.brightness),
        zoom_filter="",
    )
    post_look_parts = [x for x in [look_filter if ov_items else "", vg_cadence_flt] if x]
    post_look_flt = ",".join(post_look_parts)
    r_prefix = rotate_filter_prefix(seg.rotate_deg)
    c_prefix = crop_filter_prefix(seg.crop)

    n_frames = max(1, int(round(tl_dur * out_fps)))
    if clip.media_type == "image" and not seg.video_override:
        if use_subpixel_zoom:
            vf = f"{r_prefix}{c_prefix}fps={out_fps:.3f},{vf_layout},tpad=stop_mode=clone:stop_duration=0.15,format=rgb24"
            dec_cmd = [
                get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-framerate", f"{out_fps:.3f}", "-t", f"{tl_dur + 0.15:.4f}", "-i", str(media_path),
                "-an", "-vf", vf, "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            _render_subpixel_zoom_pipe(
                dec_cmd, seg, n_frames, W, H, out_fps, seg_out,
                render_profile=eff_prof, ov_items=ov_items, tl_dur=tl_dur, post_look_filter=post_look_flt,
                bitrate=seg_bitrate,
            )
            return
        cad_part = f",{vg_cadence_flt}" if vg_cadence_flt else ""
        vf = f"{r_prefix}{c_prefix}fps={out_fps:.3f},{vf_layout}{cad_part},tpad=stop_mode=clone:stop_duration=0.15,format=yuv420p"
        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", f"{out_fps:.3f}", "-t", f"{tl_dur + 0.15:.4f}", "-i", str(media_path),
            "-an", "-vf", vf, "-frames:v", str(n_frames),
            *_video_encode_args(eff_prof, seg_bitrate), str(seg_out),
        ]
    else:
        eff_in_sec = seg.in_sec
        eff_speed = seg.speed
        src_dur = seg.out_sec - seg.in_sec
        if seg.video_override:
            ov_path = resolve_project_path(project_root, seg.video_override)
            if not ov_path.exists():
                raise FileNotFoundError(f"video_override ikke fundet for '{seg.id}': {ov_path}")
            media_path = ov_path
            eff_in_sec = max(0.0, seg.in_sec - seg.video_override_offset_sec)
            if seg.video_override_is_timeline_speed:
                src_dur = tl_dur
                eff_speed = 1.0

        hdr_prefix = hdr_tonemap_filter_prefix(
            clip, _is_using_original(clip, media_path, project_root, seg.video_override)
        )
        do_stab = can_stab and (seg.stabilize if seg.stabilize is not None else timeline.default_stabilize)
        if do_stab:
            stab_path = stabilize_segment_video(
                media_path, eff_in_sec, src_dur, seg.stabilize_smoothing, work_dir, f"seg_{idx_i:03d}",
                render_profile=eff_prof, hdr_prefix=hdr_prefix, bitrate=stab_bitrate,
            )
            in_args = ["-i", str(stab_path)]
            hdr_inline = ""
        else:
            in_args = ["-ss", f"{eff_in_sec:.4f}", "-t", f"{src_dur + 0.10:.4f}", "-i", str(media_path)]
            hdr_inline = hdr_prefix

        pts_stage = build_speed_ramp_pts_expr(seg, src_dur, tl_dur, eff_speed)
        fps_stage = (
            f"minterpolate=fps={out_fps:.3f}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
            if seg.optical_flow and eff_speed < 0.7 and has_filter("minterpolate")
            else f"fps={out_fps:.3f}"
        )
        if use_subpixel_zoom:
            vf = f"{r_prefix}{c_prefix}{pts_stage},{fps_stage},{hdr_inline}{vf_layout},tpad=stop_mode=clone:stop_duration=0.15,format=rgb24"
            dec_cmd = [
                get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
                *in_args, "-an", "-vf", vf, "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            _render_subpixel_zoom_pipe(
                dec_cmd, seg, n_frames, W, H, out_fps, seg_out,
                render_profile=eff_prof, ov_items=ov_items, tl_dur=tl_dur, post_look_filter=post_look_flt,
                bitrate=seg_bitrate,
            )
            return
        cad_part = f",{vg_cadence_flt}" if vg_cadence_flt else ""
        vf = f"{r_prefix}{c_prefix}{pts_stage},{fps_stage},{hdr_inline}{vf_layout}{cad_part},tpad=stop_mode=clone:stop_duration=0.15,format=yuv420p"
        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            *in_args, "-an", "-vf", vf, "-frames:v", str(n_frames),
            *_video_encode_args(eff_prof, seg_bitrate), str(seg_out),
        ]
    subprocess.run(cmd, check=True)


def merge_v1_segments(
    seg_files: list[Path],
    layout: list[dict],
    fps: float,
    out_mp4: Path,
    *,
    render_profile: str = "master",
    bitrate: str = "10M",
) -> Path:
    has_transitions = (
        len(seg_files) > 1
        and has_filter("xfade")
        and any(item.get("transition_overlap", 0.0) > 0.0 and item["segment"].transition_in != "cut" for item in layout[1:])
    )
    if not has_transitions:
        concat_list = out_mp4.parent / "v1_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in seg_files) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(out_mp4),
            ],
            check=True,
        )
        return out_mp4

    cmd: list[str] = [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error"]
    for p in seg_files:
        cmd += ["-i", str(p)]

    filter_parts: list[str] = [
        f"[{i}:v]fps={fps:.3f},settb=AVTB,setsar=1,format=yuv420p[s{i}]"
        for i in range(len(seg_files))
    ]
    cur_lbl = "[s0]"
    for i in range(1, len(seg_files)):
        item = layout[i]
        seg = item["segment"]
        overlap = float(item.get("transition_overlap", 0.0))
        nxt_lbl = f"[m{i}]"
        if seg.transition_in != "cut" and overlap > 0.0:
            xf_name = XFADE_TRANSITION_MAP.get(seg.transition_in, "slideleft")
            offset = float(item["timeline_start"])
            post_fx = ""
            if seg.transition_in in ("whip_left", "whip_right") and has_filter("avgblur"):
                # Authentic directional horizontal motion blur across the whip-pan window
                t0_w = max(0.0, offset)
                t1_w = offset + overlap
                post_fx = f",avgblur=sizeX=24:sizeY=1:enable='between(t,{t0_w:.4f},{t1_w:.4f})'"
            elif seg.transition_in == "flash_invert" and has_filter("negate"):
                # Crisp 1-2 frame negative strobe across cut boundary
                t0_n = max(0.0, offset)
                t1_n = offset + min(overlap, 2.0 / max(1.0, fps))
                post_fx = f",negate=enable='between(t,{t0_n:.4f},{t1_n:.4f})'"
            filter_parts.append(
                f"{cur_lbl}[s{i}]xfade=transition={xf_name}:duration={overlap:.4f}:offset={offset:.4f}{post_fx},settb=AVTB{nxt_lbl}"
            )
        else:
            filter_parts.append(f"{cur_lbl}[s{i}]concat=n=2:v=1:a=0,settb=AVTB{nxt_lbl}")
        cur_lbl = nxt_lbl

    filter_parts.append(f"{cur_lbl}format=yuv420p[v1out]")
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[v1out]", "-an",
        *_video_encode_args(render_profile, bitrate), str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return out_mp4


def render_timeline(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    out_mp4: Path,
    use_originals: bool | None = None,
    use_cache: bool = True,
    workers: int | None = 2,
    target_lufs: float | None = None,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
    mute_music_on_export: bool | None = None,
    audio_start_offset_ms: int | None = None,
    silent_tail_ms: int | None = None,
    strip_audio: bool = False,
    dual_export: bool = False,
    silent_out_mp4: Path | None = None,
    render_profile: str = "master",
    cache_root: Path | None = None,
    fps: float | None = None,
    match_source_fps: bool = False,
    uhd_4k: bool = False,
) -> RenderResult:
    """Render tidslinje til 24/25/30 fps (eller 15 fps proxy) H.264 MP4 med content-addressed segment-cache."""
    t_start = time.monotonic()
    eff_profile = normalize_render_profile(render_profile)
    eff_use_originals = (eff_profile == "master") if use_originals is None else bool(use_originals)
    eff_uhd_4k = (eff_profile == "master") and bool(uhd_4k)

    errors = validate_timeline_against_index(timeline, index)
    if errors:
        raise ValueError("Ugyldig timeline.json:\n - " + "\n - ".join(errors))

    clips_map = index.by_id()
    master_dims = uhd_4k_dimensions(timeline.aspect_ratio) if eff_uhd_4k else (timeline.width, timeline.height)
    eff_master_fps = (
        float(validate_fps(fps))
        if fps is not None
        else (float(detect_source_fps(timeline, clips_map)) if match_source_fps else float(timeline.fps))
    )
    eff_w, eff_h, eff_fps_i = resolve_render_target(
        timeline.aspect_ratio,
        eff_master_fps,
        eff_profile,
        master_dims=master_dims,
    )
    eff_fps = float(eff_fps_i) if eff_profile == "proxy" else eff_master_fps
    seg_bitrate, merge_bitrate, stab_bitrate = _master_bitrates(eff_w, eff_h)

    has_portal_chain = timeline.portal_chain is not None and timeline.portal_chain.enabled
    layout = [] if has_portal_chain else timeline.computed_v1_layout()
    total_dur = timeline.total_duration_sec
    look_filter = build_look_filter(timeline, project_root, proxy_fast=(eff_profile == "proxy"))
    can_stab = has_filter("vidstabdetect") and has_filter("vidstabtransform")

    croot = resolve_render_cache_root(project_root, cache_root)
    cache = SegmentCache(croot / "segments") if use_cache else None
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_segs = len(timeline.portal_chain.nodes) if (has_portal_chain and timeline.portal_chain) else len(layout)

    with tempfile.TemporaryDirectory(prefix="cutstudio_render_") as tmpdir:
        tmp = Path(tmpdir)
        cache_hits = 0
        cache_misses = 0

        if has_portal_chain:
            from cutstudio.portal_chain import render_portal_chain_video

            if progress_cb:
                progress_cb("portal_chain", 0, 1, "Renderer kontinuerlig portal_chain...")
            pc_res = render_portal_chain_video(
                timeline,
                clips_map,
                project_root,
                tmp / "v1_merged.mp4",
                width=eff_w,
                height=eff_h,
                fps=eff_fps,
                render_profile=eff_profile,
                post_look_filter=look_filter,
                video_encode_args=_video_encode_args(eff_profile, merge_bitrate),
                progress_cb=progress_cb,
            )
            v1_merged = Path(pc_res["out_mp4"])
            n_segs = len(pc_res["active_nodes"])
            cache_misses = n_segs
        else:
            seg_files: list[Path | None] = [None] * n_segs
            pending_jobs: list[tuple[int, dict, str | None]] = []

            for idx_i, item in enumerate(layout):
                seg = item["segment"]
                clip = clips_map[seg.clip_id]
                key = (
                    compute_segment_cache_key(
                        seg, clip, timeline, clips_map, project_root, eff_use_originals,
                        render_profile=eff_profile, eff_w=eff_w, eff_h=eff_h, eff_fps=eff_fps,
                    )
                    if cache else None
                )
                if key and (getattr(seg, "overlay_layers", None) or getattr(timeline, "visual_glue", None)):
                    extra_blob = json.dumps(
                        {
                            "ov": getattr(seg, "overlay_layers", None) or [],
                            "vg": getattr(timeline, "visual_glue", None),
                            "st": getattr(seg, "source_type", "video"),
                            "pf": eff_profile,
                        },
                        sort_keys=True,
                    )
                    key = hashlib.sha256(f"{key}:{extra_blob}".encode("utf-8")).hexdigest()[:24]
                cached_path = cache.get(key) if (cache and key) else None
                if cached_path is not None:
                    seg_files[idx_i] = cached_path
                    cache_hits += 1
                else:
                    pending_jobs.append((idx_i, item, key))

            if progress_cb:
                progress_cb("segments", cache_hits, n_segs, f"Cache hit: {cache_hits}/{n_segs} segmenter genbrugt.")

            cache_misses = len(pending_jobs)
            max_w = recommended_render_workers(workers, studio="cutstudio")
            if pending_jobs:
                def run_job(job: tuple[int, dict, str | None]) -> tuple[int, Path]:
                    idx_i, item, key = job
                    local_out = tmp / f"v1_{idx_i:03d}.mp4"
                    _render_single_v1_segment(
                        idx_i, item, timeline, clips_map, project_root, eff_use_originals, look_filter, can_stab, tmp, local_out,
                        eff_w=eff_w, eff_h=eff_h, eff_fps=eff_fps, render_profile=eff_profile,
                        seg_bitrate=seg_bitrate, stab_bitrate=stab_bitrate,
                    )
                    if cache and key:
                        return idx_i, cache.put(key, local_out)
                    return idx_i, local_out

                done_cnt = cache_hits
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_w, len(pending_jobs))) as pool:
                    for idx_i, res_path in pool.map(run_job, pending_jobs):
                        seg_files[idx_i] = res_path
                        done_cnt += 1
                        if progress_cb:
                            progress_cb("segments", done_cnt, n_segs, f"Renderet segment {done_cnt}/{n_segs}")

            resolved_seg_files = [p for p in seg_files if p is not None]
            if progress_cb:
                progress_cb("merge", n_segs, n_segs, "Sammenkæder V1-spor og klargør lydmix...")
            v1_merged = merge_v1_segments(resolved_seg_files, layout, eff_fps, tmp / "v1_merged.mp4", render_profile=eff_profile, bitrate=merge_bitrate)

        # 2. Udtræk kildelyd med J/L-cut offsets + A1 VO / A2 SFX / A3 Musik
        audio_tracks: list[tuple[Path, float, float, float, float, float, str | None, str]] = []
        for idx_i, item in enumerate(layout):
            seg = item["segment"]
            clip = clips_map[seg.clip_id]
            if seg.use_source_audio and clip.has_audio and clip.media_type == "video":
                mpath = source_media_path(clip, project_root, eff_use_originals)
                a_src_in = max(0.0, seg.in_sec + seg.audio_in_offset)
                a_src_out = min(clip.duration_sec, seg.out_sec + seg.audio_out_offset)
                a_src_dur = a_src_out - a_src_in
                if a_src_dur > 0.03:
                    a_tl_start = max(0.0, float(item["timeline_start"]) + (a_src_in - seg.in_sec) / seg.speed)
                    wav_out = tmp / f"a2_src_{idx_i:03d}.wav"
                    af_parts = [*build_atempo_chain(seg.speed)]
                    if getattr(timeline, "speech_chain_enabled", False) and has_filter("highpass") and has_filter("equalizer"):
                        af_parts.append(build_speech_filter_chain(
                            target_lufs=float(timeline.target_lufs or -16.0),
                            denoise=has_filter("afftdn"),
                            include_loudnorm=False,
                        ))
                    af_parts.append("aresample=48000")
                    subprocess.run(
                        [
                            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{a_src_in:.4f}", "-t", f"{a_src_dur:.4f}", "-i", str(mpath),
                            "-vn", "-af", ",".join(af_parts), "-ac", "2", "-ar", "48000", str(wav_out),
                        ],
                        check=True,
                    )
                    audio_tracks.append((wav_out, a_tl_start, seg.audio_gain_db, 0.02, 0.02, a_src_dur / seg.speed, None, "ambient"))

        eff_mute_music = (
            timeline.mute_music_track_on_export
            if mute_music_on_export is None
            else bool(mute_music_on_export)
        )
        eff_audio_offset_sec = (
            timeline.audio_start_offset_ms
            if audio_start_offset_ms is None
            else max(0, int(audio_start_offset_ms))
        ) / 1000.0
        eff_silent_tail_sec = (
            timeline.planned_silent_tail_sec
            if silent_tail_ms is None
            else max(0.0, float(silent_tail_ms) / 1000.0)
        )
        music_cutoff = max(0.0, total_dur - eff_silent_tail_sec) if eff_silent_tail_sec > 0.0 else None

        has_vo = bool(timeline.a1_voiceover)
        duck_cfg = getattr(timeline, "ducking_config", None)
        sc_duck_active = (
            isinstance(duck_cfg, dict)
            and bool(duck_cfg.get("enabled", True))
            and not any(m.volume_keyframes for m in timeline.a3_music)
        )
        audio_cache_dir = croot / "audio"
        extra_groups = [
            ("vo", timeline.a1_voiceover, 0.0, "vo"),
            ("sfx", timeline.a2_sfx, 0.0, "sfx"),
            (
                "music",
                [] if eff_mute_music else timeline.a3_music,
                0.0 if sc_duck_active else (timeline.auto_duck_music_db if has_vo and not any(m.volume_keyframes for m in timeline.a3_music) else 0.0),
                "music",
            ),
        ]
        for prefix, clips_group, duck_db, role_tag in extra_groups:
            for i, aclip in enumerate(clips_group):
                eff_in = aclip.in_sec + (eff_audio_offset_sec if prefix == "music" else 0.0)
                a_dur_sec = (
                    max(0.05, aclip.out_sec - aclip.in_sec)
                    if aclip.out_sec is not None
                    else max(0.1, total_dur - aclip.timeline_start_sec)
                )
                eff_fade_out = aclip.fade_out_sec
                if prefix == "music" and music_cutoff is not None:
                    if aclip.timeline_start_sec >= music_cutoff - 0.02:
                        continue
                    a_dur_sec = min(a_dur_sec, max(0.0, music_cutoff - aclip.timeline_start_sec))
                    if a_dur_sec <= 0.05:
                        continue
                    eff_fade_out = max(aclip.fade_out_sec, min(0.25, a_dur_sec * 0.25))

                if aclip.source_path.startswith("preset:"):
                    preset_name = aclip.source_path.split(":", 1)[1]
                    src_p = synth_sfx_wav(preset_name, audio_cache_dir / f"sfx_{preset_name}.wav")
                else:
                    src_p = resolve_project_path(project_root, aclip.source_path)
                    if not src_p.exists():
                        raise FileNotFoundError(f"Lydfil ikke fundet for '{aclip.id}': {src_p}")
                wav_out = tmp / f"{prefix}_{i:03d}.wav"
                cmd = [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{eff_in:.4f}"]
                if aclip.out_sec is not None or (prefix == "music" and music_cutoff is not None):
                    cmd += ["-t", f"{max(0.05, a_dur_sec):.4f}"]
                cmd += ["-i", str(src_p), "-vn"]
                if prefix == "vo" and getattr(timeline, "speech_chain_enabled", False) and has_filter("highpass") and has_filter("equalizer"):
                    cmd += ["-af", build_speech_filter_chain(
                        target_lufs=float(timeline.target_lufs or -16.0),
                        denoise=has_filter("afftdn"),
                        include_loudnorm=False,
                    )]
                cmd += ["-ac", "2", "-ar", "48000", str(wav_out)]
                subprocess.run(cmd, check=True)
                audio_tracks.append(
                    (
                        wav_out,
                        aclip.timeline_start_sec,
                        aclip.gain_db + duck_db,
                        aclip.fade_in_sec,
                        eff_fade_out,
                        a_dur_sec,
                        build_volume_keyframes_filter(aclip.volume_keyframes),
                        role_tag,
                    )
                )

        # Room tone bed when speech_chain_enabled or explicit room_tone_path supplied
        rt_path_raw = getattr(timeline, "room_tone_path", None)
        if rt_path_raw or getattr(timeline, "speech_chain_enabled", False):
            if rt_path_raw:
                rt_src = resolve_project_path(project_root, rt_path_raw)
            else:
                rt_dur = max(1.0, total_dur)
                rt_key = f"room_tone_bed_{int(round(rt_dur * 10))}.wav"
                rt_src, _ = synth_room_tone_wav(audio_cache_dir / rt_key, rt_dur, level_db=-42.0)
            if rt_src.is_file():
                rt_gain = float(getattr(timeline, "room_tone_gain_db", -34.0))
                audio_tracks.append((rt_src, 0.0, rt_gain, 0.25, 0.25, max(0.5, total_dur), None, "sfx"))

        # 2b. Valgfri V2 filmiske 16mm Optical Titles (dybde-okklusion, optical flow-lock, per-glyph korn-erosion)
        if getattr(timeline, "v2_optical_titles", None):
            from cutstudio.optical_titles import apply_optical_titles_to_video

            if progress_cb:
                progress_cb("optical_titles", 0, 1, "Renderer 16mm Optical Titles...")
            v1_optical = tmp / "v1_optical_titles.mp4"
            apply_optical_titles_to_video(
                input_mp4=v1_merged,
                output_mp4=v1_optical,
                titles=timeline.v2_optical_titles,
                project_root=project_root,
                fps=eff_fps,
                width=eff_w,
                height=eff_h,
                proxy_fast=(eff_profile == "proxy"),
                copy_audio=False,
                cache_dir=croot / "optical_titles",
                video_crf=14 if eff_profile == "master" else 20,
                progress_cb=progress_cb,
            )
            v1_merged = v1_optical

        # 3. Endelig komposit af V1 + V2 titelkort + samlet lydmix
        if progress_cb:
            progress_cb("mux", n_segs, n_segs, "Endelig komposit (V1 + V2 + Audio)...")
        cmd: list[str] = [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(v1_merged)]
        filter_parts: list[str] = []
        v_cur = "[0:v]"
        input_idx = 1

        for t_idx, card in enumerate(timeline.v2_titles):
            card_png = tmp / f"title_{t_idx:03d}.png"
            scaled_card = _scale_title_card_for_target(card, timeline.width, eff_w)
            render_title_card_png(scaled_card, eff_w, eff_h, card_png)
            t_end = card.start_sec + card.duration_sec
            use_fx_chain = (
                card.style == "cinema_70s"
                or card.fade_in_sec > 0.01
                or card.fade_out_sec > 0.01
                or card.film_grain > 0.002
            )
            if use_fx_chain:
                cmd += ["-loop", "1", "-framerate", f"{eff_fps:.3f}", "-t", f"{card.duration_sec:.4f}", "-i", str(card_png)]
                t_lbl = f"[tcard_{t_idx}]"
                v_next = f"[v_ov_{t_idx}]"
                t_chain = ["format=rgba"]
                if card.film_grain > 0.002:
                    # Levende tidsmæssigt filmkorn i RGB-kanaler (alpha bevares uændret så 0-alpha forbliver transparent)
                    g_str = max(2, min(14, int(round(card.film_grain * 220.0))))
                    t_chain.append(f"noise=c0s={g_str}:c1s={g_str}:c2s={g_str}:c0f=t+u:c1f=t+u:c2f=t+u")
                if card.fade_in_sec > 0.01:
                    t_chain.append(f"fade=t=in:st=0:d={min(card.fade_in_sec, card.duration_sec * 0.45):.4f}:alpha=1")
                if card.fade_out_sec > 0.01:
                    fout_d = min(card.fade_out_sec, card.duration_sec * 0.45)
                    fout_st = max(0.0, card.duration_sec - fout_d)
                    t_chain.append(f"fade=t=out:st={fout_st:.4f}:d={fout_d:.4f}:alpha=1")
                t_chain.append(f"setpts=PTS-STARTPTS+{card.start_sec:.4f}/TB")
                filter_parts.append(f"[{input_idx}:v]{','.join(t_chain)}{t_lbl}")
                filter_parts.append(
                    f"{v_cur}{t_lbl}overlay=0:0:eof_action=pass:enable='between(t,{card.start_sec:.4f},{t_end:.4f})'{v_next}"
                )
            else:
                cmd += ["-loop", "1", "-t", f"{total_dur:.4f}", "-i", str(card_png)]
                v_next = f"[v_ov_{t_idx}]"
                filter_parts.append(
                    f"{v_cur}[{input_idx}:v]overlay=0:0:enable='between(t,{card.start_sec:.3f},{t_end:.3f})'{v_next}"
                )
            v_cur = v_next
            input_idx += 1

        # Deterministiske post-grade HTML/SVG web overlays (EXACT BT.709 color matrix + alpha + valgfri beatContext)
        tl_beat_map: dict | None = None
        if getattr(timeline, "beat_map_path", None):
            bm_p = resolve_project_path(project_root, str(timeline.beat_map_path))
            if bm_p.exists():
                try:
                    tl_beat_map = json.loads(bm_p.read_text(encoding="utf-8"))
                except Exception:
                    tl_beat_map = None
        for o_idx, ov in enumerate(timeline.v2_overlays):
            ov_fps = int(round(eff_fps))
            ov_rs = 1 if eff_profile == "proxy" else max(1, min(2, int(getattr(ov, "render_scale", 2) or 2)))
            ov_res = render_web_overlay_sequence(
                template_ref=ov.template,
                width=eff_w,
                height=eff_h,
                fps=ov_fps,
                duration_ms=ov.duration_sec * 1000.0,
                props=ov.props,
                cache_dir=croot / "overlays",
                base_dirs=[project_root],
                aspect=timeline.aspect_ratio,
                require_non_empty=ov.require_non_empty,
                beat_map=tl_beat_map,
                timeline_offset_ms=ov.start_sec * 1000.0,
                render_scale=ov_rs,
            )
            ov_dir = Path(ov_res["cacheDir"])
            cmd += ["-framerate", str(ov_fps), "-start_number", "0", "-i", str(ov_dir / "frame_%06d.png")]
            ov_lbl = f"[webov_{o_idx}]"
            v_next = f"[v_webov_{o_idx}]"
            ov_chain = [f"setpts=PTS-STARTPTS+{ov.start_sec:.4f}/TB", "format=rgba"]
            if ov.opacity < 0.999:
                ov_chain.append(f"colorchannelmixer=aa={max(0.0, min(1.0, ov.opacity)):.4f}")
            # Convert RGBA -> YUVA444P using BT.709 TV matrix so saturated brand hexes stay accurate post-grade.
            ov_chain.append("scale=out_color_matrix=bt709:out_range=tv,format=yuva444p")
            filter_parts.append(f"[{input_idx}:v]{','.join(ov_chain)}{ov_lbl}")
            t_end = ov.start_sec + ov.duration_sec
            filter_parts.append(
                f"{v_cur}{ov_lbl}overlay=0:0:eof_action=pass:format=yuv444:enable='between(t,{ov.start_sec:.4f},{t_end:.4f})'{v_next}"
            )
            v_cur = v_next
            input_idx += 1

        if not strip_audio:
            cmd += ["-f", "lavfi", "-t", f"{total_dur:.4f}", "-i", "anullsrc=r=48000:cl=stereo"]
            base_a_idx = input_idx
            input_idx += 1
            mix_labels = [f"[{base_a_idx}:a]"]
            mus_labels: list[str] = []
            sc_trig_labels: list[str] = []
            sc_key_labels: list[str] = []
            other_labels: list[str] = [f"[{base_a_idx}:a]"]
            emit_sc_key = bool(sc_duck_active and any(r == "music" for *_, r in audio_tracks))

            for a_idx, (wav_p, start_sec, gain_db, fade_in, fade_out, dur_sec, kf_filter, role_tag) in enumerate(audio_tracks):
                cmd += ["-i", str(wav_p)]
                delay_ms = max(0, int(round(start_sec * 1000)))
                chain = [f"aformat=sample_rates=48000:channel_layouts=stereo", "asetpts=PTS-STARTPTS", f"volume={gain_db:.2f}dB"]
                if kf_filter:
                    chain.append(kf_filter)
                if fade_in > 0:
                    chain.append(f"afade=t=in:st=0:d={fade_in:.3f}")
                if fade_out > 0 and dur_sec > fade_out:
                    chain.append(f"afade=t=out:st={max(0.0, dur_sec - fade_out):.3f}:d={fade_out:.3f}")
                if delay_ms > 0:
                    chain.append(f"adelay={delay_ms}|{delay_ms}")
                lbl = f"[a_tr_{a_idx}]"
                filter_parts.append(f"[{input_idx}:a]{','.join(chain)}{lbl}")
                mix_labels.append(lbl)
                if role_tag == "music":
                    mus_labels.append(lbl)
                elif role_tag in ("vo", "ambient"):
                    sc_trig_labels.append(lbl)
                    if emit_sc_key:
                        input_idx += 1
                        # Independent demuxer input for sidechaincompress key (avoids FFmpeg 8.0 asplit diamond deadlock)
                        cmd += ["-i", str(wav_p)]
                        key_lbl = f"[a_sc_key_{a_idx}]"
                        filter_parts.append(f"[{input_idx}:a]{','.join(chain)}{key_lbl}")
                        sc_key_labels.append(key_lbl)
                else:
                    other_labels.append(lbl)
                input_idx += 1

            eff_lufs = (
                target_lufs
                if target_lufs is not None
                else (
                    timeline.target_lufs
                    if timeline.target_lufs is not None
                    else (-16.0 if getattr(timeline, "speech_chain_enabled", False) else None)
                )
            )
            use_loudnorm = eff_lufs is not None and has_filter("loudnorm")
            if sc_duck_active and mus_labels and sc_trig_labels:
                sc_p = sidechain_compress_params(
                    threshold_db=float(duck_cfg.get("threshold_db", -28.0)),
                    reduction_db=float(duck_cfg.get("reduction_db", -12.0)),
                    attack_ms=float(duck_cfg.get("attack_ms", 80.0)),
                    release_ms=float(duck_cfg.get("release_ms", 450.0)),
                )
                if len(mus_labels) == 1:
                    filter_parts.append(
                        f"{mus_labels[0]}aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={total_dur:.4f},atrim=end={total_dur:.4f},asetpts=PTS-STARTPTS[mus]"
                    )
                else:
                    filter_parts.append(
                        f"{''.join(mus_labels)}amix=inputs={len(mus_labels)}:duration=longest:dropout_transition=0:normalize=0,"
                        f"aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={total_dur:.4f},atrim=end={total_dur:.4f},asetpts=PTS-STARTPTS[mus]"
                    )
                if len(sc_trig_labels) == 1:
                    filter_parts.append(
                        f"{sc_trig_labels[0]}aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={total_dur:.4f},atrim=end={total_dur:.4f},asetpts=PTS-STARTPTS[sc_mix]"
                    )
                else:
                    filter_parts.append(
                        f"{''.join(sc_trig_labels)}amix=inputs={len(sc_trig_labels)}:duration=longest:dropout_transition=0:normalize=0,"
                        f"aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={total_dur:.4f},atrim=end={total_dur:.4f},asetpts=PTS-STARTPTS[sc_mix]"
                    )
                if len(sc_key_labels) == 1:
                    filter_parts.append(
                        f"{sc_key_labels[0]}aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={total_dur:.4f},atrim=end={total_dur:.4f},asetpts=PTS-STARTPTS[sc_key]"
                    )
                else:
                    filter_parts.append(
                        f"{''.join(sc_key_labels)}amix=inputs={len(sc_key_labels)}:duration=longest:dropout_transition=0:normalize=0,"
                        f"aformat=sample_rates=48000:channel_layouts=stereo,"
                        f"aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS,"
                        f"apad=whole_dur={total_dur:.4f},atrim=end={total_dur:.4f},asetpts=PTS-STARTPTS[sc_key]"
                    )
                filter_parts.append(
                    f"[mus][sc_key]sidechaincompress=threshold={sc_p['threshold']:.6f}:ratio={sc_p['ratio']:.3f}"
                    f":attack={sc_p['attack']:.2f}:release={sc_p['release']:.2f}:knee={sc_p['knee']:.3f}:detection={sc_p['detection']}[mus_ducked]"
                )
                extra_other = [lbl for lbl in other_labels if lbl != f"[{base_a_idx}:a]"]
                final_inputs = ["[mus_ducked]", "[sc_mix]", *extra_other]
                if use_loudnorm:
                    filter_parts.append(
                        f"{''.join(final_inputs)}amix=inputs={len(final_inputs)}:duration=first:dropout_transition=0:normalize=0,loudnorm=I={eff_lufs:.1f}:TP=-1.5:LRA=11,alimiter=limit=0.95[a_out]"
                    )
                else:
                    filter_parts.append(
                        f"{''.join(final_inputs)}amix=inputs={len(final_inputs)}:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[a_out]"
                    )
            elif len(mix_labels) == 1:
                if use_loudnorm:
                    filter_parts.append(f"{mix_labels[0]}loudnorm=I={eff_lufs:.1f}:TP=-1.5:LRA=11,alimiter=limit=0.95[a_out]")
                else:
                    filter_parts.append(f"{mix_labels[0]}acopy[a_out]")
            else:
                if use_loudnorm:
                    filter_parts.append(
                        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,loudnorm=I={eff_lufs:.1f}:TP=-1.5:LRA=11,alimiter=limit=0.95[a_out]"
                    )
                else:
                    filter_parts.append(
                        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,alimiter=limit=0.95[a_out]"
                    )

        filter_parts.append(f"{v_cur}format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[v_out]")
        v_cur = "[v_out]"

        tmp_out = out_mp4.parent / f".{out_mp4.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.mp4"
        try:
            if strip_audio:
                cmd += [
                    "-filter_complex", ";".join(filter_parts),
                    "-map", v_cur, "-an", "-t", f"{total_dur:.4f}",
                    *_video_encode_args(eff_profile, seg_bitrate),
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                    "-movflags", "+faststart", str(tmp_out),
                ]
            else:
                cmd += [
                    "-filter_complex", ";".join(filter_parts),
                    "-map", v_cur, "-map", "[a_out]", "-t", f"{total_dur:.4f}",
                    *_video_encode_args(eff_profile, seg_bitrate),
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(tmp_out),
                ]
            subprocess.run(cmd, check=True)
            os.replace(tmp_out, out_mp4)
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

    silent_path_str: str | None = None
    a_prev: int | None = None
    a_sil: int | None = None
    if dual_export and not strip_audio:
        target_silent = silent_out_mp4 or out_mp4.with_name(f"{out_mp4.stem}_lydloes.mp4")
        sil_info = remux_silent_mp4(out_mp4, target_silent)
        prev_info = probe_media_streams(out_mp4)
        silent_path_str = str(target_silent)
        a_prev = prev_info.get("audio_streams")
        a_sil = sil_info.get("audio_streams")

    seam_metrics_path_str: str | None = None
    if out_mp4.is_file() and (len(timeline.v1_segments) >= 2 or has_portal_chain):
        try:
            from cutstudio.seam_qa import audit_timeline_seams

            seam_rep = audit_timeline_seams(out_mp4, timeline, out_dir=out_mp4.parent)
            seam_metrics_path_str = seam_rep.get("seam_metrics_json")
        except Exception:
            seam_metrics_path_str = None

    return RenderResult(
        out_mp4=str(out_mp4),
        duration_sec=round(total_dur, 3),
        segments_total=n_segs,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        elapsed_sec=round(time.monotonic() - t_start, 2),
        silent_out_mp4=silent_path_str,
        audio_streams_preview=a_prev,
        audio_streams_silent=a_sil,
        render_profile=eff_profile,
        width=eff_w,
        height=eff_h,
        fps=eff_fps,
        used_originals=eff_use_originals,
        uhd_4k=eff_uhd_4k,
        seam_metrics_json=seam_metrics_path_str,
    )
