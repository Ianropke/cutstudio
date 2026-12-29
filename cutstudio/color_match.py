"""Farvematch mellem kameraer og Flow-klip (CIE LAB Reinhard color transfer + korn & FPS-match)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from cutstudio.mcp_envelope import StudioToolError, err_envelope, ok_envelope
from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin, h264_encode_args
from cutstudio.multicam_sync import sync_multicam_clips

COLOR_MATCH_SCHEMA_VERSION = "color_match/1.0"


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)
    return np.clip(s * 255.0, 0.0, 255.0).astype(np.uint8)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB image `(H, W, 3)` to CIE L*a*b* float32."""
    lin = _srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    # D65 RGB -> XYZ
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1).astype(np.float32)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* float32 `(H, W, 3)` back to uint8 sRGB."""
    L, a, bb = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - bb / 200.0

    eps = 0.008856
    kappa = 903.3
    fx3, fy3, fz3 = fx ** 3, fy ** 3, fz ** 3
    x = np.where(fx3 > eps, fx3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(L > kappa * eps, fy3, L / kappa)
    z = np.where(fz3 > eps, fz3, (116.0 * fz - 16.0) / kappa) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(np.stack([r, g, b], axis=-1))


def compute_lab_stats(rgb: np.ndarray) -> dict[str, list[float]]:
    lab = srgb_to_lab(rgb)
    mean = [round(float(np.mean(lab[..., i])), 3) for i in range(3)]
    std = [round(float(np.std(lab[..., i])), 3) for i in range(3)]
    return {"mean": mean, "std": std}


def estimate_film_grain_sigma(rgb: np.ndarray) -> float:
    f = rgb.astype(np.float32)
    luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    if luma.shape[0] < 4 or luma.shape[1] < 4:
        return 0.0
    lap = 4.0 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:]
    mad = float(np.median(np.abs(lap - np.median(lap))))
    return round(float(max(0.0, (mad / 0.6745) / math.sqrt(20.0))), 3)


def apply_lab_color_transfer(
    target_rgb: np.ndarray,
    ref_stats: dict[str, list[float]],
    *,
    strength: float = 0.85,
) -> np.ndarray:
    """Reinhard CIE LAB mean/std color transfer blended by `strength` (0..1)."""
    t_lab = srgb_to_lab(target_rgb)
    src_m = np.mean(t_lab, axis=(0, 1))
    src_s = np.maximum(np.std(t_lab, axis=(0, 1)), 1e-3)
    dst_m = np.asarray(ref_stats["mean"], dtype=np.float32)
    dst_s = np.maximum(np.asarray(ref_stats["std"], dtype=np.float32), 1e-3)
    scale = np.clip(dst_s / src_s, 0.35, 2.8)
    transferred = (t_lab - src_m) * scale + dst_m
    blended = t_lab * (1.0 - float(strength)) + transferred * float(strength)
    blended[..., 0] = np.clip(blended[..., 0], 0.0, 100.0)
    return lab_to_srgb(blended)


def _delta_e(stats_a: dict[str, list[float]], stats_b: dict[str, list[float]]) -> float:
    return round(float(math.sqrt(sum((stats_a["mean"][i] - stats_b["mean"][i]) ** 2 for i in range(3)))), 3)


def _probe_fps(mp4: Path) -> float:
    import json

    proc = subprocess.run(
        [get_ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(mp4)],
        capture_output=True, text=True, check=True, timeout=15,
    )
    st = (json.loads(proc.stdout).get("streams") or [{}])[0]
    for k in ("avg_frame_rate", "r_frame_rate"):
        raw = st.get(k) or ""
        if "/" in raw:
            n, d = raw.split("/", 1)
            if float(d) != 0:
                return float(n) / float(d)
    return 25.0


def _probe_video_dims(path: Path) -> tuple[int, int]:
    import json

    res = subprocess.run(
        [
            get_ffprobe_bin(), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(path),
        ],
        capture_output=True, text=True, timeout=15,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise StudioToolError("INVALID_MEDIA", f"Kunne ikke læse video-dimensioner i '{path}'")
    streams = json.loads(res.stdout).get("streams") or []
    if not streams:
        raise StudioToolError("INVALID_MEDIA", f"Ingen videostream i '{path}'")
    return int(streams[0].get("width") or 0), int(streams[0].get("height") or 0)


def match_clip_to_reference(
    target_mp4: str | Path,
    reference_mp4: str | Path,
    out_mp4: str | Path,
    *,
    strength: float = 0.85,
    match_grain: bool = True,
    target_fps: float | None = None,
    preview_png: str | Path | None = None,
) -> tuple[dict[str, Any], Image.Image]:
    """Stream-match target video color/grain/FPS to reference clip via CIE LAB Reinhard transfer (preserves audio, zero PNG explosion)."""
    tgt_p = Path(target_mp4).resolve()
    ref_p = Path(reference_mp4).resolve()
    out_p = Path(out_mp4).resolve()
    fps = float(target_fps or _probe_fps(ref_p) or 25.0)
    w, h = _probe_video_dims(tgt_p)
    if w < 2 or h < 2:
        raise StudioToolError("INVALID_MEDIA", f"Ugyldige video-dimensioner i '{tgt_p}': {w}x{h}")
    ew = w - (w % 2)
    eh = h - (h % 2)

    with tempfile.TemporaryDirectory(prefix="color_match_") as td:
        ref_png = Path(td) / "ref.png"
        subprocess.run(
            [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(ref_p), "-frames:v", "1", "-pix_fmt", "rgb24", str(ref_png)],
            check=True, timeout=30,
        )
        ref_rgb = np.asarray(Image.open(ref_png).convert("RGB"), dtype=np.uint8)
        ref_stats = compute_lab_stats(ref_rgb)
        ref_grain = estimate_film_grain_sigma(ref_rgb)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = ew * eh * 3
    dec_vf = f"crop={ew}:{eh}:0:0" if (ew != w or eh != h) else ""
    dec_cmd = [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(tgt_p)]
    if dec_vf:
        dec_cmd += ["-vf", dec_vf]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    enc_cmd = [
        get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ew}x{eh}", "-r", f"{fps:.4f}", "-i", "pipe:0",
        "-i", str(tgt_p),
        "-map", "0:v:0", "-map", "1:a?",
        *h264_encode_args("8M", crf=18, preset="veryfast"),
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart",
        str(out_p),
    ]

    rng = np.random.default_rng(101)
    first_before: np.ndarray | None = None
    first_after: np.ndarray | None = None
    n_frames = 0
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec.stdout is not None and enc.stdin is not None
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape((eh, ew, 3)).copy()
            if first_before is None:
                first_before = rgb
            matched = apply_lab_color_transfer(rgb, ref_stats, strength=strength)
            if match_grain and ref_grain > 0.25:
                cur_g = estimate_film_grain_sigma(matched)
                add_s = max(0.0, ref_grain - cur_g)
                if add_s > 0.2:
                    noise = rng.normal(0.0, min(add_s, 3.5), size=matched.shape).astype(np.float32)
                    matched = np.clip(matched.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            if first_after is None:
                first_after = matched
            enc.stdin.write(matched.tobytes())
            n_frames += 1
    finally:
        if dec.stdout:
            dec.stdout.close()
        if enc.stdin:
            enc.stdin.close()
        dec_err = dec.stderr.read().decode("utf-8", errors="replace") if dec.stderr else ""
        enc_err = enc.stderr.read().decode("utf-8", errors="replace") if enc.stderr else ""
        dec_rc = dec.wait(timeout=90)
        enc_rc = enc.wait(timeout=120)

    if dec_rc != 0:
        raise StudioToolError("INVALID_MEDIA", f"Frame-dekodning fejlede for '{tgt_p}': {dec_err}")
    if enc_rc != 0:
        raise StudioToolError("PROCESS_SPAWN_FAILED", f"Color-match encoding fejlede: {enc_err}")
    if n_frames == 0 or first_before is None or first_after is None:
        raise StudioToolError("INVALID_MEDIA", f"Ingen frames i '{tgt_p}'")

    stats_before = compute_lab_stats(first_before)
    stats_after = compute_lab_stats(first_after)

    # Before / After split preview PNG
    h, w, _ = first_before.shape
    pw, ph = min(360, w), max(120, int(h * min(360, w) / max(1, w)))
    left = Image.fromarray(first_before).resize((pw, ph), Image.Resampling.BILINEAR)
    right = Image.fromarray(first_after).resize((pw, ph), Image.Resampling.BILINEAR)
    ref_im = Image.fromarray(ref_rgb).resize((pw, ph), Image.Resampling.BILINEAR)
    sheet = Image.new("RGB", (3 * pw + 40, ph + 44), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    de_b = _delta_e(stats_before, ref_stats)
    de_a = _delta_e(stats_after, ref_stats)
    draw.text((10, 10), f"LAB Color Match | deltaE: {de_b:.2f} -> {de_a:.2f} | strength={strength}", fill=(242, 236, 224))
    for i, (lbl, im) in enumerate([("BEFORE", left), ("AFTER", right), ("REF", ref_im)]):
        sheet.paste(im, (10 + i * (pw + 10), 34))
        draw.text((14 + i * (pw + 10), 36), lbl, fill=(255, 220, 120))

    if preview_png:
        pp = Path(preview_png).resolve()
        pp.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(pp)

    return {
        "schema_version": COLOR_MATCH_SCHEMA_VERSION,
        "out_mp4": str(out_p),
        "target_fps": round(fps, 3),
        "strength": float(strength),
        "delta_e_before": de_b,
        "delta_e_after": de_a,
        "ref_grain_sigma": ref_grain,
        "stats_before": stats_before,
        "stats_after": stats_after,
        "ref_stats": ref_stats,
        "preview_png": str(Path(preview_png).resolve()) if preview_png else None,
    }, sheet


def mcp_media_sync_color(args: dict[str, Any], *, root: Path | None = None) -> tuple[dict[str, Any], Image.Image | None]:
    """Unified MCP dispatcher for multicam FFT audio sync & CIE LAB color match."""
    action = str(args.get("action") or "sync").strip().lower()
    try:
        if action == "sync":
            rep = sync_multicam_clips(
                args["referencePath"],
                list(args.get("cameraPaths") or []),
                sample_rate=int(args.get("sampleRate", 16000)),
                fps=float(args.get("fps", 25.0)),
            )
            return ok_envelope({"action": "sync", **rep}), None
        if action == "color_match":
            out_mp4 = args.get("outMp4") or str((root or Path.cwd()) / ".cache" / "color_match" / "matched.mp4")
            preview_png = args.get("previewPng") or str((root or Path.cwd()) / ".cache" / "color_match" / "preview.png")
            rep, sheet = match_clip_to_reference(
                args["targetMp4"],
                args["referenceMp4"],
                out_mp4,
                strength=float(args.get("strength", 0.85)),
                match_grain=bool(args.get("matchGrain", True)),
                target_fps=args.get("targetFps"),
                preview_png=preview_png,
            )
            return ok_envelope({"action": "color_match", **rep}), sheet
        return err_envelope("INVALID_ARGUMENTS", f"Ukendt media_sync_color action: {action}"), None
    except StudioToolError as exc:
        return exc.to_envelope(), None
    except Exception as exc:
        return err_envelope("INVALID_ARGUMENTS", str(exc)), None
