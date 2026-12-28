"""Mixed-Media, Tracking & Depth-Text Motor (2D/Planar NCC tracker, lysmatch, XDoG blæk, Freeze-Sketch & 3-lags depth text)."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from cutstudio.matting import fallback_saliency_mask
from cutstudio.media_bin import get_ffmpeg_bin, h264_encode_args


def _load_bold_display_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 1),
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


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    c = hex_color.strip().lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def match_layer_lighting(
    sprite: Image.Image,
    bg_canvas: Image.Image,
    center_xy: tuple[float, float],
    strength: float = 0.42,
    black_match: float = 0.45,
) -> Image.Image:
    """Harmoniser sortniveau, lysstyrke og farvetemperatur på overlay efter baggrundsbillede/-video."""
    strength = max(0.0, min(1.0, float(strength)))
    black_match = max(0.0, min(1.0, float(black_match)))
    if strength <= 0.01:
        return sprite

    bg = bg_canvas.convert("RGB")
    bw, bh = bg.size
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    rad = max(40, min(bw, bh) // 4)
    x0, y0 = max(0, cx - rad), max(0, cy - rad)
    x1, y1 = min(bw, cx + rad), min(bh, cy + rad)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        x0, y0, x1, y1 = 0, 0, bw, bh

    patch = np.asarray(bg.crop((x0, y0, x1, y1)), dtype=np.float32)
    bg_mean = patch.mean(axis=(0, 1))
    bg_black = np.percentile(patch, 5, axis=(0, 1))

    sp_rgba = np.asarray(sprite.convert("RGBA"), dtype=np.float32)
    alpha = sp_rgba[:, :, 3]
    fg_mask = alpha > 32
    if int(fg_mask.sum()) < 16:
        return sprite

    fg_mean = np.maximum(12.0, sp_rgba[:, :, :3][fg_mask].mean(axis=0))
    bg_luma = max(18.0, float(0.299 * bg_mean[0] + 0.587 * bg_mean[1] + 0.114 * bg_mean[2]))
    fg_luma = max(18.0, float(0.299 * fg_mean[0] + 0.587 * fg_mean[1] + 0.114 * fg_mean[2]))
    tint_ratio = np.clip(bg_mean / max(12.0, bg_luma), 0.72, 1.38)
    luma_ratio = float(np.clip((bg_luma / fg_luma) ** 0.55, 0.55, 1.25))
    blended_gain = 1.0 + (tint_ratio * luma_ratio - 1.0) * strength

    rgb = sp_rgba[:, :, :3] * blended_gain[None, None, :]
    if black_match > 0.01:
        floor = bg_black * black_match * 0.55
        rgb = np.maximum(rgb, floor[None, None, :] * (rgb / 255.0 + 0.12))

    rgb = np.where((alpha > 0)[:, :, None], np.clip(rgb, 0.0, 255.0), 0.0)
    out = np.dstack([rgb.astype(np.uint8), alpha.astype(np.uint8)])
    return Image.fromarray(out, mode="RGBA")


def extract_ink_contours(
    im_or_path: Path | str | Image.Image,
    strength: float = 1.0,
    ink_color: tuple[int, int, int] = (28, 24, 22),
    transparent_bg: bool = True,
) -> Image.Image:
    """Vektoriseret Sobel + Difference-of-Gaussians håndtegnet blækkontur."""
    rgb = ImageOps.exif_transpose(im_or_path if isinstance(im_or_path, Image.Image) else Image.open(im_or_path)).convert("RGB")
    gray_im = rgb.convert("L")
    w, h = gray_im.size

    g1 = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
    g2 = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(radius=2.4)), dtype=np.float32)
    dog = np.clip((g2 - g1) * 1.9, 0.0, 255.0)
    gx = np.abs(np.roll(g1, -1, axis=1) - np.roll(g1, 1, axis=1))
    gy = np.abs(np.roll(g1, -1, axis=0) - np.roll(g1, 1, axis=0))
    grad = np.hypot(gx, gy)

    str_clamped = max(0.1, min(2.0, float(strength)))
    thresh = max(12.0, 28.0 - 8.0 * str_clamped)
    ink_alpha = np.clip((dog * 0.55 + grad * 0.65 - thresh) / 42.0, 0.0, 1.0) ** 1.15
    ink_alpha_u8 = np.clip(ink_alpha * str_clamped * 255.0, 0.0, 245.0).astype(np.uint8)

    if transparent_bg:
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[:, :, 0] = ink_color[0]
        out[:, :, 1] = ink_color[1]
        out[:, :, 2] = ink_color[2]
        out[:, :, 3] = ink_alpha_u8
        return Image.fromarray(out, mode="RGBA")

    a_f = ink_alpha_u8.astype(np.float32) / 255.0
    paper = np.array([252.0, 247.0, 236.0], dtype=np.float32)
    ink = np.array([float(ink_color[0]), float(ink_color[1]), float(ink_color[2])], dtype=np.float32)
    comp = paper[None, None, :] * (1.0 - a_f[:, :, None]) + ink[None, None, :] * a_f[:, :, None]
    out = np.dstack([np.clip(comp, 0, 255).astype(np.uint8), np.full((h, w), 255, dtype=np.uint8)])
    return Image.fromarray(out, mode="RGBA")


def stylize_photo_watercolor(im_or_path: Path | str | Image.Image, strength: float = 0.85) -> Image.Image:
    """Blød akvarel + blækkontur-stilisering af video-frame til Freeze-Sketch beats."""
    rgb = ImageOps.exif_transpose(im_or_path if isinstance(im_or_path, Image.Image) else Image.open(im_or_path)).convert("RGB")
    s = max(0.0, min(1.0, float(strength)))
    painted = rgb.filter(ImageFilter.ModeFilter(size=5)).filter(ImageFilter.GaussianBlur(radius=0.8))
    painted = ImageEnhance.Color(painted).enhance(1.15 + 0.15 * s)
    blended = Image.blend(rgb, painted, s * 0.85).convert("RGBA")
    ink = extract_ink_contours(rgb, strength=0.7 + 0.5 * s, transparent_bg=True)
    return Image.alpha_composite(blended, ink)


def _crop_ncc_patch(arr: np.ndarray, cx: float, cy: float, r: int, target_w: int, target_h: int) -> np.ndarray:
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - r), min(target_w, ix + r + 1)
    y0, y1 = max(0, iy - r), min(target_h, iy + r + 1)
    sub = arr[y0:y1, x0:x1]
    if sub.shape != (2 * r + 1, 2 * r + 1):
        out = np.full((2 * r + 1, 2 * r + 1), float(sub.mean()) if sub.size else 128.0, dtype=np.float32)
        oy, ox = max(0, r - iy), max(0, r - ix)
        out[oy : oy + sub.shape[0], ox : ox + sub.shape[1]] = sub
        return out
    return sub


def _ncc_search_step(
    arr: np.ndarray,
    cur_x: float,
    cur_y: float,
    tmpl: np.ndarray,
    patch_r: int,
    search_r: int,
    target_w: int,
    target_h: int,
) -> tuple[float, float, float, np.ndarray]:
    tmpl_zm = tmpl - tmpl.mean()
    tmpl_norm = max(1e-3, float(np.sqrt((tmpl_zm * tmpl_zm).sum())))
    pr2 = 2 * patch_r + 1

    ix, iy = int(round(cur_x)), int(round(cur_y))
    best_score = -2.0
    best_pos = (cur_x, cur_y)

    sx0, sx1 = max(patch_r, ix - search_r), min(target_w - patch_r - 1, ix + search_r)
    sy0, sy1 = max(patch_r, iy - search_r), min(target_h - patch_r - 1, iy + search_r)

    for cy in range(sy0, sy1 + 1, 2):
        for cx in range(sx0, sx1 + 1, 2):
            win = arr[cy - patch_r : cy - patch_r + pr2, cx - patch_r : cx - patch_r + pr2]
            w_zm = win - win.mean()
            denom = float(np.sqrt((w_zm * w_zm).sum()))
            if denom < 1e-3:
                continue
            ncc = float((w_zm * tmpl_zm).sum() / (denom * tmpl_norm))
            if ncc > best_score:
                best_score = ncc
                best_pos = (float(cx), float(cy))

    cx0, cy0 = int(best_pos[0]), int(best_pos[1])
    for cy in range(max(patch_r, cy0 - 2), min(target_h - patch_r, cy0 + 3)):
        for cx in range(max(patch_r, cx0 - 2), min(target_w - patch_r, cx0 + 3)):
            win = arr[cy - patch_r : cy - patch_r + pr2, cx - patch_r : cx - patch_r + pr2]
            w_zm = win - win.mean()
            denom = float(np.sqrt((w_zm * w_zm).sum()))
            if denom < 1e-3:
                continue
            ncc = float((w_zm * tmpl_zm).sum() / (denom * tmpl_norm))
            if ncc > best_score:
                best_score = ncc
                best_pos = (float(cx), float(cy))

    next_x, next_y = cur_x, cur_y
    next_tmpl = tmpl
    if best_score > 0.35:
        next_x, next_y = best_pos
        new_patch = _crop_ncc_patch(arr, next_x, next_y, patch_r, target_w, target_h)
        next_tmpl = tmpl * 0.80 + new_patch * 0.20

    return next_x, next_y, max(0.0, best_score), next_tmpl


def track_video_point(
    video_path: Path,
    x_norm: float,
    y_norm: float,
    target_w: int = 1280,
    target_h: int = 720,
    fps: int = 12,
    max_frames: int = 150,
    patch_r: int = 16,
    search_r: int = 24,
) -> dict:
    """2D Normalized Cross-Correlation punkt-tracker i real video (pure FFmpeg + NumPy)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video ikke fundet: {video_path}")
    fps = max(5, min(30, int(fps)))
    target_w = max(64, int(target_w))
    target_h = max(64, int(target_h))

    tmp_dir = Path(tempfile.mkdtemp(prefix="cutstudio_track_"))
    try:
        vf = f"fps={fps},scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},format=gray"
        subprocess.run(
            [get_ffmpeg_bin(), "-y", "-v", "error", "-i", str(video_path), "-vf", vf, "-frames:v", str(max_frames), str(tmp_dir / "f_%04d.png")],
            check=True,
        )
        files = sorted(tmp_dir.glob("f_*.png"))
        if not files:
            raise RuntimeError("Ingen frames dekodet fra video til tracking.")

        cur_x = float(np.clip(x_norm, 0.05, 0.95) * target_w)
        cur_y = float(np.clip(y_norm, 0.05, 0.95) * target_h)
        kfs = [{"t_sec": 0.0, "x": round(cur_x, 1), "y": round(cur_y, 1)}]
        confs: list[float] = []

        first_arr = np.asarray(Image.open(files[0]).convert("L"), dtype=np.float32)
        tmpl = _crop_ncc_patch(first_arr, cur_x, cur_y, patch_r, target_w, target_h)

        for idx in range(1, len(files)):
            arr = np.asarray(Image.open(files[idx]).convert("L"), dtype=np.float32)
            cur_x, cur_y, score, tmpl = _ncc_search_step(arr, cur_x, cur_y, tmpl, patch_r, search_r, target_w, target_h)
            confs.append(score)
            kfs.append({"t_sec": round(idx / fps, 3), "x": round(cur_x, 1), "y": round(cur_y, 1)})
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ok": True,
        "fps": fps,
        "frames_tracked": len(kfs),
        "mean_confidence": round(float(sum(confs) / max(1, len(confs))), 3),
        "keyframes": kfs,
    }


def track_video_planar(
    video_path: Path,
    p1_norm: tuple[float, float],
    p2_norm: tuple[float, float],
    target_w: int = 1280,
    target_h: int = 720,
    fps: int = 12,
    max_frames: int = 120,
    patch_r: int = 14,
    search_r: int = 22,
) -> dict:
    """2-punkts planar tracker (position x/y, skala og rotation) til håndholdt video."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video ikke fundet: {video_path}")
    fps = max(5, min(30, int(fps)))
    target_w = max(64, int(target_w))
    target_h = max(64, int(target_h))

    tmp_dir = Path(tempfile.mkdtemp(prefix="cutstudio_planar_"))
    try:
        vf = f"fps={fps},scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},format=gray"
        subprocess.run(
            [get_ffmpeg_bin(), "-y", "-v", "error", "-i", str(video_path), "-vf", vf, "-frames:v", str(max_frames), str(tmp_dir / "f_%04d.png")],
            check=True,
        )
        files = sorted(tmp_dir.glob("f_*.png"))
        if not files:
            raise RuntimeError("Ingen frames dekodet fra video til planar tracking.")

        x1, y1 = float(np.clip(p1_norm[0], 0.05, 0.95) * target_w), float(np.clip(p1_norm[1], 0.05, 0.95) * target_h)
        x2, y2 = float(np.clip(p2_norm[0], 0.05, 0.95) * target_w), float(np.clip(p2_norm[1], 0.05, 0.95) * target_h)
        d0 = max(12.0, math.hypot(x2 - x1, y2 - y1))
        a0 = math.atan2(y2 - y1, x2 - x1)
        cx, cy, cur_scale, cur_rot = (x1 + x2) * 0.5, (y1 + y2) * 0.5, 1.0, 0.0
        kfs = [{"t_sec": 0.0, "x": round(cx, 1), "y": round(cy, 1), "scale": 1.0, "rot": 0.0}]
        confs: list[float] = []

        first_arr = np.asarray(Image.open(files[0]).convert("L"), dtype=np.float32)
        t1 = _crop_ncc_patch(first_arr, x1, y1, patch_r, target_w, target_h)
        t2 = _crop_ncc_patch(first_arr, x2, y2, patch_r, target_w, target_h)

        for idx in range(1, len(files)):
            arr = np.asarray(Image.open(files[idx]).convert("L"), dtype=np.float32)
            x1, y1, s1, t1 = _ncc_search_step(arr, x1, y1, t1, patch_r, search_r, target_w, target_h)
            x2, y2, s2, t2 = _ncc_search_step(arr, x2, y2, t2, patch_r, search_r, target_w, target_h)
            confs.append(0.5 * (s1 + s2))
            raw_cx, raw_cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            d = max(12.0, math.hypot(x2 - x1, y2 - y1))
            raw_scale = max(0.5, min(2.0, d / d0))
            da = ((math.degrees(math.atan2(y2 - y1, x2 - x1) - a0) + 180.0) % 360.0) - 180.0
            raw_rot = max(-45.0, min(45.0, da))
            cx, cy = cx * 0.25 + raw_cx * 0.75, cy * 0.25 + raw_cy * 0.75
            cur_scale = cur_scale * 0.35 + raw_scale * 0.65
            cur_rot = cur_rot * 0.35 + raw_rot * 0.65
            kfs.append({"t_sec": round(idx / fps, 3), "x": round(cx, 1), "y": round(cy, 1), "scale": round(cur_scale, 3), "rot": round(cur_rot, 2)})
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ok": True,
        "fps": fps,
        "frames_tracked": len(kfs),
        "mean_confidence": round(float(sum(confs) / max(1, len(confs))), 3),
        "keyframes": kfs,
    }


def build_freeze_sketch_clip(
    video_path: Path,
    at_sec: float,
    hold_sec: float,
    out_mp4: Path,
    caption: str | None = None,
    fps: float = 25.0,
) -> Path:
    """Frys en live-action frame, forvandl til akvarel/blæk + valgfri note, og returnér til MP4-stump klar til override."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video ikke fundet: {video_path}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cutstudio_freeze_") as tmpdir:
        tmp = Path(tmpdir)
        raw_png = tmp / "frame.png"
        sketch_png = tmp / "sketch.png"
        subprocess.run(
            [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{at_sec:.4f}", "-i", str(video_path), "-frames:v", "1", str(raw_png)],
            check=True,
        )
        im_sketch = stylize_photo_watercolor(raw_png, strength=0.88).convert("RGBA")
        if caption:
            draw = ImageDraw.Draw(im_sketch)
            w, h = im_sketch.size
            font = _load_bold_display_font(max(24, w // 28))
            bb = draw.textbbox((0, 0), caption, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            cx, cy = w // 2, int(h * 0.82)
            draw.rounded_rectangle([cx - tw // 2 - 28, cy - th // 2 - 14, cx + tw // 2 + 28, cy + th // 2 + 14], radius=10, fill=(244, 239, 230, 235), outline=(110, 80, 117, 255), width=3)
            draw.text((cx - tw // 2, cy - th // 2 - bb[1]), caption, font=font, fill=(31, 36, 33, 255))
        im_sketch.convert("RGB").save(sketch_png)

        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-framerate", f"{fps:.3f}", "-t", f"{hold_sec:.4f}", "-i", str(sketch_png),
                *h264_encode_args(bitrate="8M", crf=18, preset="veryfast"), str(out_mp4),
            ],
            check=True,
        )
    return out_mp4


def build_depth_text_overlay_frame(
    im_rgb: Image.Image,
    text: str,
    subtitle: str | None = None,
    color_hex: str = "#6E5075",
    y_norm: float = 0.36,
) -> Image.Image:
    """3-lags depth-occluded typografi-komposit på enkelt frame (tekst ligger bag registreret forgrund)."""
    w, h = im_rgb.size
    r, g, b = _hex_to_rgb(color_hex)
    size_px = max(36, w // 12)
    font = _load_bold_display_font(size_px)

    text_im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_im)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    cx, cy = w // 2, int(round(h * y_norm))
    draw.text((cx - tw // 2, cy - th // 2 - bb[1]), text, font=font, fill=(r, g, b, 230))
    if subtitle:
        sub_font = _load_bold_display_font(max(18, size_px // 4))
        sbb = draw.textbbox((0, 0), subtitle, font=sub_font)
        draw.text((cx - (sbb[2] - sbb[0]) // 2, cy + th // 2 + 12), subtitle, font=sub_font, fill=(r, g, b, 210))

    bg_with_text = Image.alpha_composite(im_rgb.convert("RGBA"), text_im)
    fg_mask = fallback_saliency_mask(im_rgb)
    fg_arr = np.clip((np.asarray(fg_mask, dtype=np.float32) / 255.0 - 0.35) / 0.45, 0.0, 1.0)[..., None]
    live_arr = np.asarray(im_rgb.convert("RGBA"), dtype=np.float32)
    bg_arr = np.asarray(bg_with_text, dtype=np.float32)
    comp = live_arr * fg_arr + bg_arr * (1.0 - fg_arr)
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGBA").convert("RGB")
