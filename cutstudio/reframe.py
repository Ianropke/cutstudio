"""Smart Face-Tracked 9:16 / 4:5 Auto-Reframe med deadband & EMA-udglatning."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin
from cutstudio.schema import CropBox
from cutstudio.studio_fabric import heavy_compute_guard
from cutstudio import vision_faces as _vision_faces

REFRAME_SCHEMA_VERSION = "smart_reframe/1.0"

_ASPECT_RATIOS: dict[str, float] = {
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
    "4:5": 4.0 / 5.0,
    "1:1": 1.0,
}


def _probe_dims(video_path: Path) -> tuple[int, int, float]:
    proc = subprocess.run(
        [get_ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True, timeout=15,
    )
    info = json.loads(proc.stdout)
    st = (info.get("streams") or [{}])[0]
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    return int(st.get("width") or 1920), int(st.get("height") or 1080), dur


def _subject_center_fallback(rgb: np.ndarray) -> tuple[float, float, float]:
    """Deterministic skin-tone / saliency center estimator returning normalized (cx, cy, confidence)."""
    h, w, _ = rgb.shape
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (r > 60)
    if float(np.mean(skin)) >= 0.015:
        ys, xs = np.where(skin)
        return float(np.mean(xs) / max(1, w)), float(np.mean(ys) / max(1, h)), 0.75

    # Gradient saliency fallback
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    mag = gx + gy
    total = float(np.sum(mag))
    if total > 1e-3:
        yy, xx = np.mgrid[0:h, 0:w]
        cx = float(np.sum(xx * mag) / total) / max(1, w)
        cy = float(np.sum(yy * mag) / total) / max(1, h)
        return cx, cy, 0.45
    return 0.5, 0.45, 0.2


def _build_crop_box(cx: float, cy: float, src_w: int, src_h: int, target_aspect: str) -> CropBox:
    src_ar = float(src_w) / max(1.0, float(src_h))
    tgt_ar = _ASPECT_RATIOS.get(target_aspect, 9.0 / 16.0)
    if tgt_ar < src_ar:
        crop_w = max(0.10, min(1.0, tgt_ar / src_ar))
        crop_h = 1.0
    else:
        crop_w = 1.0
        crop_h = max(0.10, min(1.0, src_ar / tgt_ar))
    x0 = max(0.0, min(1.0 - crop_w, cx - crop_w * 0.5))
    y0 = max(0.0, min(1.0 - crop_h, cy - crop_h * 0.5))
    return CropBox(x=round(x0, 4), y=round(y0, 4), w=round(crop_w, 4), h=round(crop_h, 4))


def compute_face_tracked_reframe(
    video_path: str | Path,
    target_aspect: str = "9:16",
    *,
    sample_fps: float = 2.0,
    smooth_alpha: float = 0.25,
    deadband: float = 0.03,
    preview_png: str | Path | None = None,
) -> tuple[dict[str, Any], Image.Image | None]:
    """Track subject center across frames with deadband + EMA smoothing and return CropBox + keyframes."""
    vp = Path(video_path).resolve()
    src_w, src_h, dur = _probe_dims(vp)
    keyframes: list[dict[str, Any]] = []
    preview_frames: list[tuple[np.ndarray, CropBox]] = []

    with tempfile.TemporaryDirectory(prefix="reframe_") as td:
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(vp),
                "-vf", f"fps={float(sample_fps):.2f},scale=640:-2",
                "-frames:v", "40",
                str(Path(td) / "f_%04d.png"),
            ],
            check=False, timeout=45,
        )
        files = sorted(Path(td).glob("f_*.png"))
        vision_res = _vision_faces.detect_faces_in_images(files)
        vision_available = (vision_res.get("backend") == "apple_vision_faces" and not vision_res.get("isFallback"))
        faces_by_path: dict[str, list[dict[str, Any]]] = {}
        if vision_available:
            for item in vision_res.get("results") or []:
                faces_by_path[str(Path(item["path"]).resolve())] = list(item.get("faces") or [])

        used_vision_face = False
        prev_cx, prev_cy = 0.5, 0.45
        raw_samples: list[tuple[float, np.ndarray, float, float, float]] = []
        with heavy_compute_guard("smart_reframe", studio="cutstudio", timeout_sec=60.0):
            for i, fp in enumerate(files):
                t = round(min(dur, i / max(0.1, float(sample_fps))), 2)
                rgb = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
                vfaces = faces_by_path.get(str(fp.resolve()), []) if vision_available else []
                if vfaces:
                    used_vision_face = True
                    # Track primary (largest) Vision face center
                    x0, y0, x1, y1 = vfaces[0]["box"]
                    rcx = float((x0 + x1) * 0.5)
                    rcy = float((y0 + y1) * 0.5)
                    conf = float(vfaces[0].get("confidence") or 0.9)
                    source = "apple_vision_faces"
                else:
                    rcx, rcy, conf = _subject_center_fallback(rgb)
                    source = "skin_saliency_fallback"
                if i == 0:
                    sx, sy = rcx, rcy
                else:
                    dx = rcx - prev_cx
                    dy = rcy - prev_cy
                    sx = prev_cx if abs(dx) < deadband else prev_cx + smooth_alpha * dx
                    sy = prev_cy if abs(dy) < deadband else prev_cy + smooth_alpha * dy
                prev_cx, prev_cy = sx, sy
                raw_samples.append((t, rgb, sx, sy, conf))
                keyframes.append({
                    "time_sec": t,
                    "cx": round(sx, 4),
                    "cy": round(sy, 4),
                    "confidence": round(conf, 3),
                    "source": source,
                    "face_count": len(vfaces),
                })

            if raw_samples:
                pick_idxs = sorted({0, len(raw_samples) // 2, len(raw_samples) - 1})
                for idx in pick_idxs:
                    _, rgb, sx, sy, _ = raw_samples[idx]
                    preview_frames.append((rgb, _build_crop_box(sx, sy, src_w, src_h, target_aspect)))

    backend = "apple_vision_faces" if used_vision_face else ("apple_vision_faces_no_faces" if vision_available else "skin_saliency_fallback")
    is_fallback = not used_vision_face

    if keyframes:
        med_cx = float(np.median([k["cx"] for k in keyframes]))
        med_cy = float(np.median([k["cy"] for k in keyframes]))
    else:
        med_cx, med_cy = 0.5, 0.45

    crop = _build_crop_box(med_cx, med_cy, src_w, src_h, target_aspect)

    sheet: Image.Image | None = None
    if preview_frames:
        cw, ch = 220, 140
        pad = 10
        sheet = Image.new("RGB", (len(preview_frames) * (cw + pad) + pad, ch + 38), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 8), f"Smart Reframe -> {target_aspect} (cx={med_cx:.2f}, cy={med_cy:.2f})", fill=(242, 236, 224))
        for i, (rgb, cb) in enumerate(preview_frames):
            im = Image.fromarray(rgb).resize((cw, ch), Image.Resampling.BILINEAR)
            d2 = ImageDraw.Draw(im)
            d2.rectangle([cb.x * cw, cb.y * ch, (cb.x + cb.w) * cw, (cb.y + cb.h) * ch], outline=(90, 230, 140), width=3)
            sheet.paste(im, (pad + i * (cw + pad), 30))
        if preview_png:
            pp = Path(preview_png).resolve()
            pp.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(pp)

    return {
        "schema_version": REFRAME_SCHEMA_VERSION,
        "target_aspect": target_aspect,
        "isFallback": is_fallback,
        "backend": backend,
        "crop_box": crop.model_dump(),
        "center": {"cx": round(med_cx, 4), "cy": round(med_cy, 4)},
        "keyframes": keyframes,
        "preview_png": str(Path(preview_png).resolve()) if preview_png else None,
    }, sheet
