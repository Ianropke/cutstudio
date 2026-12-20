"""Visuel frame-inspektion til præcise klippepunkter, overgange, storyboards og farveankre."""

from __future__ import annotations

import io
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from cutstudio.media_bin import find_monospace_font, get_ffmpeg_bin
from cutstudio.schema import ClipEntry, ClipsIndex, CropBox, Timeline, format_tc


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        find_monospace_font(),
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for fp in candidates:
        if fp and Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def to_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def resolve_project_path(project_root: Path, path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (project_root / p).resolve()


def resolve_clip_media(clip: ClipEntry, project_root: Path, prefer_proxy: bool = True) -> Path:
    if clip.media_type == "image":
        for cand in [clip.clean_path, clip.proxy_path, clip.source_path]:
            if cand:
                p = resolve_project_path(project_root, cand)
                if p.exists():
                    return p
    if prefer_proxy and clip.proxy_path:
        pp = resolve_project_path(project_root, clip.proxy_path)
        if pp.exists():
            return pp
    return resolve_project_path(project_root, clip.source_path)


def apply_crop(im: Image.Image, crop: CropBox | None) -> Image.Image:
    if crop is None:
        return im
    w, h = im.size
    left = int(round(crop.x * w))
    top = int(round(crop.y * h))
    right = min(w, int(round((crop.x + crop.w) * w)))
    bottom = min(h, int(round((crop.y + crop.h) * h)))
    return im.crop((left, top, max(left + 2, right), max(top + 2, bottom)))


def extract_frame_image(
    media_path: Path,
    time_sec: float,
    max_w: int = 420,
    media_type: str = "video",
    crop: CropBox | None = None,
) -> Image.Image:
    if not media_path.exists():
        raise FileNotFoundError(f"Mediefil ikke fundet: {media_path}")
    if media_type == "image" or media_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        with Image.open(media_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            im = apply_crop(im, crop)
            if im.width > max_w:
                im = im.resize((max_w, max(2, round(im.height * max_w / im.width))), Image.Resampling.LANCZOS)
            return im

    t = max(0.0, time_sec)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        vf_parts = []
        if crop is not None:
            vf_parts.append(f"crop=iw*{crop.w:.6f}:ih*{crop.h:.6f}:iw*{crop.x:.6f}:ih*{crop.y:.6f}")
        vf_parts.append(f"scale='min({max_w},iw)':-2")
        cmd = [
            get_ffmpeg_bin(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{t:.4f}",
            "-i",
            str(media_path),
            "-frames:v",
            "1",
            "-vf",
            ",".join(vf_parts),
            str(tmp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Kunne ikke udtrække frame ved {t:.3f}s fra {media_path.name}: {res.stderr}")
        with Image.open(tmp_path) as im:
            return im.convert("RGB")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def render_strip_image(
    clip: ClipEntry,
    project_root: Path,
    center_sec: float,
    step_sec: float = 0.16,
    count: int = 12,
    fps: float = 25.0,
    crop: CropBox | None = None,
) -> Image.Image:
    media_path = resolve_clip_media(clip, project_root, prefer_proxy=(crop is None))
    if clip.media_type == "image":
        count = 1
        times = [0.0]
    else:
        half = count // 2
        times = [
            max(0.0, min(max(0.0, clip.duration_sec - 0.04), center_sec + (i - half) * step_sec))
            for i in range(count)
        ]
    frames = [extract_frame_image(media_path, t, max_w=360, media_type=clip.media_type, crop=crop) for t in times]
    fw, fh = frames[0].size

    cols = 1 if count == 1 else 4
    rows = (count + cols - 1) // cols
    pad = 14
    header_h = 46
    label_h = 30
    cell_w = fw
    cell_h = fh + label_h

    canvas_w = max(560, pad + cols * (cell_w + pad))
    canvas_h = header_h + pad + rows * (cell_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#F4EFE6")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(17)
    label_font = load_font(12)

    draw.rectangle([0, 0, canvas_w, header_h], fill="#1F2421")
    draw.text(
        (pad, 14),
        f"INSPECT STRIP · {clip.clip_id} · center {format_tc(center_sec, fps)} ({center_sec:.2f}s) · step {step_sec:.2f}s",
        fill="#F4EFE6",
        font=title_font,
    )

    half_idx = count // 2
    for idx, (im, t) in enumerate(zip(frames, times)):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cell_w + pad)
        y = header_h + pad + r * (cell_h + pad)
        is_center = idx == half_idx
        if is_center:
            draw.rectangle([x - 4, y - 4, x + cell_w + 4, y + cell_h + 4], outline="#B5382A", width=4)
        canvas.paste(im, (x, y))
        draw.rectangle([x, y + fh, x + cell_w, y + cell_h], fill="#242926" if not is_center else "#B5382A")
        delta = t - center_sec
        sign = "+" if delta >= 0 else ""
        label = f"{format_tc(t, fps)}  ({t:.2f}s | {sign}{delta:.2f}s)"
        draw.text((x + 8, y + fh + 7), label, fill="#FFFFFF", font=label_font)

    return canvas


def render_compare_image(
    clip_a: ClipEntry,
    time_a: float,
    clip_b: ClipEntry,
    time_b: float,
    project_root: Path,
    fps: float = 25.0,
    crop_a: CropBox | None = None,
    crop_b: CropBox | None = None,
) -> Image.Image:
    path_a = resolve_clip_media(clip_a, project_root, prefer_proxy=(crop_a is None))
    path_b = resolve_clip_media(clip_b, project_root, prefer_proxy=(crop_b is None))
    im_a = extract_frame_image(path_a, time_a, max_w=640, media_type=clip_a.media_type, crop=crop_a)
    im_b = extract_frame_image(path_b, time_b, max_w=640, media_type=clip_b.media_type, crop=crop_b)

    target_h = max(im_a.height, im_b.height)
    if im_a.height != target_h:
        im_a = im_a.resize((round(im_a.width * target_h / im_a.height), target_h), Image.Resampling.LANCZOS)
    if im_b.height != target_h:
        im_b = im_b.resize((round(im_b.width * target_h / im_b.height), target_h), Image.Resampling.LANCZOS)

    pad = 20
    header_h = 48
    footer_h = 36
    gap = 12
    canvas_w = pad * 2 + im_a.width + gap + im_b.width
    canvas_h = header_h + pad + target_h + footer_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), "#F4EFE6")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(17)
    label_font = load_font(13)

    draw.rectangle([0, 0, canvas_w, header_h], fill="#1F2421")
    draw.text(
        (pad, 14),
        f"CUT COMPARE · OUT {clip_a.clip_id} @ {format_tc(time_a, fps)} -> IN {clip_b.clip_id} @ {format_tc(time_b, fps)}",
        fill="#F4EFE6",
        font=title_font,
    )

    x_a = pad
    x_b = pad + im_a.width + gap
    y = header_h + pad
    canvas.paste(im_a, (x_a, y))
    canvas.paste(im_b, (x_b, y))
    draw.rectangle([x_a + im_a.width + 4, y, x_a + im_a.width + gap - 4, y + target_h], fill="#B5382A")

    draw.rectangle([x_a, y + target_h, x_a + im_a.width, y + target_h + footer_h], fill="#242926")
    draw.text((x_a + 10, y + target_h + 10), f"UD: {clip_a.clip_id} · {format_tc(time_a, fps)} ({time_a:.2f}s)", fill="#FFFFFF", font=label_font)

    draw.rectangle([x_b, y + target_h, x_b + im_b.width, y + target_h + footer_h], fill="#242926")
    draw.text((x_b + 10, y + target_h + 10), f"IND: {clip_b.clip_id} · {format_tc(time_b, fps)} ({time_b:.2f}s)", fill="#FFFFFF", font=label_font)
    return canvas


def render_timeline_storyboard_image(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    max_thumbs: int = 24,
    cols: int = 4,
    thumb_w: int = 340,
) -> Image.Image:
    """Render et samlet visuelt storyboard-kontaktark for en tidslinjes V1-segmenter."""
    clips_map = index.by_id()
    layout = timeline.computed_v1_layout()[:max_thumbs]
    if not layout:
        im = Image.new("RGB", (640, 200), "#1F2421")
        ImageDraw.Draw(im).text((24, 90), "Tom tidslinje (ingen V1-segmenter)", fill="#F4EFE6", font=load_font(18))
        return im

    thumbs: list[tuple[Image.Image, dict]] = []
    for item in layout:
        seg = item["segment"]
        clip = clips_map.get(seg.clip_id)
        if clip is None:
            ph = Image.new("RGB", (thumb_w, int(thumb_w * 9 / 16)), "#3B2828")
            ImageDraw.Draw(ph).text((12, 20), f"Manglende: {seg.clip_id}", fill="#FFFFFF", font=load_font(13))
            thumbs.append((ph, item))
            continue

        if seg.video_override:
            ov = resolve_project_path(project_root, seg.video_override)
            mpath = ov if ov.exists() else resolve_clip_media(clip, project_root, prefer_proxy=True)
            mid_t = max(0.0, ((seg.in_sec + seg.out_sec) * 0.5) - seg.video_override_offset_sec)
        else:
            mpath = resolve_clip_media(clip, project_root, prefer_proxy=(seg.crop is None))
            mid_t = (seg.in_sec + seg.out_sec) * 0.5

        raw_thumb = extract_frame_image(mpath, mid_t, max_w=thumb_w, media_type=clip.media_type, crop=seg.crop)
        target_h = int(round(thumb_w * 9 / 16))
        box = Image.new("RGB", (thumb_w, target_h), seg.bg_color or "#121318")
        scale_im = raw_thumb.copy()
        scale_im.thumbnail((thumb_w, target_h), Image.Resampling.LANCZOS)
        box.paste(scale_im, ((thumb_w - scale_im.width) // 2, (target_h - scale_im.height) // 2))
        thumbs.append((box, item))

    fw, fh = thumbs[0][0].size
    cols = max(1, min(cols, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    pad = 14
    header_h = 50
    label_h = 44
    cell_h = fh + label_h
    canvas_w = pad + cols * (fw + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#F4EFE6")
    draw = ImageDraw.Draw(canvas)
    h_font = load_font(17)
    l_font = load_font(12)

    draw.rectangle([0, 0, canvas_w, header_h], fill="#1F2421")
    draw.text(
        (pad, 15),
        f"STORYBOARD · {timeline.name}_{timeline.version} ({timeline.aspect_ratio}) · {len(timeline.v1_segments)} klip · {timeline.total_duration_sec:.2f}s",
        fill="#F4EFE6",
        font=h_font,
    )

    for idx, (box, item) in enumerate(thumbs):
        seg = item["segment"]
        r = idx // cols
        c = idx % cols
        x = pad + c * (fw + pad)
        y = header_h + pad + r * (cell_h + pad)
        canvas.paste(box, (x, y))
        draw.rectangle([x, y + fh, x + fw, y + fh + label_h], fill="#242926")
        line1 = f"#{idx + 1} {seg.id} [{seg.layout_mode}] · {format_tc(item['timeline_start'], timeline.fps)}"
        line2 = f"{seg.scene[:34]} ({item['timeline_duration']:.2f}s)"
        draw.text((x + 8, y + fh + 6), line1[:46], fill="#F4EFE6", font=l_font)
        draw.text((x + 8, y + fh + 23), line2[:46], fill="#B8B2A6", font=l_font)

    return canvas


def extract_frame_anchor(
    clip: ClipEntry,
    time_sec: float,
    project_root: Path,
    out_path: Path | None = None,
    max_w: int = 1280,
) -> tuple[Image.Image, dict]:
    """Udtræk reference-frame + farve-/lysniveaukontinuitet (til match cut eller Google Flow)."""
    media_path = resolve_clip_media(clip, project_root, prefer_proxy=False)
    im = extract_frame_image(media_path, time_sec, max_w=max_w, media_type=clip.media_type)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path)

    thumb = im.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.float32)
    mean_rgb = [round(float(x), 1) for x in arr.mean(axis=(0, 1))]
    brightness = round((0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2]) / 255.0, 3)
    warmth = round((mean_rgb[0] - mean_rgb[2]) / 255.0, 3)
    q_im = thumb.quantize(colors=5, method=Image.Quantize.MEDIANCUT).convert("RGB")
    counts = Counter(getattr(q_im, "get_flattened_data", q_im.getdata)())
    palette_hex = [f"#{r:02X}{g:02X}{b:02X}" for (r, g, b), _ in counts.most_common(5)]

    info = {
        "clip_id": clip.clip_id,
        "time_sec": time_sec,
        "width": im.size[0],
        "height": im.size[1],
        "path": str(out_path) if out_path else None,
        "lighting": {
            "meanRgb": mean_rgb,
            "brightness": brightness,
            "warmth": warmth,
            "paletteHex": palette_hex,
        },
    }
    return im, info
