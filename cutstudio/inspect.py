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


def render_timeline_frame_preview(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    time_sec: float,
    width: int = 420,
    cache_root: Path | None = None,
) -> Image.Image:
    """Hurtig frame-preview af tidslinje (V1 layout/crop + V2 titelkort + V2 web overlays) til visuel diff."""
    from cutstudio.project_store import resolve_render_cache_root
    from cutstudio.renderer import render_title_card_png
    from cutstudio.web_overlay import render_web_overlay_frame

    W = max(64, int(width))
    H = max(64, int(round(W * (timeline.height / max(1, timeline.width)))))
    canvas = Image.new("RGBA", (W, H), (24, 24, 28, 255))
    clips_map = index.by_id()
    layout = timeline.computed_v1_layout()
    t = max(0.0, float(time_sec))

    active_item = None
    for item in layout:
        if item["timeline_start"] <= t < item["timeline_end"]:
            active_item = item
            break
    if active_item is None and layout:
        active_item = layout[-1] if t >= layout[-1]["timeline_end"] else layout[0]

    if active_item is not None:
        seg = active_item["segment"]
        clip = clips_map.get(seg.clip_id)
        if clip is not None:
            local_t = seg.in_sec + max(0.0, t - float(active_item["timeline_start"])) * seg.speed
            if clip.media_type != "image":
                local_t = min(max(0.0, local_t), max(0.0, clip.duration_sec - 0.04))
            try:
                media_p = resolve_clip_media(clip, project_root, prefer_proxy=True)
                fr = extract_frame_image(media_p, local_t, max_w=W, media_type=clip.media_type, crop=seg.crop)
                bg_hex = seg.bg_color or "#F4EFE6"
                try:
                    bg_im = Image.new("RGBA", (W, H), bg_hex)
                except Exception:
                    bg_im = Image.new("RGBA", (W, H), (244, 239, 230, 255))
                if seg.layout_mode == "fill":
                    fr_fit = ImageOps.fit(fr, (W, H), method=Image.Resampling.BILINEAR)
                    bg_im.alpha_composite(fr_fit.convert("RGBA"), (0, 0))
                else:
                    pad_frac = 0.06 if seg.layout_mode == "postcard" else 0.0
                    inner_w = max(8, int(round(W * (1.0 - 2 * pad_frac))))
                    inner_h = max(8, int(round(H * (1.0 - 2 * pad_frac))))
                    fr_c = ImageOps.contain(fr, (inner_w, inner_h), method=Image.Resampling.BILINEAR)
                    ox = (W - fr_c.size[0]) // 2
                    oy = (H - fr_c.size[1]) // 2
                    bg_im.alpha_composite(fr_c.convert("RGBA"), (ox, oy))
                canvas = bg_im
            except Exception:
                pass

    # Active V2 title cards
    for card in timeline.v2_titles:
        if card.start_sec <= t <= card.start_sec + card.duration_sec:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_png = Path(tf.name)
            try:
                render_title_card_png(card, timeline.width, timeline.height, tmp_png)
                with Image.open(tmp_png) as tc_im:
                    tc_resized = tc_im.convert("RGBA").resize((W, H), Image.Resampling.BILINEAR)
                canvas.alpha_composite(tc_resized)
            finally:
                tmp_png.unlink(missing_ok=True)

    # Active V2 web overlays (cached CDP frames)
    for ov in timeline.v2_overlays:
        if ov.start_sec <= t <= ov.start_sec + ov.duration_sec:
            try:
                ov_im, _ = render_web_overlay_frame(
                    template_ref=ov.template,
                    width=timeline.width,
                    height=timeline.height,
                    fps=int(round(timeline.fps)),
                    t_ms=(t - ov.start_sec) * 1000.0,
                    duration_ms=ov.duration_sec * 1000.0,
                    props=ov.props,
                    cache_dir=resolve_render_cache_root(project_root, cache_root) / "overlays",
                    base_dirs=[project_root],
                    aspect=timeline.aspect_ratio,
                    require_non_empty=False,
                )
                if ov_im.size != (W, H):
                    ov_im = ov_im.resize((W, H), Image.Resampling.LANCZOS)
                if ov.opacity < 0.999:
                    ov_im.putalpha(ov_im.getchannel("A").point(lambda v: int(v * ov.opacity)))
                canvas.alpha_composite(ov_im)
            except Exception:
                pass

    return canvas.convert("RGB")


def _compute_diff_panel(img_a: Image.Image, img_b: Image.Image, threshold: int = 4, gain: float = 4.0) -> tuple[Image.Image, dict]:
    a_rgb = img_a.convert("RGB")
    b_rgb = img_b.convert("RGB")
    if a_rgb.size != b_rgb.size:
        b_rgb = b_rgb.resize(a_rgb.size, Image.Resampling.BILINEAR)
    arr_a = np.asarray(a_rgb, dtype=np.int16)
    arr_b = np.asarray(b_rgb, dtype=np.int16)
    abs_diff = np.abs(arr_b - arr_a)
    max_ch = abs_diff.max(axis=2)
    mask = max_ch > int(threshold)
    total_px = max(1, int(max_ch.size))
    changed_px = int(np.count_nonzero(mask))
    gray = (0.299 * arr_b[:, :, 0] + 0.587 * arr_b[:, :, 1] + 0.114 * arr_b[:, :, 2]) * 0.28
    out = np.stack([gray, gray, gray], axis=2)
    if changed_px > 0:
        mag = np.clip(max_ch.astype(np.float32) * float(gain), 60.0, 255.0)
        out[mask, 0] = mag[mask]
        out[mask, 1] = np.clip(mag[mask] * 0.14, 0.0, 64.0)
        out[mask, 2] = np.clip(mag[mask] * 0.65, 40.0, 220.0)
    diff_im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    bbox = None
    if changed_px > 0:
        ys, xs = np.nonzero(mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        ImageDraw.Draw(diff_im).rectangle(
            (bbox[0], bbox[1], max(bbox[0], bbox[2] - 1), max(bbox[1], bbox[3] - 1)),
            outline=(0, 235, 255),
            width=2,
        )
    return diff_im, {
        "changed_pixels": changed_px,
        "total_pixels": total_px,
        "changed_pct": round((changed_px / float(total_px)) * 100.0, 4),
        "mean_abs_diff": round(float(abs_diff.mean()), 4),
        "max_delta": int(max_ch.max()) if max_ch.size else 0,
        "changed_bbox": bbox,
    }


def render_timeline_visual_diff(
    tl_a: Timeline,
    tl_b: Timeline,
    index: ClipsIndex,
    project_root: Path,
    times_sec: list[float] | None = None,
    width: int = 420,
    from_label: str = "BEFORE",
    to_label: str = "AFTER",
    cache_root: Path | None = None,
) -> tuple[Image.Image, dict]:
    """Render 3-kolonne multimodal visuel diff (`BEFORE | AFTER | DIFF x4`) mellem to tidslinjer."""
    if times_sec:
        pts = [max(0.0, float(x)) for x in times_sec]
    else:
        max_dur = max(tl_a.total_duration_sec, tl_b.total_duration_sec, 0.2)
        cands: list[float] = [0.0, max_dur * 0.5, max(0.0, max_dur - 1.0 / max(1.0, tl_b.fps))]
        for ov in [*tl_a.v2_overlays, *tl_b.v2_overlays]:
            cands.append(ov.start_sec + ov.duration_sec * 0.5)
        for tc in [*tl_a.v2_titles, *tl_b.v2_titles]:
            cands.append(tc.start_sec + tc.duration_sec * 0.5)
        pts = []
        for c in cands:
            c_clamped = round(max(0.0, min(max_dur, c)), 2)
            if not any(abs(c_clamped - p) < 0.08 for p in pts):
                pts.append(c_clamped)
        pts = sorted(pts)[:4]

    rows = []
    frame_metrics = []
    for t in pts:
        im_a = render_timeline_frame_preview(tl_a, index, project_root, t, width=width, cache_root=cache_root)
        im_b = render_timeline_frame_preview(tl_b, index, project_root, t, width=width, cache_root=cache_root)
        im_d, m = _compute_diff_panel(im_a, im_b)
        m["time_sec"] = round(t, 3)
        frame_metrics.append(m)
        rows.append((f"t={t:.2f}s", im_a, im_b, im_d, m))

    header_h = 32
    pad = 12
    cell_w = rows[0][1].size[0]
    total_w = cell_w * 3 + pad * 4
    total_h = sum(r[1].size[1] + header_h + pad for r in rows) + pad
    sheet = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    dr = ImageDraw.Draw(sheet)
    font = load_font(14)
    y = pad
    for lbl, im_a, im_b, im_d, m in rows:
        dr.text((pad, y + 6), f"{lbl} · {from_label}", fill=(220, 224, 232), font=font)
        dr.text((pad * 2 + cell_w, y + 6), f"{lbl} · {to_label}", fill=(220, 224, 232), font=font)
        col = (255, 110, 180) if m["changed_pct"] > 0 else (130, 220, 150)
        dr.text((pad * 3 + cell_w * 2, y + 6), f"DIFF x4 · {m['changed_pct']:.2f}% (max {m['max_delta']})", fill=col, font=font)
        y += header_h
        sheet.paste(im_a, (pad, y))
        sheet.paste(im_b, (pad * 2 + cell_w, y))
        sheet.paste(im_d, (pad * 3 + cell_w * 2, y))
        y += im_a.size[1] + pad

    overall = round(sum(m["changed_pct"] for m in frame_metrics) / max(1, len(frame_metrics)), 4)
    return sheet, {
        "frames": frame_metrics,
        "overall_changed_pct": overall,
        "any_pixel_changed": any(m["changed_pixels"] > 0 for m in frame_metrics),
        "width": sheet.size[0],
        "height": sheet.size[1],
    }
