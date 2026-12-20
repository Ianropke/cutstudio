"""Kompilér Timeline -> deterministisk 25 fps MP4 via VideoToolbox, content-addressed cache & parallel rendering."""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from cutstudio.audio_mix import synth_sfx_wav
from cutstudio.cache import SegmentCache, compute_segment_cache_key
from cutstudio.inspect import resolve_project_path
from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin, has_filter
from cutstudio.schema import (
    ClipEntry,
    ClipsIndex,
    CropBox,
    RenderResult,
    Timeline,
    TitleCard,
    VideoSegment,
    VolumeKeyframe,
    validate_timeline_against_index,
)
from cutstudio.studio_fabric import recommended_render_workers
from cutstudio.web_overlay import render_web_overlay_sequence

XFADE_TRANSITION_MAP = {
    "whip_left": "slideleft",
    "whip_right": "slideright",
    "dip_cream": "fadewhite",
    "dissolve": "fade",
    "flash_white": "fadewhite",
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
    """Kopier videostream tabsfrit uden lydspor (-c:v copy -an) og verificér 0 audio streams."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_mp4), "-c:v", "copy", "-an", "-movflags", "+faststart", str(dst_mp4),
        ],
        check=True,
    )
    info = probe_media_streams(dst_mp4)
    if not info.get("exists") or info.get("video_streams", 0) < 1 or info.get("audio_streams", 1) != 0:
        raise RuntimeError(f"Lydløs eksport-verifikation fejlede for {dst_mp4}: {info}")
    return info


def load_title_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Futura.ttc",
        "/System/Library/Fonts/Avenir Next.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_title_card_png(card: TitleCard, width: int, height: int, out_png: Path) -> Path:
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


def rotate_filter_prefix(rotate_deg: int) -> str:
    if rotate_deg == 90:
        return "transpose=1,"
    if rotate_deg == 180:
        return "hflip,vflip,"
    if rotate_deg == 270:
        return "transpose=2,"
    return ""


def build_look_filter(timeline: Timeline, project_root: Path) -> str:
    parts: list[str] = []
    if timeline.look_lut:
        lut_p = resolve_project_path(project_root, timeline.look_lut)
        if not lut_p.exists():
            raise FileNotFoundError(f"LUT-fil ikke fundet: {lut_p}")
        if not has_filter("lut3d"):
            raise RuntimeError("FFmpeg mangler 'lut3d'-filteret til look_lut.")
        escaped = str(lut_p).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
        parts.append(f"lut3d=file='{escaped}'")
    if timeline.film_grain > 0:
        strength = max(1, int(round(timeline.film_grain)))
        parts.append(f"noise=alls={strength}:allf=t")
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
) -> Path:
    ffmpeg = get_ffmpeg_bin()
    raw_trim = work_dir / f"{tag}_raw.mp4"
    trf_file = work_dir / f"{tag}_transforms.trf"
    stab_trim = work_dir / f"{tag}_stab.mp4"

    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{in_sec:.4f}", "-t", f"{src_dur:.4f}", "-i", str(media_path),
            "-an", "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "14M", "-pix_fmt", "yuv420p",
            str(raw_trim),
        ],
        check=True,
    )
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
            "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "14M", "-pix_fmt", "yuv420p",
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
) -> None:
    panels = [
        {"clip_id": seg.clip_id, "in_sec": seg.in_sec, "speed": seg.speed, "crop": seg.crop, "stabilize": seg.stabilize, "smoothing": seg.stabilize_smoothing},
        *[{"clip_id": p.clip_id, "in_sec": p.in_sec, "speed": p.speed, "crop": p.crop, "stabilize": p.stabilize, "smoothing": p.stabilize_smoothing} for p in seg.companion_panels],
    ]
    n_panels = len(panels)
    margin_x = int(round(timeline.width * 0.04)) // 2 * 2
    gap = 24
    avail_w = timeline.width - 2 * margin_x - gap * (n_panels - 1)
    panel_w = (avail_w // n_panels) // 2 * 2
    panel_h = int(round(timeline.height * 0.86)) // 2 * 2
    max_9_16_w = int(round(panel_h * 9 / 16)) // 2 * 2
    if n_panels == 2:
        panel_w = min(panel_w, int(round(panel_h * 0.72)) // 2 * 2)
    else:
        panel_w = min(panel_w, max_9_16_w)

    total_row_w = n_panels * panel_w + (n_panels - 1) * gap
    start_x = (timeline.width - total_row_w) // 2
    top_y = (timeline.height - panel_h) // 2

    ff_bg = hex_to_ffmpeg_color(seg.bg_color)
    cmd: list[str] = [
        get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={ff_bg}:s={timeline.width}x{timeline.height}:r={timeline.fps:.3f}:d={tl_dur:.4f}",
    ]
    filter_parts: list[str] = []
    cur_lbl = "[0:v]"
    can_stab = has_filter("vidstabdetect") and has_filter("vidstabtransform")
    look_suffix = f",{look_filter}" if look_filter else ""

    for i, p in enumerate(panels):
        clip = clips_map[p["clip_id"]]
        mpath = source_media_path(clip, project_root, use_originals, has_crop=p["crop"] is not None)
        if clip.media_type == "image":
            cmd += ["-loop", "1", "-framerate", f"{timeline.fps:.3f}", "-t", f"{tl_dur:.4f}", "-i", str(mpath)]
            pts_expr = ""
        else:
            src_dur = max(0.08, tl_dur * p["speed"])
            do_stab = can_stab and (p["stabilize"] if p["stabilize"] is not None else timeline.default_stabilize)
            if do_stab:
                stab_path = stabilize_segment_video(mpath, p["in_sec"], src_dur, p["smoothing"], work_dir, f"{seg.id}_p{i}")
                cmd += ["-i", str(stab_path)]
            else:
                cmd += ["-ss", f"{p['in_sec']:.4f}", "-t", f"{src_dur:.4f}", "-i", str(mpath)]
            pts_expr = f"setpts=(PTS-STARTPTS)/{p['speed']:.6f},"

        in_idx = i + 1
        c_prefix = crop_filter_prefix(p["crop"])
        p_lbl = f"[pan_{i}]"
        filter_parts.append(
            f"[{in_idx}:v]{c_prefix}{pts_expr}fps={timeline.fps:.3f},"
            f"scale={panel_w}:{panel_h}:force_original_aspect_ratio=increase,"
            f"crop={panel_w}:{panel_h},setsar=1{look_suffix}{p_lbl}"
        )
        px = start_x + i * (panel_w + gap)
        nxt_lbl = f"[ov_{i}]"
        filter_parts.append(f"{cur_lbl}{p_lbl}overlay={px}:{top_y}:shortest=1{nxt_lbl}")
        cur_lbl = nxt_lbl

    filter_parts.append(f"{cur_lbl}format=yuv420p[vout]")
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-an", "-t", f"{tl_dur:.4f}",
        "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "8M", "-pix_fmt", "yuv420p", str(seg_out),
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
) -> None:
    seg = item["segment"]
    clip = clips_map[seg.clip_id]
    tl_dur = item["timeline_duration"]

    if seg.layout_mode in ("diptych", "triptych") and seg.companion_panels and timeline.aspect_ratio == "16:9":
        render_multipanel_segment(
            seg, tl_dur, timeline, clips_map, project_root, use_originals, look_filter, work_dir, seg_out
        )
        return

    media_path = source_media_path(clip, project_root, use_originals, has_crop=(seg.crop is not None or seg.rotate_deg != 0))
    zoom_filter = build_zoom_filter(seg, tl_dur, timeline.width, timeline.height, timeline.fps)
    vf_layout = build_video_filter(
        seg.layout_mode,
        timeline.width,
        timeline.height,
        seg.bg_color,
        look_filter=look_filter,
        exposure_filter=exposure_filter_part(seg.gamma, seg.brightness),
        zoom_filter=zoom_filter,
    )
    r_prefix = rotate_filter_prefix(seg.rotate_deg)
    c_prefix = crop_filter_prefix(seg.crop)

    if clip.media_type == "image" and not seg.video_override:
        vf = f"{r_prefix}{c_prefix}fps={timeline.fps:.3f},{vf_layout},format=yuv420p"
        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", f"{timeline.fps:.3f}", "-t", f"{tl_dur:.4f}", "-i", str(media_path),
            "-an", "-vf", vf, "-t", f"{tl_dur:.4f}",
            "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "8M", "-pix_fmt", "yuv420p", str(seg_out),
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

        do_stab = can_stab and (seg.stabilize if seg.stabilize is not None else timeline.default_stabilize)
        if do_stab:
            stab_path = stabilize_segment_video(
                media_path, eff_in_sec, src_dur, seg.stabilize_smoothing, work_dir, f"seg_{idx_i:03d}"
            )
            in_args = ["-i", str(stab_path)]
        else:
            in_args = ["-ss", f"{eff_in_sec:.4f}", "-t", f"{src_dur:.4f}", "-i", str(media_path)]

        pts_stage = build_speed_ramp_pts_expr(seg, src_dur, tl_dur, eff_speed)
        fps_stage = (
            f"minterpolate=fps={timeline.fps:.3f}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
            if seg.optical_flow and eff_speed < 0.7 and has_filter("minterpolate")
            else f"fps={timeline.fps:.3f}"
        )
        vf = f"{r_prefix}{c_prefix}{pts_stage},{fps_stage},{vf_layout},format=yuv420p"
        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            *in_args, "-an", "-vf", vf, "-t", f"{tl_dur:.4f}",
            "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "8M", "-pix_fmt", "yuv420p", str(seg_out),
        ]
    subprocess.run(cmd, check=True)


def merge_v1_segments(
    seg_files: list[Path],
    layout: list[dict],
    fps: float,
    out_mp4: Path,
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
            filter_parts.append(
                f"{cur_lbl}[s{i}]xfade=transition={xf_name}:duration={overlap:.4f}:offset={offset:.4f},settb=AVTB{nxt_lbl}"
            )
        else:
            filter_parts.append(f"{cur_lbl}[s{i}]concat=n=2:v=1:a=0,settb=AVTB{nxt_lbl}")
        cur_lbl = nxt_lbl

    filter_parts.append(f"{cur_lbl}format=yuv420p[v1out]")
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[v1out]", "-an",
        "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "10M", "-pix_fmt", "yuv420p", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return out_mp4


def render_timeline(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    out_mp4: Path,
    use_originals: bool = False,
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
) -> RenderResult:
    """Render tidslinje til 24/25/30 fps H.264 MP4 med content-addressed segment-cache og parallel eksekvering."""
    t_start = time.monotonic()
    errors = validate_timeline_against_index(timeline, index)
    if errors:
        raise ValueError("Ugyldig timeline.json:\n - " + "\n - ".join(errors))

    clips_map = index.by_id()
    layout = timeline.computed_v1_layout()
    total_dur = timeline.total_duration_sec
    look_filter = build_look_filter(timeline, project_root)
    can_stab = has_filter("vidstabdetect") and has_filter("vidstabtransform")

    cache = SegmentCache(project_root / ".segment_cache") if use_cache else None
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_segs = len(layout)

    with tempfile.TemporaryDirectory(prefix="cutstudio_render_") as tmpdir:
        tmp = Path(tmpdir)
        seg_files: list[Path | None] = [None] * n_segs
        cache_hits = 0
        pending_jobs: list[tuple[int, dict, str | None]] = []

        for idx_i, item in enumerate(layout):
            seg = item["segment"]
            clip = clips_map[seg.clip_id]
            key = compute_segment_cache_key(seg, clip, timeline, clips_map, project_root, use_originals) if cache else None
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
                    idx_i, item, timeline, clips_map, project_root, use_originals, look_filter, can_stab, tmp, local_out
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
        v1_merged = merge_v1_segments(resolved_seg_files, layout, timeline.fps, tmp / "v1_merged.mp4")

        # 2. Udtræk kildelyd med J/L-cut offsets + A1 VO / A2 SFX / A3 Musik
        audio_tracks: list[tuple[Path, float, float, float, float, float, str | None]] = []
        for idx_i, item in enumerate(layout):
            seg = item["segment"]
            clip = clips_map[seg.clip_id]
            if seg.use_source_audio and clip.has_audio and clip.media_type == "video":
                mpath = source_media_path(clip, project_root, use_originals)
                a_src_in = max(0.0, seg.in_sec + seg.audio_in_offset)
                a_src_out = min(clip.duration_sec, seg.out_sec + seg.audio_out_offset)
                a_src_dur = a_src_out - a_src_in
                if a_src_dur > 0.03:
                    a_tl_start = max(0.0, float(item["timeline_start"]) + (a_src_in - seg.in_sec) / seg.speed)
                    wav_out = tmp / f"a2_src_{idx_i:03d}.wav"
                    af_parts = [*build_atempo_chain(seg.speed), "aresample=48000"]
                    subprocess.run(
                        [
                            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{a_src_in:.4f}", "-t", f"{a_src_dur:.4f}", "-i", str(mpath),
                            "-vn", "-af", ",".join(af_parts), "-ac", "2", "-ar", "48000", str(wav_out),
                        ],
                        check=True,
                    )
                    audio_tracks.append((wav_out, a_tl_start, seg.audio_gain_db, 0.02, 0.02, a_src_dur / seg.speed, None))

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
        audio_cache_dir = project_root / ".audio_cache"
        extra_groups = [
            ("vo", timeline.a1_voiceover, 0.0),
            ("sfx", timeline.a2_sfx, 0.0),
            (
                "music",
                [] if eff_mute_music else timeline.a3_music,
                timeline.auto_duck_music_db if has_vo and not any(m.volume_keyframes for m in timeline.a3_music) else 0.0,
            ),
        ]
        for prefix, clips_group, duck_db in extra_groups:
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
                cmd += ["-i", str(src_p), "-vn", "-ac", "2", "-ar", "48000", str(wav_out)]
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
                    )
                )

        # 3. Endelig komposit af V1 + V2 titelkort + samlet lydmix
        if progress_cb:
            progress_cb("mux", n_segs, n_segs, "Endelig komposit (V1 + V2 + Audio)...")
        cmd: list[str] = [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(v1_merged)]
        filter_parts: list[str] = []
        v_cur = "[0:v]"
        input_idx = 1

        for t_idx, card in enumerate(timeline.v2_titles):
            card_png = tmp / f"title_{t_idx:03d}.png"
            render_title_card_png(card, timeline.width, timeline.height, card_png)
            cmd += ["-loop", "1", "-t", f"{total_dur:.4f}", "-i", str(card_png)]
            v_next = f"[v_ov_{t_idx}]"
            t_end = card.start_sec + card.duration_sec
            filter_parts.append(
                f"{v_cur}[{input_idx}:v]overlay=0:0:enable='between(t,{card.start_sec:.3f},{t_end:.3f})'{v_next}"
            )
            v_cur = v_next
            input_idx += 1

        # Deterministiske post-grade HTML/SVG web overlays (EXACT BT.709 color matrix + alpha)
        for o_idx, ov in enumerate(timeline.v2_overlays):
            ov_fps = int(round(timeline.fps))
            ov_res = render_web_overlay_sequence(
                template_ref=ov.template,
                width=timeline.width,
                height=timeline.height,
                fps=ov_fps,
                duration_ms=ov.duration_sec * 1000.0,
                props=ov.props,
                cache_dir=project_root / ".overlay_cache",
                base_dirs=[project_root],
                aspect=timeline.aspect_ratio,
                require_non_empty=ov.require_non_empty,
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

            for a_idx, (wav_p, start_sec, gain_db, fade_in, fade_out, dur_sec, kf_filter) in enumerate(audio_tracks):
                cmd += ["-i", str(wav_p)]
                delay_ms = max(0, int(round(start_sec * 1000)))
                chain = [f"volume={gain_db:.2f}dB"]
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
                input_idx += 1

            eff_lufs = target_lufs if target_lufs is not None else timeline.target_lufs
            use_loudnorm = eff_lufs is not None and has_filter("loudnorm")
            if len(mix_labels) == 1:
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

        if strip_audio:
            cmd += [
                "-filter_complex", ";".join(filter_parts),
                "-map", v_cur, "-an", "-t", f"{total_dur:.4f}",
                "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "8M",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
            ]
        else:
            cmd += [
                "-filter_complex", ";".join(filter_parts),
                "-map", v_cur, "-map", "[a_out]", "-t", f"{total_dur:.4f}",
                "-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", "8M",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out_mp4),
            ]
        subprocess.run(cmd, check=True)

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
    )
