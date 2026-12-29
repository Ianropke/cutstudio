"""F2: Unified BT.709 seam QA for all V1 cuts and portal_chain transitions.

Uses BT.709 luminance (`0.2126*R + 0.7152*G + 0.0722*B`) matching CelStudio's
`engine/seam_qa.py`, preserves strict thresholds for continuous/non-intentional
transitions, and reports intentional V1 cuts (`cut`, `dip_black`, `dip_cream`,
`flash_white`, `flash_invert`) as `INFO` without triggering `FAIL`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from cutstudio.mcp_envelope import StudioToolError, ok_envelope, safe_join_root
from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin
from cutstudio.project_store import ProjectStore, atomic_write_text, slugify
from cutstudio.schema import Timeline

LUMA_STANDARD = "BT.709"

INTENTIONAL_CUT_TRANSITIONS = frozenset({
    "cut",
    "dip_black",
    "dip_cream",
    "flash_white",
    "flash_invert",
})

SEAM_THRESHOLDS: dict[str, float] = {
    "luma_fail_single_frame": 3.0,
    "luma_warn_single_frame": 2.0,
    "luma_fail_net_window": 4.0,
    "step_bounce_fail_ratio": 2.5,
    "step_bounce_fail_min_mae": 10.0,
}


def frame_luma_bt709_rgb(frames_rgb: np.ndarray) -> np.ndarray:
    """Compute BT.709 luminance (0..255 float32) from RGB frame array `(..., H, W, 3)`."""
    arr = frames_rgb.astype(np.float32, copy=False)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def _probe_video(mp4_path: Path) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                get_ffprobe_bin(), "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
                "-of", "json", str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        info = json.loads(proc.stdout)
    except Exception as exc:
        raise StudioToolError("INVALID_MEDIA", f"ffprobe failed for '{mp4_path}': {exc}") from exc

    streams = info.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise StudioToolError("INVALID_MEDIA", f"No video stream found in '{mp4_path}'")

    def _parse_fps(val: str | None) -> float:
        if not val or val == "0/0":
            return 0.0
        if "/" in val:
            num, den = val.split("/", 1)
            return float(num) / float(den) if float(den) != 0 else 0.0
        return float(val)

    fps = _parse_fps(vstream.get("avg_frame_rate")) or _parse_fps(vstream.get("r_frame_rate")) or 24.0
    duration = float((info.get("format") or {}).get("duration") or 0.0)
    return {
        "duration_sec": round(duration, 4),
        "fps": round(fps, 4),
        "width": int(vstream.get("width") or 0),
        "height": int(vstream.get("height") or 0),
    }


def compute_transition_seam_metrics(
    mp4_path: Path,
    t_center: float,
    fps: float,
    total_dur_sec: float,
    out_w: int,
    out_h: int,
    *,
    window_half_sec: float = 0.50,
    intentional_cut: bool = False,
) -> dict[str, Any]:
    """Compute native-fps BT.709 seam metrics around `t_center`.

    Strict thresholds apply when `intentional_cut=False` (e.g. `portal_chain`, dissolves,
    or explicit continuous-motion boundaries). Intentional cuts keep all raw measurements
    and `raw_luma_gate` / `raw_step_bounce_gate`, while reporting `INFO` instead of `FAIL`.
    """
    fps_v = max(12.0, float(fps))
    t0 = max(0.0, float(t_center) - float(window_half_sec))
    t1 = min(max(t0 + 0.25, float(total_dur_sec)), float(t_center) + float(window_half_sec))
    dur = max(0.25, t1 - t0)
    w_s = 270
    h_s = max(64, int(round(w_s * (max(1, out_h) / max(1, out_w)))) // 2 * 2)

    proc = subprocess.Popen(
        [
            get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
            "-ss", f"{t0:.4f}", "-t", f"{dur:.4f}", "-i", str(mp4_path),
            "-vf", f"fps={fps_v:.4f},scale={w_s}:{h_s}:flags=bilinear",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    raw_bytes = proc.stdout.read()
    proc.wait()
    frame_bytes = w_s * h_s * 3
    n_fr = len(raw_bytes) // frame_bytes
    if n_fr < 2:
        raw_gate = "WARN"
        out_gate = "INFO" if intentional_cut else raw_gate
        return {
            "luma_standard": LUMA_STANDARD,
            "fps": round(fps_v, 3),
            "frames_decoded": n_fr,
            "max_abs_dluma": 0.0,
            "abs_max_dluma": 0.0,
            "net_dl": 0.0,
            "max_step_mae": 0.0,
            "step_baseline_mae": 0.0,
            "step_bounce_ratio": 0.0,
            "stutter_flag": False,
            "intentional_cut": bool(intentional_cut),
            "raw_luma_gate": raw_gate,
            "raw_step_bounce_gate": raw_gate,
            "luma_gate": out_gate,
            "step_bounce_gate": out_gate,
            "frames": [],
        }

    frames = np.frombuffer(raw_bytes[: n_fr * frame_bytes], dtype=np.uint8).reshape((n_fr, h_s, w_s, 3)).astype(np.float32)
    luma = frame_luma_bt709_rgb(frames).mean(axis=(1, 2))
    dluma = np.zeros(n_fr, dtype=np.float32)
    dluma[1:] = luma[1:] - luma[:-1]
    step_mae = np.zeros(n_fr, dtype=np.float32)
    step_mae[1:] = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2, 3))

    c_idx = max(1, min(n_fr - 1, int(round((float(t_center) - t0) * fps_v))))
    lo = max(1, c_idx - 4)
    hi = min(n_fr - 1, c_idx + 5)

    dl_slice = dluma[lo : hi + 1]
    st_slice = step_mae[lo : hi + 1]
    max_dl_idx = lo + int(np.argmax(np.abs(dl_slice)))
    max_st_idx = lo + int(np.argmax(st_slice))

    max_dl_signed = float(dluma[max_dl_idx])
    abs_max_dl = abs(max_dl_signed)
    net_dl = float(luma[min(n_fr - 1, c_idx + 4)] - luma[max(0, c_idx - 2)])
    max_step = float(step_mae[max_st_idx])

    other_steps = [float(step_mae[i]) for i in range(1, n_fr) if i != max_st_idx]
    baseline = float(np.median(other_steps)) if other_steps else float(step_mae[1])
    bounce_ratio = max_step / max(1.0, baseline)

    stutter_flag = any(
        (float(step_mae[i]) < 1.5 and (
            (i > 1 and float(step_mae[i - 1]) > 15.0) or (i + 1 < n_fr and float(step_mae[i + 1]) > 15.0)
        ))
        for i in range(lo, hi + 1)
    )

    if abs_max_dl > SEAM_THRESHOLDS["luma_fail_single_frame"] or abs(net_dl) > SEAM_THRESHOLDS["luma_fail_net_window"]:
        raw_luma_gate = "FAIL"
    elif abs_max_dl > SEAM_THRESHOLDS["luma_warn_single_frame"]:
        raw_luma_gate = "WARN"
    else:
        raw_luma_gate = "PASS"

    raw_step_bounce_gate = (
        "FAIL"
        if (
            bounce_ratio >= SEAM_THRESHOLDS["step_bounce_fail_ratio"]
            and max_step >= SEAM_THRESHOLDS["step_bounce_fail_min_mae"]
        )
        or stutter_flag
        else "PASS"
    )

    luma_gate = "INFO" if intentional_cut else raw_luma_gate
    step_bounce_gate = "INFO" if intentional_cut else raw_step_bounce_gate

    f_lo = max(0, c_idx - 6)
    f_hi = min(n_fr - 1, c_idx + 7)
    per_frame = [
        {
            "t_sec": round(t0 + i / fps_v, 3),
            "luma": round(float(luma[i]), 2),
            "dluma": round(float(dluma[i]), 2),
            "step_mae": round(float(step_mae[i]), 2),
        }
        for i in range(f_lo, f_hi + 1)
    ]

    return {
        "luma_standard": LUMA_STANDARD,
        "fps": round(fps_v, 3),
        "frames_decoded": n_fr,
        "max_abs_dluma": round(max_dl_signed, 2),
        "abs_max_dluma": round(abs_max_dl, 2),
        "max_dluma_t_sec": round(t0 + max_dl_idx / fps_v, 3),
        "net_dl": round(net_dl, 2),
        "max_step_mae": round(max_step, 2),
        "max_step_t_sec": round(t0 + max_st_idx / fps_v, 3),
        "step_baseline_mae": round(baseline, 2),
        "step_bounce_ratio": round(bounce_ratio, 2),
        "stutter_flag": bool(stutter_flag),
        "intentional_cut": bool(intentional_cut),
        "raw_luma_gate": raw_luma_gate,
        "raw_step_bounce_gate": raw_step_bounce_gate,
        "luma_gate": luma_gate,
        "step_bounce_gate": step_bounce_gate,
        "frames": per_frame,
    }


def derive_timeline_seam_boundaries(
    timeline: Timeline,
    *,
    skip_macro_bridges: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Return `(mode, boundaries)` for either a `portal_chain` or regular V1 timeline."""
    cfg = timeline.portal_chain
    if cfg is not None and cfg.enabled:
        from cutstudio.portal_chain import compute_node_depths, compute_node_times, resolve_active_nodes

        nodes = resolve_active_nodes(cfg, skip_macro_bridges=skip_macro_bridges)
        ref_depths = compute_node_depths(nodes)
        times = compute_node_times(nodes, ref_depths, float(cfg.duration_sec), cfg.depth_curve)
        boundaries: list[dict[str, Any]] = []
        for k in range(len(nodes) - 1):
            boundaries.append({
                "index": k + 1,
                "transition": f"{nodes[k].id} -> {nodes[k + 1].id}",
                "transition_type": "portal_chain",
                "from_role": nodes[k].role,
                "to_role": nodes[k + 1].role,
                "boundary_sec": round(float(times[k + 1]), 3),
                "intentional_cut": False,
            })
        return "portal_chain", boundaries

    layout = timeline.computed_v1_layout()
    boundaries = []
    for k in range(len(layout) - 1):
        seg_a = layout[k]["segment"]
        seg_b = layout[k + 1]["segment"]
        t_boundary = float(layout[k + 1]["timeline_start"]) + float(layout[k + 1]["transition_overlap"]) / 2.0
        tr_type = str(seg_b.transition_in or "cut")
        boundaries.append({
            "index": k + 1,
            "transition": f"{seg_a.id} -> {seg_b.id}",
            "transition_type": tr_type,
            "from_segment_id": seg_a.id,
            "to_segment_id": seg_b.id,
            "boundary_sec": round(t_boundary, 3),
            "intentional_cut": tr_type in INTENTIONAL_CUT_TRANSITIONS,
        })
    return "v1_cuts", boundaries


def _extract_strip_png(
    mp4_path: Path,
    t_center: float,
    total_dur: float,
    strip_png: Path,
    *,
    sample_fps: float = 3.0,
    window_half_sec: float = 0.50,
    tile_w: int = 216,
    out_w: int = 1080,
    out_h: int = 1920,
) -> Path:
    tile_h = max(120, int(round(tile_w * (max(1, out_h) / max(1.0, float(out_w))))))
    t_start = max(0.0, t_center - window_half_sec)
    t_end = min(max(t_start + 0.25, total_dur), t_center + window_half_sec)
    dur = max(0.25, t_end - t_start)
    n_cols = max(3, int(round(window_half_sec * 2.0 * sample_fps)) + 1)
    strip_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t_start:.3f}", "-t", f"{dur:.3f}", "-i", str(mp4_path),
            "-vf", (
                f"fps={sample_fps:.3f},"
                f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
                f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color=0x101012,"
                f"tile={n_cols}x1:padding=4:color=0x101012"
            ),
            "-frames:v", "1", str(strip_png),
        ],
        check=True,
    )
    return strip_png


def audit_timeline_seams(
    mp4_path: Path,
    timeline: Timeline | None = None,
    *,
    out_dir: Path | None = None,
    cut_timestamps_sec: list[float] | None = None,
    window_half_sec: float = 0.50,
    generate_strips: bool = False,
    sample_fps: float = 3.0,
    tile_w: int = 216,
    skip_macro_bridges: bool = False,
) -> dict[str, Any]:
    """Audit all transition seams in an MP4 using BT.709 luma and write `seam_metrics.json`."""
    if not mp4_path.is_file():
        raise StudioToolError("TARGET_NOT_FOUND", f"MP4 not found: '{mp4_path}'")

    media = _probe_video(mp4_path)
    fps = float(media["fps"] or (timeline.fps if timeline else 24.0))
    total_dur = float(media["duration_sec"] or (timeline.total_duration_sec if timeline else 0.0))
    out_w = int(media["width"] or (timeline.width if timeline else 1080))
    out_h = int(media["height"] or (timeline.height if timeline else 1920))

    if cut_timestamps_sec is not None:
        mode = "explicit_cuts"
        boundaries = [
            {
                "index": idx + 1,
                "transition": f"cut_{idx + 1:02d}",
                "transition_type": "explicit",
                "boundary_sec": round(float(t), 3),
                "intentional_cut": False,
            }
            for idx, t in enumerate(cut_timestamps_sec)
        ]
    elif timeline is not None:
        mode, boundaries = derive_timeline_seam_boundaries(timeline, skip_macro_bridges=skip_macro_bridges)
    else:
        raise StudioToolError("INVALID_ARGUMENTS", "Provide timeline or cutTimestampsSec")

    dest_dir = Path(out_dir) if out_dir is not None else mp4_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    transitions: list[dict[str, Any]] = []
    strip_images: list[tuple[str, Image.Image]] = []
    for b in boundaries:
        t_center = float(b["boundary_sec"])
        metrics = compute_transition_seam_metrics(
            mp4_path,
            t_center,
            fps,
            total_dur,
            out_w,
            out_h,
            window_half_sec=window_half_sec,
            intentional_cut=bool(b["intentional_cut"]),
        )
        entry = {**b, **metrics}
        if generate_strips:
            strip_png = dest_dir / f"seam_t{b['index']:02d}.png"
            _extract_strip_png(
                mp4_path,
                t_center,
                total_dur,
                strip_png,
                sample_fps=sample_fps,
                window_half_sec=window_half_sec,
                tile_w=tile_w,
                out_w=out_w,
                out_h=out_h,
            )
            entry["strip_png"] = str(strip_png)
            with Image.open(strip_png) as im:
                strip_images.append((
                    f"T{b['index']:02d} {b['transition']} (@ {t_center:.2f}s | dL={metrics['max_abs_dluma']:+.1f}, net={metrics['net_dl']:+.1f})",
                    im.convert("RGB"),
                ))
        transitions.append(entry)

    combined_png_str: str | None = None
    if generate_strips and strip_images:
        combined_png = dest_dir / "seam_all_transitions.png"
        max_w = max(im.width for _, im in strip_images)
        pad = 12
        total_h = sum(im.height + 24 + pad for _, im in strip_images) + pad
        canvas = Image.new("RGB", (max_w + 2 * pad, total_h), (14, 14, 16))
        draw = ImageDraw.Draw(canvas)
        y_cur = pad
        for label, im in strip_images:
            draw.text((pad, y_cur), label, fill=(240, 240, 240))
            canvas.paste(im, (pad, y_cur + 20))
            y_cur += im.height + 24 + pad
        canvas.save(combined_png)
        combined_png_str = str(combined_png)

    summary = {
        "transition_count": len(transitions),
        "luma_fail_count": sum(1 for t in transitions if t["luma_gate"] == "FAIL"),
        "luma_warn_count": sum(1 for t in transitions if t["luma_gate"] == "WARN"),
        "step_bounce_fail_count": sum(1 for t in transitions if t["step_bounce_gate"] == "FAIL"),
        "intentional_cut_count": sum(1 for t in transitions if t["intentional_cut"]),
        "max_abs_dluma_overall": round(max((t["abs_max_dluma"] for t in transitions), default=0.0), 2),
        "max_step_mae_overall": round(max((t["max_step_mae"] for t in transitions), default=0.0), 2),
    }
    status = (
        "fail"
        if (summary["luma_fail_count"] > 0 or summary["step_bounce_fail_count"] > 0)
        else ("warn" if summary["luma_warn_count"] > 0 else "pass")
    )

    seam_metrics_path = dest_dir / "seam_metrics.json"
    payload: dict[str, Any] = {
        "luma_standard": LUMA_STANDARD,
        "mode": mode,
        "status": status,
        "mp4_path": str(mp4_path),
        "fps": round(fps, 3),
        "duration_sec": round(total_dur, 3),
        "thresholds": dict(SEAM_THRESHOLDS),
        "summary": summary,
        "transitions": transitions,
        "seam_metrics_json": str(seam_metrics_path),
    }
    if combined_png_str is not None:
        payload["combined_png"] = combined_png_str

    atomic_write_text(seam_metrics_path, json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def mcp_audit_timeline_seams(
    store: ProjectStore,
    project_id: str,
    timeline_id: str | None = None,
    *,
    mp4_path: str | None = None,
    out_dir: str | None = None,
    cut_timestamps_sec: list[float] | None = None,
    window_half_sec: float = 0.50,
    generate_strips: bool = False,
    skip_macro_bridges: bool = False,
) -> dict[str, Any]:
    """MCP wrapper returning standard ok/error envelope with strict workspace path validation."""
    try:
        pid = str(project_id or "").strip()
        if not pid:
            raise StudioToolError("INVALID_ARGUMENTS", "projectId is required")
        try:
            root = store.resolve_project_root(pid)
        except FileNotFoundError as exc:
            raise StudioToolError("TARGET_NOT_FOUND", str(exc), details={"project_id": pid}) from exc

        tid: str | None = None
        tl: Timeline | None = None
        if timeline_id:
            tid = slugify(str(timeline_id))
            try:
                tl = store.load_timeline(pid, tid)
            except FileNotFoundError as exc:
                raise StudioToolError(
                    "TARGET_NOT_FOUND",
                    str(exc),
                    details={"project_id": pid, "timeline_id": tid},
                ) from exc

        resolved_out: Path | None = None
        if out_dir:
            resolved_out = safe_join_root(root, str(out_dir))

        if mp4_path:
            resolved_mp4 = safe_join_root(root, str(mp4_path))
        elif tid:
            cand = safe_join_root(root, "exports", f"{tid}.mp4")
            if not cand.is_file():
                alt = safe_join_root(root, "exports", "preview_med_lyd.mp4")
                cand = alt
            resolved_mp4 = cand
        else:
            raise StudioToolError("INVALID_ARGUMENTS", "Provide timelineId or mp4Path")

        if not resolved_mp4.is_file():
            raise StudioToolError(
                "TARGET_NOT_FOUND",
                f"MP4 not found: '{resolved_mp4}'",
                details={"project_id": pid, "timeline_id": tid},
            )

        if resolved_out is None:
            resolved_out = resolved_mp4.parent
        try:
            store.assert_writable(pid, resolved_out, is_edit=False)
        except PermissionError as exc:
            raise StudioToolError("READ_ONLY_PROJECT", str(exc), details={"project_id": pid}) from exc

        payload = audit_timeline_seams(
            resolved_mp4,
            tl,
            out_dir=resolved_out,
            cut_timestamps_sec=cut_timestamps_sec,
            window_half_sec=float(window_half_sec),
            generate_strips=bool(generate_strips),
            skip_macro_bridges=bool(skip_macro_bridges),
        )
        return ok_envelope(payload)
    except StudioToolError as exc:
        return exc.to_envelope()
    except PermissionError as exc:
        return StudioToolError("READ_ONLY_PROJECT", str(exc)).to_envelope()
    except Exception as exc:
        return StudioToolError("INVALID_MEDIA", str(exc)).to_envelope()
