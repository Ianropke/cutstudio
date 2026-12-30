"""'Best Moments'-scoring ved ingest (lyd-peaks + udtryk/Vision-eller-fallback + stabilitet)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin
from cutstudio.studio_fabric import heavy_compute_guard
from cutstudio import vision_faces as _vision_faces

BEST_MOMENTS_SCHEMA_VERSION = "best_moments/1.0"


def _probe_duration(video_path: Path) -> float:
    import json

    proc = subprocess.run(
        [get_ffprobe_bin(), "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True, timeout=15,
    )
    return float((json.loads(proc.stdout).get("format") or {}).get("duration") or 0.0)


def _sample_frames(video_path: Path, sample_fps: float = 1.0, max_frames: int = 30) -> list[tuple[float, np.ndarray]]:
    dur = _probe_duration(video_path)
    if dur <= 0.0:
        return []
    with tempfile.TemporaryDirectory(prefix="best_moments_") as td:
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path),
                "-vf", f"fps={float(sample_fps):.2f},scale=160:-2",
                "-frames:v", str(int(max_frames)),
                str(Path(td) / "f_%04d.png"),
            ],
            check=False, timeout=45,
        )
        files = sorted(Path(td).glob("f_*.png"))
        out: list[tuple[float, np.ndarray]] = []
        for i, fp in enumerate(files):
            t = round(min(dur, i / max(0.1, float(sample_fps))), 2)
            out.append((t, np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)))
        return out


def _expression_score_fallback(rgb: np.ndarray) -> float:
    """Deterministic skin-center/contrast proxy when Vision face/smile detector is unavailable."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (r > 60)
    skin_frac = float(np.mean(skin))
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    contrast = min(1.0, float(np.std(luma)) / 65.0)
    return round(float(min(1.0, skin_frac * 2.5 * 0.65 + contrast * 0.35)), 3)


def score_best_moments(
    video_path: str | Path,
    *,
    audio_peaks_sec: list[float] | None = None,
    max_moments: int = 5,
    enable_vision: bool = True,
    sample_fps: float = 1.0,
) -> dict[str, Any]:
    """Score candidate best moments combining audio energy, Apple Vision face presence & stability."""
    vp = Path(video_path).resolve()
    dur = _probe_duration(vp)
    if dur <= 0.0:
        return {
            "schema_version": BEST_MOMENTS_SCHEMA_VERSION,
            "isFallback": True,
            "backend": "no_frames",
            "moments": [],
        }

    frames: list[tuple[float, np.ndarray, list[dict[str, Any]]]] = []
    vision_available = False
    with tempfile.TemporaryDirectory(prefix="best_moments_") as td:
        subprocess.run(
            [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(vp),
                "-vf", f"fps={float(sample_fps):.2f},scale=480:-2",
                "-frames:v", "30",
                str(Path(td) / "f_%04d.png"),
            ],
            check=False, timeout=45,
        )
        files = sorted(Path(td).glob("f_*.png"))
        faces_by_path: dict[str, list[dict[str, Any]]] = {}
        if enable_vision and files:
            vres = _vision_faces.detect_faces_in_images(files)
            if vres.get("backend") == "apple_vision_faces" and not vres.get("isFallback"):
                vision_available = True
                for item in vres.get("results") or []:
                    faces_by_path[str(Path(item["path"]).resolve())] = list(item.get("faces") or [])
        with heavy_compute_guard("best_moments_score", studio="cutstudio", timeout_sec=60.0):
            for i, fp in enumerate(files):
                t = round(min(dur, i / max(0.1, float(sample_fps))), 2)
                frames.append((t, np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8), faces_by_path.get(str(fp.resolve()), [])))

    is_fallback = not vision_available
    backend = "apple_vision_faces" if vision_available else ("disabled" if not enable_vision else "heuristic_expression_fallback")

    if not frames:
        return {
            "schema_version": BEST_MOMENTS_SCHEMA_VERSION,
            "isFallback": is_fallback,
            "backend": backend,
            "moments": [],
        }

    peaks = [float(t) for t in (audio_peaks_sec or [])]
    scored: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None

    for t_sec, rgb, vfaces in frames:
        gray = 0.2126 * rgb[..., 0].astype(np.float32) + 0.7152 * rgb[..., 1].astype(np.float32) + 0.0722 * rgb[..., 2].astype(np.float32)
        if prev_gray is None:
            stability = 0.85
        else:
            mad = float(np.mean(np.abs(gray - prev_gray)))
            stability = max(0.0, min(1.0, 1.0 - mad / 50.0))
        prev_gray = gray

        audio_score = 0.0
        if peaks:
            min_dt = min(abs(t_sec - p) for p in peaks)
            audio_score = max(0.0, 1.0 - min_dt / 1.5)

        if not enable_vision:
            expr_score = 0.0
        elif vision_available:
            if vfaces:
                best = vfaces[0]
                x0, y0, x1, y1 = best["box"]
                area = max(0.0, (x1 - x0) * (y1 - y0))
                conf = float(best.get("confidence") or 0.85)
                cx = (x0 + x1) * 0.5
                center_bonus = max(0.0, 1.0 - abs(cx - 0.5) * 1.4)
                expr_score = round(min(1.0, 0.45 * conf + 0.35 * min(1.0, area * 14.0) + 0.20 * center_bonus), 3)
            else:
                expr_score = 0.0
        else:
            expr_score = _expression_score_fallback(rgb)

        total = round(0.40 * audio_score + 0.35 * expr_score + 0.25 * stability, 3)

        reasons: list[str] = []
        if audio_score >= 0.6:
            reasons.append("audio_peak")
        if vision_available and vfaces:
            reasons.append("face_detected")
        elif expr_score >= 0.45:
            reasons.append("subject_presence")
        if stability >= 0.8:
            reasons.append("stable")
        if not reasons:
            reasons.append("candidate")

        scored.append({
            "time_sec": round(t_sec, 2),
            "score": total,
            "audio_score": round(audio_score, 3),
            "expression_score": expr_score,
            "stability_score": round(stability, 3),
            "face_count": len(vfaces),
            "reason": ",".join(reasons),
        })

    scored.sort(key=lambda m: (-m["score"], m["time_sec"]))
    picked: list[dict[str, Any]] = []
    for item in scored:
        if len(picked) >= max(1, int(max_moments)):
            break
        if any(abs(item["time_sec"] - p["time_sec"]) < 0.9 for p in picked):
            continue
        picked.append(item)

    picked.sort(key=lambda m: m["time_sec"])
    return {
        "schema_version": BEST_MOMENTS_SCHEMA_VERSION,
        "isFallback": is_fallback,
        "backend": backend,
        "moments": picked,
    }


def format_best_moments_labels(report: dict[str, Any]) -> list[str]:
    """Backwards-compatible `list[str]` representation for `GeminiAnalysis.best_moments`."""
    return [
        f"best@{m['time_sec']:.2f}s (score={m['score']:.2f}, {m['reason']})"
        for m in (report.get("moments") or [])
    ]
