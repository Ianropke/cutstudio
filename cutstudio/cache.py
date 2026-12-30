"""Content-addressed segment-cache med SHA-256 hash og automatisk LRU-oprydning."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from cutstudio.direction import normalize_render_profile
from cutstudio.inspect import resolve_project_path
from cutstudio.schema import ClipEntry, Timeline, VideoSegment


def _file_fingerprint(path: Path) -> str:
    try:
        st = path.stat()
        return f"{path.name}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return str(path)


def compute_segment_cache_key(
    seg: VideoSegment,
    clip: ClipEntry,
    timeline: Timeline,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    use_originals: bool,
    *,
    render_profile: str = "master",
    eff_w: int | None = None,
    eff_h: int | None = None,
    eff_fps: float | None = None,
) -> str:
    """Beregn deterministisk SHA-256 nøgle over alle visuelle input og parametre for ét V1-segment."""
    media_fp = ""
    if seg.video_override:
        ov_p = resolve_project_path(project_root, seg.video_override)
        media_fp = f"override:{_file_fingerprint(ov_p)}"
    else:
        src_p = resolve_project_path(project_root, clip.source_path)
        px_p = resolve_project_path(project_root, clip.proxy_path) if clip.proxy_path else None
        active_p = src_p if (use_originals or seg.crop or seg.rotate_deg or not px_p or not px_p.exists()) else px_p
        media_fp = _file_fingerprint(active_p)

    lut_fp = ""
    if timeline.look_lut:
        if str(timeline.look_lut).strip().lower() in ("warm_editorial", "high_contrast_punch", "clean_neutral"):
            lut_fp = f"builtin:{str(timeline.look_lut).strip().lower()}"
        else:
            lut_p = resolve_project_path(project_root, timeline.look_lut)
            lut_fp = _file_fingerprint(lut_p)

    panel_fps = []
    for p in seg.companion_panels:
        pc = clips_map.get(p.clip_id)
        if pc:
            p_src = resolve_project_path(project_root, pc.source_path)
            p_px = resolve_project_path(project_root, pc.proxy_path) if pc.proxy_path else None
            p_active = p_src if (use_originals or p.crop or not p_px or not p_px.exists()) else p_px
            p_fp = _file_fingerprint(p_active)
            p_hdr = bool(pc.is_hdr)
        else:
            p_fp = p.clip_id
            p_hdr = False
        panel_fps.append({"panel": p.model_dump(), "fp": p_fp, "is_hdr": p_hdr})

    overlay_fps: list[dict] = []
    for ov in (getattr(seg, "overlay_layers", None) or []):
        ov_d = dict(ov) if isinstance(ov, dict) else (ov.model_dump() if hasattr(ov, "model_dump") else {"raw": str(ov)})
        raw_p = ov_d.get("path") or ov_d.get("file") or ""
        ov_fp = None
        if isinstance(raw_p, str) and raw_p and not raw_p.startswith("studio://"):
            cand = Path(raw_p)
            if not cand.is_absolute():
                cand = project_root / cand
            if cand.exists():
                ov_fp = _file_fingerprint(cand)
        overlay_fps.append({"ov": ov_d, "fp": ov_fp})

    eff_prof = normalize_render_profile(render_profile)
    payload = {
        "schema": "cutstudio_seg_v8_overlays",
        "render_profile": eff_prof,
        "use_originals": bool(use_originals),
        "is_hdr": bool(clip.is_hdr),
        "media_fp": media_fp,
        "lut_fp": lut_fp,
        "style_pack": getattr(timeline, "style_pack", None),
        "w": int(eff_w or timeline.width),
        "h": int(eff_h or timeline.height),
        "fps": float(eff_fps or timeline.fps),
        "grain": timeline.film_grain,
        "default_stab": timeline.default_stabilize,
        "seg": {
            "clip_id": seg.clip_id,
            "in_sec": seg.in_sec,
            "out_sec": seg.out_sec,
            "speed": seg.speed,
            "optical_flow": seg.optical_flow,
            "layout_mode": seg.layout_mode,
            "bg_color": seg.bg_color,
            "crop": seg.crop.model_dump() if seg.crop else None,
            "rotate_deg": seg.rotate_deg,
            "gamma": seg.gamma,
            "brightness": seg.brightness,
            "zoom_start": seg.zoom_start,
            "zoom_end": seg.zoom_end,
            "zoom_ease": seg.zoom_ease,
            "zoom_anchor_x": seg.zoom_anchor_x,
            "zoom_anchor_y": seg.zoom_anchor_y,
            "speed_ramp": seg.speed_ramp,
            "speed_ramp_strength": seg.speed_ramp_strength,
            "stutter_events": [s.model_dump() for s in seg.stutter_events],
            "output_stepped_fps": seg.output_stepped_fps,
            "frame_echo": seg.frame_echo.model_dump() if seg.frame_echo else None,
            "stabilize": seg.stabilize,
            "stabilize_smoothing": seg.stabilize_smoothing,
            "video_override": seg.video_override,
            "video_override_offset_sec": seg.video_override_offset_sec,
            "video_override_is_timeline_speed": seg.video_override_is_timeline_speed,
            "panels": panel_fps,
            "overlay_layers": overlay_fps,
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class SegmentCache:
    """Disk-baseret segment-cache med automatisk LRU-begrænsning (standard max 4 GB)."""

    def __init__(self, cache_dir: Path, max_bytes: int = 4 * 1024 * 1024 * 1024):
        self.cache_dir = cache_dir
        self.max_bytes = max_bytes
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.mp4"

    def get(self, key: str) -> Path | None:
        p = self.path_for(key)
        if p.exists() and p.stat().st_size > 128:
            os.utime(p, None)
            return p
        return None

    def invalidate(self, key: str) -> bool:
        p = self.path_for(key)
        if p.exists():
            try:
                p.unlink()
                return True
            except OSError:
                return False
        return False

    def put(self, key: str, rendered_file: Path) -> Path:
        dst = self.path_for(key)
        tmp = self.cache_dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.mp4.tmp"
        try:
            shutil.copy2(rendered_file, tmp)
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        self.evict_if_needed()
        return dst

    def evict_if_needed(self) -> int:
        files = []
        total = 0
        for f in self.cache_dir.glob("*.mp4"):
            try:
                st = f.stat()
            except OSError:
                continue
            files.append((st.st_mtime_ns, st.st_size, f))
            total += st.st_size
        if total <= self.max_bytes:
            return 0
        files.sort(key=lambda x: x[0])
        removed = 0
        for _, sz, f in files:
            if total <= self.max_bytes:
                break
            try:
                f.unlink()
                total -= sz
                removed += 1
            except OSError:
                pass
        return removed

    def stats(self) -> dict:
        total = 0
        count = 0
        for f in self.cache_dir.glob("*.mp4"):
            try:
                total += f.stat().st_size
                count += 1
            except OSError:
                pass
        return {
            "cache_dir": str(self.cache_dir),
            "entries": count,
            "size_mb": round(total / (1024 * 1024), 2),
            "max_mb": round(self.max_bytes / (1024 * 1024), 1),
        }
