"""CutStudio Cinematic Optical Title Engine (16mm Optical Printer, CoreML Depth Occlusion, Vision Matting & Optical Flow).

Designet til Apple Silicon (8 GB RAM-venlig ROI-baseret vektoriseret OpenCV/NumPy):
- Rumlig dybde-okklusion via CelStudios CoreML Depth Anything V2 (`depth_anything`) og/eller CutStudios
  Apple Vision forgrundsmaske (`cutstudio/matting.py`) med edge-aware Fast Guided Filter og blød kant-feathering.
- Kamera-forankring (`optical_flow_lock`) via OpenCV LK+RANSAC / Farneback optical flow med parallaksefaktor.
- Per-glyph organisk rendering og opløsning:
  (a) Forskudt ind-/ud-timing, udvidende spærring og blød individuel drift
  (b) Animeret multi-oktav støj-/16mm-filmkorns-erosion (bogstaver fordamper ujævnt i korn)
  (c) Subtil optisk refraktions-/varmeforvrængning via `cv2.remap`
  (d) Varm anisotropisk halation-bloom med valgfri fysisk light-wrap omkring okkluderende silhuetter
- 16mm Optical Printer-finish: blød optisk MTF + ink-bleed-afrunding, 24 fps gate weave (±0.35-0.45 px),
  0.6 px kromatisk aberration og lysreaktiv blending (`screen`, `luma_reactive`, `sub_luma`, `soft_light`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import uuid
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import cv2  # type: ignore[import-not-found]

    _HAS_CV2 = True
except Exception:  # pragma: no cover - fallback for minimal CI without OpenCV
    cv2 = None  # type: ignore[assignment]
    _HAS_CV2 = False

from cutstudio.inspect import get_ffmpeg_bin, resolve_project_path
from cutstudio.matting import segment_subject_mask
from cutstudio.media_bin import get_ffprobe_bin
from cutstudio.schema import OpticalTitleSpec
from cutstudio.studio_fabric import evict_lru_dir_cache, heavy_compute_guard

DEFAULT_OPTICAL_CACHE_MAX_BYTES = 1024 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mask_meta_path(cache_png: Path) -> Path:
    return cache_png.with_suffix(".meta.json")


def _write_mask_meta(cache_png: Path, backend: str) -> None:
    meta_p = _mask_meta_path(cache_png)
    tmp_p = meta_p.with_name(f".{meta_p.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp_p.write_text(json.dumps({"backend": str(backend)}), encoding="utf-8")
        os.replace(tmp_p, meta_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass


def _read_cached_backend(cache_png: Path, fallback_label: str) -> str:
    meta_p = _mask_meta_path(cache_png)
    if meta_p.exists():
        try:
            data = json.loads(meta_p.read_text(encoding="utf-8"))
            bk = str(data.get("backend") or "").strip()
            if bk:
                return bk if bk.endswith("_cached") else f"{bk}_cached"
        except Exception:
            pass
    return fallback_label if fallback_label.endswith("_cached") else f"{fallback_label}_cached"

REPO_ROOT = Path(__file__).resolve().parent.parent

# Kuraterede macOS-skrifter med eksakte TTC-indeks til 1970'er 16mm / NFB / editorial typografi
_FONT_REGISTRY: dict[str, list[tuple[str, int]]] = {
    "baskerville_italic": [
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Hoefler Text.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Georgia Italic.ttf", 0),
    ],
    "baskerville_regular": [
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Hoefler Text.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Georgia.ttf", 0),
    ],
    "baskerville_semibold_italic": [
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 5),
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2),
    ],
    "baskerville_semibold": [
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 4),
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0),
    ],
    "hoefler_italic": [
        ("/System/Library/Fonts/Supplemental/Hoefler Text.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2),
    ],
    "cochin_italic": [
        ("/System/Library/Fonts/Supplemental/Cochin.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2),
    ],
    "optima_regular": [
        ("/System/Library/Fonts/Optima.ttc", 0),
        ("/System/Library/Fonts/Supplemental/GillSans.ttc", 0),
    ],
    "optima_bold": [
        ("/System/Library/Fonts/Optima.ttc", 1),
        ("/System/Library/Fonts/Optima.ttc", 0),
        ("/System/Library/Fonts/Supplemental/GillSans.ttc", 4),
    ],
    "optima_italic": [
        ("/System/Library/Fonts/Optima.ttc", 2),
        ("/System/Library/Fonts/Supplemental/GillSans.ttc", 2),
    ],
    "gill_sans_light": [
        ("/System/Library/Fonts/Supplemental/GillSans.ttc", 7),
        ("/System/Library/Fonts/Avenir Next.ttc", 10),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 7),
    ],
    "gill_sans_regular": [
        ("/System/Library/Fonts/Supplemental/GillSans.ttc", 0),
        ("/System/Library/Fonts/Optima.ttc", 0),
    ],
    "gill_sans_italic": [
        ("/System/Library/Fonts/Supplemental/GillSans.ttc", 2),
        ("/System/Library/Fonts/Optima.ttc", 2),
    ],
    "futura_medium": [
        ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
        ("/System/Library/Fonts/Avenir Next.ttc", 5),
    ],
    "futura_italic": [
        ("/System/Library/Fonts/Supplemental/Futura.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
    ],
    "avenir_next_regular": [
        ("/System/Library/Fonts/Avenir Next.ttc", 7),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
    ],
    "avenir_next_ultralight": [
        ("/System/Library/Fonts/Avenir Next.ttc", 10),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 5),
    ],
    "helvetica_neue_light": [
        ("/System/Library/Fonts/HelveticaNeue.ttc", 7),
        ("/System/Library/Fonts/Helvetica.ttc", 0),
    ],
}

# 3 kuraterede filmiske presets (kan overskrives felt-for-felt i OpticalTitleSpec)
OPTICAL_TITLE_PRESETS: dict[str, dict[str, Any]] = {
    "nfb_optical_print": {
        "font_family": "baskerville_italic",
        "font_size": 84,
        "letter_spacing_em": 0.05,
        "tracking_expand_em": 0.045,
        "text_color": "#F5EAD4",
        "opacity": 0.90,
        "blend_mode": "luma_reactive",
        "contrast_bed_strength": 0.0,
        "contrast_bed_radius_px": 40.0,
        "fade_in_sec": 1.05,
        "fade_out_sec": 1.15,
        "glyph_stagger_sec": 0.50,
        "glyph_order": "organic",
        "glyph_drift_px": -5.0,
        "erosion_strength": 0.86,
        "refraction_strength": 2.4,
        "refraction_hold_ratio": 0.08,
        "dissolve_blur_px": 1.4,
        "halation_strength": 0.56,
        "halation_anisotropy": 2.5,
        "halation_color": "#FF9552",
        "halation_light_wrap": 0.20,
        "optical_mtf_blur_px": 0.95,
        "ink_bleed": 0.44,
        "gate_weave_px": 0.42,
        "chromatic_aberration_px": 0.65,
        "grain_amount": 0.085,
        "scene_color_bleed": 0.14,
    },
    "emulsion_drift": {
        "font_family": "optima_regular",
        "font_size": 58,
        "letter_spacing_em": 0.18,
        "tracking_expand_em": 0.14,
        "text_color": "#FAF4E8",
        "opacity": 0.86,
        "blend_mode": "screen",
        "contrast_bed_strength": 0.0,
        "contrast_bed_radius_px": 44.0,
        "fade_in_sec": 1.25,
        "fade_out_sec": 1.35,
        "glyph_stagger_sec": 0.60,
        "glyph_order": "center_out",
        "glyph_drift_px": -16.0,
        "erosion_strength": 0.66,
        "refraction_strength": 12.5,
        "refraction_hold_ratio": 0.035,
        "dissolve_blur_px": 5.8,
        "halation_strength": 0.80,
        "halation_anisotropy": 3.4,
        "halation_color": "#FFB070",
        "halation_light_wrap": 0.24,
        "optical_mtf_blur_px": 1.15,
        "ink_bleed": 0.24,
        "gate_weave_px": 0.36,
        "chromatic_aberration_px": 0.72,
        "grain_amount": 0.070,
        "scene_color_bleed": 0.18,
    },
    "emulsion_drift_plus": {
        "font_family": "optima_bold",
        "font_size": 74,
        "letter_spacing_em": 0.16,
        "tracking_expand_em": 0.13,
        "text_color": "#FBF5E9",
        "opacity": 0.90,
        "blend_mode": "emulsion_hybrid",
        "contrast_bed_strength": 0.16,
        "contrast_bed_radius_px": 48.0,
        "fade_in_sec": 0.72,
        "fade_out_sec": 0.88,
        "glyph_stagger_sec": 0.34,
        "glyph_order": "center_out",
        "glyph_drift_px": -14.0,
        "erosion_strength": 0.62,
        "refraction_strength": 12.5,
        "refraction_hold_ratio": 0.03,
        "dissolve_blur_px": 5.2,
        "halation_strength": 0.72,
        "halation_anisotropy": 3.0,
        "halation_color": "#FFAE6E",
        "halation_light_wrap": 0.22,
        "optical_mtf_blur_px": 0.95,
        "ink_bleed": 0.22,
        "gate_weave_px": 0.36,
        "chromatic_aberration_px": 0.65,
        "grain_amount": 0.065,
        "scene_color_bleed": 0.12,
    },
    "sub_luma_watermark": {
        "font_family": "gill_sans_regular",
        "font_size": 54,
        "letter_spacing_em": 0.16,
        "tracking_expand_em": 0.06,
        "text_color": "#F3ECDE",
        "opacity": 0.68,
        "blend_mode": "sub_luma",
        "contrast_bed_strength": 0.0,
        "contrast_bed_radius_px": 40.0,
        "fade_in_sec": 1.15,
        "fade_out_sec": 1.25,
        "glyph_stagger_sec": 0.68,
        "glyph_order": "organic",
        "glyph_drift_px": -4.0,
        "erosion_strength": 0.92,
        "refraction_strength": 2.0,
        "refraction_hold_ratio": 0.04,
        "dissolve_blur_px": 1.6,
        "halation_strength": 0.36,
        "halation_anisotropy": 1.9,
        "halation_color": "#F5C392",
        "halation_light_wrap": 0.16,
        "optical_mtf_blur_px": 0.80,
        "ink_bleed": 0.18,
        "gate_weave_px": 0.34,
        "chromatic_aberration_px": 0.55,
        "grain_amount": 0.10,
        "scene_color_bleed": 0.34,
    },
    "custom": {
        "font_family": "baskerville_italic",
        "font_size": 72,
        "letter_spacing_em": 0.10,
        "tracking_expand_em": 0.05,
        "text_color": "#F5ECD8",
        "opacity": 0.85,
        "blend_mode": "luma_reactive",
        "contrast_bed_strength": 0.0,
        "contrast_bed_radius_px": 44.0,
        "fade_in_sec": 1.0,
        "fade_out_sec": 1.0,
        "glyph_stagger_sec": 0.45,
        "glyph_order": "organic",
        "glyph_drift_px": -6.0,
        "erosion_strength": 0.80,
        "refraction_strength": 3.0,
        "refraction_hold_ratio": 0.08,
        "dissolve_blur_px": 1.5,
        "halation_strength": 0.50,
        "halation_anisotropy": 2.4,
        "halation_color": "#FF9858",
        "halation_light_wrap": 0.18,
        "optical_mtf_blur_px": 0.90,
        "ink_bleed": 0.35,
        "gate_weave_px": 0.40,
        "chromatic_aberration_px": 0.60,
        "grain_amount": 0.08,
        "scene_color_bleed": 0.18,
    },
}


@dataclass(frozen=True)
class ResolvedOpticalParams:
    """Fuldt opløste numeriske parametre for en OpticalTitleSpec efter preset-merge."""

    spec: OpticalTitleSpec
    font_family: str
    font_size: int
    letter_spacing_em: float
    tracking_expand_em: float
    text_rgb: tuple[float, float, float]
    opacity: float
    blend_mode: str
    contrast_bed_strength: float
    contrast_bed_radius_px: float
    fade_in_sec: float
    fade_out_sec: float
    glyph_stagger_sec: float
    glyph_order: str
    glyph_drift_px: float
    erosion_strength: float
    refraction_strength: float
    refraction_hold_ratio: float
    dissolve_blur_px: float
    halation_strength: float
    halation_anisotropy: float
    halation_rgb: tuple[float, float, float]
    halation_light_wrap: float
    optical_mtf_blur_px: float
    ink_bleed: float
    gate_weave_px: float
    chromatic_aberration_px: float
    grain_amount: float
    scene_color_bleed: float


def _parse_hex_rgb01(hex_color: str, fallback: tuple[float, float, float] = (0.96, 0.92, 0.84)) -> tuple[float, float, float]:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
        except ValueError:
            pass
    return fallback


def resolve_optical_params(spec: OpticalTitleSpec, width: int = 1080) -> ResolvedOpticalParams:
    """Merge preset-defaults med eksplicitte felt-overskrivelser og skalér fontstørrelse proportionalt med billedbredde."""
    base = OPTICAL_TITLE_PRESETS.get(spec.preset, OPTICAL_TITLE_PRESETS["nfb_optical_print"])
    scale = float(width) / 1080.0

    def _pick(field: str) -> Any:
        val = getattr(spec, field, None)
        return base[field] if val is None else val

    raw_sz = int(_pick("font_size"))
    scaled_sz = max(14, int(round(raw_sz * scale)))
    fade_in = min(float(_pick("fade_in_sec")), spec.duration_sec * 0.48)
    fade_out = min(float(_pick("fade_out_sec")), spec.duration_sec * 0.48)
    stagger = min(float(_pick("glyph_stagger_sec")), max(0.0, min(fade_in, fade_out) * 0.72))

    return ResolvedOpticalParams(
        spec=spec,
        font_family=str(_pick("font_family")),
        font_size=scaled_sz,
        letter_spacing_em=float(_pick("letter_spacing_em")),
        tracking_expand_em=float(_pick("tracking_expand_em")),
        text_rgb=_parse_hex_rgb01(str(_pick("text_color")), (0.96, 0.92, 0.84)),
        opacity=float(_pick("opacity")),
        blend_mode=str(_pick("blend_mode")),
        contrast_bed_strength=float(_pick("contrast_bed_strength")),
        contrast_bed_radius_px=float(_pick("contrast_bed_radius_px")) * scale,
        fade_in_sec=fade_in,
        fade_out_sec=fade_out,
        glyph_stagger_sec=stagger,
        glyph_order=str(_pick("glyph_order")),
        glyph_drift_px=float(_pick("glyph_drift_px")) * scale,
        erosion_strength=float(_pick("erosion_strength")),
        refraction_strength=float(_pick("refraction_strength")) * scale,
        refraction_hold_ratio=float(_pick("refraction_hold_ratio")),
        dissolve_blur_px=float(_pick("dissolve_blur_px")) * scale,
        halation_strength=float(_pick("halation_strength")),
        halation_anisotropy=float(_pick("halation_anisotropy")),
        halation_rgb=_parse_hex_rgb01(str(_pick("halation_color")), (1.0, 0.58, 0.32)),
        halation_light_wrap=float(_pick("halation_light_wrap")),
        optical_mtf_blur_px=float(_pick("optical_mtf_blur_px")) * scale,
        ink_bleed=float(_pick("ink_bleed")),
        gate_weave_px=float(_pick("gate_weave_px")) * scale,
        chromatic_aberration_px=float(_pick("chromatic_aberration_px")) * scale,
        grain_amount=float(_pick("grain_amount")),
        scene_color_bleed=float(_pick("scene_color_bleed")),
    )


def load_optical_font(font_family: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Indlæs skrifttype fra kurateret 16mm-register, direkte filsti eller ren fallback."""
    candidates: list[tuple[str, int]] = []
    if font_family and os.path.exists(font_family):
        candidates.append((font_family, 0))
    candidates.extend(_FONT_REGISTRY.get(font_family, []))
    # Generiske sikre fallbacks (macOS + Linux CI)
    candidates.extend(
        [
            ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2),
            ("/System/Library/Fonts/Optima.ttc", 0),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ]
    )
    for path, idx in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, max(8, int(size)), index=idx)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Fast OpenCV/NumPy image primitives (med NumPy/PIL-fallback hvis cv2 mangler)
# ---------------------------------------------------------------------------


def _gaussian_blur(arr: np.ndarray, sigma_x: float, sigma_y: float | None = None) -> np.ndarray:
    sx = max(0.0, float(sigma_x))
    sy = sx if sigma_y is None else max(0.0, float(sigma_y))
    if sx < 0.08 and sy < 0.08:
        return arr
    if _HAS_CV2:
        # OpenCV accepterer ksize=(0,0) med positiv sigma; kræver >=0.05 hvis ene er 0
        eff_sx = max(0.05, sx) if sx > 0.0 else 0.05
        eff_sy = max(0.05, sy) if sy > 0.0 else 0.05
        if sx < 0.08:
            kx, eff_sx = 1, 0.0
        else:
            kx = 0
        if sy < 0.08:
            ky, eff_sy = 1, 0.0
        else:
            ky = 0
        return cv2.GaussianBlur(arr, (kx, ky), sigmaX=eff_sx, sigmaY=eff_sy, borderType=cv2.BORDER_CONSTANT)
    # PIL-fallback (isotropisk)
    rad = max(sx, sy)
    if arr.ndim == 2:
        im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
        return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32) / 255.0
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32) / 255.0


def _subpixel_shift(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Sub-pixel translation af 2D eller 3D float32-array uden 1px-hop."""
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return arr
    h, w = arr.shape[:2]
    if _HAS_CV2:
        mat = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        return cv2.warpAffine(
            arr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    # Vektoriseret bilineær NumPy-fallback
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx - float(dx)
    sy = yy - float(dy)
    valid = (sx >= 0.0) & (sx <= w - 1.0) & (sy >= 0.0) & (sy <= h - 1.0)
    sx_c = np.clip(sx, 0.0, float(w - 1) - 1e-4)
    sy_c = np.clip(sy, 0.0, float(h - 1) - 1e-4)
    x0 = sx_c.astype(np.int32)
    y0 = sy_c.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = sx_c - x0
    wy = sy_c - y0
    if arr.ndim == 3:
        wx = wx[:, :, None]
        wy = wy[:, :, None]
        valid = valid[:, :, None]
    out = (
        arr[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + arr[y0, x1] * wx * (1.0 - wy)
        + arr[y1, x0] * (1.0 - wx) * wy
        + arr[y1, x1] * wx * wy
    )
    return np.where(valid, out, 0.0).astype(np.float32)


def _remap_buffer(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Optisk refraktions-/bølge-warp via cv2.remap (med vektoriseret bilineær NumPy-fallback)."""
    if _HAS_CV2:
        return cv2.remap(
            arr,
            map_x.astype(np.float32, copy=False),
            map_y.astype(np.float32, copy=False),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    h, w = arr.shape[:2]
    valid = (map_x >= 0.0) & (map_x <= w - 1.0) & (map_y >= 0.0) & (map_y <= h - 1.0)
    sx = np.clip(map_x, 0.0, float(w - 1) - 1e-4)
    sy = np.clip(map_y, 0.0, float(h - 1) - 1e-4)
    x0 = sx.astype(np.int32)
    y0 = sy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = sx - x0
    wy = sy - y0
    if arr.ndim == 3:
        wx = wx[:, :, None]
        wy = wy[:, :, None]
        valid = valid[:, :, None]
    out = (
        arr[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + arr[y0, x1] * wx * (1.0 - wy)
        + arr[y1, x0] * (1.0 - wx) * wy
        + arr[y1, x1] * wx * wy
    )
    return np.where(valid, out, 0.0).astype(np.float32)


def _smoothstep(x: float | np.ndarray) -> Any:
    if isinstance(x, np.ndarray):
        t = np.clip(x, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# CelStudio CoreML Depth Anything V2 + CutStudio Apple Vision Matting Bridge
# ---------------------------------------------------------------------------


def find_celstudio_depth_tools() -> tuple[Path | None, Path | None]:
    """Find CelStudios kompilerede CoreML `depth_anything`-binær og `DepthAnythingV2SmallF16`-model."""
    roots: list[Path] = []
    env_root = os.environ.get("CELSTUDIO_ROOT")
    if env_root:
        roots.append(Path(env_root))
    roots.extend(
        [
            Path.home() / "CelStudio",
            Path.home() / "dev" / "celstudio",
            REPO_ROOT.parent / "celstudio",
        ]
    )
    bin_path: Path | None = None
    model_path: Path | None = None
    for r in roots:
        if bin_path is None:
            cand_bin = r / "bin" / "depth_anything"
            if cand_bin.exists() and os.access(cand_bin, os.X_OK):
                bin_path = cand_bin
        if model_path is None:
            for mname in ("DepthAnythingV2SmallF16.mlmodelc", "DepthAnythingV2SmallF16.mlpackage"):
                cand_m = r / "models" / mname
                if cand_m.exists():
                    model_path = cand_m
                    break
    return bin_path, model_path


def _fallback_depth_01(frame_rgb: np.ndarray) -> np.ndarray:
    """Deterministisk dybdefallback når CoreML ikke er tilgængelig (f.eks. headless Linux CI)."""
    h, w, _ = frame_rgb.shape
    luma = (0.299 * frame_rgb[:, :, 0] + 0.587 * frame_rgb[:, :, 1] + 0.114 * frame_rgb[:, :, 2]).astype(np.float32) / 255.0
    yy = np.linspace(0.05, 0.90, h, dtype=np.float32)[:, None]
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    d = np.clip(yy * 0.78 + np.clip((gx + gy) * 1.6, 0.0, 0.22), 0.0, 1.0)
    return _gaussian_blur(d.astype(np.float32), max(2.0, min(w, h) * 0.006))


def estimate_frame_depth_01(
    frame_rgb: np.ndarray,
    *,
    cache_png: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Udtræk 0..1 CoreML Depth Anything V2 dybdekort (1.0=nær, 0.0=himmel/fjern) for en videoframe."""
    h, w, _ = frame_rgb.shape
    if cache_png is not None and cache_png.exists():
        with Image.open(cache_png) as im:
            dl = im.convert("L")
            if dl.size != (w, h):
                dl = dl.resize((w, h), Image.Resampling.BILINEAR)
            return (np.asarray(dl, dtype=np.float32) / 255.0).clip(0.0, 1.0), _read_cached_backend(cache_png, "unknown_depth")

    bin_p, model_p = find_celstudio_depth_tools()
    if bin_p is not None and model_p is not None:
        with tempfile.TemporaryDirectory(prefix="cutstudio_optdepth_") as td:
            in_p = Path(td) / "frame.png"
            out_p = cache_png if cache_png is not None else (Path(td) / "depth.png")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame_rgb, mode="RGB").save(in_p)
            try:
                with heavy_compute_guard("optical_title_depth", studio="cutstudio"):
                    proc = subprocess.run(
                        [str(bin_p), str(in_p), str(out_p), str(model_p)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                if proc.returncode == 0 and out_p.exists():
                    if cache_png is not None:
                        _write_mask_meta(cache_png, "coreml_depth_anything_v2")
                    with Image.open(out_p) as im:
                        dl = im.convert("L")
                        if dl.size != (w, h):
                            dl = dl.resize((w, h), Image.Resampling.BILINEAR)
                        return (np.asarray(dl, dtype=np.float32) / 255.0).clip(0.0, 1.0), "coreml_depth_anything_v2"
            except Exception:
                pass

    fb = _fallback_depth_01(frame_rgb)
    if cache_png is not None:
        cache_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(fb * 255.0, 0, 255).astype(np.uint8), mode="L").save(cache_png)
        _write_mask_meta(cache_png, "monocular_gradient_fallback")
    return fb, "monocular_gradient_fallback"


def estimate_frame_matte_01(
    frame_rgb: np.ndarray,
    *,
    cache_png: Path | None = None,
    all_instances: bool = False,
) -> tuple[np.ndarray, str]:
    """Udtræk 0..1 forgrunds-/personmaske via CutStudios Apple Vision `matting.py`."""
    h, w, _ = frame_rgb.shape
    if cache_png is not None and cache_png.exists():
        with Image.open(cache_png) as im:
            ml = im.convert("L")
            if ml.size != (w, h):
                ml = ml.resize((w, h), Image.Resampling.BILINEAR)
            return (np.asarray(ml, dtype=np.float32) / 255.0).clip(0.0, 1.0), _read_cached_backend(cache_png, "unknown_matte")

    with tempfile.TemporaryDirectory(prefix="cutstudio_optmatte_") as td:
        in_p = Path(td) / "frame.png"
        Image.fromarray(frame_rgb, mode="RGB").save(in_p)
        mask_im, backend = segment_subject_mask(in_p, out_mask_path=cache_png, all_instances=all_instances)
        if cache_png is not None:
            _write_mask_meta(cache_png, backend)
        if mask_im.size != (w, h):
            mask_im = mask_im.resize((w, h), Image.Resampling.BILINEAR)
        return (np.asarray(mask_im.convert("L"), dtype=np.float32) / 255.0).clip(0.0, 1.0), backend


def fast_guided_filter(guide_01: np.ndarray, src_01: np.ndarray, radius: int = 6, eps: float = 1.5e-3) -> np.ndarray:
    """He et al. Fast Guided Filter i vektoriseret OpenCV/NumPy (~3 ms ved 1080p) til skarp silhuet-kantlåsning."""
    if not _HAS_CV2:
        return src_01
    I = guide_01.astype(np.float32, copy=False)
    p = src_01.astype(np.float32, copy=False)
    k = max(3, int(radius) * 2 + 1)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    corr_I = cv2.boxFilter(I * I, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    corr_Ip = cv2.boxFilter(I * p, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)

    var_I = np.maximum(0.0, corr_I - mean_I * mean_I)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    return np.clip(mean_a * I + mean_b, 0.0, 1.0).astype(np.float32)


def refine_depth_occlusion_mask(
    depth_01: np.ndarray,
    frame_rgb: np.ndarray,
    *,
    threshold: float = 0.035,
    softness: float = 0.020,
    edge_refine: bool = True,
    feather_px: float = 1.5,
) -> np.ndarray:
    """Konvertér CoreML-dybdekort til kant-låsbar 0..1 okklusionsmaske (1.0 = scene okkluderer titel)."""
    lo = float(threshold) - float(softness) * 0.5
    hi = float(threshold) + float(softness) * 0.5
    raw_occ = _smoothstep((depth_01 - lo) / max(1e-4, hi - lo)).astype(np.float32)

    if edge_refine and _HAS_CV2:
        # Kombineret luminans + himmelblå kroma-guide giver skarpt signal ved både spir mod blå himmel & mod skyer
        f = frame_rgb.astype(np.float32) / 255.0
        luma = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        sky_blue = np.clip((f[:, :, 2] - 0.5 * (f[:, :, 0] + f[:, :, 1])) + 0.35, 0.0, 1.0)
        guide = (0.55 * luma + 0.45 * (1.0 - sky_blue)).astype(np.float32)
        refined = fast_guided_filter(guide, raw_occ, radius=7, eps=1.2e-3)
        # Mild S-kontrast fjerner blød CoreML 518px-halo uden at give hakkede kanter
        raw_occ = np.clip((refined - 0.08) / 0.84, 0.0, 1.0).astype(np.float32)

    if feather_px > 0.2:
        raw_occ = _gaussian_blur(raw_occ, float(feather_px) * 0.55)
    return np.clip(raw_occ, 0.0, 1.0).astype(np.float32)


def warp_mask_by_flow(mask_01: np.ndarray, prev_gray_small: np.ndarray, cur_gray_small: np.ndarray) -> np.ndarray:
    """Propagér en okklusionsmaske mellem keyframes via tæt Farneback optical flow (M1-hurtig 1/4-skala)."""
    if not _HAS_CV2:
        return mask_01
    h, w = mask_01.shape[:2]
    sh, sw = cur_gray_small.shape[:2]
    # Beregn flow fra cur -> prev så vi kan backward-sample mask_prev direkte via cv2.remap
    flow_c2p = cv2.calcOpticalFlowFarneback(
        cur_gray_small, prev_gray_small, None, 0.5, 3, 13, 3, 5, 1.1, 0
    )
    flow_full = cv2.resize(flow_c2p, (w, h), interpolation=cv2.INTER_LINEAR)
    flow_full[:, :, 0] *= float(w) / max(1.0, float(sw))
    flow_full[:, :, 1] *= float(h) / max(1.0, float(sh))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warped = cv2.remap(
        mask_01.astype(np.float32, copy=False),
        (xx + flow_full[:, :, 0]).astype(np.float32),
        (yy + flow_full[:, :, 1]).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# OpenCV Optical Flow Kamera-Forankring
# ---------------------------------------------------------------------------


def compute_camera_flow_trajectory(
    gray_small_frames: list[np.ndarray],
    full_w: int,
    full_h: int,
    *,
    smooth_sigma: float = 2.2,
) -> list[tuple[float, float]]:
    """Beregn glat kumulativ kamera-forskydning (dx, dy) i fulde pixels fra sekvens af nedskalerede gråtoneframes."""
    n = len(gray_small_frames)
    if n <= 1 or not _HAS_CV2:
        return [(0.0, 0.0) for _ in range(n)]

    sh, sw = gray_small_frames[0].shape[:2]
    sx = float(full_w) / max(1.0, float(sw))
    sy = float(full_h) / max(1.0, float(sh))

    steps_dx = np.zeros(n, dtype=np.float64)
    steps_dy = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        g0 = gray_small_frames[i - 1]
        g1 = gray_small_frames[i]
        dx_s, dy_s = 0.0, 0.0
        used_lk = False

        pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=200, qualityLevel=0.015, minDistance=10, blockSize=5)
        if pts0 is not None and len(pts0) >= 12:
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                g0, g1, pts0, None, winSize=(15, 15), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if pts1 is not None and status is not None:
                good = status.ravel() == 1
                p0_g = pts0[good]
                p1_g = pts1[good]
                if len(p0_g) >= 8:
                    mat, inliers = cv2.estimateAffinePartial2D(
                        p0_g, p1_g, method=cv2.RANSAC, ransacReprojThreshold=2.2, maxIters=400
                    )
                    if mat is not None and inliers is not None and int(inliers.sum()) >= 6:
                        # Evaluér affin-transform i billedets CENTRUM (ikke hjørnet (0,0)), så rene zooms ikke skaber falsk drift
                        cx_s, cy_s = sw * 0.5, sh * 0.5
                        dx_s = float(mat[0, 0] * cx_s + mat[0, 1] * cy_s + mat[0, 2] - cx_s)
                        dy_s = float(mat[1, 0] * cx_s + mat[1, 1] * cy_s + mat[1, 2] - cy_s)
                        used_lk = True
                    else:
                        diff = (p1_g - p0_g).reshape(-1, 2)
                        dx_s = float(np.median(diff[:, 0]))
                        dy_s = float(np.median(diff[:, 1]))
                        used_lk = True

        if not used_lk:
            flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            dx_s = float(np.median(flow[:, :, 0]))
            dy_s = float(np.median(flow[:, :, 1]))

        # Klem ekstreme kliphop så kamera-låsen aldrig springer på en sceneovergang
        dx_f = max(-32.0, min(32.0, dx_s * sx))
        dy_f = max(-32.0, min(32.0, dy_s * sy))
        steps_dx[i] = dx_f
        steps_dy[i] = dy_f

    cum_dx = np.cumsum(steps_dx)
    cum_dy = np.cumsum(steps_dy)

    # Nul-fase Gaussisk udglatning fjerner LK-mikrostøj og bevarer al reel kamerabevægelse
    if smooth_sigma > 0.2 and n >= 5:
        rad = max(1, int(math.ceil(smooth_sigma * 2.5)))
        kx = np.arange(-rad, rad + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (kx / smooth_sigma) ** 2)
        kern /= kern.sum()
        pad_x = np.pad(cum_dx, (rad, rad), mode="edge")
        pad_y = np.pad(cum_dy, (rad, rad), mode="edge")
        cum_dx = np.convolve(pad_x, kern, mode="valid")
        cum_dy = np.convolve(pad_y, kern, mode="valid")

    return [(float(cum_dx[i]), float(cum_dy[i])) for i in range(n)]


# ---------------------------------------------------------------------------
# Per-Glyph 16mm Optical Printer Renderer
# ---------------------------------------------------------------------------


@dataclass
class _GlyphSprite:
    char: str
    alpha_01: np.ndarray  # (gh, gw) float32 efter 2x supersampling + optical ink-bleed + MTF
    origin_x: float  # relativ x fra tekstblokkens centrum (px)
    origin_y: float  # relativ y fra tekstblokkens baseline-centrum (px)
    offset_from_center_x: float  # brugt til udvidende tracking
    rank_in: float  # [0..1] forskudt ind-rækkefølge
    rank_out: float  # [0..1] forskudt ud-rækkefølge
    phase: float  # organisk individuel fase


def _build_multioctave_noise_tile(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generér to sømløse tilebare multi-oktav 16mm-emulsionsstøjfelter (grov + mellem oktav)."""
    rng = np.random.default_rng(seed)

    def _tile_octave(grid_n: int) -> np.ndarray:
        coarse = rng.uniform(0.0, 1.0, size=(grid_n, grid_n)).astype(np.float32)
        if _HAS_CV2:
            # Periodic wrap-pad før bicubic opskalering sikrer 100 % sømløs tiling
            pad = 2
            wrapped = np.pad(coarse, ((pad, pad), (pad, pad)), mode="wrap")
            up = cv2.resize(wrapped, (size + 2 * pad * (size // grid_n), size + 2 * pad * (size // grid_n)), interpolation=cv2.INTER_CUBIC)
            off = pad * (size // grid_n)
            tile = up[off : off + size, off : off + size]
        else:
            im = Image.fromarray((coarse * 255.0).astype(np.uint8), mode="L")
            tile = np.asarray(im.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        lo, hi = float(np.percentile(tile, 2)), float(np.percentile(tile, 98))
        return np.clip((tile - lo) / max(1e-4, hi - lo), 0.0, 1.0).astype(np.float32)

    oct_coarse = _tile_octave(16)  # ~32px emulsion clouds
    oct_mid = _tile_octave(64)  # ~8px silver-halide clumps
    return oct_coarse, oct_mid


class OpticalTitleInstance:
    """Tilstandsfuld, M1-RAM-letvægts 16mm Optical Title-instans for én enkelt titel."""

    def __init__(self, spec: OpticalTitleSpec, width: int, height: int) -> None:
        self.spec = spec
        self.width = int(width)
        self.height = int(height)
        self.params = resolve_optical_params(spec, width=width)
        self.seed = int(hashlib.sha256(f"{spec.id}:{spec.text}".encode("utf-8")).hexdigest()[:8], 16)
        self.glyphs: list[_GlyphSprite] = []
        self.block_w: float = 0.0
        self.block_h: float = 0.0
        self._build_glyph_sprites()
        self._noise_coarse, self._noise_mid = _build_multioctave_noise_tile(512, self.seed + 131)

    def _build_glyph_sprites(self) -> None:
        p = self.params
        text = self.spec.text
        if not text:
            return

        ss = 2  # 2x supersampling for krystalklar 16mm optical ink-bleed
        font_hi = load_optical_font(p.font_family, p.font_size * ss)
        probe = Image.new("L", (16, 16), 0)
        pdraw = ImageDraw.Draw(probe)

        tracking_px = p.letter_spacing_em * p.font_size
        # Mål eksakt kerning-bevaret advance pr. tegn ved 2x
        advances: list[float] = []
        prev_len = 0.0
        for i, ch in enumerate(text):
            cur_len = float(pdraw.textlength(text[: i + 1], font=font_hi))
            adv = max(0.0, (cur_len - prev_len) / ss)
            if i < len(text) - 1:
                adv += tracking_px
            advances.append(adv)
            prev_len = cur_len

        total_w = sum(advances)
        ascent, descent = (p.font_size * 0.80, p.font_size * 0.22)
        if hasattr(font_hi, "getmetrics"):
            try:
                asc, desc = font_hi.getmetrics()
                ascent, descent = float(asc) / ss, float(desc) / ss
            except Exception:
                pass
        self.block_w = max(16.0, total_w)
        self.block_h = max(float(p.font_size), ascent + descent)

        # Opbyg synlige ikke-blanke glyffer
        non_space_indices = [i for i, ch in enumerate(text) if not ch.isspace()]
        n_vis = max(1, len(non_space_indices))
        rng = np.random.default_rng(self.seed + 42)
        organic_jit_in = rng.uniform(0.0, 1.0, size=n_vis)
        organic_jit_out = rng.uniform(0.0, 1.0, size=n_vis)

        x_cursor = 0.0
        vis_idx = 0
        center_offset_x = total_w * 0.5
        if self.spec.align == "left":
            align_shift = 0.0
        elif self.spec.align == "right":
            align_shift = -total_w
        else:
            align_shift = -center_offset_x

        pad_hi = max(16, int(round(p.font_size * 0.45 * ss)))
        ink = max(0.0, min(1.0, p.ink_bleed))

        for i, ch in enumerate(text):
            adv = advances[i]
            if ch.isspace():
                x_cursor += adv
                continue

            bb = pdraw.textbbox((0, 0), ch, font=font_hi)
            gw_hi = max(4, int(math.ceil(bb[2] - bb[0])))
            gh_hi = max(4, int(math.ceil(bb[3] - bb[1])))
            cw_hi = gw_hi + 2 * pad_hi
            ch_hi = gh_hi + 2 * pad_hi

            g_im = Image.new("L", (cw_hi, ch_hi), 0)
            g_draw = ImageDraw.Draw(g_im)
            g_draw.text((pad_hi - bb[0], pad_hi - bb[1]), ch, fill=255, font=font_hi)
            a_hi = np.asarray(g_im, dtype=np.float32) / 255.0

            # 16mm Optical Printer Ink-Bleed: blød PSF + fotografisk Kodalith H&D-kurve afrunder skarpe hjørner
            if ink > 0.01:
                spread = _gaussian_blur(a_hi, 1.05 + 1.65 * ink)
                thresh = 0.46 - 0.11 * ink
                slope = 10.5 - 3.6 * ink
                lith = 1.0 / (1.0 + np.exp(-slope * (spread - thresh)))
                # Rens ekstremt lav halefejl til 0.0
                lith = np.clip((lith - 0.025) / 0.975, 0.0, 1.0)
                a_hi = a_hi * (1.0 - ink * 0.85) + lith * (ink * 0.85)

            # Nedskalér 2x -> 1x (AREA for antialiaseret filmisk skarphed)
            dw = max(2, int(round(cw_hi / ss)))
            dh = max(2, int(round(ch_hi / ss)))
            if _HAS_CV2:
                a_1x = cv2.resize(a_hi, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
            else:
                a_1x = (
                    np.asarray(
                        Image.fromarray(np.clip(a_hi * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                            (dw, dh), Image.Resampling.LANCZOS
                        ),
                        dtype=np.float32,
                    )
                    / 255.0
                )

            # Optisk 16mm MTF-blødhed
            if p.optical_mtf_blur_px > 0.05:
                a_1x = _gaussian_blur(a_1x, p.optical_mtf_blur_px * 0.58)

            # Præcis typografisk placering relativt til anker
            glyph_left_1x = x_cursor + align_shift + (float(bb[0]) - pad_hi) / ss
            glyph_top_1x = (float(bb[1]) - pad_hi) / ss - (ascent * 0.58)
            glyph_center_rel = (x_cursor + adv * 0.5) - center_offset_x

            lin_u = vis_idx / max(1.0, float(n_vis - 1)) if n_vis > 1 else 0.5
            if p.glyph_order == "left_to_right":
                r_in = lin_u
                r_out = lin_u
            elif p.glyph_order == "right_to_left":
                r_in = 1.0 - lin_u
                r_out = 1.0 - lin_u
            elif p.glyph_order == "center_out":
                c_dist = abs(glyph_center_rel) / max(1.0, total_w * 0.5)
                r_in = min(1.0, max(0.0, c_dist * 0.85 + float(organic_jit_in[vis_idx]) * 0.15))
                r_out = min(1.0, max(0.0, (1.0 - c_dist) * 0.78 + float(organic_jit_out[vis_idx]) * 0.22))
            else:  # "organic"
                r_in = min(1.0, max(0.0, 0.48 * lin_u + 0.52 * float(organic_jit_in[vis_idx])))
                r_out = min(1.0, max(0.0, 0.38 * lin_u + 0.62 * float(organic_jit_out[vis_idx])))

            self.glyphs.append(
                _GlyphSprite(
                    char=ch,
                    alpha_01=np.clip(a_1x, 0.0, 1.0).astype(np.float32),
                    origin_x=glyph_left_1x,
                    origin_y=glyph_top_1x,
                    offset_from_center_x=glyph_center_rel,
                    rank_in=r_in,
                    rank_out=r_out,
                    phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                )
            )
            x_cursor += adv
            vis_idx += 1

    def is_active(self, t_sec: float) -> bool:
        return self.spec.start_sec <= t_sec < (self.spec.start_sec + self.spec.duration_sec)

    def _sample_animated_erosion_field(self, roi_h: int, roi_w: int, frame_idx: int, t_sec: float) -> np.ndarray:
        """Sample animeret 3-oktav 16mm-emulsionsstøjfelt (grov + mellem + 2x2 korn) i [0..1]."""
        ts = self._noise_coarse.shape[0]
        # Rolig organisk drift af emulsion-skyer + hurtigere 24 fps 2x2 sølvkorn
        ox1 = int(round(t_sec * 9.0)) % ts
        oy1 = int(round(-t_sec * 6.0)) % ts
        ox2 = int(round(-t_sec * 17.0)) % ts
        oy2 = int(round(t_sec * 11.0)) % ts

        ry = np.arange(roi_h, dtype=np.int32)
        rx = np.arange(roi_w, dtype=np.int32)
        c1 = self._noise_coarse[(ry[:, None] + oy1) % ts, (rx[None, :] + ox1) % ts]
        c2 = self._noise_mid[(ry[:, None] + oy2) % ts, (rx[None, :] + ox2) % ts]

        rng = np.random.default_rng(self.seed + frame_idx * 104729)
        gh = max(1, (roi_h + 1) // 2)
        gw = max(1, (roi_w + 1) // 2)
        fine_half = rng.uniform(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        fine = np.repeat(np.repeat(fine_half, 2, axis=0), 2, axis=1)[:roi_h, :roi_w]

        return (0.48 * c1 + 0.32 * c2 + 0.20 * fine).astype(np.float32)

    def _gate_weave_offset(self, frame_idx: int, t_sec: float) -> tuple[float, float]:
        amp = self.params.gate_weave_px
        if amp <= 1e-4:
            return 0.0, 0.0
        rng = np.random.default_rng(self.seed + 7919 * frame_idx + 17)
        # Kombination af langsom 16mm film-transport bølge + 24 fps mekanisk perforations-mikrospil
        wx = amp * (0.48 * math.sin(t_sec * 3.7 + 0.4) + 0.52 * float(rng.uniform(-1.0, 1.0)))
        wy = amp * (0.48 * math.cos(t_sec * 2.9 + 1.1) + 0.52 * float(rng.uniform(-1.0, 1.0)))
        return max(-amp, min(amp, wx)), max(-amp, min(amp, wy))

    def composite_on_frame(
        self,
        frame_rgb: np.ndarray,
        t_sec: float,
        frame_idx: int,
        *,
        track_dx: float = 0.0,
        track_dy: float = 0.0,
        occlusion_mask_full: np.ndarray | None = None,
        proxy_fast: bool = False,
    ) -> np.ndarray:
        """Rendér og kompositér denne optiske titel oven på (eller bag dybdeplan i) frame_rgb (H, W, 3) uint8."""
        if not self.glyphs or not self.is_active(t_sec):
            return frame_rgb

        p = self.params
        tau = float(t_sec - self.spec.start_sec)
        dur = max(1e-3, float(self.spec.duration_sec))
        p_life = max(0.0, min(1.0, tau / dur))

        # Beregn per-glyph livscyklus (forskudt ind- og ud-timing)
        n_g = len(self.glyphs)
        d_in = max(0.12, p.fade_in_sec - p.glyph_stagger_sec)
        d_out = max(0.12, p.fade_out_sec - p.glyph_stagger_sec)
        exit_window_start = max(0.0, dur - p.fade_out_sec)

        vis_list: list[tuple[float, float, float]] = []  # (vis, v_in, v_out)
        max_vis = 0.0
        for g in self.glyphs:
            if p.fade_in_sec > 1e-4:
                t_in0 = g.rank_in * p.glyph_stagger_sec
                v_in = float(_smoothstep((tau - t_in0) / d_in))
            else:
                v_in = 1.0
            if p.fade_out_sec > 1e-4:
                t_out0 = exit_window_start + g.rank_out * p.glyph_stagger_sec
                v_out = 1.0 - float(_smoothstep((tau - t_out0) / d_out))
            else:
                v_out = 1.0
            vis = v_in * v_out
            if vis > max_vis:
                max_vis = vis
            vis_list.append((vis, v_in, v_out))

        if max_vis <= 1e-4:
            return frame_rgb

        # Beregn generøs ROI-strip så cv2.remap, tracking-udvidelse & anisotropisk halation aldrig klippes
        gw_x, gw_y = self._gate_weave_offset(frame_idx, t_sec)
        anchor_x = self.spec.x_ratio * self.width + track_dx + gw_x
        anchor_y = self.spec.y_ratio * self.height + track_dy + gw_y

        max_expand_px = abs(p.tracking_expand_em) * p.font_size * max(1, n_g) * 0.75
        bed_pad = (p.contrast_bed_radius_px * 2.6) if p.contrast_bed_strength > 0.005 else 0.0
        halo_pad_x = int(math.ceil(max(64.0, bed_pad, 26.0 * p.halation_anisotropy + p.refraction_strength * 2.0 + max_expand_px)))
        halo_pad_y = int(math.ceil(max(56.0, bed_pad, 28.0 + abs(p.glyph_drift_px) * 1.5 + p.refraction_strength * 2.0)))

        if self.spec.align == "left":
            x_min = int(math.floor(anchor_x - halo_pad_x))
            x_max = int(math.ceil(anchor_x + self.block_w + halo_pad_x))
        elif self.spec.align == "right":
            x_min = int(math.floor(anchor_x - self.block_w - halo_pad_x))
            x_max = int(math.ceil(anchor_x + halo_pad_x))
        else:
            x_min = int(math.floor(anchor_x - self.block_w * 0.5 - halo_pad_x))
            x_max = int(math.ceil(anchor_x + self.block_w * 0.5 + halo_pad_x))
        y_min = int(math.floor(anchor_y - self.block_h * 0.85 - halo_pad_y))
        y_max = int(math.ceil(anchor_y + self.block_h * 0.85 + halo_pad_y))

        rx0 = max(0, x_min)
        ry0 = max(0, y_min)
        rx1 = min(self.width, x_max)
        ry1 = min(self.height, y_max)
        if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
            return frame_rgb

        roi_w = rx1 - rx0
        roi_h = ry1 - ry0

        # 1. Saml per-glyph buffer med sub-pixel placering, udvidende spærring og multi-oktav 16mm-kornerosion
        erosion_field = self._sample_animated_erosion_field(roi_h, roi_w, frame_idx, t_sec)
        eta = max(0.0, min(1.0, p.erosion_strength))
        softness = max(0.06, 0.24 - 0.11 * eta)

        title_alpha = np.zeros((roi_h, roi_w), dtype=np.float32)
        avg_dissolve = 0.0
        avg_exit = 0.0
        active_cnt = 0

        for idx, g in enumerate(self.glyphs):
            vis, v_in, v_out = vis_list[idx]
            if vis <= 1e-4:
                continue
            active_cnt += 1
            dissolve_g = 1.0 - vis
            exit_g = 1.0 - v_out
            avg_dissolve += dissolve_g
            avg_exit += exit_g

            # Udvidende spærring over livstiden + ekstra åndedræt under opløsning
            expand_mult = 0.35 * p_life + 0.65 * (exit_g ** 1.2)
            norm_offset = g.offset_from_center_x / max(1.0, float(p.font_size))
            dx_expand = norm_offset * p.tracking_expand_em * p.font_size * expand_mult

            # Organisk individuel svæve-drift (stærkest under ind-/ud-opløsning)
            entry_drift = (1.0 - v_in) * (-p.glyph_drift_px * 0.35)
            exit_drift = (exit_g ** 1.35) * p.glyph_drift_px
            micro_sway_x = 0.45 * math.sin(t_sec * 1.15 + g.phase)
            micro_sway_y = 0.55 * math.cos(t_sec * 0.92 + g.phase * 1.3)

            gx_f = (anchor_x - rx0) + g.origin_x + dx_expand + micro_sway_x
            gy_f = (anchor_y - ry0) + g.origin_y + entry_drift + exit_drift + micro_sway_y

            ix = int(math.floor(gx_f))
            iy = int(math.floor(gy_f))
            fx = gx_f - ix
            fy = gy_f - iy

            # Sub-pixel forskydning af det lille glyph-sprite (ekstremt hurtigt!)
            gh, gw = g.alpha_01.shape
            sp_padded = np.zeros((gh + 2, gw + 2), dtype=np.float32)
            sp_padded[:gh, :gw] = g.alpha_01
            sp = _subpixel_shift(sp_padded, fx, fy)
            sh, sw = sp.shape

            # Skær til ROI-grænser
            dst_x0 = max(0, ix)
            dst_y0 = max(0, iy)
            dst_x1 = min(roi_w, ix + sw)
            dst_y1 = min(roi_h, iy + sh)
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                continue

            src_x0 = dst_x0 - ix
            src_y0 = dst_y0 - iy
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)

            ga = sp[src_y0:src_y1, src_x0:src_x1]
            if eta > 0.01 and vis < 0.999:
                nf = erosion_field[dst_y0:dst_y1, dst_x0:dst_x1]
                # Kant-først fysisk emulsions-erosion: kanten fordamper let før kernen
                height_field = 0.78 * nf + 0.22 * ga
                thresh = (1.0 - vis) * (1.0 + 2.0 * softness) - softness
                eroded = _smoothstep((height_field - thresh) / softness)
                fade_ramp = 0.25 + 0.75 * float(_smoothstep(vis / 0.16))
                eff_ga = ga * ((1.0 - eta) * vis + eta * eroded * fade_ramp)
            else:
                eff_ga = ga * vis

            # Blød screen-union af glyffer så overlappende skrå seriffer/halo aldrig overmætter
            cur = title_alpha[dst_y0:dst_y1, dst_x0:dst_x1]
            title_alpha[dst_y0:dst_y1, dst_x0:dst_x1] = 1.0 - (1.0 - cur) * (1.0 - eff_ga)

        if active_cnt == 0 or float(title_alpha.max()) <= 1e-4:
            return frame_rgb

        avg_dissolve /= float(active_cnt)
        avg_exit /= float(active_cnt)

        # 2. Valgfri optisk bokeh-/defokus-opløsning under ind-/ud-fade
        if p.dissolve_blur_px > 0.15 and avg_dissolve > 0.02:
            blur_r = p.dissolve_blur_px * (avg_dissolve ** 1.35)
            if blur_r > 0.18:
                title_alpha = _gaussian_blur(title_alpha, blur_r)

        # 3. Subtil optisk refraktions-/varmeforvrængning via cv2.remap
        refrac_env = p.refraction_hold_ratio + (1.0 - p.refraction_hold_ratio) * (avg_dissolve ** 1.15)
        refrac_amp = p.refraction_strength * refrac_env
        if (not proxy_fast) and refrac_amp > 0.12:
            yy, xx = np.mgrid[0:roi_h, 0:roi_w].astype(np.float32)
            # Glatte multi-frekvens optiske bølger + langsom varmestrømning opad
            kx = 2.0 * math.pi / max(48.0, float(p.font_size) * 2.1)
            ky = 2.0 * math.pi / max(40.0, float(p.font_size) * 1.7)
            ph1 = t_sec * 1.45
            ph2 = t_sec * 2.35
            disp_x = refrac_amp * (
                0.60 * np.sin(yy * ky + ph1 + 0.35 * np.cos(xx * kx * 0.7))
                + 0.40 * np.cos(xx * kx * 1.25 - yy * ky * 0.8 + ph2)
            )
            disp_y = refrac_amp * (
                0.55 * np.cos(xx * kx + ph1 * 0.85)
                + 0.45 * np.sin(yy * ky * 1.15 + xx * kx * 0.6 - ph2 * 0.9)
            ) - (avg_exit * refrac_amp * 0.35)
            title_alpha = np.clip(_remap_buffer(title_alpha, xx - disp_x, yy - disp_y), 0.0, 1.0)

        # 4. Varm anisotropisk 16mm halation-bloom (bred vandret filmbase-spredning + tæt glød)
        halo_alpha = np.zeros_like(title_alpha)
        if (not proxy_fast) and p.halation_strength > 0.01:
            aniso = max(1.0, float(p.halation_anisotropy))
            tight = _gaussian_blur(title_alpha, 3.2 * math.sqrt(aniso), 3.2 / math.sqrt(aniso))
            wide = _gaussian_blur(title_alpha, 10.5 * aniso, 7.5)
            halo_alpha = np.clip((0.55 * tight + 0.75 * wide) * float(p.halation_strength), 0.0, 1.25)

        # 5. Opbyg lys-buffer med 0.6 px kromatisk aberration FØR dybde-okklusion (holder spir-kanter 100% rene)
        bg_roi = frame_rgb[ry0:ry1, rx0:rx1].astype(np.float32) / 255.0
        bg_luma = (0.2126 * bg_roi[:, :, 0] + 0.7152 * bg_roi[:, :, 1] + 0.0722 * bg_roi[:, :, 2]).astype(np.float32)

        # Lysreaktiv farve-absorption fra scenens omgivende himmel/lys
        base_col = np.array(p.text_rgb, dtype=np.float32)[None, None, :]
        if p.scene_color_bleed > 0.01:
            bg_soft = _gaussian_blur(bg_roi, 14.0) if not proxy_fast else bg_roi
            # Løft mørk baggrund lidt så farve-bleed bevarer filmisk glød i himmel/skygge
            bg_tint = np.clip(bg_soft * 0.85 + 0.25, 0.0, 1.0)
            glyph_rgb = base_col * (1.0 - p.scene_color_bleed) + (base_col * bg_tint * 1.15) * p.scene_color_bleed
            glyph_rgb = np.clip(glyph_rgb, 0.0, 1.0)
        else:
            glyph_rgb = np.broadcast_to(base_col, (roi_h, roi_w, 3)).copy()

        # 0.6 px lateral optisk kromatisk aberration på glyffernes R/B-kanaler
        ca_px = p.chromatic_aberration_px if not proxy_fast else 0.0
        if ca_px > 0.05:
            a_r = _subpixel_shift(title_alpha, +ca_px, +ca_px * 0.22)
            a_g = title_alpha
            a_b = _subpixel_shift(title_alpha, -ca_px, -ca_px * 0.22)
            alpha_rgb = np.stack([a_r, a_g, a_b], axis=2)
        else:
            alpha_rgb = title_alpha[:, :, None]

        # 6. Anvend rumlig dybde-/forgrunds-okklusion (+ fysisk light-wrap på halation!)
        if occlusion_mask_full is not None:
            occ_roi = occlusion_mask_full[ry0:ry1, rx0:rx1]
            if self.spec.occlusion_invert:
                occ_roi = 1.0 - occ_roi
            occ_vis_glyph = (1.0 - occ_roi)[:, :, None]
            occ_vis_halo = (1.0 - occ_roi * (1.0 - p.halation_light_wrap))[:, :, None]
        else:
            occ_vis_glyph = 1.0
            occ_vis_halo = 1.0

        eff_alpha_rgb = np.clip(alpha_rgb * p.opacity, 0.0, 1.0) * occ_vis_glyph
        eff_halo = (halo_alpha * p.opacity)[:, :, None] * occ_vis_halo

        # 7. Integreret levende 24 fps 2x2 16mm-filmkorn i selve bogstav-emulsionen
        if (not proxy_fast) and p.grain_amount > 0.002:
            rng_g = np.random.default_rng(self.seed + 31337 + frame_idx * 4999)
            gh2, gw2 = max(1, (roi_h + 1) // 2), max(1, (roi_w + 1) // 2)
            g_small = rng_g.normal(0.0, p.grain_amount, size=(gh2, gw2, 1)).astype(np.float32)
            grain = np.repeat(np.repeat(g_small, 2, axis=0), 2, axis=1)[:roi_h, :roi_w, :]
            glyph_rgb = np.clip(glyph_rgb + grain * 0.85, 0.0, 1.0)
            eff_alpha_rgb = np.clip(eff_alpha_rgb * (1.0 + grain * 1.15), 0.0, 1.0)

        # 8. Lysreaktiv 16mm-blending mod scenen (+ valgfri ultrablød, bred lokal kontrast-dæmpning uden boks/skygge)
        halo_col = np.array(p.halation_rgb, dtype=np.float32)[None, None, :]
        # Blød screen-komposit af halation så lyse skyer aldrig overstyrer hårdt
        halo_add = halo_col * eff_halo * (1.0 - bg_roi * 0.52)

        bg_for_blend = bg_roi
        if p.contrast_bed_strength > 0.005:
            # Stor, fjerblød lokal kontrast-dæmpning (~40-55 px radius, maks. 14-18 % mørkning) - 0 synlig skyggekant
            bed_rad = max(8.0, float(p.contrast_bed_radius_px))
            ds_w = max(8, roi_w // 4)
            ds_h = max(8, roi_h // 4)
            if _HAS_CV2:
                a_ds = cv2.resize(title_alpha, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
                b_ds = _gaussian_blur(a_ds, bed_rad * 0.25)
                bed_mask = cv2.resize(b_ds, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
            else:
                bed_mask = _gaussian_blur(title_alpha, bed_rad)
            # Normalisér blidt så dæmpningen følger titlens egen ind-/ud-envelope og dækker jævnt ud til første/sidste bogstav
            peak_ref = max(0.18, float(bed_mask.max()))
            bed_norm = np.power(np.clip(bed_mask / peak_ref, 0.0, 1.0), 0.72) * float(min(1.0, float(title_alpha.max())))
            # Luma-vægtet: stærkest over lyse himle/glas/lofter, blidere over mørke indendørsscener
            luma_w = 0.45 + 0.55 * _smoothstep((bg_luma - 0.22) / 0.52)
            bed_dark = np.clip(bed_norm * luma_w * float(p.contrast_bed_strength), 0.0, float(p.contrast_bed_strength))
            bg_for_blend = bg_roi * (1.0 - bed_dark[:, :, None])

        mode = p.blend_mode
        if mode == "emulsion_hybrid":
            # Variant B+: hybrid normal + screen ved ~0.88-0.92 peak-opacitet + bred ultrablød kontrast-dæmpning
            screened = 1.0 - (1.0 - bg_for_blend) * (1.0 - glyph_rgb)
            hybrid_fg = 0.54 * glyph_rgb + 0.46 * screened
            comp = bg_for_blend * (1.0 - eff_alpha_rgb) + hybrid_fg * eff_alpha_rgb + halo_add * 0.52
        elif mode == "screen":
            screened = 1.0 - (1.0 - bg_for_blend) * (1.0 - glyph_rgb)
            comp = bg_for_blend * (1.0 - eff_alpha_rgb) + screened * eff_alpha_rgb
            comp = comp + halo_add * 0.62
        elif mode == "soft_light":
            # Pegtop soft light
            sl = (1.0 - 2.0 * glyph_rgb) * (bg_for_blend * bg_for_blend) + 2.0 * glyph_rgb * bg_for_blend
            comp = bg_for_blend * (1.0 - eff_alpha_rgb) + sl * eff_alpha_rgb + halo_add * 0.45
        elif mode == "sub_luma":
            # Ultra-diskret analog watermark der næsten kun lever i scenens lys/emulsion
            sl = (1.0 - 2.0 * glyph_rgb) * (bg_for_blend * bg_for_blend) + 2.0 * glyph_rgb * bg_for_blend
            screened = 1.0 - (1.0 - bg_for_blend) * (1.0 - glyph_rgb)
            # Reagerer blidt på scenens mellem-/højlys; mere gennemtrængelig i helt hvide skyer
            luma_mod = np.clip(0.58 + 0.42 * (1.0 - np.abs(bg_luma - 0.50) * 1.35), 0.35, 1.0)[:, :, None]
            emulsion_blend = 0.54 * sl + 0.46 * screened
            eff_sub = eff_alpha_rgb * luma_mod
            comp = bg_for_blend * (1.0 - eff_sub) + emulsion_blend * eff_sub + halo_add * 0.36
        elif mode == "luma_reactive":
            # 70'er NFB Optical Print: skærm-lysende i mørk/blå himmel, blød emulsionstæthed over skyer
            screened = 1.0 - (1.0 - bg_for_blend) * (1.0 - glyph_rgb)
            # Meget blid lokal emulsion-kontrastdæmpning udelukkende over lyse skyer/klipper (ingen sort skygge-boks)
            hi_cloud = np.clip((bg_luma - 0.58) / 0.42, 0.0, 1.0)[:, :, None]
            soft_bed = _gaussian_blur(title_alpha, 7.0)[:, :, None] * occ_vis_glyph * hi_cloud * 0.20 * p.opacity
            bg_bed = bg_for_blend * (1.0 - soft_bed)
            opt_col = 0.64 * screened + 0.36 * glyph_rgb
            comp = bg_bed * (1.0 - eff_alpha_rgb) + opt_col * eff_alpha_rgb + halo_add * 0.55
        else:  # "normal"
            comp = bg_for_blend * (1.0 - eff_alpha_rgb) + glyph_rgb * eff_alpha_rgb + halo_add * 0.45

        # Blød 16mm highlight roll-off over 0.94 så lyse bogstaver aldrig klipper digitalt
        over = np.maximum(0.0, comp - 0.94)
        comp = np.where(comp > 0.94, 0.94 + 0.06 * (1.0 - np.exp(-over / 0.06)), comp)

        out = frame_rgb.copy()
        out[ry0:ry1, rx0:rx1] = np.clip(comp * 255.0, 0.0, 255.0).astype(np.uint8)
        return out


# ---------------------------------------------------------------------------
# Video Pipeline: Streaming Pass med CoreML Depth, Apple Vision Matte & Flow Cache
# ---------------------------------------------------------------------------


def _probe_video_meta(mp4_path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            get_ffprobe_bin(),
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(mp4_path),
        ],
        stderr=subprocess.DEVNULL,
    ).decode("utf-8", "ignore")
    data = json.loads(out)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"Ingen videostrøm fundet i {mp4_path}")
    rfr = str(v_stream.get("r_frame_rate") or "24/1")
    num, den = (rfr.split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "fps": fps,
        "duration_sec": float(data.get("format", {}).get("duration") or 0.0),
        "has_audio": a_stream is not None,
    }


def _scene_cache_key(mp4_path: Path, clip_start_sec: float, clip_dur_sec: float, w: int, h: int, fps: float) -> str:
    content_sha = _sha256_file(mp4_path)
    raw = f"{content_sha}|{clip_start_sec:.3f}|{clip_dur_sec:.3f}|{w}x{h}@{fps:.3f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _load_static_mask_01(path: Path, w: int, h: int) -> np.ndarray:
    with Image.open(path) as im:
        ml = im.convert("L")
        if ml.size != (w, h):
            ml = ml.resize((w, h), Image.Resampling.BILINEAR)
        return (np.asarray(ml, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def apply_optical_titles_to_video(
    input_mp4: Path,
    output_mp4: Path,
    titles: list[OpticalTitleSpec],
    *,
    project_root: Path | None = None,
    clip_start_sec: float = 0.0,
    clip_duration_sec: float | None = None,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
    proxy_fast: bool = False,
    copy_audio: bool = True,
    cache_dir: Path | None = None,
    max_cache_bytes: int | None = None,
    video_crf: int = 15,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Påfør én eller flere Cinematic Optical Titles på en video (eller et udsnit) med 8 GB RAM-sikret streaming.

    - `clip_start_sec` / `clip_duration_sec` muliggør lynhurtige Gate 2-piloter på et udsnit af en master-MP4,
      hvor `OpticalTitleSpec.start_sec` angives i lokal udsnitstid [0..clip_duration_sec].
    - Bevarer nøjagtig kildelyd (når `copy_audio=True` og kilden har lyd) og skriver BT.709 `yuv420p` MP4.
    """
    if not input_mp4.exists():
        raise FileNotFoundError(f"Input-video ikke fundet: {input_mp4}")

    meta = _probe_video_meta(input_mp4)
    eff_w = int(width or meta["width"])
    eff_h = int(height or meta["height"])
    eff_fps = float(fps or meta["fps"])
    eff_dur = float(clip_duration_sec) if clip_duration_sec is not None else max(0.05, meta["duration_sec"] - clip_start_sec)
    n_frames = max(1, int(round(eff_dur * eff_fps)))

    instances = [OpticalTitleInstance(t, eff_w, eff_h) for t in titles]

    # Bestem hvilke frames der har aktiv titel (så vi sparer CoreML/Vision-arbejde på inaktive frames)
    active_frame_flags = [
        any(inst.is_active(i / eff_fps) for inst in instances)
        for i in range(n_frames)
    ]
    need_flow = any(t.optical_flow_lock for t in titles) or any(
        t.occlusion_mode != "none" and t.occlusion_stride > 1 for t in titles
    )
    need_depth = any(t.occlusion_mode in ("depth", "depth_and_matte") and not t.depth_map_path for t in titles)
    need_matte = any(t.occlusion_mode in ("foreground_matte", "depth_and_matte") and not t.matte_path for t in titles)

    # Opsæt content-addressed scene-cache (optical flow + CoreML depth + Vision matte keyframes)
    sc_dir: Path | None = None
    eff_max_cache_bytes = DEFAULT_OPTICAL_CACHE_MAX_BYTES
    if max_cache_bytes is not None:
        eff_max_cache_bytes = max(1, int(max_cache_bytes))
    else:
        env_mb = os.environ.get("CUTSTUDIO_OPTICAL_CACHE_MAX_MB")
        if env_mb and env_mb.isdigit():
            eff_max_cache_bytes = max(1, int(env_mb)) * 1024 * 1024
    if cache_dir is not None:
        ckey = _scene_cache_key(input_mp4, clip_start_sec, eff_dur, eff_w, eff_h, eff_fps)
        sc_dir = Path(cache_dir) / ckey
        sc_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.utime(sc_dir, None)
        except OSError:
            pass

    # Pass 1 (kun når flow eller multi-frame okklusion kræves): dekod letvægts 1/4-skala gråtone KUN for aktive titelvinduer
    sw = max(64, (eff_w // 4) // 2 * 2)
    sh = max(64, (eff_h // 4) // 2 * 2)
    title_windows: list[tuple[int, int]] = []
    active_window_frames: set[int] = set()
    for t in titles:
        f0 = max(0, int(math.floor(t.start_sec * eff_fps)))
        f1 = min(n_frames - 1, int(math.ceil((t.start_sec + t.duration_sec) * eff_fps)))
        title_windows.append((f0, f1))
        active_window_frames.update(range(f0, f1 + 1))

    gray_small: dict[int, np.ndarray] = {}
    # Per-titel isoleret kamera-flow (undgår bro-klip-kontaminering på multi-kapitel-film og er 3-4x hurtigere!)
    title_rel_flow: list[dict[int, tuple[float, float]]] = [{} for _ in titles]

    if need_flow and active_window_frames:
        max_f_needed = max(active_window_frames)
        dec_s_cmd = [get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
        if clip_start_sec > 1e-4:
            dec_s_cmd += ["-ss", f"{clip_start_sec:.4f}"]
        dec_s_cmd += [
            "-t", f"{eff_dur + 0.08:.4f}",
            "-i", str(input_mp4),
            "-an",
            "-vf", f"fps={eff_fps:.4f},scale={sw}:{sh}:flags=bilinear",
            "-frames:v", str(max_f_needed + 1),
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ]
        g_bytes = sw * sh
        dec_g = subprocess.Popen(dec_s_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert dec_g.stdout is not None
        last_g: np.ndarray | None = None
        try:
            for i in range(max_f_needed + 1):
                buf_g = dec_g.stdout.read(g_bytes)
                if len(buf_g) < g_bytes:
                    if last_g is None:
                        break
                    g_fr = last_g
                else:
                    g_fr = np.frombuffer(buf_g, dtype=np.uint8).reshape((sh, sw)).copy()
                    last_g = g_fr
                if i in active_window_frames:
                    gray_small[i] = g_fr
        finally:
            try:
                dec_g.stdout.close()
            except Exception:
                pass
            dec_g.wait()

        for idx_t, t in enumerate(titles):
            if not t.optical_flow_lock:
                continue
            f0, f1 = title_windows[idx_t]
            win_len = f1 - f0 + 1
            win_cache = (sc_dir / f"flow_win_{f0:05d}_{f1:05d}.json") if sc_dir is not None else None
            win_traj: list[tuple[float, float]] | None = None
            if win_cache is not None and win_cache.exists():
                try:
                    loaded = json.loads(win_cache.read_text(encoding="utf-8"))
                    if len(loaded) == win_len:
                        win_traj = [(float(x[0]), float(x[1])) for x in loaded]
                except Exception:
                    win_traj = None
            if win_traj is None:
                if progress_cb:
                    progress_cb("optical_titles", idx_t, len(titles), f"Analyserer kamera-optical-flow ({t.id})...")
                win_frames = [gray_small[fi] for fi in range(f0, f1 + 1) if fi in gray_small]
                win_traj = compute_camera_flow_trajectory(win_frames, eff_w, eff_h) if win_frames else [(0.0, 0.0)] * win_len
                if win_cache is not None and len(win_traj) == win_len:
                    win_cache.write_text(json.dumps(win_traj), encoding="utf-8")

            mid_local = max(0, min(len(win_traj) - 1, len(win_traj) // 2))
            ref_dx, ref_dy = win_traj[mid_local]
            title_rel_flow[idx_t] = {
                (f0 + k): (win_traj[k][0] - ref_dx, win_traj[k][1] - ref_dy)
                for k in range(len(win_traj))
            }

    # Bestem hvilke keyframe-indeks der skal have CoreML-dybde og/eller Apple Vision forgrundsmaske
    depth_kf_set: set[int] = set()
    matte_kf_set: set[int] = set()
    for t in titles:
        if t.occlusion_mode == "none":
            continue
        f0 = max(0, int(math.floor(t.start_sec * eff_fps)))
        f1 = min(n_frames - 1, int(math.ceil((t.start_sec + t.duration_sec) * eff_fps)))
        stride = max(1, int(t.occlusion_stride))
        kfs = list(range(f0, f1 + 1, stride))
        if f1 not in kfs:
            kfs.append(f1)
        if t.occlusion_mode in ("depth", "depth_and_matte") and not t.depth_map_path:
            depth_kf_set.update(kfs)
        if t.occlusion_mode in ("foreground_matte", "depth_and_matte") and not t.matte_path:
            matte_kf_set.update(kfs)

    depth_keyframes: dict[int, np.ndarray] = {}
    matte_keyframes: dict[int, np.ndarray] = {}
    depth_backends: set[str] = set()
    matte_backends: set[str] = set()

    # Forindlæs evt. statiske maskestier
    static_depth: dict[str, np.ndarray] = {}
    static_matte: dict[str, np.ndarray] = {}
    for t in titles:
        if t.depth_map_path:
            dp = resolve_project_path(project_root, t.depth_map_path) if project_root else Path(t.depth_map_path)
            if dp.exists():
                static_depth[t.id] = _load_static_mask_01(dp, eff_w, eff_h)
        if t.matte_path:
            mp = resolve_project_path(project_root, t.matte_path) if project_root else Path(t.matte_path)
            if mp.exists():
                static_matte[t.id] = _load_static_mask_01(mp, eff_w, eff_h)

    # Pass 2 (kun hvis CoreML depth eller Vision matte keyframes mangler i cache): ekstrahér kun keyframes via streaming
    needed_kfs = sorted(depth_kf_set | matte_kf_set)
    if needed_kfs:
        # Tjek hvad der allerede findes i disk-cachen
        missing_kfs: list[int] = []
        for kf in needed_kfs:
            d_ok = (kf not in depth_kf_set) or (sc_dir is not None and (sc_dir / f"depth_{kf:05d}.png").exists())
            m_ok = (kf not in matte_kf_set) or (sc_dir is not None and (sc_dir / f"matte_{kf:05d}.png").exists())
            if d_ok and m_ok:
                if kf in depth_kf_set and sc_dir is not None:
                    d_p = sc_dir / f"depth_{kf:05d}.png"
                    depth_keyframes[kf] = _load_static_mask_01(d_p, eff_w, eff_h)
                    depth_backends.add(_read_cached_backend(d_p, "unknown_depth"))
                if kf in matte_kf_set and sc_dir is not None:
                    m_p = sc_dir / f"matte_{kf:05d}.png"
                    matte_keyframes[kf] = _load_static_mask_01(m_p, eff_w, eff_h)
                    matte_backends.add(_read_cached_backend(m_p, "unknown_matte"))
            else:
                missing_kfs.append(kf)

        if missing_kfs:
            missing_set = set(missing_kfs)
            max_kf = max(missing_kfs)
            dec_kf_cmd = [get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
            if clip_start_sec > 1e-4:
                dec_kf_cmd += ["-ss", f"{clip_start_sec:.4f}"]
            dec_kf_cmd += [
                "-t", f"{eff_dur + 0.08:.4f}",
                "-i", str(input_mp4),
                "-an",
                "-vf", f"fps={eff_fps:.4f},scale={eff_w}:{eff_h}:flags=lanczos",
                "-frames:v", str(max_kf + 1),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            f_bytes = eff_w * eff_h * 3
            dec_p = subprocess.Popen(dec_kf_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert dec_p.stdout is not None
            try:
                for fi in range(max_kf + 1):
                    buf = dec_p.stdout.read(f_bytes)
                    if len(buf) < f_bytes:
                        break
                    if fi not in missing_set:
                        continue
                    fr = np.frombuffer(buf, dtype=np.uint8).reshape((eff_h, eff_w, 3))
                    if fi in depth_kf_set:
                        d_cache = (sc_dir / f"depth_{fi:05d}.png") if sc_dir is not None else None
                        d01, d_bk = estimate_frame_depth_01(fr, cache_png=d_cache)
                        depth_keyframes[fi] = d01
                        depth_backends.add(d_bk)
                    if fi in matte_kf_set:
                        m_cache = (sc_dir / f"matte_{fi:05d}.png") if sc_dir is not None else None
                        m01, m_bk = estimate_frame_matte_01(fr, cache_png=m_cache)
                        matte_keyframes[fi] = m01
                        matte_backends.add(m_bk)
                    if progress_cb:
                        progress_cb("optical_titles_masks", fi + 1, max_kf + 1, f"Dybde/matte keyframe {fi}")
            finally:
                try:
                    dec_p.stdout.close()
                except Exception:
                    pass
                dec_p.wait()

    sorted_depth_kfs = sorted(depth_keyframes.keys())
    sorted_matte_kfs = sorted(matte_keyframes.keys())

    def _interp_keyframe_map(
        kf_dict: dict[int, np.ndarray],
        sorted_kfs: list[int],
        fi: int,
    ) -> np.ndarray | None:
        if not sorted_kfs:
            return None
        if fi in kf_dict:
            return kf_dict[fi]
        if fi <= sorted_kfs[0]:
            return kf_dict[sorted_kfs[0]]
        if fi >= sorted_kfs[-1]:
            return kf_dict[sorted_kfs[-1]]
        # Find omgivelser k0 < fi < k1
        lo_i = 0
        for j in range(len(sorted_kfs) - 1):
            if sorted_kfs[j] <= fi <= sorted_kfs[j + 1]:
                lo_i = j
                break
        k0, k1 = sorted_kfs[lo_i], sorted_kfs[lo_i + 1]
        w1 = float(fi - k0) / max(1.0, float(k1 - k0))
        m0 = kf_dict[k0]
        m1 = kf_dict[k1]
        if k0 in gray_small and k1 in gray_small and fi in gray_small:
            m0_w = warp_mask_by_flow(m0, gray_small[k0], gray_small[fi])
            m1_w = warp_mask_by_flow(m1, gray_small[k1], gray_small[fi])
            return (m0_w * (1.0 - w1) + m1_w * w1).astype(np.float32)
        return (m0 * (1.0 - w1) + m1 * w1).astype(np.float32)

    # Pass 3: Hoved-streaming (læs 1 RGB24-frame -> kompositér aktive optiske titler -> pipe ud til BT.709 H.264)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_final_mp4 = output_mp4.parent / f".{output_mp4.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.mp4"
    try:
        with tempfile.TemporaryDirectory(prefix="cutstudio_optrender_") as td:
            tmp_video = Path(td) / "optical_video_only.mp4" if (copy_audio and meta["has_audio"]) else tmp_final_mp4

            dec_cmd = [get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
            if clip_start_sec > 1e-4:
                dec_cmd += ["-ss", f"{clip_start_sec:.4f}"]
            dec_cmd += [
                "-t", f"{eff_dur + 0.08:.4f}",
                "-i", str(input_mp4),
                "-an",
                "-vf", f"fps={eff_fps:.4f},scale={eff_w}:{eff_h}:flags=lanczos",
                "-frames:v", str(n_frames),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]

            enc_cmd = [
                get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{eff_w}x{eff_h}", "-r", f"{eff_fps:.4f}", "-i", "pipe:0",
                "-an", "-frames:v", str(n_frames),
                "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                "-c:v", "libx264", "-preset", "fast", "-crf", str(int(video_crf)), "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-movflags", "+faststart",
                str(tmp_video),
            ]

            dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert dec_proc.stdout is not None and enc_proc.stdin is not None

            f_bytes = eff_w * eff_h * 3
            frames_written = 0
            last_frame: np.ndarray | None = None
            try:
                for fi in range(n_frames):
                    buf = dec_proc.stdout.read(f_bytes)
                    if len(buf) < f_bytes:
                        if last_frame is None:
                            break
                        frame = last_frame.copy()
                    else:
                        frame = np.frombuffer(buf, dtype=np.uint8).reshape((eff_h, eff_w, 3)).copy()
                        last_frame = frame

                    t_sec = fi / eff_fps
                    if active_frame_flags[fi]:
                        cur_depth_raw = _interp_keyframe_map(depth_keyframes, sorted_depth_kfs, fi) if sorted_depth_kfs else None
                        cur_matte_raw = _interp_keyframe_map(matte_keyframes, sorted_matte_kfs, fi) if sorted_matte_kfs else None

                        for idx_t, inst in enumerate(instances):
                            if not inst.is_active(t_sec):
                                continue
                            spec = inst.spec
                            # Kamera-lås forskydning relativt til titlens midtpunkt * parallax_factor
                            if spec.optical_flow_lock:
                                rel_dx, rel_dy = title_rel_flow[idx_t].get(fi, (0.0, 0.0))
                                tdx = rel_dx * float(spec.parallax_factor)
                                tdy = rel_dy * float(spec.parallax_factor)
                            else:
                                tdx, tdy = 0.0, 0.0

                            occ_mask: np.ndarray | None = None
                            if spec.occlusion_mode in ("depth", "depth_and_matte"):
                                d_src = static_depth.get(spec.id, cur_depth_raw)
                                if d_src is not None:
                                    occ_d = refine_depth_occlusion_mask(
                                        d_src,
                                        frame,
                                        threshold=float(spec.depth_threshold),
                                        softness=float(spec.depth_softness),
                                        edge_refine=bool(spec.occlusion_edge_refine) and not proxy_fast,
                                        feather_px=float(spec.occlusion_feather_px),
                                    )
                                    occ_mask = occ_d

                            if spec.occlusion_mode in ("foreground_matte", "depth_and_matte"):
                                m_src = static_matte.get(spec.id, cur_matte_raw)
                                if m_src is not None:
                                    occ_m = m_src
                                    if spec.occlusion_feather_px > 0.2:
                                        occ_m = _gaussian_blur(occ_m, float(spec.occlusion_feather_px) * 0.55)
                                    occ_mask = occ_m if occ_mask is None else np.maximum(occ_mask, occ_m)

                            frame = inst.composite_on_frame(
                                frame,
                                t_sec,
                                fi,
                                track_dx=tdx,
                                track_dy=tdy,
                                occlusion_mask_full=occ_mask,
                                proxy_fast=proxy_fast,
                            )

                    enc_proc.stdin.write(frame.tobytes())
                    frames_written += 1
                    if progress_cb and (fi % max(1, int(round(eff_fps))) == 0 or fi == n_frames - 1):
                        progress_cb("optical_titles", fi + 1, n_frames, f"Optical title frame {fi + 1}/{n_frames}")
            finally:
                try:
                    dec_proc.stdout.close()
                except Exception:
                    pass
                try:
                    enc_proc.stdin.close()
                except Exception:
                    pass
                dec_proc.wait()
                enc_err = enc_proc.stderr.read().decode("utf-8", "ignore") if enc_proc.stderr else ""
                enc_rc = enc_proc.wait()
                if enc_rc != 0:
                    raise RuntimeError(f"Optical titles FFmpeg-encoding fejlede (rc={enc_rc}): {enc_err[-300:]}")

            # Mux eksakt kildelyd (tabsfri stream-copy på fuld video, præcis AAC på udsnit)
            if copy_audio and meta["has_audio"] and tmp_video != tmp_final_mp4:
                is_full_video = (clip_start_sec <= 1e-4) and (clip_duration_sec is None)
                mux_cmd = [
                    get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(tmp_video),
                ]
                if not is_full_video and clip_start_sec > 1e-4:
                    mux_cmd += ["-ss", f"{clip_start_sec:.4f}"]
                if not is_full_video:
                    mux_cmd += ["-t", f"{frames_written / eff_fps:.4f}"]
                mux_cmd += [
                    "-i", str(input_mp4),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy",
                    *(["-c:a", "copy"] if is_full_video else ["-c:a", "aac", "-b:a", "256k"]),
                    "-shortest", "-movflags", "+faststart",
                    str(tmp_final_mp4),
                ]
                subprocess.run(mux_cmd, check=True)
        os.replace(tmp_final_mp4, output_mp4)
    finally:
        if tmp_final_mp4.exists():
            try:
                tmp_final_mp4.unlink()
            except OSError:
                pass

    if cache_dir is not None:
        evict_lru_dir_cache(Path(cache_dir), eff_max_cache_bytes)

    all_rel = [pt for d in title_rel_flow for pt in d.values()]
    max_flow_dx = max((abs(x[0]) for x in all_rel), default=0.0)
    max_flow_dy = max((abs(x[1]) for x in all_rel), default=0.0)
    per_title_flow = {
        titles[i].id: [
            round(max((abs(v[0]) for v in title_rel_flow[i].values()), default=0.0), 2),
            round(max((abs(v[1]) for v in title_rel_flow[i].values()), default=0.0), 2),
        ]
        for i in range(len(titles))
    }
    return {
        "out_mp4": str(output_mp4),
        "frames": frames_written,
        "duration_sec": round(frames_written / eff_fps, 3),
        "width": eff_w,
        "height": eff_h,
        "fps": round(eff_fps, 3),
        "titles_rendered": [t.id for t in titles],
        "has_cv2": _HAS_CV2,
        "depth_backends": sorted(depth_backends),
        "matte_backends": sorted(matte_backends),
        "depth_keyframes": len(depth_keyframes),
        "matte_keyframes": len(matte_keyframes),
        "flow_max_shift_px": [round(max_flow_dx, 2), round(max_flow_dy, 2)],
        "per_title_flow_px": per_title_flow,
    }
