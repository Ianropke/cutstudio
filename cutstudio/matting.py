"""Lokal forgrunds-segmentering (Apple Vision helper + NumPy saliency + valgfri O(1)-RAM SAM 2.1)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from cutstudio.studio_fabric import heavy_compute_guard

REPO_ROOT = Path(__file__).resolve().parent.parent


def default_vision_binary(repo_root: Path | None = None) -> Path:
    root = repo_root or REPO_ROOT
    return root / "bin" / "foreground_matte"


def compile_vision_helper(repo_root: Path | None = None) -> Path:
    """Kompilér swift/foreground_matte.swift til bin/foreground_matte med Apple Vision + Accelerate."""
    root = repo_root or REPO_ROOT
    swift_src = root / "swift" / "foreground_matte.swift"
    out_bin = default_vision_binary(root)
    if not swift_src.exists():
        raise FileNotFoundError(f"Swift-kilde ikke fundet: {swift_src}")
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError("swiftc ikke fundet på PATH (kræver Xcode Command Line Tools).")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([swiftc, "-O", str(swift_src), "-o", str(out_bin)], check=True)
    return out_bin


def _load_transposed_rgb(im_or_path: Path | str | Image.Image) -> Image.Image:
    if isinstance(im_or_path, Image.Image):
        return ImageOps.exif_transpose(im_or_path).convert("RGB")
    with Image.open(im_or_path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def fallback_saliency_mask(im_rgb: Image.Image) -> Image.Image:
    """Deterministisk baggrundsdistance + lokal kantdetalje-maske når Swift/Vision ikke bruges."""
    w, h = im_rgb.size
    sw = min(240, max(32, w // 4))
    sh = max(32, int(round(h * (sw / max(1, w)))))
    small = im_rgb.resize((sw, sh), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg_med[None, None, :], axis=2)

    blur = np.asarray(small.filter(ImageFilter.GaussianBlur(radius=3.0)), dtype=np.float32)
    detail = np.abs(arr - blur).mean(axis=2)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    cx = np.exp(-((xx / max(1, sw) - 0.5) ** 2) / (2 * 0.34 ** 2))
    cy = np.clip((yy / max(1, sh) - 0.12) / 0.88, 0.0, 1.0)

    score = (dist / max(20.0, float(np.percentile(dist, 92)))) * 0.65 + (detail / max(8.0, float(np.percentile(detail, 92)))) * 0.35
    score = score * (0.45 + 0.55 * cx * cy)
    lo, hi = float(np.percentile(score, 25)), float(np.percentile(score, 95))
    norm = np.clip((score - lo) / max(1e-4, hi - lo), 0.0, 1.0)
    matte_small = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=2.5))
    return matte_small.resize((w, h), Image.Resampling.BILINEAR)


def segment_subject_mask(
    image_path: Path,
    out_mask_path: Path | None = None,
    all_instances: bool = False,
    vision_bin: Path | None = None,
) -> tuple[Image.Image, str]:
    """Udtræk forgrundsmaske via Apple Vision CLI (stdin RGB24) eller NumPy saliency-fallback."""
    if not image_path.exists():
        raise FileNotFoundError(f"Billede ikke fundet: {image_path}")
    im_rgb = _load_transposed_rgb(image_path)
    w, h = im_rgb.size
    mask_im: Image.Image | None = None
    backend = "numpy_saliency"

    vbin = vision_bin or default_vision_binary()
    if vbin.exists() and os.access(vbin, os.X_OK):
        cmd = [str(vbin), str(w), str(h)]
        if all_instances:
            cmd.append("all")
        try:
            with heavy_compute_guard("foreground_matte", studio="cutstudio"):
                proc = subprocess.run(cmd, input=im_rgb.tobytes(), capture_output=True, timeout=30)
            if proc.returncode == 0 and len(proc.stdout) == w * h:
                cand = Image.frombytes("L", (w, h), proc.stdout)
                ratio = float((np.asarray(cand) > 96).mean())
                if 0.008 <= ratio <= 0.94:
                    mask_im = cand
                    backend = "apple_vision:all" if all_instances else "apple_vision:center"
        except Exception:
            mask_im = None

    if mask_im is None:
        mask_im = fallback_saliency_mask(im_rgb)

    if out_mask_path is not None:
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask_im.save(out_mask_path, optimize=True)
    return mask_im, backend


def slice_photo_depth_layers(
    image_path: Path,
    out_dir: Path,
    all_instances: bool = False,
) -> dict:
    """Split et stillbillede i baggrund, mellemgrund og forgrunds-cutout til 2.5D parallax."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = _load_transposed_rgb(image_path)
    w, h = rgb.size

    mask_path = out_dir / "subject_mask.png"
    subj_mask, backend = segment_subject_mask(image_path, out_mask_path=mask_path, all_instances=all_instances)
    subj_soft = subj_mask.filter(ImageFilter.GaussianBlur(radius=max(2.0, min(w, h) * 0.004)))
    subj_arr = np.asarray(subj_soft, dtype=np.float32) / 255.0
    rgb_arr = np.asarray(rgb, dtype=np.float32)

    bg_soft = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
    haze = np.array([248.0, 244.0, 236.0], dtype=np.float32)
    bg_im = Image.fromarray(np.clip(bg_soft * 0.94 + haze * 0.06, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    bg_path = out_dir / "layer_bg.png"
    bg_im.save(bg_path, optimize=True)

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    horizon_alpha = np.clip((yy - 0.34) / 0.22, 0.0, 1.0)
    mid_alpha = np.clip(horizon_alpha * (1.0 - subj_arr * 0.85), 0.0, 1.0)
    mid_path = out_dir / "layer_mid.png"
    Image.fromarray(np.dstack([rgb_arr.astype(np.uint8), (mid_alpha * 255.0).astype(np.uint8)]), mode="RGBA").save(mid_path, optimize=True)

    fg_path = out_dir / "layer_fg.png"
    Image.fromarray(np.dstack([rgb_arr.astype(np.uint8), np.clip(subj_arr * 255.0, 0, 255).astype(np.uint8)]), mode="RGBA").save(fg_path, optimize=True)

    return {
        "backend": backend,
        "width": w,
        "height": h,
        "subject_mask": str(mask_path),
        "layer_bg": str(bg_path),
        "layer_mid": str(mid_path),
        "layer_fg": str(fg_path),
    }


def sam2_video_matte_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False
