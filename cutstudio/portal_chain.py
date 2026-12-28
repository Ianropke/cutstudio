"""Kontinuerlig 'Infinite Portal Zoom'-motor (portal_chain) til CutStudio.

Funktioner:
- Global eksponentiel dybdevariabel Z(t) med aspect-projiceret scale_k(t) = 2^(Z(t) - z_k) (0 snap-back)
- Retlinet off-center pivot-kompensation uden sorte kanter og 0.0 px child-låsning
- Blød diagonal-exit over alle 4 skærmhjørner uden over-skalering af lag k+1 (0 diskontinuitet over z_{k+1})
- Synkron skalering + radial/elliptisk maske + rotation på full_dissolve makro-bridges (aldrig frossen kant)
- Ingen pop-in ved allow_nested_grandchild=False (child opacity starter altid ved 0.0 ved z_k)
- Blød asymptotisk ease-out landing på slutbilledet (outro_ma_hold_sec)
- Skærmrums Post-FX (16mm halation, deterministisk 2x2 filmkorn, vignet) EFTER zoom
- Apple M1 8 GB RAM-sikret SlidingWindowImageCache (maks. 3 residente lag)
- 3-4 fps Gate 3 transition-strip udtræk direkte fra renderet MP4 til film-critic
"""

from __future__ import annotations

from collections import OrderedDict
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageOps

from cutstudio.inspect import get_ffmpeg_bin, resolve_project_path
from cutstudio.media_bin import get_ffprobe_bin
from cutstudio.schema import (
    ClipEntry,
    PortalChainConfig,
    PortalDepthCurve,
    PortalNode,
    PortalPostFxConfig,
    PortalSpec,
    Timeline,
)

_VIGNETTE_CACHE: dict[tuple[int, int, float], np.ndarray] = {}
_OCCLUSION_MASK_CACHE: dict[tuple[str, int, int, float, float], Image.Image] = {}
_DEPTH_MAP_CACHE: dict[tuple[str, int, int, float, float], np.ndarray] = {}
_RADIAL_WEIGHT_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _pil_resample(quality: str, *, proxy_fast: bool = False, affine: bool = False) -> Image.Resampling:
    """Returnér PIL resampling-filter (LANCZOS til master-kvalitet, BILINEAR til proxy)."""
    if proxy_fast or quality == "bilinear":
        return Image.Resampling.BILINEAR
    if quality == "bicubic" or affine:
        return Image.Resampling.BICUBIC
    return Image.Resampling.LANCZOS


def _ease_unit(u: float, mode: str) -> float:
    t = max(0.0, min(1.0, float(u)))
    if mode == "ease_in":
        return t * t
    if mode == "ease_in_cubic":
        return t * t * t
    if mode == "ease_out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    if mode == "ease_in_out":
        return t * t * (3.0 - 2.0 * t)
    return t


def eval_video_tail_warp(u: float, tail_speed_mult: float, tail_start_frac: float) -> float:
    """Glat, strengt monoton tidskurve u -> u_src i [0..1], der komprimerer Flow-broers langsomme ease-out-hale.

    Integrerer hastighedsprofilen w(x) = 1 + (M - 1) * smoothstep((x - u0) / (1 - u0)) eksakt analytisk.
    """
    t = max(0.0, min(1.0, float(u)))
    m = max(1.0, float(tail_speed_mult))
    u0 = max(0.30, min(0.95, float(tail_start_frac)))
    if m <= 1.0 + 1e-4:
        return t
    span = max(1e-4, 1.0 - u0)

    def _integral(x: float) -> float:
        if x <= u0:
            return x
        s = min(1.0, (x - u0) / span)
        # Integral af smoothstep(s) = 3s^2 - 2s^3 er s^3 - 0.5*s^4
        return x + (m - 1.0) * span * (s * s * s - 0.5 * s * s * s * s)

    return max(0.0, min(1.0, _integral(t) / max(1e-6, _integral(1.0))))


def _load_depth_map_01(
    depth_path: str,
    project_root: Path,
    out_w: int,
    out_h: int,
    focus_x: float,
    focus_y: float,
) -> np.ndarray | None:
    """Indlæs 8-bit Depth Anything V2 dybdekort (255=nær..0=fjern) cover-croppet til (out_w, out_h) i [0..1]."""
    dp = resolve_project_path(project_root, depth_path)
    if not dp.exists():
        return None
    ckey = (str(dp), out_w, out_h, round(focus_x, 4), round(focus_y, 4))
    cached = _DEPTH_MAP_CACHE.get(ckey)
    if cached is not None:
        return cached
    with Image.open(dp) as raw_d:
        d_im = ImageOps.exif_transpose(raw_d).convert("L")
        dw, dh = d_im.size
        x0f, y0f, vwf, vhf = _compute_cover_crop_window(dw, dh, out_w, out_h, focus_x, focus_y)
        if vwf < 0.9999 or vhf < 0.9999:
            x0 = int(round(x0f * dw))
            y0 = int(round(y0f * dh))
            cw = max(2, int(round(vwf * dw)))
            ch = max(2, int(round(vhf * dh)))
            x0 = max(0, min(dw - cw, x0))
            y0 = max(0, min(dh - ch, y0))
            d_im = d_im.crop((x0, y0, x0 + cw, y0 + ch))
        d_im = d_im.resize((out_w, out_h), Image.Resampling.BILINEAR)
        # Blød kant-udglatning (0.7 % af kortsiden) fjerner 1px silhuet-rivning ved 2.5D-warp
        blur_r = max(2.0, min(out_w, out_h) * 0.007)
        d_im = d_im.filter(ImageFilter.GaussianBlur(radius=blur_r))
        arr = (np.asarray(d_im, dtype=np.float32) / 255.0).clip(0.0, 1.0)
    if len(_DEPTH_MAP_CACHE) >= 6:
        _DEPTH_MAP_CACHE.clear()
    _DEPTH_MAP_CACHE[ckey] = arr
    return arr


def apply_depth_parallax_25d(
    frame_rgb: np.ndarray,
    depth_01: np.ndarray,
    progress: float,
    strength: float,
    *,
    sway_x: float = 0.0,
    sway_y: float = 0.0,
    pivot_y: float = 0.5,
) -> np.ndarray:
    """Ægte 2.5D-dybdeparallakse via vektoriseret backward-mapping (forgrund flytter sig hurtigere end baggrund)."""
    if strength <= 1e-5 or (abs(progress) <= 1e-5 and abs(sway_x) <= 1e-5 and abs(sway_y) <= 1e-5):
        return frame_rgb

    h, w, _ = frame_rgb.shape
    if depth_01.shape != (h, w):
        d_im = Image.fromarray(np.clip(depth_01 * 255.0, 0, 255).astype(np.uint8), mode="L")
        depth_use = np.asarray(d_im.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    else:
        depth_use = depth_01

    py = max(0.05, min(0.95, float(pivot_y)))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1.0, float(w - 1))) - 0.5
    ny = (yy / max(1.0, float(h - 1))) - py

    # Himmel (depth ~ 0) forbliver næsten forankret; forgrund (depth ~ 0.8-1.0) glider tydeligt i 3D-dybde
    d_rel = np.clip(depth_use - 0.12, -0.12, 0.88)
    s_amt = float(strength)
    p = float(progress)
    overscan = 1.0 + s_amt * abs(p) * 0.85 + (abs(sway_x) + abs(sway_y)) * 0.65
    local_scale = (1.0 + s_amt * p * d_rel * 2.4) * overscan

    src_nx = nx / np.maximum(0.5, local_scale) - float(sway_x) * d_rel + 0.5
    src_ny = ny / np.maximum(0.5, local_scale) - float(sway_y) * d_rel + py

    src_x = np.clip(src_nx * (w - 1), 0.0, float(w - 1) - 1e-4)
    src_y = np.clip(src_ny * (h - 1), 0.0, float(h - 1) - 1e-4)

    x0 = src_x.astype(np.int32)
    y0 = src_y.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (src_x - x0)[:, :, None]
    wy = (src_y - y0)[:, :, None]

    f = frame_rgb.astype(np.float32)
    top = f[y0, x0] * (1.0 - wx) + f[y0, x1] * wx
    bot = f[y1, x0] * (1.0 - wx) + f[y1, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


class VideoNodeReader:
    """Apple M1 8 GB RAM-sikret video- og Live Photo-læser (maks. 1 aktiv FFmpeg-pipe pr. node, Display-P3/HDR->BT.709)."""

    def __init__(self) -> None:
        self._active_key: tuple[str, int, int, float, float, float, float, float] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._next_idx: int = 0
        self._last_frame: np.ndarray | None = None
        self._last_idx: int = -1
        self._eof: bool = False
        self._frame_cache: OrderedDict[tuple[str, int, int, int, float, float], np.ndarray] = OrderedDict()
        self._color_vf_cache: dict[str, str] = {}

    def _probe_color_prefix_vf(self, video_path: Path) -> str:
        """Detektér Display P3 (smpte432) / 10-bit HLG/PQ HDR og returnér korrekt BT.709 SDR farvekonvertering."""
        key = str(video_path)
        cached = self._color_vf_cache.get(key)
        if cached is not None:
            return cached
        vf_prefix = ""
        try:
            out = subprocess.check_output(
                [
                    get_ffprobe_bin(), "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=color_primaries,color_transfer,color_space,pix_fmt",
                    "-of", "json", str(video_path),
                ],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", "ignore")
            streams = json.loads(out).get("streams", [])
            if streams:
                st = streams[0]
                trc = str(st.get("color_transfer") or "").lower()
                prim = str(st.get("color_primaries") or "").lower()
                cspace = str(st.get("color_space") or "").lower()
                if trc in ("arib-std-b67", "smpte2084"):
                    # 10-bit HLG / Dolby Vision / PQ HDR -> BT.709 SDR via Hable tonemap
                    in_p = prim if prim in ("bt2020", "smpte432", "bt709") else "bt2020"
                    in_s = "bt2020ncl" if "2020" in cspace else (cspace if cspace in ("bt709", "smpte170m") else "bt2020ncl")
                    vf_prefix = (
                        f"format=gbrpf32le,colorspace=all=bt709:iprimaries={in_p}:ispace={in_s}:trc=linear:fast=0,"
                        "tonemap=hable:desat=0,colorspace=all=bt709:trc=bt709:fast=0,"
                    )
                elif prim in ("smpte432", "bt2020"):
                    # Apple Display P3 (smpte432) / wide-gamut BT.2020 SDR Live Photo -> eksplicit BT.709 SDR.
                    # Standard SDR-video (fx Google Flow smpte170m + iec61966-2-1) har allerede BT.709/sRGB-primærer
                    # og må IKKE gennem itrc=iec61966-2-1->trc=bt709, som mørkner mellemtoner med ~11 luma.
                    in_p = prim
                    in_t = "bt709" if trc in ("", "unknown", "iec61966-2-1") else (
                        trc if trc in ("bt709", "smpte170m", "gamma22") else "bt709"
                    )
                    in_s = "bt2020ncl" if cspace == "bt2020nc" else (
                        cspace if cspace in ("bt709", "smpte170m", "bt470bg") else "bt709"
                    )
                    vf_prefix = f"colorspace=all=bt709:iprimaries={in_p}:itrc={in_t}:ispace={in_s}:fast=0,"
        except Exception:
            vf_prefix = ""
        self._color_vf_cache[key] = vf_prefix
        return vf_prefix

    def _close_pipe(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._active_key = None
        self._next_idx = 0
        self._eof = False

    def _build_crop_scale_vf(
        self,
        src_w: int,
        src_h: int,
        out_w: int,
        out_h: int,
        focus_x: float,
        focus_y: float,
    ) -> str:
        """Dynamisk iw/ih cover-crop så iOS Live Photos (clean-aperture != coded dims) og rotation altid virker."""
        _ = (src_w, src_h)
        dst_ar = float(out_w) / max(1.0, float(out_h))
        fx = max(0.0, min(1.0, float(focus_x)))
        fy = max(0.0, min(1.0, float(focus_y)))
        cw_expr = f"trunc(if(gt(iw/ih\\,{dst_ar:.6f})\\,ih*{dst_ar:.6f}\\,iw)/2)*2"
        ch_expr = f"trunc(if(gt(iw/ih\\,{dst_ar:.6f})\\,ih\\,iw/{dst_ar:.6f})/2)*2"
        cx_expr = f"clip(iw*{fx:.5f}-out_w/2\\,0\\,iw-out_w)"
        cy_expr = f"clip(ih*{fy:.5f}-out_h/2\\,0\\,ih-out_h)"
        return f"crop={cw_expr}:{ch_expr}:{cx_expr}:{cy_expr},scale={out_w}:{out_h}:flags=lanczos"

    def get_frame(
        self,
        video_path: Path,
        src_w: int,
        src_h: int,
        out_w: int,
        out_h: int,
        local_t_sec: float,
        *,
        video_in_sec: float = 0.0,
        video_out_sec: float | None = None,
        video_speed: float = 1.0,
        out_fps: float = 24.0,
        focus_x: float = 0.5,
        focus_y: float = 0.5,
        sequential: bool = True,
        seg_dur_sec: float | None = None,
        tail_speed_mult: float = 1.0,
        tail_start_frac: float = 0.68,
        src_fps: float | None = None,
    ) -> np.ndarray:
        """Returnér RGB24-frame (out_h, out_w, 3) ved local_t_sec inde i videoklippet (inkl. valgfri hale-acceleration)."""
        use_tail_warp = float(tail_speed_mult) > 1.001 and seg_dur_sec is not None and video_out_sec is not None
        if use_tail_warp:
            u_lin = max(0.0, min(1.0, float(local_t_sec) / max(1e-4, float(seg_dur_sec))))
            u_warped = eval_video_tail_warp(u_lin, tail_speed_mult, tail_start_frac)
            src_span = max(0.05, float(video_out_sec) - float(video_in_sec))
            src_t = float(video_in_sec) + u_warped * src_span
            pipe_fps = float(src_fps) if (src_fps and src_fps >= 12.0) else float(out_fps)
            frame_idx = max(0, int(round((src_t - float(video_in_sec)) * pipe_fps)))
            pipe_speed = 1.0
        else:
            src_t = float(video_in_sec) + max(0.0, float(local_t_sec)) * float(video_speed)
            pipe_fps = float(out_fps)
            frame_idx = max(0, int(round(max(0.0, float(local_t_sec)) * float(out_fps))))
            pipe_speed = float(video_speed)

        if video_out_sec is not None:
            eof_margin = max(0.045, 1.1 / max(12.0, pipe_fps))
            src_t = min(src_t, max(float(video_in_sec), float(video_out_sec) - eof_margin))

        color_prefix = self._probe_color_prefix_vf(video_path)
        vf_crop = color_prefix + self._build_crop_scale_vf(src_w, src_h, out_w, out_h, focus_x, focus_y)

        if not sequential:
            ckey = (str(video_path), out_w, out_h, int(round(src_t * 1000.0)), round(focus_x, 3), round(focus_y, 3))
            hit = self._frame_cache.get(ckey)
            if hit is not None:
                self._frame_cache.move_to_end(ckey)
                return hit
            nbytes = out_w * out_h * 3
            cmd = [
                get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
                "-ss", f"{src_t:.4f}", "-i", str(video_path),
                "-vf", vf_crop, "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False).stdout
            if len(raw) < nbytes:
                cmd_eof = [
                    get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
                    "-sseof", "-0.12", "-i", str(video_path),
                    "-vf", vf_crop, "-update", "1", "-frames:v", "1",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ]
                raw = subprocess.run(cmd_eof, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False).stdout
            if len(raw) >= nbytes:
                arr = np.frombuffer(raw[:nbytes], dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            else:
                raise RuntimeError(
                    f"VideoNodeReader kunne ikke dekode enkelt-frame fra {video_path} @ {src_t:.3f}s (vf={vf_crop})"
                )
            if len(self._frame_cache) >= 6:
                self._frame_cache.popitem(last=False)
            self._frame_cache[ckey] = arr
            return arr

        # Sekventiel streaming-pipe (kun 1 aktiv FFmpeg-proces ad gangen -> <15 MB RAM på M1!)
        pkey = (
            str(video_path), out_w, out_h, round(video_in_sec, 4),
            round(pipe_speed, 4), round(pipe_fps, 3), round(focus_x, 4), round(focus_y, 4),
        )
        if self._active_key != pkey or frame_idx < self._last_idx:
            self._close_pipe()
            pts_expr = f"(PTS-STARTPTS)/{pipe_speed:.6f}"
            vf = f"{vf_crop},setpts={pts_expr},fps={pipe_fps:.4f}"
            cmd = [get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
            if video_in_sec > 1e-4:
                cmd += ["-ss", f"{float(video_in_sec):.4f}"]
            if video_out_sec is not None:
                seg_src_dur = max(0.05, float(video_out_sec) - float(video_in_sec))
                # -t FØR -i begrænser input-varigheden, så slow-mo setpts=(PTS-STARTPTS)/speed ikke afskæres for tidligt!
                cmd += ["-t", f"{seg_src_dur + 0.08:.4f}"]
            cmd += ["-i", str(video_path)]
            cmd += ["-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self._active_key = pkey
            self._next_idx = 0
            self._last_idx = -1
            self._last_frame = None
            self._eof = False

        if frame_idx == self._last_idx and self._last_frame is not None:
            return self._last_frame

        nbytes = out_w * out_h * 3
        assert self._proc is not None and self._proc.stdout is not None
        while self._next_idx <= frame_idx and not self._eof:
            buf = self._proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                self._eof = True
                break
            self._last_frame = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            self._last_idx = self._next_idx
            self._next_idx += 1

        if self._last_frame is not None:
            return self._last_frame
        err_txt = ""
        if self._proc.stderr:
            try:
                err_txt = self._proc.stderr.read().decode("utf-8", "ignore")[-300:]
            except Exception:
                pass
        raise RuntimeError(
            f"VideoNodeReader returnerede ingen frames fra {video_path} (vf={vf_crop}): {err_txt}"
        )

    def close(self) -> None:
        self._close_pipe()
        self._frame_cache.clear()


def _sample_occlusion_mask(
    mask_path: str,
    project_root: Path,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    focus_x: float,
    focus_y: float,
    cx: float,
    cy: float,
    scale: float,
) -> np.ndarray | None:
    """Sample en forgrunds-okklusionsmaske (hvid=forgrunds-okklusion, fx elevatorgelænder) i samme cover+zoom-rum."""
    mp = resolve_project_path(project_root, mask_path)
    if not mp.exists():
        return None
    ckey = (str(mp), out_w, out_h, round(focus_x, 4), round(focus_y, 4))
    cropped_m = _OCCLUSION_MASK_CACHE.get(ckey)
    if cropped_m is None:
        with Image.open(mp) as raw_m:
            m_im = ImageOps.exif_transpose(raw_m).convert("L")
            mw, mh = m_im.size
            x0f, y0f, vwf, vhf = _compute_cover_crop_window(mw, mh, out_w, out_h, focus_x, focus_y)
            if vwf < 0.9999 or vhf < 0.9999:
                x0 = int(round(x0f * mw))
                y0 = int(round(y0f * mh))
                cw = max(2, int(round(vwf * mw)))
                ch = max(2, int(round(vhf * mh)))
                m_im = m_im.crop((max(0, min(mw - cw, x0)), max(0, min(mh - ch, y0)), max(0, min(mw - cw, x0)) + cw, max(0, min(mh - ch, y0)) + ch))
            if len(_OCCLUSION_MASK_CACHE) >= 8:
                _OCCLUSION_MASK_CACHE.clear()
            _OCCLUSION_MASK_CACHE[ckey] = m_im
            cropped_m = m_im

    iw, ih = cropped_m.size
    s = max(1.0, float(scale))
    cw = iw / s
    ch = ih / s
    x0 = max(0.0, min(iw - cw, cx * iw - cw * 0.5))
    y0 = max(0.0, min(ih - ch, cy * ih - ch * 0.5))
    sampled = cropped_m.resize((out_w, out_h), resample=Image.Resampling.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))
    return (np.asarray(sampled, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def compute_child_fade_window(
    k: int,
    nodes: list[PortalNode],
    dz_seg: float,
    seg_dur_sec: float,
) -> tuple[float, float]:
    """Beregn (fade_start_u, fade_span_u) for næste portal (k+1) under streng 2-lags-gate uden sent pop-in.

    - Venter til forrige forgrunds-exit (k-1) er faset ud ved s_mult = 2.0 (dz = 1.0),
      MEN afkortes altid med loft <= 0.40 så store portaler aldrig klemmes til et sent pop-in.
    - Garanterer en blød fade-rampe på mindst ~0.80 s (eller min. 22 % af segmentet).
    """
    if k == 0:
        fade_start = 0.04
    else:
        prev_portal = nodes[k - 1].portal
        if prev_portal is None or prev_portal.mask_shape == "full_dissolve":
            fade_start = 0.08
        else:
            # k-1 forsvinder helt ved s_mult = 2.0 (dz = log2(2.0) = 1.0)
            u_fg_clear = 1.0 / max(0.25, float(dz_seg))
            fade_start = min(0.40, u_fg_clear + 0.03)

    min_ramp_u = 0.80 / max(0.5, float(seg_dur_sec))
    fade_span = max(0.22, min(0.42, min_ramp_u))
    # Sørg for at fade-in når 1.0 senest ved u_seg = 0.85
    if fade_start + fade_span > 0.85:
        fade_span = max(0.18, 0.85 - fade_start)
    return fade_start, fade_span


def _smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def resolve_active_nodes(
    cfg: PortalChainConfig,
    *,
    skip_macro_bridges: bool = False,
) -> list[PortalNode]:
    """Returnér de aktive portal-noder (udelad evt. valgfrie makro-bridges i animatic/proxy)."""
    if not skip_macro_bridges:
        nodes = list(cfg.nodes)
    else:
        nodes = [
            n for n in cfg.nodes
            if not (n.role == "macro_bridge" and n.optional_in_animatic)
        ]
    if len(nodes) < 2:
        raise ValueError(
            f"portal_chain har kun {len(nodes)} aktive noder (kræver mindst 2)."
        )
    return nodes


def compute_node_depths(nodes: list[PortalNode]) -> list[float]:
    """Beregn aspect-uafhængig reference log2-dybde z_k for hver node (bruges til beat-synk tidskoder)."""
    depths = [0.0]
    for k in range(len(nodes) - 1):
        portal = nodes[k].portal
        p_scale = float(portal.portal_scale) if portal is not None else 0.22
        p_scale = max(0.02, min(0.95, p_scale))
        depths.append(depths[-1] + math.log2(1.0 / p_scale))
    return depths


def compute_effective_node_depths(
    nodes: list[PortalNode],
    clips_map: dict[str, ClipEntry],
    out_w: int,
    out_h: int,
) -> list[float]:
    """Beregn mål-aspect-projiceret log2-dybde z_k så child_screen_frac rammer EKSKT 1.0 ved z_{k+1}.

    Eliminerer overshoot og ping-pong snap-backs i 9:16 og 16:9.
    """
    depths = [0.0]
    for k in range(len(nodes) - 1):
        node = nodes[k]
        portal = node.portal or PortalSpec()
        clip = clips_map.get(node.clip_id)
        if clip is not None:
            _, _, p_scale_eff = project_portal_to_cover_frame(
                clip.display_width,
                clip.display_height,
                out_w,
                out_h,
                portal.anchor_x,
                portal.anchor_y,
                portal.portal_scale,
                focus_x=portal.anchor_x,
                focus_y=portal.anchor_y,
            )
        else:
            p_scale_eff = float(portal.portal_scale)
        p_scale_eff = max(0.02, min(0.95, p_scale_eff))
        depths.append(depths[-1] + math.log2(1.0 / p_scale_eff))
    return depths


def compute_node_times(
    nodes: list[PortalNode],
    depths: list[float],
    duration_sec: float,
    depth_curve: PortalDepthCurve,
) -> list[float]:
    """Beregn tidspunkt t_k hvor hver node rammer 100% fuldskærm (s_k = 1.0).

    Brug altid aspect-uafhængige reference-dybder (compute_node_depths) her, så 9:16 og 16:9
    forbliver 100 % beat-synkroniserede til musikken.
    """
    n = len(nodes)
    t_start = min(float(depth_curve.intro_hold_sec), duration_sec * 0.35)
    t_end = max(t_start + 0.1, duration_sec - min(float(depth_curve.outro_ma_hold_sec), duration_sec * 0.35))
    total_z = max(1e-6, depths[-1] - depths[0])

    explicit: list[float | None] = [
        float(nd.target_time_sec) if nd.target_time_sec is not None else None
        for nd in nodes
    ]
    if all(t is None for t in explicit):
        return [t_start + (z / total_z) * (t_end - t_start) for z in depths]

    times = list(explicit)
    if times[0] is None:
        times[0] = t_start
    if times[-1] is None:
        times[-1] = t_end

    # Interpolér manglende mellemnoder proportionalt med reference-dybde mellem nærmeste faste naboer
    idx = 0
    while idx < n:
        if times[idx] is not None:
            idx += 1
            continue
        left = idx - 1
        right = idx + 1
        while right < n and times[right] is None:
            right += 1
        t_l = float(times[left])  # type: ignore[arg-type]
        t_r = float(times[right])  # type: ignore[arg-type]
        z_l = depths[left]
        z_r = depths[right]
        dz = max(1e-6, z_r - z_l)
        for j in range(left + 1, right):
            frac = (depths[j] - z_l) / dz
            times[j] = t_l + frac * (t_r - t_l)
        idx = right

    return [float(t) for t in times]  # type: ignore[arg-type]


def _compute_pchip_tangents(ts: list[float], zs: list[float]) -> list[float]:
    """Fritsch-Carlson monoton kubisk Hermite (PCHIP) tangenter: strengt monoton + C1 uden hastighedsknæk."""
    n = len(ts)
    if n < 2:
        return [0.0] * n
    hs = [max(1e-6, ts[i + 1] - ts[i]) for i in range(n - 1)]
    ds = [(zs[i + 1] - zs[i]) / hs[i] for i in range(n - 1)]
    if n == 2:
        return [ds[0], ds[0]]

    ms = [0.0] * n
    for i in range(1, n - 1):
        if ds[i - 1] * ds[i] <= 0.0:
            ms[i] = 0.0
        else:
            w1 = 2.0 * hs[i] + hs[i - 1]
            w2 = hs[i] + 2.0 * hs[i - 1]
            ms[i] = (w1 + w2) / (w1 / ds[i - 1] + w2 / ds[i])

    # Endepunkts-tangenter (bevarer monotonitet)
    m0 = ((2.0 * hs[0] + hs[1]) * ds[0] - hs[0] * ds[1]) / max(1e-6, hs[0] + hs[1])
    if m0 * ds[0] <= 0.0:
        m0 = 0.0
    elif abs(m0) > 3.0 * abs(ds[0]):
        m0 = 3.0 * ds[0]
    ms[0] = m0

    mn = ((2.0 * hs[-1] + hs[-2]) * ds[-1] - hs[-1] * ds[-2]) / max(1e-6, hs[-1] + hs[-2])
    if mn * ds[-1] <= 0.0:
        mn = 0.0
    elif abs(mn) > 3.0 * abs(ds[-1]):
        mn = 3.0 * ds[-1]
    ms[-1] = mn
    return ms


def eval_depth_at_time(
    t: float,
    node_times: list[float],
    node_depths: list[float],
    depth_curve: PortalDepthCurve,
) -> float:
    """Evaluér global eksponentiel dybde Z(t) (strengt monoton, C1 Hermite/glat, valgfri beat-puls)."""
    if t <= node_times[0]:
        return node_depths[0]
    if t >= node_times[-1]:
        return node_depths[-1]

    seg_i = 0
    for i in range(len(node_times) - 1):
        if node_times[i] <= t <= node_times[i + 1]:
            seg_i = i
            break

    t0, t1 = node_times[seg_i], node_times[seg_i + 1]
    z0, z1 = node_depths[seg_i], node_depths[seg_i + 1]
    dt = max(1e-6, t1 - t0)
    u = max(0.0, min(1.0, (t - t0) / dt))

    if depth_curve.easing == "c1_hermite":
        ms = _compute_pchip_tangents(node_times, node_depths)
        m0, m1 = ms[seg_i], ms[seg_i + 1]
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        z = h00 * z0 + h10 * dt * m0 + h01 * z1 + h11 * dt * m1
    elif depth_curve.easing == "smooth_log":
        s_u = u * u * (3.0 - 2.0 * u)
        u_eff = 0.70 * u + 0.30 * s_u
        z = z0 + (z1 - z0) * u_eff
    else:
        z = z0 + (z1 - z0) * u

    bp = depth_curve.beat_pulse
    if bp.enabled and bp.amplitude > 1e-4:
        local_slope = (z1 - z0) / dt
        freq_hz = bp.bpm / 60.0
        omega = 2.0 * math.pi * freq_hz
        max_amp = min(float(bp.amplitude), (0.65 * local_slope) / max(1e-3, omega))
        span = max(1e-6, node_times[-1] - node_times[0])
        u_global = (t - node_times[0]) / span
        env = min(1.0, u_global * 10.0) * min(1.0, (1.0 - u_global) * 10.0)
        z += max_amp * env * math.sin(omega * (t - bp.offset_sec))

    return max(node_depths[0], min(node_depths[-1], z))


def eval_depth_velocity_at_time(
    t: float,
    node_times: list[float],
    node_depths: list[float],
    depth_curve: PortalDepthCurve,
) -> float:
    """Beregn øjeblikkelig log2-zoom-hastighed |dZ/dt| (oktaver/sek.) til radial motion blur og inerti-outro."""
    eps = 1e-3
    t_lo = max(node_times[0], min(node_times[-1] - eps, t - eps * 0.5))
    t_hi = min(node_times[-1], t_lo + eps)
    if t_hi <= t_lo + 1e-6:
        return 0.0
    z_lo = eval_depth_at_time(t_lo, node_times, node_depths, depth_curve)
    z_hi = eval_depth_at_time(t_hi, node_times, node_depths, depth_curve)
    return max(0.0, (z_hi - z_lo) / (t_hi - t_lo))


def _compute_cover_crop_window(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
) -> tuple[float, float, float, float]:
    """Returnér normaliseret cover-crop vindue (x0, y0, vw, vh) i kildebillede-rum,
    centreret omkring (focus_x, focus_y) så motiv/hoved aldrig klippes ud i 16:9 eller 9:16."""
    src_ar = src_w / max(1.0, float(src_h))
    dst_ar = dst_w / max(1.0, float(dst_h))
    if abs(src_ar - dst_ar) < 1e-4:
        return 0.0, 0.0, 1.0, 1.0
    if src_ar > dst_ar:
        vw = dst_ar / src_ar
        x0 = max(0.0, min(1.0 - vw, float(focus_x) - vw * 0.5))
        return x0, 0.0, vw, 1.0
    vh = src_ar / dst_ar
    y0 = max(0.0, min(1.0 - vh, float(focus_y) - vh * 0.5))
    return 0.0, y0, 1.0, vh


def check_portal_cover_bounds(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    ax: float,
    ay: float,
    portal_scale: float,
    focus_x: float | None = None,
    focus_y: float | None = None,
) -> str | None:
    """Returnér fejlbesked hvis portalen beskæres uden for mål-aspectet eller opskaleres > 0.85, ellers None."""
    fx = ax if focus_x is None else focus_x
    fy = ay if focus_y is None else focus_y
    x0, y0, vw, vh = _compute_cover_crop_window(src_w, src_h, dst_w, dst_h, fx, fy)
    raw_ax = (ax - x0) / max(1e-6, vw)
    raw_ay = (ay - y0) / max(1e-6, vh)
    raw_scale = portal_scale / max(1e-6, vw)
    if raw_ax < 0.02 or raw_ax > 0.98 or raw_ay < 0.02 or raw_ay > 0.98:
        return (
            f"Portal-anker ({ax:.3f}, {ay:.3f}) falder uden for cover-crop i {dst_w}x{dst_h} "
            f"(projiceret: {raw_ax:.3f}, {raw_ay:.3f})."
        )
    if raw_scale > 0.85:
        return (
            f"Portal-skala ({portal_scale:.3f}) vokser til {raw_scale:.3f} (> 0.85) efter cover-crop til {dst_w}x{dst_h}."
        )
    return None


def project_portal_to_cover_frame(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    ax: float,
    ay: float,
    portal_scale: float,
    focus_x: float | None = None,
    focus_y: float | None = None,
    *,
    strict_bounds: bool = False,
) -> tuple[float, float, float]:
    """Projicér portalkoordinater fra kildebillede [0..1] til motiv-centreret cover-beskåret målformat [0..1]."""
    fx = ax if focus_x is None else focus_x
    fy = ay if focus_y is None else focus_y
    if strict_bounds:
        err = check_portal_cover_bounds(src_w, src_h, dst_w, dst_h, ax, ay, portal_scale, fx, fy)
        if err is not None:
            raise ValueError(err)

    x0, y0, vw, vh = _compute_cover_crop_window(src_w, src_h, dst_w, dst_h, fx, fy)
    if vw >= 0.9999 and vh >= 0.9999:
        return ax, ay, portal_scale

    new_ax = (ax - x0) / max(1e-6, vw)
    new_ay = (ay - y0) / max(1e-6, vh)
    new_scale = portal_scale / max(1e-6, vw)

    new_ax = max(0.03, min(0.97, new_ax))
    new_ay = max(0.03, min(0.97, new_ay))
    new_scale = max(0.02, min(0.85, new_scale))
    return new_ax, new_ay, new_scale


def compute_parent_view_and_portal_screen(
    ax: float,
    ay: float,
    portal_scale: float,
    scale: float,
) -> tuple[float, float, float, float]:
    """Beregn retlinet off-center pivot-kompensation uden sorte kanter.

    Returnerer (cx, cy, p_scr_x, p_scr_y) i normaliserede koordinater [0..1]:
    - (cx, cy): kameraets synscenter i parent-billedets koordinater
    - (p_scr_x, p_scr_y): portalens eksakte position på skærmen
    """
    s = max(1.0, float(scale))
    p_scale = max(0.02, min(0.95, float(portal_scale)))
    s_target = 1.0 / p_scale

    if s <= 1.0 + 1e-6 or s_target <= 1.0 + 1e-6:
        return 0.5, 0.5, ax, ay

    alpha_raw = max(0.0, min(1.0, math.log2(s) / math.log2(s_target)))

    # Fælles lovlig alpha_max så udsnittet [c - 1/(2s), c + 1/(2s)] altid forbliver i [0, 1]^2
    alpha_max = 1.0
    if ax < 0.5 - 1e-6:
        alpha_max = min(alpha_max, ((s - 1.0) * ax) / (0.5 - ax))
    elif ax > 0.5 + 1e-6:
        alpha_max = min(alpha_max, ((s - 1.0) * (1.0 - ax)) / (ax - 0.5))

    if ay < 0.5 - 1e-6:
        alpha_max = min(alpha_max, ((s - 1.0) * ay) / (0.5 - ay))
    elif ay > 0.5 + 1e-6:
        alpha_max = min(alpha_max, ((s - 1.0) * (1.0 - ay)) / (ay - 0.5))

    alpha = max(0.0, min(alpha_raw, alpha_max))

    p_scr_x = (1.0 - alpha) * ax + alpha * 0.5
    p_scr_y = (1.0 - alpha) * ay + alpha * 0.5

    cx = ax - (p_scr_x - 0.5) / s
    cy = ay - (p_scr_y - 0.5) / s

    half = 0.5 / s
    cx = max(half, min(1.0 - half, cx))
    cy = max(half, min(1.0 - half, cy))

    p_scr_x = 0.5 + s * (ax - cx)
    p_scr_y = 0.5 + s * (ay - cy)
    return cx, cy, p_scr_x, p_scr_y


class SlidingWindowImageCache:
    """Apple M1 8 GB RAM-sikret LRU-cache, der kun holder maks. N dekodede lag i hukommelsen."""

    def __init__(
        self,
        max_resident: int = 3,
        max_long_edge: int = 3840,
        target_aspect: tuple[int, int] = (1920, 1080),
    ) -> None:
        self.max_resident = max(2, int(max_resident))
        self.max_long_edge = max(720, int(max_long_edge))
        self.target_w, self.target_h = target_aspect
        self._items: OrderedDict[str, tuple[Image.Image, tuple[int, int]]] = OrderedDict()
        self.loads = 0
        self.evictions = 0
        self.peak_resident = 0

    def get(
        self,
        key: str,
        path: Path,
        *,
        focus_x: float = 0.5,
        focus_y: float = 0.5,
    ) -> tuple[Image.Image, tuple[int, int]]:
        """Hent motiv-centreret cover-beskåret RGB-billede samt originale kildedimensioner (src_w, src_h)."""
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]

        while len(self._items) >= self.max_resident:
            _, (old_im, _) = self._items.popitem(last=False)
            try:
                old_im.close()
            except Exception:
                pass
            self.evictions += 1

        with Image.open(path) as raw:
            icc_bytes = raw.info.get("icc_profile")
            im = ImageOps.exif_transpose(raw).convert("RGB")
            if icc_bytes:
                try:
                    src_prof = ImageCms.ImageCmsProfile(BytesIO(icc_bytes))
                    dst_prof = ImageCms.createProfile("sRGB")
                    converted = ImageCms.profileToProfile(im, src_prof, dst_prof, outputMode="RGB")
                    if converted is not None:
                        im = converted
                except Exception:
                    pass
            src_w, src_h = im.size
            x0f, y0f, vwf, vhf = _compute_cover_crop_window(
                src_w, src_h, self.target_w, self.target_h, focus_x, focus_y
            )
            if vwf < 0.9999 or vhf < 0.9999:
                x0 = int(round(x0f * src_w))
                y0 = int(round(y0f * src_h))
                cw = max(2, int(round(vwf * src_w)))
                ch = max(2, int(round(vhf * src_h)))
                x0 = max(0, min(src_w - cw, x0))
                y0 = max(0, min(src_h - ch, y0))
                im = im.crop((x0, y0, x0 + cw, y0 + ch))

            cur_w, cur_h = im.size
            long_edge = max(cur_w, cur_h)
            if long_edge > self.max_long_edge:
                scale = self.max_long_edge / float(long_edge)
                im = im.resize(
                    (max(2, int(round(cur_w * scale))), max(2, int(round(cur_h * scale)))),
                    Image.Resampling.LANCZOS,
                )

        self._items[key] = (im, (src_w, src_h))
        self.loads += 1
        self.peak_resident = max(self.peak_resident, len(self._items))
        return im, (src_w, src_h)

    def current_keys(self) -> list[str]:
        return list(self._items.keys())

    def close_all(self) -> None:
        while self._items:
            _, (im, _) = self._items.popitem(last=False)
            try:
                im.close()
            except Exception:
                pass

    def stats(self) -> dict[str, int]:
        return {
            "max_resident": self.max_resident,
            "current_resident": len(self._items),
            "peak_resident": self.peak_resident,
            "loads": self.loads,
            "evictions": self.evictions,
        }


def _sample_zoomed_frame(
    img: Image.Image,
    cx: float,
    cy: float,
    scale: float,
    out_w: int,
    out_h: int,
    *,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> np.ndarray:
    """Sub-pixel 64-bit float udsnit af et billede ved (cx, cy, scale) -> uint8 (H, W, 3)."""
    iw, ih = img.size
    s = max(1.0, float(scale))
    cw = iw / s
    ch = ih / s
    x0 = cx * iw - cw * 0.5
    y0 = cy * ih - ch * 0.5
    x0 = max(0.0, min(iw - cw, x0))
    y0 = max(0.0, min(ih - ch, y0))
    sampled = img.resize((out_w, out_h), resample=resample, box=(x0, y0, x0 + cw, y0 + ch))
    return np.asarray(sampled, dtype=np.uint8)


def _compute_exit_expanded_radii(
    rx_phys: float,
    ry_phys: float,
    out_w: int,
    out_h: int,
    u_seg: float,
    feather_px: float,
    mask_shape: str,
    *,
    expand_start_u: float = 0.68,
) -> tuple[float, float]:
    """Ekspandér blødt portal-maskens radius ud over skærmdiagonalen i slutningen af segmentet,
    så alle 4 hjørner slipper 100 % sømløst ved u_seg = 1.0 uden at over-skalere child-billedet."""
    rx = max(1.0, float(rx_phys))
    ry = max(1.0, float(ry_phys))
    if mask_shape == "circle":
        r_eq = min(rx, ry)
        rx = ry = r_eq

    if u_seg <= expand_start_u:
        return rx, ry

    e_exit = _smoothstep((u_seg - expand_start_u) / max(1e-4, 1.0 - expand_start_u))
    # Afstand fra centrum til hjørne + generøs feather-margin -> maske == 1.0 i alle 4 hjørner ved u_seg = 1.0
    r_diag = math.hypot(out_w * 0.5, out_h * 0.5) + max(40.0, float(feather_px) * 2.5)
    target_rx = max(rx, r_diag)
    target_ry = max(ry, r_diag)
    return rx + (target_rx - rx) * e_exit, ry + (target_ry - ry) * e_exit


def _build_portal_mask(
    out_w: int,
    out_h: int,
    cx_px: float,
    cy_px: float,
    rx_px: float,
    ry_px: float,
    portal: PortalSpec,
    project_root: Path | None = None,
    *,
    rotation_deg_override: float | None = None,
    shape_override: str | None = None,
) -> np.ndarray:
    """Generér fjerblød float32 skærmmaske [0..1] (H, W) for en portal."""
    eff_shape = shape_override or portal.mask_shape
    eff_rot = float(portal.rotation_deg) if rotation_deg_override is None else float(rotation_deg_override)

    if eff_shape == "custom_alpha" and portal.mask_path and project_root is not None:
        mp = resolve_project_path(project_root, portal.mask_path)
        if mp.exists():
            with Image.open(mp) as raw_m:
                alpha_m = raw_m.convert("L")
                mw = max(2, int(round(rx_px * 2.0)))
                mh = max(2, int(round(ry_px * 2.0)))
                alpha_m = alpha_m.resize((mw, mh), Image.Resampling.BILINEAR)
                if abs(eff_rot) > 0.05:
                    alpha_m = alpha_m.rotate(-eff_rot, resample=Image.Resampling.BILINEAR, expand=True)
                canvas_m = Image.new("L", (out_w, out_h), 0)
                px = int(round(cx_px - alpha_m.width * 0.5))
                py = int(round(cy_px - alpha_m.height * 0.5))
                canvas_m.paste(alpha_m, (px, py))
                if portal.feather_px > 0.5:
                    canvas_m = canvas_m.filter(ImageFilter.GaussianBlur(radius=float(portal.feather_px) * 0.35))
                return np.asarray(canvas_m, dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    dx = xx - float(cx_px)
    dy = yy - float(cy_px)

    if abs(eff_rot) > 0.05:
        rad = math.radians(-eff_rot)
        cos_r = math.cos(rad)
        sin_r = math.sin(rad)
        dx, dy = dx * cos_r - dy * sin_r, dx * sin_r + dy * cos_r

    rx = max(1.0, float(rx_px))
    ry = max(1.0, float(ry_px))

    if eff_shape == "rect":
        dist = np.maximum(np.abs(dx) / rx, np.abs(dy) / ry)
    else:
        dist = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)

    feather_norm = max(0.02, float(portal.feather_px) / max(4.0, min(rx, ry)))
    inner = max(0.0, 1.0 - feather_norm)
    outer = 1.0 + feather_norm * 0.35
    t = np.clip((dist - inner) / max(1e-4, outer - inner), 0.0, 1.0)
    mask = 1.0 - (t * t * (3.0 - 2.0 * t))
    return mask.astype(np.float32)


def _sample_child_into_screen(
    child_img: Image.Image,
    out_w: int,
    out_h: int,
    portal_cx_px: float,
    portal_cy_px: float,
    child_w_px: float,
    child_h_px: float,
    rotation_deg: float = 0.0,
    *,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Sample child-billedet direkte til den synlige skærm-region for høj skarphed og lavt RAM-forbrug."""
    half_w = child_w_px * 0.5
    half_h = child_h_px * 0.5
    x0 = max(0, int(math.floor(portal_cx_px - half_w)))
    y0 = max(0, int(math.floor(portal_cy_px - half_h)))
    x1 = min(out_w, int(math.ceil(portal_cx_px + half_w)))
    y1 = min(out_h, int(math.ceil(portal_cy_px + half_h)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0, 3), dtype=np.float32), (0, 0, 0, 0)

    pw = x1 - x0
    ph = y1 - y0
    iw, ih = child_img.size

    if abs(rotation_deg) <= 0.05:
        u0 = ((x0 - (portal_cx_px - half_w)) / max(1e-4, child_w_px)) * iw
        v0 = ((y0 - (portal_cy_px - half_h)) / max(1e-4, child_h_px)) * ih
        u1 = ((x1 - (portal_cx_px - half_w)) / max(1e-4, child_w_px)) * iw
        v1 = ((y1 - (portal_cy_px - half_h)) / max(1e-4, child_h_px)) * ih
        u0 = max(0.0, min(float(iw), u0))
        v0 = max(0.0, min(float(ih), v0))
        u1 = max(u0 + 1e-3, min(float(iw), u1))
        v1 = max(v0 + 1e-3, min(float(ih), v1))
        patch_im = child_img.resize((pw, ph), resample=resample, box=(u0, v0, u1, v1))
        return np.asarray(patch_im, dtype=np.float32), (x0, y0, x1, y1)

    rad = math.radians(-float(rotation_deg))
    cos_r = math.cos(rad)
    sin_r = math.sin(rad)
    sx = iw / max(1e-4, child_w_px)
    sy = ih / max(1e-4, child_h_px)
    dx0 = x0 - portal_cx_px
    dy0 = y0 - portal_cy_px
    a = cos_r * sx
    b = -sin_r * sx
    c = (cos_r * dx0 - sin_r * dy0) * sx + iw * 0.5
    d = sin_r * sy
    e = cos_r * sy
    f = (sin_r * dx0 + cos_r * dy0) * sy + ih * 0.5
    aff_res = Image.Resampling.BILINEAR if resample == Image.Resampling.BILINEAR else Image.Resampling.BICUBIC
    patch_im = child_img.transform(
        (pw, ph),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=aff_res,
    )
    return np.asarray(patch_im, dtype=np.float32), (x0, y0, x1, y1)


def _blend_child_into_canvas(
    canvas_f: np.ndarray,
    child_patch: np.ndarray,
    bbox: tuple[int, int, int, int],
    mask_full: np.ndarray,
    portal: PortalSpec,
    screen_width_frac: float,
    color_bridge_strength: float = 0.0,
    opacity_mult: float = 1.0,
    tunnel_depth_shadow: float = 0.0,
) -> np.ndarray:
    """Kompositér child-patch på canvas med fjerblød maske, tunnel-dybdeskygge, refleksions-blend og farvebro."""
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0 or opacity_mult <= 1e-4:
        return canvas_f

    bg = canvas_f[y0:y1, x0:x1]
    fg = child_patch
    m_raw = mask_full[y0:y1, x0:x1, None]
    m = m_raw * float(max(0.0, min(1.0, opacity_mult)))

    # Indre tunnel-dybdeskygge langs portal-kanten (giver rumlig 3D-dybde bag forgrundsrammen)
    if tunnel_depth_shadow > 1e-3 and screen_width_frac < 0.85:
        depth_w = float(tunnel_depth_shadow) * max(0.0, 1.0 - screen_width_frac / 0.85)
        # Mørkner yderkanten inde i portalen (hvor m_raw er mellem 0.1 og 0.95)
        inner_rim = np.clip(1.0 - m_raw, 0.0, 1.0)
        shade = 1.0 - depth_w * (0.35 + 0.65 * inner_rim)
        fg = fg * shade

    if color_bridge_strength > 1e-3 and screen_width_frac < 0.72:
        bridge_w = color_bridge_strength * max(0.0, 1.0 - screen_width_frac / 0.72)
        bg_mean = bg.mean(axis=(0, 1), keepdims=True)
        fg_mean = np.maximum(1.0, fg.mean(axis=(0, 1), keepdims=True))
        gain = np.clip(bg_mean / fg_mean, 0.72, 1.38)
        fg = np.clip(fg * (1.0 - bridge_w + bridge_w * gain), 0.0, 255.0)

    rb = portal.reflection_blend
    if rb.enabled:
        t_fade = (screen_width_frac - rb.fade_start_screen_frac) / max(
            1e-4, rb.fade_end_screen_frac - rb.fade_start_screen_frac
        )
        normal_w = _smoothstep(t_fade)
        refl_opacity = rb.min_opacity + (1.0 - rb.min_opacity) * normal_w

        if rb.mode == "lighten":
            refl_rgb = np.maximum(bg, fg)
        else:
            refl_rgb = 255.0 * (1.0 - (1.0 - bg / 255.0) * (1.0 - fg / 255.0))

        blended_fg = refl_rgb * (1.0 - normal_w) + fg * normal_w
        eff_alpha = m * refl_opacity
        canvas_f[y0:y1, x0:x1] = bg * (1.0 - eff_alpha) + blended_fg * eff_alpha
    else:
        canvas_f[y0:y1, x0:x1] = bg * (1.0 - m) + fg * m

    return canvas_f


def _composite_foreground_exit_layer(
    canvas_f: np.ndarray,
    prev_node: PortalNode,
    prev_im: Image.Image,
    prev_src_dims: tuple[int, int],
    exit_scale_mult: float,
    out_w: int,
    out_h: int,
    project_root: Path,
    blur_px: float = 3.0,
) -> tuple[np.ndarray, bool]:
    """Kompositér forrige lag (k-1) som et ægte fysisk forgrunds-exit-lag oven på lag k.

    Rammen (øjenlåg, kameralinse-bezel, vinglaskant, elevatorvægge) fortsætter med at skalere
    eksponentielt forbi 1.0x helt ud over alle 4 skærmhjørner.
    Returnerer (canvas_f, still_visible).
    """
    prev_portal = prev_node.portal
    if prev_portal is None or prev_portal.mask_shape == "full_dissolve":
        return canvas_f, False

    p_sw, p_sh = prev_src_dims
    prev_ax, prev_ay, prev_p_scale = project_portal_to_cover_frame(
        p_sw, p_sh, out_w, out_h, prev_portal.anchor_x, prev_portal.anchor_y, prev_portal.portal_scale,
        focus_x=prev_portal.anchor_x, focus_y=prev_portal.anchor_y,
    )

    s_mult = max(1.0, float(exit_scale_mult))
    rx_phys = (s_mult * out_w * 0.5) * math.sqrt(float(prev_portal.aspect_ratio_xy))
    ry_phys = (s_mult * out_h * 0.5) / math.sqrt(float(prev_portal.aspect_ratio_xy))
    if prev_portal.mask_shape == "circle":
        rx_phys = ry_phys = min(rx_phys, ry_phys)

    # Tjek om portal-hullet allerede har passeret alle 4 skærmhjørner med fuld margin
    half_diag = math.hypot(out_w * 0.5, out_h * 0.5)
    feather = float(prev_portal.feather_px)
    if prev_portal.aperture_mask_path:
        fully_exited = False
    elif prev_portal.mask_shape == "rect":
        fully_exited = (rx_phys > out_w * 0.5 + feather * 1.5) and (ry_phys > out_h * 0.5 + feather * 1.5)
    else:
        fully_exited = min(rx_phys, ry_phys) > half_diag + feather * 1.5

    use_alpha_fade = bool(prev_portal.exit_alpha_fade)
    if fully_exited or (use_alpha_fade and s_mult >= 2.0):
        return canvas_f, False

    # Når exit_alpha_fade=False (2x outpaint-lag): behold 100% fast opacity hele vejen ud over alle 4 hjørner!
    if use_alpha_fade:
        corner_fade = 1.0 - _smoothstep((s_mult - 1.60) / 0.40)
        if corner_fade <= 1e-4:
            return canvas_f, False
    else:
        corner_fade = 1.0

    # Sample forrige lag (k-1) centreret eksakt om (prev_ax, prev_ay) ved s_fg = s_mult / prev_p_scale
    s_fg = s_mult / max(0.02, prev_p_scale)
    fg_u8 = _sample_zoomed_frame(prev_im, prev_ax, prev_ay, s_fg, out_w, out_h)

    # Subtil optisk defocus når forgrundsrammen passerer helt tæt forbi kamera-linsen (0 ved s_mult=1.0 -> 0 boundary-diff)
    if blur_px > 0.2 and s_mult > 1.02:
        blur_r = float(blur_px) * _smoothstep((s_mult - 1.02) / 0.75)
        if blur_r > 0.25:
            fg_u8 = np.asarray(
                Image.fromarray(fg_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=blur_r)),
                dtype=np.uint8,
            )

    # Portal-hullet i midten har eksakt samme radius og center (0.5, 0.5) som slutningen af forrige segment
    if prev_portal.aperture_mask_path:
        ap_m = _sample_occlusion_mask(
            prev_portal.aperture_mask_path, project_root, p_sw, p_sh, out_w, out_h,
            prev_portal.anchor_x, prev_portal.anchor_y, prev_ax, prev_ay, s_fg,
        )
        hole_mask = ap_m if ap_m is not None else np.ones((out_h, out_w), dtype=np.float32)
    else:
        hole_mask = _build_portal_mask(
            out_w, out_h, out_w * 0.5, out_h * 0.5, rx_phys, ry_phys, prev_portal, project_root,
            rotation_deg_override=0.0,
        )
    # Valgfri forgrunds-okklusionsmaske (fx elevator-gelænderet) der forbliver foran child-laget under exit
    if prev_portal.occlusion_mask_path:
        occ = _sample_occlusion_mask(
            prev_portal.occlusion_mask_path, project_root, p_sw, p_sh, out_w, out_h,
            prev_portal.anchor_x, prev_portal.anchor_y, prev_ax, prev_ay, s_fg,
        )
        if occ is not None:
            hole_mask = hole_mask * (1.0 - occ)

    fg_alpha = ((1.0 - hole_mask) * corner_fade)[:, :, None]
    if float(fg_alpha.max()) <= 1e-4:
        return canvas_f, False

    canvas_f = canvas_f * (1.0 - fg_alpha) + fg_u8.astype(np.float32) * fg_alpha
    return canvas_f, True


def _apply_radial_motion_blur(arr: np.ndarray, strength: float, zoom_velocity_oct_s: float) -> np.ndarray:
    """180-graders optisk radial motion blur skaleret efter faktisk zoomhastighed (skarp midte, slørede hjørner)."""
    if strength <= 1e-3 or zoom_velocity_oct_s <= 0.04:
        return arr
    h, w, _ = arr.shape
    # Fysisk 180-graders shutter ved 24 fps -> radial stræk mod hjørnerne
    span = min(0.036, float(zoom_velocity_oct_s) * math.log(2.0) * (0.5 / 24.0) * 2.8 * float(strength))
    if span <= 0.0012:
        return arr

    rkey = (w, h)
    rmask = _RADIAL_WEIGHT_CACHE.get(rkey)
    if rmask is None:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = np.clip((xx * xx + yy * yy - 0.12) / 1.15, 0.0, 1.0)
        rmask = (r2 * r2)[:, :, None]
        if len(_RADIAL_WEIGHT_CACHE) < 8:
            _RADIAL_WEIGHT_CACHE[rkey] = rmask

    base_im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    acc = arr.copy()
    # Fysisk fremad-bevægelse: radial shutter-træk langs [1.0 .. 1.0+span] (altid box inden for [0, w]x[0, h])
    taps = (0.25, 0.50, 0.75, 1.0)
    for tap in taps:
        s = 1.0 + span * tap
        cw, ch = w / s, h / s
        x0 = max(0.0, (w - cw) * 0.5)
        y0 = max(0.0, (h - ch) * 0.5)
        sim = base_im.resize((w, h), Image.Resampling.BILINEAR, box=(x0, y0, min(float(w), x0 + cw), min(float(h), y0 + ch)))
        acc += np.asarray(sim, dtype=np.float32)
    blurred = acc / float(1 + len(taps))
    return arr * (1.0 - rmask) + blurred * rmask


def _apply_boc_16mm_grade(arr: np.ndarray) -> np.ndarray:
    """Samlende analog 16mm Boards of Canada film-grade (blød highlight roll-off, løftet sortpunkt, harmoni)."""
    x = np.clip(arr / 255.0, 0.0, 1.0)
    # 1. Blød filmisk S-kurve + highlight roll-off (tæmmer hård digital iPhone-HDR)
    lifted = 0.022 + 0.952 * x
    s_curve = lifted * lifted * (3.0 - 2.0 * lifted)
    y = 0.72 * lifted + 0.28 * s_curve
    # 2. Let analog desaturering (0.89) så stærke telefonfarver og AI-broer smelter sammen
    luma = (0.2126 * y[:, :, 0] + 0.7152 * y[:, :, 1] + 0.0722 * y[:, :, 2])[:, :, None]
    y = luma + (y - luma) * 0.89
    # 3. Subtil 16mm split-tone: varm cremet højlys, kølig dyb skifer i skygger
    hi_w = np.clip((luma - 0.45) / 0.55, 0.0, 1.0)
    lo_w = np.clip((0.45 - luma) / 0.45, 0.0, 1.0)
    y[:, :, 0] += (0.022 * hi_w - 0.012 * lo_w)[:, :, 0]
    y[:, :, 1] += (0.010 * hi_w + 0.002 * lo_w)[:, :, 0]
    y[:, :, 2] += (-0.016 * hi_w + 0.018 * lo_w)[:, :, 0]
    return np.clip(y * 255.0, 0.0, 255.0)


def _apply_chromatic_aberration(arr: np.ndarray, ca_px: float) -> np.ndarray:
    """Subtil optisk 16mm linse-kromatisk aberration mod hjørnerne (R udad, G halvt, B anker)."""
    if ca_px <= 0.15:
        return arr
    h, w, _ = arr.shape
    u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    s_r = 1.0 + (2.0 * float(ca_px)) / max(100.0, float(min(w, h)))
    s_g = 1.0 + (1.0 * float(ca_px)) / max(100.0, float(min(w, h)))
    cw_r, ch_r = w / s_r, h / s_r
    x0_r, y0_r = max(0.0, (w - cw_r) * 0.5), max(0.0, (h - ch_r) * 0.5)
    cw_g, ch_g = w / s_g, h / s_g
    x0_g, y0_g = max(0.0, (w - cw_g) * 0.5), max(0.0, (h - ch_g) * 0.5)
    r_ch = Image.fromarray(u8[:, :, 0], mode="L").resize(
        (w, h), Image.Resampling.BILINEAR, box=(x0_r, y0_r, min(float(w), x0_r + cw_r), min(float(h), y0_r + ch_r))
    )
    g_ch = Image.fromarray(u8[:, :, 1], mode="L").resize(
        (w, h), Image.Resampling.BILINEAR, box=(x0_g, y0_g, min(float(w), x0_g + cw_g), min(float(h), y0_g + ch_g))
    )
    out = arr.copy()
    out[:, :, 0] = np.asarray(r_ch, dtype=np.float32)
    out[:, :, 1] = np.asarray(g_ch, dtype=np.float32)
    return out


def _apply_camera_micro_float(
    frame_rgb: np.ndarray,
    t_sec: float,
    amount: float,
    *,
    proxy_fast: bool = False,
) -> np.ndarray:
    """Subtil organisk kamera-svæv (0.4 % drift + 0.25 deg mikro-roll) så bevægelsen har fysisk vægt."""
    if amount <= 1e-3:
        return frame_rgb
    h, w, _ = frame_rgb.shape
    amp = float(amount)
    dx = (0.0045 * math.sin(t_sec * 0.85) + 0.0022 * math.cos(t_sec * 1.43)) * amp * w
    dy = (0.0038 * math.cos(t_sec * 0.71 + 0.6) + 0.0018 * math.sin(t_sec * 1.29)) * amp * h
    roll_deg = (0.28 * math.sin(t_sec * 0.62 + 0.4)) * amp
    overscan = 1.0 + 0.018 * amp
    rad = math.radians(-roll_deg)
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    inv_s = 1.0 / overscan
    cx, cy = w * 0.5, h * 0.5
    a = cos_r * inv_s
    b = -sin_r * inv_s
    c = cx - a * cx - b * cy + dx
    d = sin_r * inv_s
    e = cos_r * inv_s
    f = cy - d * cx - e * cy + dy
    res = Image.Resampling.BILINEAR if proxy_fast else Image.Resampling.BICUBIC
    warped = Image.fromarray(frame_rgb, mode="RGB").transform((w, h), Image.Transform.AFFINE, (a, b, c, d, e, f), resample=res)
    return np.asarray(warped, dtype=np.uint8)


def apply_portal_post_fx(
    frame_rgb: np.ndarray,
    frame_idx: int,
    fx: PortalPostFxConfig,
    *,
    proxy_fast: bool = False,
    zoom_velocity_oct_s: float = 0.0,
) -> np.ndarray:
    """Anvend skærmrums-FX EFTER zoom: radial motion blur, 16mm grade, CA, halation, vignet og 2x2 filmkorn."""
    h, w, _ = frame_rgb.shape
    arr = frame_rgb.astype(np.float32, copy=True)

    if (not proxy_fast) and fx.radial_motion_blur > 0.005 and zoom_velocity_oct_s > 0.04:
        arr = _apply_radial_motion_blur(arr, fx.radial_motion_blur, zoom_velocity_oct_s)

    if fx.film_grade_preset == "boc_16mm":
        arr = _apply_boc_16mm_grade(arr)

    if (not proxy_fast) and fx.chromatic_aberration_px > 0.15:
        arr = _apply_chromatic_aberration(arr, fx.chromatic_aberration_px)

    if (not proxy_fast) and fx.halation_amount > 0.005:
        luma = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]) / 255.0
        hi = np.clip((luma - fx.halation_threshold) / max(0.02, 1.0 - fx.halation_threshold), 0.0, 1.0)
        if float(hi.max()) > 0.01:
            glow_src = np.clip(arr * hi[:, :, None], 0.0, 255.0).astype(np.uint8)
            ds_w = max(16, w // 4)
            ds_h = max(16, h // 4)
            rad = max(1.0, float(fx.halation_radius_px) * 0.25)
            glow_im = (
                Image.fromarray(glow_src, mode="RGB")
                .resize((ds_w, ds_h), Image.Resampling.BILINEAR)
                .filter(ImageFilter.GaussianBlur(radius=rad))
                .resize((w, h), Image.Resampling.BILINEAR)
            )
            glow_arr = np.asarray(glow_im, dtype=np.float32)
            glow_arr[:, :, 0] *= 1.18
            glow_arr[:, :, 1] *= 0.92
            glow_arr[:, :, 2] *= 0.72
            arr = arr + glow_arr * float(fx.halation_amount)

    if fx.vignette_amount > 0.005:
        vkey = (w, h, round(float(fx.vignette_amount), 4))
        vmask = _VIGNETTE_CACHE.get(vkey)
        if vmask is None:
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            r2 = xx * xx + yy * yy
            vmask = np.clip(1.0 - float(fx.vignette_amount) * np.maximum(0.0, r2 - 0.28), 0.42, 1.0)[:, :, None]
            if len(_VIGNETTE_CACHE) < 16:
                _VIGNETTE_CACHE[vkey] = vmask
        arr *= vmask

    if (not proxy_fast) and fx.grain_amount > 0.002:
        rng = np.random.default_rng(seed=910217 + frame_idx * 7919)
        std = 255.0 * float(fx.grain_amount)
        if fx.grain_size_px == 2:
            gh = max(1, (h + 1) // 2)
            gw = max(1, (w + 1) // 2)
            noise_small = rng.normal(0.0, std, size=(gh, gw, 1)).astype(np.float32)
            noise = np.repeat(np.repeat(noise_small, 2, axis=0), 2, axis=1)[:h, :w, :]
        else:
            noise = rng.normal(0.0, std, size=(h, w, 1)).astype(np.float32)
        arr += noise

    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def _sample_zoomed_frame_pivot(
    img: Image.Image,
    pivot_x: float,
    pivot_y: float,
    scale: float,
    out_w: int,
    out_h: int,
    *,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> np.ndarray:
    """Pivot-forankret sub-pixel zoom: ved pivot_y=0.15 forbliver top-spiret/himmel forankret mens bunden glider ud."""
    iw, ih = img.size
    s = max(1.0, float(scale))
    cw = iw / s
    ch = ih / s
    px = max(0.0, min(1.0, float(pivot_x)))
    py = max(0.0, min(1.0, float(pivot_y)))
    x0 = max(0.0, min(iw - cw, px * (iw - cw)))
    y0 = max(0.0, min(ih - ch, py * (ih - ch)))
    sampled = img.resize((out_w, out_h), resample=resample, box=(x0, y0, x0 + cw, y0 + ch))
    return np.asarray(sampled, dtype=np.uint8)


def _apply_node_motion_pass(
    base_im_or_u8: Image.Image | np.ndarray,
    node: PortalNode,
    u_motion: float,
    t_global: float,
    cfg: PortalChainConfig,
    project_root: Path,
    out_w: int,
    out_h: int,
    fx: float,
    fy: float,
    res_filter: Image.Resampling,
    *,
    proxy_fast: bool = False,
) -> np.ndarray:
    """Anvend node-bevægelse (pivot-zoom + CoreML 2.5D depth-parallax + micro-float) på et billede.

    Bruges både på indgående foto og synkront på udgående bro-slutframe under moving crossfade (0.0 px drift!).
    """
    u_eased = _ease_unit(u_motion, node.zoom_ease)
    s0 = max(1.0, float(node.entry_zoom_scale))
    s1 = max(1.0, float(node.exit_zoom_scale))
    s_cur = s0 * ((s1 / s0) ** u_eased) if abs(s1 - s0) > 1e-4 else s0
    py = float(node.zoom_pivot_y)

    if isinstance(base_im_or_u8, Image.Image):
        frame_u8 = _sample_zoomed_frame_pivot(base_im_or_u8, 0.5, py, s_cur, out_w, out_h, resample=res_filter)
    else:
        if s_cur > 1.0005 or base_im_or_u8.shape[1] != out_w or base_im_or_u8.shape[0] != out_h:
            frame_u8 = _sample_zoomed_frame_pivot(
                Image.fromarray(base_im_or_u8, mode="RGB"), 0.5, py, s_cur, out_w, out_h, resample=res_filter
            )
        else:
            frame_u8 = base_im_or_u8

    if node.depth_map_path and node.depth_parallax_strength > 1e-4:
        dm = _load_depth_map_01(node.depth_map_path, project_root, out_w, out_h, fx, fy)
        if dm is not None:
            p_val = u_eased if node.zoom_ease != "ease_out" else (1.0 - (1.0 - u_motion) ** 3)
            env_in = _smoothstep(u_motion / 0.25)
            float_amp = float(cfg.post_fx.camera_micro_float) * env_in
            sway_x = 0.008 * math.sin(t_global * 0.75) * float_amp if float_amp > 1e-3 else 0.0
            sway_y = 0.005 * math.cos(t_global * 0.58 + 0.5) * float_amp if float_amp > 1e-3 else 0.0
            frame_u8 = apply_depth_parallax_25d(
                frame_u8, dm, p_val, float(node.depth_parallax_strength), sway_x=sway_x, sway_y=sway_y, pivot_y=py
            )

    if cfg.post_fx.camera_micro_float > 1e-3 and node.role not in ("video_bridge", "live_photo"):
        # Symmetrisk ind/ud-envelope sikrer 0.0 px micro-float forskydning mod både ind- og udgående videobro
        env_in = _smoothstep(u_motion / 0.25)
        env_out = _smoothstep((1.0 - u_motion) / 0.25)
        frame_u8 = _apply_camera_micro_float(
            frame_u8, t_global, float(cfg.post_fx.camera_micro_float) * env_in * env_out, proxy_fast=proxy_fast
        )
    return frame_u8


def _render_single_hybrid_node(
    node: PortalNode,
    clip: ClipEntry,
    local_t: float,
    seg_dur: float,
    t_global: float,
    cfg: PortalChainConfig,
    project_root: Path,
    img_cache: SlidingWindowImageCache,
    video_reader: VideoNodeReader | None,
    out_w: int,
    out_h: int,
    *,
    fps: float = 24.0,
    proxy_fast: bool = False,
    sequential_video: bool = True,
) -> tuple[np.ndarray, float]:
    """Rendér én hybrid-node (live_photo, video_bridge eller 2.5D depth-parallax photo) -> (rgb_u8, zoom_vel_oct_s)."""
    src_path = resolve_project_path(project_root, clip.source_path)
    fx = node.focus_x if node.focus_x is not None else (node.portal.anchor_x if node.portal else 0.5)
    fy = node.focus_y if node.focus_y is not None else (node.portal.anchor_y if node.portal else 0.5)
    u = max(0.0, min(1.0, local_t / max(1e-4, seg_dur)))

    s0 = max(1.0, float(node.entry_zoom_scale))
    s1 = max(1.0, float(node.exit_zoom_scale))
    # Med crossfade_follow_motion=True starter fremdrift med det samme (u_motion=u -> 0 stop-go-pause!),
    # fordi udgående bro-frame med-skaleres eksakt synkront under crossfaden.
    cf_hold = 0.0 if node.crossfade_follow_motion else (float(node.crossfade_in_sec) if node.role == "photo" else 0.0)
    if cf_hold > 1e-4 and seg_dur > cf_hold + 0.05:
        u_motion = max(0.0, min(1.0, (local_t - cf_hold) / max(1e-4, seg_dur - cf_hold)))
    else:
        u_motion = u
    zoom_vel = abs(math.log2(s1 / s0)) / max(0.25, seg_dur - cf_hold) if abs(s1 - s0) > 1e-4 else 0.0
    res_filter = _pil_resample(cfg.post_fx.resample_quality, proxy_fast=proxy_fast)

    if node.role in ("live_photo", "video_bridge"):
        if video_reader is None:
            video_reader = VideoNodeReader()
        max_z = max(s0, s1)
        dec_scale = min(1.25, max_z) if max_z > 1.005 else 1.0
        dec_w = max(2, int(round(out_w * dec_scale)) // 2 * 2)
        dec_h = max(2, int(round(out_h * dec_scale)) // 2 * 2)
        raw_u8 = video_reader.get_frame(
            src_path,
            clip.display_width,
            clip.display_height,
            dec_w,
            dec_h,
            local_t,
            video_in_sec=float(node.video_in_sec),
            video_out_sec=node.video_out_sec,
            video_speed=float(node.video_speed),
            out_fps=fps,
            focus_x=fx,
            focus_y=fy,
            sequential=sequential_video,
            seg_dur_sec=seg_dur,
            tail_speed_mult=float(node.video_tail_speed_mult),
            tail_start_frac=float(node.video_tail_start_frac),
            src_fps=float(clip.fps),
        )
        frame_u8 = _apply_node_motion_pass(
            raw_u8, node, u_motion, t_global, cfg, project_root, out_w, out_h, fx, fy, res_filter, proxy_fast=proxy_fast
        )
        if node.role == "video_bridge":
            zoom_vel = max(zoom_vel, 0.35)
    else:
        im, _ = img_cache.get(node.id, src_path, focus_x=fx, focus_y=fy)
        frame_u8 = _apply_node_motion_pass(
            im, node, u_motion, t_global, cfg, project_root, out_w, out_h, fx, fy, res_filter, proxy_fast=proxy_fast
        )

    # Optisk MTF/skarpheds-rampe på 4K-foto efter 1080p video_bridge (0.65px -> 0.0px over 0.70s = usynlig fokus-overgang!)
    if (not proxy_fast) and node.role == "photo" and node.crossfade_in_sec > 1e-4 and local_t < 0.70:
        mtf_sigma = 0.65 * (1.0 - _smoothstep(local_t / 0.70))
        if mtf_sigma > 0.08:
            frame_u8 = np.asarray(
                Image.fromarray(frame_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=mtf_sigma)),
                dtype=np.uint8,
            )

    # Valgfri per-node tone/kontrast-match (fx Live Photo <-> AI-videobro uden global grade-forskydning)
    c_scale = float(getattr(node, "contrast_scale", 1.0))
    l_off = float(getattr(node, "luma_offset", 0.0))
    if abs(c_scale - 1.0) > 1e-4 or abs(l_off) > 1e-4:
        f32 = frame_u8.astype(np.float32)
        f32 = (f32 - 127.5) * c_scale + 127.5 + l_off
        frame_u8 = np.clip(f32, 0.0, 255.0).astype(np.uint8)

    return frame_u8, zoom_vel


def composite_portal_frame_at_depth(
    z: float,
    frame_idx: int,
    nodes: list[PortalNode],
    node_depths: list[float],
    cfg: PortalChainConfig,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    img_cache: SlidingWindowImageCache,
    out_w: int,
    out_h: int,
    *,
    proxy_fast: bool = False,
    outro_progress: float = 0.0,
    seg_dur_sec: float = 6.0,
    zoom_velocity_oct_s: float = 0.0,
    outro_incoming_vel: float | None = None,
    outro_dur_sec: float = 2.0,
    t_sec: float = 0.0,
) -> np.ndarray:
    """Rendér én komplet portal_chain-frame direkte ved eksakt dybde Z (bruges af både renderer og boundary-tests)."""
    res_filter = _pil_resample(cfg.post_fx.resample_quality, proxy_fast=proxy_fast)

    # Find aktivt parent-lag k hvor z_k <= z < z_{k+1}
    k = 0
    for i in range(len(nodes) - 1):
        if z >= node_depths[i] - 1e-9:
            k = i

    # Hvis vi er helt ved sidste node (outro Ma-hvile med blød ease-out bevægelse + forgrunds-exit for k-1)
    if k >= len(nodes) - 1 or z >= node_depths[-1] - 1e-9:
        last_node = nodes[-1]
        last_clip = clips_map[last_node.clip_id]
        last_path = resolve_project_path(project_root, last_clip.source_path)
        l_fx = last_node.focus_x if last_node.focus_x is not None else (last_node.portal.anchor_x if last_node.portal else 0.5)
        l_fy = last_node.focus_y if last_node.focus_y is not None else (last_node.portal.anchor_y if last_node.portal else 0.42)
        im_last, _ = img_cache.get(last_node.id, last_path, focus_x=l_fx, focus_y=l_fy)
        u_out = max(0.0, min(1.0, float(outro_progress)))
        ease_out = 1.0 - ((1.0 - u_out) ** 3)
        if cfg.depth_curve.outro_match_velocity and outro_incoming_vel is not None and outro_incoming_vel > 1e-3:
            # Eksakt C1 inerti-match: d(log2 s)/dt ved u=0 == outro_incoming_vel, faldende glat til 0 ved u=1
            dz_total = min(math.log2(1.26), (float(outro_incoming_vel) * max(0.25, float(outro_dur_sec))) / 3.0)
            s_outro = 2.0 ** (dz_total * ease_out)
            eff_vel = float(outro_incoming_vel) * ((1.0 - u_out) ** 2)
        else:
            s_outro = 1.0 + float(cfg.depth_curve.outro_ease_out_scale) * ease_out
            eff_vel = zoom_velocity_oct_s

        base_u8 = _sample_zoomed_frame(im_last, 0.5, 0.5, s_outro, out_w, out_h, resample=res_filter)
        if last_node.depth_map_path and last_node.depth_parallax_strength > 1e-4:
            dm = _load_depth_map_01(last_node.depth_map_path, project_root, out_w, out_h, l_fx, l_fy)
            if dm is not None:
                base_u8 = apply_depth_parallax_25d(base_u8, dm, ease_out, float(last_node.depth_parallax_strength))
        canvas_f = base_u8.astype(np.float32)

        # Lad forrige lag (N-2) flyve fysisk ud over alle 4 hjørner i starten af outroen (0 boundary-diff ved u_out=0)
        if len(nodes) >= 2:
            prev_node = nodes[-2]
            if prev_node.role not in ("video_bridge", "live_photo") and prev_node.portal is not None:
                prev_clip = clips_map[prev_node.clip_id]
                prev_path = resolve_project_path(project_root, prev_clip.source_path)
                p_fx = prev_node.portal.anchor_x
                p_fy = prev_node.portal.anchor_y
                prev_im, prev_dims = img_cache.get(prev_node.id, prev_path, focus_x=p_fx, focus_y=p_fy)
                max_exit_pow = 1.45 if prev_node.portal.exit_alpha_fade else 1.50
                fg_exit_mult = max(s_outro, 2.0 ** (max_exit_pow * _smoothstep(u_out / 0.38)))
                canvas_f, _ = _composite_foreground_exit_layer(
                    canvas_f,
                    prev_node,
                    prev_im,
                    prev_dims,
                    fg_exit_mult,
                    out_w,
                    out_h,
                    project_root,
                    blur_px=float(cfg.post_fx.foreground_exit_blur_px),
                )

        frame_u8 = np.clip(canvas_f, 0.0, 255.0).astype(np.uint8)
        if cfg.post_fx.camera_micro_float > 1e-3:
            frame_u8 = _apply_camera_micro_float(frame_u8, t_sec, cfg.post_fx.camera_micro_float, proxy_fast=proxy_fast)
        return apply_portal_post_fx(
            frame_u8, frame_idx, cfg.post_fx, proxy_fast=proxy_fast, zoom_velocity_oct_s=eff_vel
        )

    parent_node = nodes[k]
    child_node = nodes[k + 1]
    parent_clip = clips_map[parent_node.clip_id]
    child_clip = clips_map[child_node.clip_id]
    parent_path = resolve_project_path(project_root, parent_clip.source_path)
    child_path = resolve_project_path(project_root, child_clip.source_path)

    portal = parent_node.portal or PortalSpec()
    c_fx = child_node.portal.anchor_x if child_node.portal else 0.5
    c_fy = child_node.portal.anchor_y if child_node.portal else 0.42

    parent_im, (p_sw, p_sh) = img_cache.get(
        parent_node.id, parent_path, focus_x=portal.anchor_x, focus_y=portal.anchor_y
    )
    child_im, (c_sw, c_sh) = img_cache.get(
        child_node.id, child_path, focus_x=c_fx, focus_y=c_fy
    )

    ax, ay, p_scale = project_portal_to_cover_frame(
        p_sw, p_sh, out_w, out_h, portal.anchor_x, portal.anchor_y, portal.portal_scale,
        focus_x=portal.anchor_x, focus_y=portal.anchor_y,
    )

    dz_seg = max(1e-6, node_depths[k + 1] - node_depths[k])
    u_seg = max(0.0, min(1.0, (z - node_depths[k]) / dz_seg))
    s_k = max(1.0, 2.0 ** (z - node_depths[k]))
    cx, cy, p_scr_x, p_scr_y = compute_parent_view_and_portal_screen(ax, ay, p_scale, s_k)

    # 1. Rendér parent-lag k (skalerer altid monotont — aldrig frosset!)
    canvas_f = _sample_zoomed_frame(parent_im, cx, cy, s_k, out_w, out_h, resample=res_filter).astype(np.float32)

    # 2. Beregn child-lag k+1 i parent-portalens eksakte skærmkoordinater
    child_screen_frac = min(1.0, s_k * p_scale)
    child_w_px = child_screen_frac * out_w
    child_h_px = child_screen_frac * out_h
    portal_cx_px = p_scr_x * out_w
    portal_cy_px = p_scr_y * out_h

    eff_rot = float(portal.rotation_deg) * (1.0 - _smoothstep((u_seg - 0.55) / 0.40))

    if portal.mask_shape == "full_dissolve":
        if u_seg > 0.42 and child_w_px >= 2.0 and child_h_px >= 2.0:
            alpha_handoff = _smoothstep((u_seg - 0.42) / 0.48)
            child_patch, bbox = _sample_child_into_screen(
                child_im, out_w, out_h, portal_cx_px, portal_cy_px, child_w_px, child_h_px, eff_rot, resample=res_filter
            )
            rx_phys = (child_w_px * 0.5) * math.sqrt(float(portal.aspect_ratio_xy))
            ry_phys = (child_h_px * 0.5) / math.sqrt(float(portal.aspect_ratio_xy))
            rx_m, ry_m = _compute_exit_expanded_radii(
                rx_phys, ry_phys, out_w, out_h, u_seg, max(24.0, float(portal.feather_px)), "ellipse",
                expand_start_u=0.62,
            )
            mask_k1 = _build_portal_mask(
                out_w, out_h, portal_cx_px, portal_cy_px, rx_m, ry_m, portal, project_root,
                rotation_deg_override=eff_rot, shape_override="ellipse",
            )
            canvas_f = _blend_child_into_canvas(
                canvas_f,
                child_patch,
                bbox,
                mask_k1,
                portal,
                child_screen_frac,
                color_bridge_strength=float(cfg.post_fx.color_bridge_strength),
                opacity_mult=alpha_handoff,
            )
    elif child_w_px >= 2.0 and child_h_px >= 2.0:
        if not cfg.allow_nested_grandchild:
            fade_start, fade_span = compute_child_fade_window(k, nodes, dz_seg, seg_dur_sec)
            intro_opacity = _smoothstep((u_seg - fade_start) / max(1e-4, fade_span))
        else:
            intro_opacity = 1.0

        if intro_opacity > 1e-4:
            child_patch, bbox = _sample_child_into_screen(
                child_im, out_w, out_h, portal_cx_px, portal_cy_px, child_w_px, child_h_px, eff_rot, resample=res_filter
            )
            if portal.aperture_mask_path:
                ap_m = _sample_occlusion_mask(
                    portal.aperture_mask_path, project_root, p_sw, p_sh, out_w, out_h,
                    portal.anchor_x, portal.anchor_y, cx, cy, s_k,
                )
                mask_k1 = ap_m if ap_m is not None else np.zeros((out_h, out_w), dtype=np.float32)
            else:
                rx_phys = (child_w_px * 0.5) * math.sqrt(float(portal.aspect_ratio_xy))
                ry_phys = (child_h_px * 0.5) / math.sqrt(float(portal.aspect_ratio_xy))
                if portal.mask_shape == "circle":
                    rx_phys = ry_phys = min(rx_phys, ry_phys)
                mask_k1 = _build_portal_mask(
                    out_w, out_h, portal_cx_px, portal_cy_px, rx_phys, ry_phys, portal, project_root,
                    rotation_deg_override=eff_rot,
                )
            if portal.occlusion_mask_path:
                occ = _sample_occlusion_mask(
                    portal.occlusion_mask_path, project_root, p_sw, p_sh, out_w, out_h,
                    portal.anchor_x, portal.anchor_y, cx, cy, s_k,
                )
                if occ is not None:
                    mask_k1 = mask_k1 * (1.0 - occ)

            canvas_f = _blend_child_into_canvas(
                canvas_f,
                child_patch,
                bbox,
                mask_k1,
                portal,
                child_screen_frac,
                color_bridge_strength=float(cfg.post_fx.color_bridge_strength),
                opacity_mult=intro_opacity,
                tunnel_depth_shadow=float(cfg.post_fx.tunnel_depth_shadow),
            )

    # 2b. Ægte fysisk forgrunds-exit-lag for k-1 oven på lag k
    if k > 0:
        prev_node = nodes[k - 1]
        if (
            prev_node.role not in ("video_bridge", "live_photo")
            and prev_node.portal is not None
            and prev_node.portal.mask_shape != "full_dissolve"
        ):
            prev_clip = clips_map[prev_node.clip_id]
            prev_path = resolve_project_path(project_root, prev_clip.source_path)
            p_fx = prev_node.portal.anchor_x
            p_fy = prev_node.portal.anchor_y
            prev_im, prev_dims = img_cache.get(prev_node.id, prev_path, focus_x=p_fx, focus_y=p_fy)
            canvas_f, _ = _composite_foreground_exit_layer(
                canvas_f,
                prev_node,
                prev_im,
                prev_dims,
                s_k,
                out_w,
                out_h,
                project_root,
                blur_px=float(cfg.post_fx.foreground_exit_blur_px),
            )

    # 3. Valgfrit 3. indlejret lag (k+2)
    if cfg.allow_nested_grandchild and k + 2 < len(nodes) and child_node.portal is not None:
        g_node = nodes[k + 2]
        g_portal = child_node.portal
        if g_portal.mask_shape != "full_dissolve":
            g_ax, g_ay, g_p_scale = project_portal_to_cover_frame(
                c_sw, c_sh, out_w, out_h, g_portal.anchor_x, g_portal.anchor_y, g_portal.portal_scale,
                focus_x=c_fx, focus_y=c_fy,
            )
            g_screen_frac = child_screen_frac * g_p_scale
            g_w_px = g_screen_frac * out_w
            g_h_px = g_screen_frac * out_h
            if g_w_px >= 6.0 and g_h_px >= 6.0:
                g_clip = clips_map[g_node.clip_id]
                g_path = resolve_project_path(project_root, g_clip.source_path)
                g_fx = g_node.portal.anchor_x if g_node.portal else 0.5
                g_fy = g_node.portal.anchor_y if g_node.portal else 0.42
                g_im, _ = img_cache.get(g_node.id, g_path, focus_x=g_fx, focus_y=g_fy)

                dx_local = (g_ax - 0.5) * child_w_px
                dy_local = (g_ay - 0.5) * child_h_px
                if abs(eff_rot) > 0.05:
                    rad = math.radians(eff_rot)
                    cos_r, sin_r = math.cos(rad), math.sin(rad)
                    dx_local, dy_local = dx_local * cos_r - dy_local * sin_r, dx_local * sin_r + dy_local * cos_r
                g_cx_px = portal_cx_px + dx_local
                g_cy_px = portal_cy_px + dy_local
                g_rot = eff_rot + float(g_portal.rotation_deg)

                g_patch, g_bbox = _sample_child_into_screen(
                    g_im, out_w, out_h, g_cx_px, g_cy_px, g_w_px, g_h_px, g_rot, resample=res_filter
                )
                g_rx = (g_w_px * 0.5) * math.sqrt(float(g_portal.aspect_ratio_xy))
                g_ry = (g_h_px * 0.5) / math.sqrt(float(g_portal.aspect_ratio_xy))
                if g_portal.mask_shape == "circle":
                    g_rx = g_ry = min(g_rx, g_ry)
                mask_k2 = _build_portal_mask(
                    out_w, out_h, g_cx_px, g_cy_px, g_rx, g_ry, g_portal, project_root,
                    rotation_deg_override=g_rot,
                )
                canvas_f = _blend_child_into_canvas(
                    canvas_f,
                    g_patch,
                    g_bbox,
                    mask_k2,
                    g_portal,
                    g_screen_frac,
                    color_bridge_strength=float(cfg.post_fx.color_bridge_strength),
                )

    frame_u8 = np.clip(canvas_f, 0.0, 255.0).astype(np.uint8)
    if cfg.post_fx.camera_micro_float > 1e-3:
        frame_u8 = _apply_camera_micro_float(frame_u8, t_sec, cfg.post_fx.camera_micro_float, proxy_fast=proxy_fast)
    return apply_portal_post_fx(
        frame_u8, frame_idx, cfg.post_fx, proxy_fast=proxy_fast, zoom_velocity_oct_s=zoom_velocity_oct_s
    )


def composite_portal_frame(
    t_sec: float,
    frame_idx: int,
    nodes: list[PortalNode],
    node_times: list[float],
    node_depths: list[float],
    cfg: PortalChainConfig,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    img_cache: SlidingWindowImageCache,
    out_w: int,
    out_h: int,
    *,
    proxy_fast: bool = False,
    video_reader: VideoNodeReader | None = None,
    fps: float = 24.0,
    sequential_video: bool = True,
) -> np.ndarray:
    """Rendér én komplet multi-lag eller hybrid portal_chain-frame ved tidspunkt t_sec (uint8 RGB, (H, W, 3))."""
    # Find aktiv node k på tidslinjen [node_times[k], node_times[k+1]]
    seg_k = 0
    for i in range(len(node_times)):
        if t_sec >= node_times[i] - 1e-9:
            seg_k = i
    cur_node = nodes[seg_k]
    t_seg_start = node_times[seg_k]
    t_seg_end = node_times[seg_k + 1] if seg_k + 1 < len(node_times) else float(cfg.duration_sec)
    seg_dur = max(0.05, t_seg_end - t_seg_start)

    # Hybrid-sti for live_photo, video_bridge eller 2.5D-photo uden portal til næste lag
    next_is_video = (seg_k + 1 < len(nodes)) and (nodes[seg_k + 1].role in ("video_bridge", "live_photo"))
    use_hybrid = (
        cur_node.role in ("live_photo", "video_bridge")
        or (cur_node.portal is None and (cur_node.depth_map_path is not None or seg_k < len(nodes) - 1))
        or (cur_node.portal is None and seg_k == len(nodes) - 1 and seg_k > 0 and nodes[seg_k - 1].role in ("video_bridge", "live_photo"))
        or next_is_video
    )
    if use_hybrid:
        local_t = max(0.0, t_sec - t_seg_start)
        frame_u8, z_vel = _render_single_hybrid_node(
            cur_node,
            clips_map[cur_node.clip_id],
            local_t,
            seg_dur,
            t_sec,
            cfg,
            project_root,
            img_cache,
            video_reader,
            out_w,
            out_h,
            fps=fps,
            proxy_fast=proxy_fast,
            sequential_video=sequential_video,
        )
        # Valgfri ultrakort optisk crossfade (4-6 frames) over hybrid-overgang for 0 codec/kompressions-hop
        if seg_k > 0 and cur_node.crossfade_in_sec > 1e-4 and local_t < cur_node.crossfade_in_sec:
            prev_node = nodes[seg_k - 1]
            prev_dur = max(0.05, node_times[seg_k] - node_times[seg_k - 1])
            # Når cur_node er et foto (2.5D-forlængelse), rører cur_node ikke video_reader -> behold sekventiel pipe
            # på prev_node (Live Photo) så VFR-klip ALDRIG falder tilbage til -ss drift under crossfaden!
            prev_seq = bool(sequential_video and cur_node.role == "photo")
            prev_u8, prev_vel = _render_single_hybrid_node(
                prev_node,
                clips_map[prev_node.clip_id],
                prev_dur,
                prev_dur,
                t_sec,
                cfg,
                project_root,
                img_cache,
                video_reader,
                out_w,
                out_h,
                fps=fps,
                proxy_fast=proxy_fast,
                sequential_video=prev_seq,
            )
            # Synkron moving crossfade: med-skalér + 2.5D-warp udgående slutframe eksakt som indgående foto
            # -> 0.0 px relativ drift (0 dobbeltsko) OG 0 stop-go-pause!
            # NB: prev_u8 matcher allerede cur_node ved u=0 (skala=entry_zoom_scale), så vi anvender KUN
            # den relative zoom-delta (1.0 -> exit/entry) for at undgå 1-frame dobbelt-zoom når entry > 1.0!
            if cur_node.crossfade_follow_motion and cur_node.role == "photo":
                cur_fx = cur_node.focus_x if cur_node.focus_x is not None else (cur_node.portal.anchor_x if cur_node.portal else 0.5)
                cur_fy = cur_node.focus_y if cur_node.focus_y is not None else (cur_node.portal.anchor_y if cur_node.portal else 0.5)
                u_cf = max(0.0, min(1.0, local_t / max(1e-4, seg_dur)))
                res_f = _pil_resample(cfg.post_fx.resample_quality, proxy_fast=proxy_fast)
                s0_cur = max(1.0, float(cur_node.entry_zoom_scale))
                s1_cur = max(1.0, float(cur_node.exit_zoom_scale))
                rel_node = (
                    cur_node.model_copy(update={"entry_zoom_scale": 1.0, "exit_zoom_scale": max(1.0, s1_cur / s0_cur)})
                    if s0_cur > 1.0005
                    else cur_node
                )
                prev_u8 = _apply_node_motion_pass(
                    prev_u8, rel_node, u_cf, t_sec, cfg, project_root, out_w, out_h, cur_fx, cur_fy, res_f, proxy_fast=proxy_fast
                )
            w_in = _smoothstep(local_t / float(cur_node.crossfade_in_sec))
            blended = prev_u8.astype(np.float32) * (1.0 - w_in) + frame_u8.astype(np.float32) * w_in
            frame_u8 = np.clip(blended, 0.0, 255.0).astype(np.uint8)
            z_vel = prev_vel * (1.0 - w_in) + z_vel * w_in
        return apply_portal_post_fx(
            frame_u8, frame_idx, cfg.post_fx, proxy_fast=proxy_fast, zoom_velocity_oct_s=z_vel
        )

    z = eval_depth_at_time(t_sec, node_times, node_depths, cfg.depth_curve)
    z_vel = eval_depth_velocity_at_time(t_sec, node_times, node_depths, cfg.depth_curve)
    outro_progress = 0.0
    outro_dur = max(1e-3, float(cfg.duration_sec) - node_times[-1])
    outro_in_vel: float | None = None
    if t_sec > node_times[-1]:
        outro_progress = max(0.0, min(1.0, (t_sec - node_times[-1]) / outro_dur))
        outro_in_vel = eval_depth_velocity_at_time(node_times[-1] - 1e-3, node_times, node_depths, cfg.depth_curve)

    return composite_portal_frame_at_depth(
        z,
        frame_idx,
        nodes,
        node_depths,
        cfg,
        clips_map,
        project_root,
        img_cache,
        out_w,
        out_h,
        proxy_fast=proxy_fast,
        outro_progress=outro_progress,
        seg_dur_sec=max(0.5, seg_dur),
        zoom_velocity_oct_s=z_vel,
        outro_incoming_vel=outro_in_vel,
        outro_dur_sec=outro_dur,
        t_sec=t_sec,
    )


def render_portal_chain_video(
    timeline: Timeline,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: float,
    render_profile: str = "master",
    post_look_filter: str = "",
    video_encode_args: list[str] | None = None,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Rendér hele portal_chain som én kontinuerlig MP4 via RGB24 -> FFmpeg pipe."""
    cfg = timeline.portal_chain
    if cfg is None or not cfg.enabled:
        raise ValueError("Timeline har ingen aktiv portal_chain.")

    proxy_fast = render_profile == "proxy"
    skip_bridges = proxy_fast and bool(cfg.skip_macro_bridges_in_proxy)
    nodes = resolve_active_nodes(cfg, skip_macro_bridges=skip_bridges)
    ref_depths = compute_node_depths(nodes)
    times = compute_node_times(nodes, ref_depths, float(cfg.duration_sec), cfg.depth_curve)
    eff_depths = compute_effective_node_depths(nodes, clips_map, width, height)

    n_frames = max(1, int(round(float(cfg.duration_sec) * float(fps))))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    enc_args = video_encode_args or ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    bt709_vf = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    vf_chain = f"{post_look_filter},{bt709_vf}" if post_look_filter else bt709_vf
    enc_cmd = [
        get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "pipe:0",
        "-an", "-frames:v", str(n_frames),
        "-vf", vf_chain,
        *enc_args,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
        str(out_mp4),
    ]

    max_edge = min(cfg.memory.max_source_long_edge_px, 1920) if proxy_fast else cfg.memory.max_source_long_edge_px
    img_cache = SlidingWindowImageCache(
        max_resident=cfg.memory.max_resident_layers,
        max_long_edge=max_edge,
        target_aspect=(width, height),
    )
    video_reader = VideoNodeReader()

    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert enc.stdin is not None
    try:
        for i in range(n_frames):
            t_sec = i / max(1.0, float(fps))
            frame = composite_portal_frame(
                t_sec,
                i,
                nodes,
                times,
                eff_depths,
                cfg,
                clips_map,
                project_root,
                img_cache,
                width,
                height,
                proxy_fast=proxy_fast,
                video_reader=video_reader,
                fps=fps,
                sequential_video=True,
            )
            enc.stdin.write(frame.tobytes())
            if progress_cb and (i % max(1, int(round(fps))) == 0 or i == n_frames - 1):
                progress_cb("portal_chain", i + 1, n_frames, f"Portal-frame {i + 1}/{n_frames}")
    finally:
        try:
            enc.stdin.close()
        except Exception:
            pass
        video_reader.close()
        cache_stats = img_cache.stats()
        img_cache.close_all()

    enc_err = enc.stderr.read().decode("utf-8", "ignore") if enc.stderr else ""
    rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"portal_chain FFmpeg-encoding fejlede (rc={rc}): {enc_err[-300:]}")

    return {
        "out_mp4": str(out_mp4),
        "frames": n_frames,
        "duration_sec": round(n_frames / max(1.0, float(fps)), 3),
        "active_nodes": [n.id for n in nodes],
        "node_times_sec": [round(t, 3) for t in times],
        "skipped_macro_bridges": skip_bridges,
        "cache_stats": cache_stats,
    }


def render_portal_preflight_sheet(
    timeline: Timeline,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    out_png: Path,
    *,
    skip_macro_bridges: bool = False,
    tile_w: int = 480,
) -> Path:
    """Generér preflight-sigtekornsark med alle fotos, portal-ellipse, anker og opskaleringsfaktor."""
    cfg = timeline.portal_chain
    if cfg is None or not cfg.enabled:
        raise ValueError("Timeline har ingen aktiv portal_chain.")
    nodes = resolve_active_nodes(cfg, skip_macro_bridges=skip_macro_bridges)
    tile_h = max(120, int(round(tile_w * (timeline.height / max(1.0, float(timeline.width))))))
    cols = min(4, max(1, len(nodes)))
    rows = int(math.ceil(len(nodes) / float(cols)))
    pad = 16
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * (tile_h + 28) + (rows + 1) * pad), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)

    cache = SlidingWindowImageCache(max_resident=2, max_long_edge=max(tile_w, tile_h) * 2, target_aspect=(tile_w, tile_h))
    video_reader = VideoNodeReader()
    try:
        for idx, node in enumerate(nodes):
            clip = clips_map[node.clip_id]
            fx = node.focus_x if node.focus_x is not None else (node.portal.anchor_x if node.portal else 0.5)
            fy = node.focus_y if node.focus_y is not None else (node.portal.anchor_y if node.portal else 0.42)
            src_p = resolve_project_path(project_root, clip.source_path)
            if node.role in ("live_photo", "video_bridge") or clip.media_type == "video":
                raw_f = video_reader.get_frame(
                    src_p, clip.display_width, clip.display_height, tile_w, tile_h, 0.0,
                    video_in_sec=float(node.video_in_sec), video_out_sec=node.video_out_sec,
                    focus_x=fx, focus_y=fy, sequential=False,
                )
                tile = Image.fromarray(raw_f, mode="RGB")
                sw, sh = clip.display_width, clip.display_height
            else:
                im, (sw, sh) = cache.get(node.id, src_p, focus_x=fx, focus_y=fy)
                tile = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            td = ImageDraw.Draw(tile)
            label = f"{idx + 1}. {node.id} ({node.role})"
            if node.portal is not None and idx < len(nodes) - 1:
                ax, ay, p_sc = project_portal_to_cover_frame(
                    sw, sh, tile_w, tile_h, node.portal.anchor_x, node.portal.anchor_y, node.portal.portal_scale,
                    focus_x=fx, focus_y=fy,
                )
                cx_px, cy_px = ax * tile_w, ay * tile_h
                rx = (p_sc * tile_w * 0.5) * math.sqrt(float(node.portal.aspect_ratio_xy))
                ry = (p_sc * tile_h * 0.5) / math.sqrt(float(node.portal.aspect_ratio_xy))
                if node.portal.mask_shape == "circle":
                    rx = ry = min(rx, ry)
                upscale = 1.0 / max(0.02, p_sc)
                col = (255, 70, 70) if upscale > 5.0 else (80, 235, 130)
                if node.portal.mask_shape == "rect":
                    td.rectangle((cx_px - rx, cy_px - ry, cx_px + rx, cy_px + ry), outline=col, width=3)
                else:
                    td.ellipse((cx_px - rx, cy_px - ry, cx_px + rx, cy_px + ry), outline=col, width=3)
                td.line((cx_px - 10, cy_px, cx_px + 10, cy_px), fill=col, width=2)
                td.line((cx_px, cy_px - 10, cx_px, cy_px + 10), fill=col, width=2)
                label += f" | {node.portal.kind} {upscale:.1f}x"

            r, c = divmod(idx, cols)
            ox = pad + c * (tile_w + pad)
            oy = pad + r * (tile_h + 28 + pad)
            sheet.paste(tile, (ox, oy))
            draw.text((ox + 4, oy + tile_h + 6), label, fill=(235, 235, 235))
    finally:
        video_reader.close()
        cache.close_all()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def render_portal_transition_strip(
    timeline: Timeline,
    clips_map: dict[str, ClipEntry],
    project_root: Path,
    out_png: Path,
    *,
    skip_macro_bridges: bool = False,
    fractions: tuple[float, ...] = (0.25, 0.50, 0.75),
    tile_w: int = 420,
) -> Path:
    """Generér preflight kontaktark med 25% / 50% / 75% skala for hvert portal-skift."""
    cfg = timeline.portal_chain
    if cfg is None or not cfg.enabled:
        raise ValueError("Timeline har ingen aktiv portal_chain.")
    nodes = resolve_active_nodes(cfg, skip_macro_bridges=skip_macro_bridges)
    ref_depths = compute_node_depths(nodes)
    times = compute_node_times(nodes, ref_depths, float(cfg.duration_sec), cfg.depth_curve)

    tile_h = max(120, int(round(tile_w * (timeline.height / max(1.0, float(timeline.width))))))
    eff_depths = compute_effective_node_depths(nodes, clips_map, tile_w, tile_h)
    n_trans = len(nodes) - 1
    n_cols = len(fractions)
    pad = 14
    sheet = Image.new(
        "RGB",
        (n_cols * tile_w + (n_cols + 1) * pad, n_trans * (tile_h + 26) + (n_trans + 1) * pad),
        (16, 16, 18),
    )
    draw = ImageDraw.Draw(sheet)

    cache = SlidingWindowImageCache(
        max_resident=cfg.memory.max_resident_layers,
        max_long_edge=min(cfg.memory.max_source_long_edge_px, 1920),
        target_aspect=(tile_w, tile_h),
    )
    video_reader = VideoNodeReader()
    try:
        for k in range(n_trans):
            t0, t1 = times[k], times[k + 1]
            for c_idx, frac in enumerate(fractions):
                t_sample = t0 + (t1 - t0) * frac
                frame = composite_portal_frame(
                    t_sample,
                    k * 100 + c_idx,
                    nodes,
                    times,
                    eff_depths,
                    cfg,
                    clips_map,
                    project_root,
                    cache,
                    tile_w,
                    tile_h,
                    proxy_fast=False,
                    video_reader=video_reader,
                    fps=float(timeline.fps),
                    sequential_video=False,
                )
                ox = pad + c_idx * (tile_w + pad)
                oy = pad + k * (tile_h + 26 + pad)
                sheet.paste(Image.fromarray(frame, mode="RGB"), (ox, oy))
                draw.text(
                    (ox + 4, oy + tile_h + 5),
                    f"{nodes[k].id} -> {nodes[k + 1].id} ({int(round(frac * 100))}% @ {t_sample:.1f}s)",
                    fill=(235, 235, 235),
                )
    finally:
        video_reader.close()
        cache.close_all()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def _compute_transition_seam_metrics(
    mp4_path: Path,
    t_center: float,
    fps: float,
    total_dur_sec: float,
    out_w: int,
    out_h: int,
    *,
    window_half_sec: float = 0.50,
) -> dict[str, Any]:
    """Beregn eksakte native-fps 24fps søm-målinger (max |dluma|, net_dl, step-MAE & bounce-ratio) omkring t_center."""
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
        return {
            "fps": round(fps_v, 3),
            "frames_decoded": n_fr,
            "max_abs_dluma": 0.0,
            "abs_max_dluma": 0.0,
            "net_dl": 0.0,
            "max_step_mae": 0.0,
            "step_baseline_mae": 0.0,
            "step_bounce_ratio": 0.0,
            "luma_gate": "WARN",
            "step_bounce_gate": "WARN",
            "stutter_flag": False,
            "frames": [],
        }

    frames = np.frombuffer(raw_bytes[: n_fr * frame_bytes], dtype=np.uint8).reshape((n_fr, h_s, w_s, 3)).astype(np.float32)
    luma = frames.mean(axis=(1, 2, 3))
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

    # Baseline fra de øvrige frames i vinduet (udelader enkelt-peak så 1-frame bounce ikke skjuler sig selv)
    other_steps = [float(step_mae[i]) for i in range(1, n_fr) if i != max_st_idx]
    baseline = float(np.median(other_steps)) if other_steps else float(step_mae[1])
    bounce_ratio = max_step / max(1.0, baseline)

    stutter_flag = any(
        (float(step_mae[i]) < 1.5 and (
            (i > 1 and float(step_mae[i - 1]) > 15.0) or (i + 1 < n_fr and float(step_mae[i + 1]) > 15.0)
        ))
        for i in range(lo, hi + 1)
    )

    if abs_max_dl > 3.0 or abs(net_dl) > 4.0:
        luma_gate = "FAIL"
    elif abs_max_dl > 2.0:
        luma_gate = "WARN"
    else:
        luma_gate = "PASS"

    step_bounce_gate = "FAIL" if (bounce_ratio >= 2.5 and max_step >= 10.0) or stutter_flag else "PASS"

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
        "luma_gate": luma_gate,
        "step_bounce_gate": step_bounce_gate,
        "frames": per_frame,
    }


def extract_gate3_transition_strips(
    mp4_path: Path,
    timeline: Timeline,
    out_dir: Path,
    *,
    sample_fps: float = 3.0,
    window_sec: float = 1.5,
    tile_w: int = 216,
    skip_macro_bridges: bool = False,
) -> dict[str, Any]:
    """Udtræk tætte 3-4 fps overgangs-strips samt native-fps seam_metrics.json direkte fra MP4 (Gate 3).

    Fanger ping-pong/snap-backs, eksponeringshop (max |dluma| / net_dl), zoom-bounces (step-MAE) og spøgeri før film-critic.
    """
    cfg = timeline.portal_chain
    if cfg is None or not cfg.enabled:
        raise ValueError("Timeline har ingen aktiv portal_chain.")
    if not mp4_path.exists():
        raise FileNotFoundError(f"MP4 ikke fundet til Gate 3-udtræk: {mp4_path}")

    nodes = resolve_active_nodes(cfg, skip_macro_bridges=skip_macro_bridges)
    ref_depths = compute_node_depths(nodes)
    times = compute_node_times(nodes, ref_depths, float(cfg.duration_sec), cfg.depth_curve)

    tile_h = max(120, int(round(tile_w * (timeline.height / max(1.0, float(timeline.width))))))
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cols = max(3, int(round(window_sec * 2.0 * sample_fps)) + 1)
    strips: list[dict[str, Any]] = []
    strip_images: list[tuple[str, Image.Image]] = []
    seam_transitions: list[dict[str, Any]] = []

    for k in range(len(nodes) - 1):
        t_center = times[k + 1]
        t_start = max(0.0, t_center - window_sec)
        t_end = min(float(cfg.duration_sec), t_center + window_sec)
        dur = max(0.25, t_end - t_start)
        strip_png = out_dir / f"gate3_t{k + 1:02d}_{nodes[k].id}_to_{nodes[k + 1].id}.png"

        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t_start:.3f}", "-t", f"{dur:.3f}", "-i", str(mp4_path),
            "-vf", f"fps={sample_fps:.3f},scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color=0x101012,tile={n_cols}x1:padding=4:color=0x101012",
            "-frames:v", "1", str(strip_png),
        ]
        subprocess.run(cmd, check=True)

        metrics = _compute_transition_seam_metrics(
            mp4_path,
            t_center,
            float(timeline.fps),
            float(cfg.duration_sec),
            int(timeline.width),
            int(timeline.height),
            window_half_sec=min(0.50, float(window_sec)),
        )
        tr_label = f"{nodes[k].id} -> {nodes[k + 1].id}"
        seam_transitions.append({
            "index": k + 1,
            "transition": tr_label,
            "from_role": nodes[k].role,
            "to_role": nodes[k + 1].role,
            "boundary_sec": round(t_center, 3),
            **metrics,
        })

        strips.append({
            "transition": tr_label,
            "boundary_sec": round(t_center, 3),
            "window_sec": [round(t_start, 3), round(t_end, 3)],
            "sample_fps": sample_fps,
            "strip_png": str(strip_png),
            "max_abs_dluma": metrics["max_abs_dluma"],
            "net_dl": metrics["net_dl"],
            "max_step_mae": metrics["max_step_mae"],
            "step_bounce_ratio": metrics["step_bounce_ratio"],
            "luma_gate": metrics["luma_gate"],
            "step_bounce_gate": metrics["step_bounce_gate"],
        })
        with Image.open(strip_png) as im:
            strip_images.append((
                f"T{k + 1:02d} {tr_label} (@ {t_center:.2f}s | dL={metrics['max_abs_dluma']:+.1f}, net={metrics['net_dl']:+.1f}, step={metrics['max_step_mae']:.1f})",
                im.convert("RGB"),
            ))

    # Saml én kombineret oversigts-PNG med alle overgangs-strips
    combined_png = out_dir / "gate3_all_transitions_dense.png"
    if strip_images:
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

    seam_summary = {
        "transition_count": len(seam_transitions),
        "luma_fail_count": sum(1 for t in seam_transitions if t["luma_gate"] == "FAIL"),
        "luma_warn_count": sum(1 for t in seam_transitions if t["luma_gate"] == "WARN"),
        "step_bounce_fail_count": sum(1 for t in seam_transitions if t["step_bounce_gate"] == "FAIL"),
        "max_abs_dluma_overall": round(max((t["abs_max_dluma"] for t in seam_transitions), default=0.0), 2),
        "max_step_mae_overall": round(max((t["max_step_mae"] for t in seam_transitions), default=0.0), 2),
    }
    seam_metrics_path = out_dir / "seam_metrics.json"
    seam_metrics_payload = {
        "mp4_path": str(mp4_path),
        "fps": float(timeline.fps),
        "thresholds": {
            "luma_fail_single_frame": 3.0,
            "luma_warn_single_frame": 2.0,
            "luma_fail_net_window": 4.0,
            "step_bounce_fail_ratio": 2.5,
            "step_bounce_fail_min_mae": 10.0,
        },
        "summary": seam_summary,
        "transitions": seam_transitions,
    }
    seam_metrics_path.write_text(json.dumps(seam_metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "mp4_path": str(mp4_path),
        "sample_fps": sample_fps,
        "window_sec": window_sec,
        "transition_count": len(strips),
        "combined_png": str(combined_png),
        "seam_metrics_json": str(seam_metrics_path),
        "seam_metrics_summary": seam_summary,
        "strips": strips,
    }


def extract_sequential_node_end_frame(
    node: PortalNode,
    clip: ClipEntry,
    seg_dur_sec: float,
    project_root: Path,
    out_w: int,
    out_h: int,
    *,
    fps: float = 24.0,
    out_path: Path | None = None,
) -> np.ndarray:
    """Udtræk den eksakte sekventielle VFR-slutframe fra VideoNodeReader til 2.5D-forlængelse (0.00 MAE, nul -ss drift).

    Kører præcis samme sekventielle FFmpeg-pipe (inkl. Display P3/HDR -> BT.709 og slow-mo setpts) som under
    render_portal_chain_video frem til overgangsframen idx = round(seg_dur_sec * fps), så en efterfølgende
    photo-node matcher 1:1 uden manuel video_speed-kalibrering.
    """
    src_path = resolve_project_path(project_root, clip.source_path)
    fx = node.focus_x if node.focus_x is not None else (node.portal.anchor_x if node.portal else 0.5)
    fy = node.focus_y if node.focus_y is not None else (node.portal.anchor_y if node.portal else 0.5)
    n_frames = max(1, int(round(max(0.05, float(seg_dur_sec)) * float(fps))))

    reader = VideoNodeReader()
    try:
        frame: np.ndarray | None = None
        for idx in range(n_frames + 1):
            frame = reader.get_frame(
                src_path,
                clip.display_width,
                clip.display_height,
                out_w,
                out_h,
                local_t_sec=idx / float(fps),
                video_in_sec=float(node.video_in_sec),
                video_out_sec=node.video_out_sec,
                video_speed=float(node.video_speed),
                out_fps=float(fps),
                focus_x=fx,
                focus_y=fy,
                sequential=True,
                seg_dur_sec=float(seg_dur_sec),
                tail_speed_mult=float(node.video_tail_speed_mult),
                tail_start_frac=float(node.video_tail_start_frac),
                src_fps=float(clip.fps),
            )
        assert frame is not None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame, mode="RGB").save(out_path)
        return frame
    finally:
        reader.close()
