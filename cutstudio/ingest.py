"""Generaliseret ingest-pipeline: ffprobe + 720p SDR CFR proxies + EXIF-stills + lydtoppe + shot-detect + valgfri Whisper/Gemini."""

from __future__ import annotations

import collections
import datetime as dt
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from cutstudio.media_bin import (
    find_monospace_font,
    get_ffmpeg_bin,
    h264_encode_args,
    has_filter,
    load_dotenv_if_present,
    probe_media,
)
from cutstudio.schema import (
    AudioPeak,
    ClipEntry,
    ClipsIndex,
    GeminiAnalysis,
    TranscriptSegment,
)

VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
GEMINI_FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]


def parse_fraction(val: str | None) -> float:
    if not val or val == "0/0":
        return 0.0
    if "/" in val:
        num, den = val.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(val)


def sanitize_clip_id(rel_path: Path, include_ext: bool = False) -> str:
    stem = str(rel_path.with_suffix("")).replace(os.sep, "__")
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
    if include_ext and rel_path.suffix:
        ext_clean = re.sub(r"[^a-zA-Z0-9]+", "", rel_path.suffix.lower())
        return f"{cleaned}_{ext_clean}".lower()
    return cleaned.lower()


def extract_rotation(vstream: dict) -> int:
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"]))) % 360
        except ValueError:
            pass
    for sd in vstream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except ValueError:
                pass
    return 0


def build_hdr_to_sdr_filter(scale_expr: str = "") -> str:
    prefix = f"{scale_expr}," if scale_expr else ""
    if has_filter("zscale") and has_filter("tonemap"):
        return (
            f"{prefix}"
            "zscale=t=linear:npl=130,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=tonemap=mobius:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    if has_filter("tonemap"):
        return (
            f"{prefix}format=gbrpf32le,tonemap=mobius:desat=0,"
            "colorspace=all=bt709:iall=bt2020:fast=1,format=yuv420p"
        )
    return f"{prefix}format=yuv420p"


def choose_proxy_fps(avg_fps: float) -> float:
    """Vælg kanonisk proxy-FPS uden at snappe 23.976/24 fps kilder op til 25 fps."""
    if avg_fps >= 48.0:
        return 60.0
    if avg_fps >= 27.5:
        return 30.0
    if avg_fps <= 24.5:
        return 24.0
    return 25.0


def build_proxy(
    src: Path,
    dst: Path,
    is_hdr: bool,
    target_fps: float,
    force: bool = False,
    burn_tc_label: str | None = None,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        return dst

    scale_expr = "scale='if(gte(iw,ih),-2,min(720,iw))':'if(gte(iw,ih),min(720,ih),-2)'"
    fps_str = f"{target_fps:.3f}".rstrip("0").rstrip(".")
    vf_chain = build_hdr_to_sdr_filter(scale_expr) if is_hdr else f"{scale_expr},format=yuv420p"

    if burn_tc_label and has_filter("drawtext"):
        font_path = find_monospace_font()
        font_opt = f":fontfile='{font_path}'" if font_path else ""
        safe_label = burn_tc_label.replace(":", r"\:").replace("'", "")
        tc_rate = max(1, round(target_fps))
        draw_expr = (
            f"drawtext=timecode='00\\:00\\:00\\:00':rate={tc_rate}"
            f"{font_opt}:fontsize=22:fontcolor=white"
            ":box=1:boxcolor=black@0.7:boxborderw=8:x=16:y=h-th-16,"
            f"drawtext=text='{safe_label}'{font_opt}:fontsize=18:fontcolor=white"
            ":box=1:boxcolor=black@0.7:boxborderw=6:x=16:y=16"
        )
        vf_chain = f"{vf_chain},{draw_expr}"

    def run_encode(vf: str) -> subprocess.CompletedProcess:
        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
            "-vf", vf, "-r", fps_str, "-fps_mode", "cfr",
            *h264_encode_args(bitrate="4M", crf=21, preset="veryfast"),
            "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(dst),
        ]
        return subprocess.run(cmd, capture_output=True, text=True)

    res = run_encode(vf_chain)
    if res.returncode != 0 and is_hdr:
        res = run_encode(f"{scale_expr},format=yuv420p")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg proxy-fejl for {src.name}: {res.stderr.strip()}")
    return dst


def build_image_assets(src: Path, clean_dst: Path, proxy_dst: Path, force: bool = False) -> tuple[int, int]:
    clean_dst.parent.mkdir(parents=True, exist_ok=True)
    proxy_dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        w, h = im.size
        if force or not clean_dst.exists():
            im.save(clean_dst, format="JPEG", quality=95, subsampling=0)
        if force or not proxy_dst.exists():
            px = im.copy()
            px.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            px.save(proxy_dst, format="JPEG", quality=88)
        return w, h


def detect_audio_peaks(src: Path, top_k: int = 5) -> list[AudioPeak]:
    res = subprocess.run(
        [get_ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True,
    )
    if res.returncode != 0 or not res.stdout:
        return []
    samples = np.frombuffer(res.stdout, dtype=np.float32)
    win = 8000
    if len(samples) < win:
        return []
    n_wins = len(samples) // win
    trimmed = samples[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    median_db = float(np.median(db))
    candidates = [(i * 0.5 + 0.25, float(val)) for i, val in enumerate(db) if val > max(-40.0, median_db + 3.0)]
    candidates.sort(key=lambda x: x[1], reverse=True)
    selected: list[AudioPeak] = []
    for t, level in candidates:
        if all(abs(t - p.time_sec) >= 1.0 for p in selected):
            selected.append(AudioPeak(time_sec=round(t, 2), level_db=round(level, 1)))
        if len(selected) >= top_k:
            break
    selected.sort(key=lambda p: p.time_sec)
    return selected


def detect_shot_cuts(src: Path, threshold: float = 0.32, max_shots: int = 12) -> list[float]:
    """Detektér skud-skift via FFmpeg scene-filter uden ekstra Python-pakker."""
    cmd = [
        get_ffmpeg_bin(), "-hide_banner", "-i", str(src),
        "-vf", f"select='gt(scene,{threshold:.2f})',showinfo", "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    times: list[float] = []
    for m in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", res.stderr or ""):
        t = round(float(m.group(1)), 2)
        if not times or t - times[-1] >= 0.4:
            times.append(t)
        if len(times) >= max_shots:
            break
    return times


def transcribe_local_whisper(src: Path, model_repo: str) -> list[TranscriptSegment]:
    try:
        import mlx_whisper  # type: ignore[import-not-found]
    except ImportError:
        return []

    result = mlx_whisper.transcribe(str(src), path_or_hf_repo=model_repo)
    segments: list[TranscriptSegment] = []
    for seg in result.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if text:
            segments.append(
                TranscriptSegment(
                    start_sec=round(float(seg.get("start", 0.0)), 2),
                    end_sec=round(float(seg.get("end", 0.0)), 2),
                    text=text,
                )
            )
    return segments


def analyze_with_gemini(proxy_path: Path, model_name: str, media_type: str = "video") -> GeminiAnalysis:
    load_dotenv_if_present()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return GeminiAnalysis(source="unindexed")
    try:
        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]
    except ImportError:
        return GeminiAnalysis(source="unindexed", editorial_notes="google-genai ikke installeret (brug optional 'ai'-gruppe).")

    models_to_try = [m for m in [model_name, *GEMINI_FALLBACK_MODELS] if m]
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120_000))
    prompt = (
        "Du er klipper-assistent for CutStudio. Analysér video eller foto objektivt på dansk til struktureret JSON: "
        "location, people, summary, scene_guess, tags, framing, usable_ambient_sound, reactions (før/efter handling), "
        "motion_anchors, best_moments og editorial_notes. Brug KUN faktiske tidskoder."
    )

    uploaded = None
    if media_type == "image" or proxy_path.suffix.lower() in IMAGE_EXTS:
        mime = "image/png" if proxy_path.suffix.lower() == ".png" else "image/jpeg"
        content_part: object = types.Part.from_bytes(data=proxy_path.read_bytes(), mime_type=mime)
    else:
        uploaded = client.files.upload(file=str(proxy_path))
        while uploaded.state and uploaded.state.name == "PROCESSING":
            time.sleep(1.5)
            uploaded = client.files.get(name=uploaded.name)
        if uploaded.state and uploaded.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini upload state: {uploaded.state.name}")
        content_part = uploaded

    last_err = ""
    try:
        for candidate in models_to_try:
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=[content_part, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=GeminiAnalysis,
                        temperature=0.2,
                    ),
                )
                parsed = GeminiAnalysis.model_validate_json(response.text)
                parsed.source = "gemini"
                return parsed
            except Exception as exc:
                last_err = f"{candidate}: {type(exc).__name__}: {exc}"
                time.sleep(1.0)
        return GeminiAnalysis(source="unindexed", editorial_notes=f"Gemini utilgængelig: {last_err[:180]}")
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


def ingest_directory(
    input_dir: Path,
    proxy_dir: Path,
    output_index: Path,
    processed_dir: Path | None = None,
    only_subdir: str | None = None,
    merge: bool = False,
    skip_whisper: bool = False,
    skip_gemini: bool = False,
    detect_shots: bool = True,
    force_proxy: bool = False,
    whisper_model: str = "mlx-community/whisper-large-v3-turbo",
    gemini_model: str = "gemini-2.5-flash",
    update_story_memory: bool = False,
) -> ClipsIndex:
    load_dotenv_if_present()
    input_dir = input_dir.resolve()
    proxy_dir = proxy_dir.resolve()
    output_index = output_index.resolve()
    proc_dir = (processed_dir or output_index.parent.parent / "processed").resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input-mappe findes ikke: {input_dir}")

    scan_root = (input_dir / only_subdir).resolve() if only_subdir else input_dir
    media_files = sorted(
        p for p in scan_root.rglob("*")
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS)
    )
    stem_counts = collections.Counter(str(p.relative_to(input_dir).with_suffix("")).lower() for p in media_files)

    existing_map: dict[str, ClipEntry] = {}
    existing_clips: list[ClipEntry] = []
    if output_index.exists():
        try:
            old = ClipsIndex.model_validate_json(output_index.read_text(encoding="utf-8"))
            existing_clips = old.clips
            existing_map = old.by_id()
        except Exception:
            pass

    entries: list[ClipEntry] = []
    for path in media_files:
        rel = path.relative_to(input_dir)
        ext = path.suffix.lower()
        rel_stem = str(rel.with_suffix("")).lower()
        include_ext = (ext in IMAGE_EXTS) or (stem_counts[rel_stem] > 1)
        clip_id = sanitize_clip_id(rel, include_ext=include_ext)

        if ext in IMAGE_EXTS:
            clean_master = proc_dir / "stills" / f"{clip_id}.jpg"
            proxy_path = proxy_dir / f"{clip_id}.jpg"
            disp_w, disp_h = build_image_assets(path, clean_master, proxy_path, force=force_proxy)
            prev = existing_map.get(clip_id)
            effective_clean = (
                prev.clean_path if prev and prev.clean_path and Path(prev.clean_path).exists() else str(clean_master)
            )
            orientation = "vertical" if disp_h > disp_w else ("horizontal" if disp_w > disp_h else "square")
            analysis = GeminiAnalysis(source="unindexed")
            if not skip_gemini:
                analysis = analyze_with_gemini(proxy_path, model_name=gemini_model, media_type="image")
            elif prev and prev.analysis.source == "gemini":
                analysis = prev.analysis

            entries.append(
                ClipEntry(
                    clip_id=clip_id, media_type="image", source_path=str(path), proxy_path=str(proxy_path),
                    clean_path=effective_clean, duration_sec=30.0, width=disp_w, height=disp_h,
                    display_width=disp_w, display_height=disp_h, rotation=0, orientation=orientation,
                    fps=25.0, avg_fps=25.0, is_vfr=False, is_hdr=False, codec_name="jpeg",
                    has_audio=False, analysis=analysis,
                )
            )
            continue

        probe = probe_media(path)
        streams = probe.get("streams") or []
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if vstream is None:
            continue

        width, height = int(vstream["width"]), int(vstream["height"])
        rotation = extract_rotation(vstream)
        disp_w, disp_h = (height, width) if rotation in (90, 270) else (width, height)
        orientation = "vertical" if disp_h > disp_w else ("horizontal" if disp_w > disp_h else "square")
        r_fps = parse_fraction(vstream.get("r_frame_rate")) or 25.0
        avg_fps = parse_fraction(vstream.get("avg_frame_rate")) or r_fps
        is_vfr = abs(r_fps - avg_fps) / max(r_fps, 1.0) > 0.03
        duration_sec = float(probe.get("format", {}).get("duration") or vstream.get("duration") or 0.0)
        color_transfer = vstream.get("color_transfer")
        color_primaries = vstream.get("color_primaries")
        is_hdr = (color_transfer in {"arib-std-b67", "smpte2084"}) or (color_primaries == "bt2020")
        proxy_fps = choose_proxy_fps(avg_fps)

        proxy_path = proxy_dir / f"{clip_id}.mp4"
        build_proxy(path, proxy_path, is_hdr=is_hdr, target_fps=proxy_fps, force=force_proxy)

        has_audio = astream is not None
        peaks = detect_audio_peaks(proxy_path) if has_audio else []
        transcript = transcribe_local_whisper(proxy_path, model_repo=whisper_model) if (has_audio and not skip_whisper) else (
            existing_map[clip_id].transcript if clip_id in existing_map else []
        )

        analysis = GeminiAnalysis(source="unindexed")
        if not skip_gemini:
            analysis = analyze_with_gemini(proxy_path, model_name=gemini_model, media_type="video")
        elif clip_id in existing_map and existing_map[clip_id].analysis.source == "gemini":
            analysis = existing_map[clip_id].analysis

        if detect_shots and duration_sec > 2.5 and not analysis.best_moments:
            cuts = detect_shot_cuts(proxy_path)
            if cuts:
                analysis.best_moments = [f"shot_cut@{t:.2f}s" for t in cuts]
        if not analysis.best_moments and duration_sec >= 0.5:
            try:
                from cutstudio.best_moments import format_best_moments_labels, score_best_moments

                bm = score_best_moments(
                    proxy_path,
                    audio_peaks_sec=[p.time_sec for p in peaks],
                    max_moments=4,
                    enable_vision=True,
                )
                labels = format_best_moments_labels(bm)
                if labels:
                    analysis.best_moments = labels
            except Exception as exc:
                import logging

                logging.getLogger(__name__).warning("best_moments scoring skipped for %s: %s", clip_id, exc)

        entries.append(
            ClipEntry(
                clip_id=clip_id, media_type="video", source_path=str(path), proxy_path=str(proxy_path),
                duration_sec=round(duration_sec, 3), width=width, height=height,
                display_width=disp_w, display_height=disp_h, rotation=rotation, orientation=orientation,
                fps=round(r_fps, 3), avg_fps=round(avg_fps, 3), is_vfr=is_vfr, is_hdr=is_hdr,
                color_transfer=color_transfer, color_primaries=color_primaries,
                codec_name=vstream.get("codec_name"), has_audio=has_audio,
                audio_sample_rate=int(astream["sample_rate"]) if astream and astream.get("sample_rate") else None,
                audio_channels=int(astream["channels"]) if astream and astream.get("channels") else None,
                transcript=transcript, audio_peaks=peaks, analysis=analysis,
            )
        )

    final_clips = entries
    if merge and existing_clips:
        new_ids = {c.clip_id for c in entries}
        kept = [c for c in existing_clips if c.clip_id not in new_ids]
        final_clips = sorted([*kept, *entries], key=lambda c: c.clip_id)

    idx = ClipsIndex(generated_at=dt.datetime.now(dt.timezone.utc).isoformat(), clips=final_clips)
    output_index.parent.mkdir(parents=True, exist_ok=True)
    output_index.write_text(idx.model_dump_json(indent=2), encoding="utf-8")
    if update_story_memory:
        try:
            from cutstudio.story_memory import index_project_story_memory

            index_project_story_memory(output_index.parent.parent, idx, run_whisper=False, run_vision=True)
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning("story_memory indexing skipped: %s", exc)
    return idx
