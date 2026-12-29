"""CutStudio v2.1 Visuel kritiker: lokal (Ollama vision) eller transparent heuristisk fallback.

Tier A: lokal Ollama vision-model (127.0.0.1, 0 DKK). Tier C: deterministiske frame-målinger
(`source: "heuristic_fallback"`, `confidence: 0.35`). Kritikeren retter aldrig selv noget; den
rapporterer og eskalerer til menneskeligt review (ingen retry-loops).
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cutstudio.media_bin import get_ffmpeg_bin, get_ffprobe_bin
from cutstudio.project_store import ProjectStore, safe_subpath, slugify
from cutstudio.renderer import render_timeline
from cutstudio.studio_fabric import heavy_compute_guard

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_VISION_MODEL = "llama3.2-vision"
HEURISTIC_CONFIDENCE = 0.35


def _ollama_url() -> str:
    # Kun lokale loopback-adresser tillades (SSRF-beskyttelse via eksakt URL-parsing).
    url = os.environ.get("CUTSTUDIO_OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost")
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"Kun lokal Ollama tillades (127.0.0.1/localhost), fik: {url}")
    return url


def _probe_duration(mp4: Path) -> float:
    proc = subprocess.run(
        [get_ffprobe_bin(), "-v", "error", "-show_entries", "format=duration", "-of", "json", str(mp4)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return float((json.loads(proc.stdout).get("format") or {}).get("duration") or 0.0)


def extract_sample_frames(mp4: Path, out_dir: Path, count: int = 8, width: int = 480) -> list[tuple[float, Path]]:
    """Udtræk jævnt fordelte frames (lille opløsning → lav RAM)."""
    dur = _probe_duration(mp4)
    if dur <= 0.0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    n = max(1, min(24, int(count)))
    frames: list[tuple[float, Path]] = []
    for i in range(n):
        ts = dur * (i + 0.5) / n
        dst = out_dir / f"frame_{i:02d}.png"
        subprocess.run(
            [get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{ts:.3f}",
             "-i", str(mp4), "-frames:v", "1", "-vf", f"scale={int(width)}:-2", str(dst)],
            check=True, timeout=60,
        )
        if dst.exists():
            frames.append((round(ts, 3), dst))
    return frames


def frame_metrics(png: Path) -> dict[str, float]:
    with Image.open(png) as im:
        luma = np.asarray(im.convert("L"), dtype=np.float32)
    gx = np.abs(np.diff(luma, axis=1)).mean() if luma.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(luma, axis=0)).mean() if luma.shape[0] > 1 else 0.0
    return {
        "mean": float(luma.mean()),
        "std": float(luma.std()),
        "sharpness": float(gx + gy),
        "black_ratio": float((luma < 16).mean()),
        "blown_ratio": float((luma > 240).mean()),
    }


def _small_gray(png: Path) -> np.ndarray:
    with Image.open(png) as im:
        return np.asarray(im.convert("L").resize((48, 27)), dtype=np.float32)


def critique_heuristic(frames: list[tuple[float, Path]]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    prev_small: np.ndarray | None = None
    for ts, png in frames:
        m = frame_metrics(png)
        if m["mean"] < 12.0 or m["black_ratio"] > 0.97:
            issues.append({"severity": "error", "code": "black_frame", "time_sec": ts, "message": f"Næsten sort frame ved {ts:.2f}s (mean={m['mean']:.1f})."})
        if m["blown_ratio"] > 0.35:
            issues.append({"severity": "warning", "code": "blown_highlights", "time_sec": ts, "message": f"{m['blown_ratio']*100:.0f}% overeksponerede pixels ved {ts:.2f}s."})
        if m["std"] < 14.0 and m["mean"] >= 12.0:
            issues.append({"severity": "warning", "code": "low_contrast", "time_sec": ts, "message": f"Lav kontrast (std={m['std']:.1f}) ved {ts:.2f}s."})
        if m["sharpness"] < 1.2 and m["mean"] >= 12.0:
            issues.append({"severity": "warning", "code": "soft_or_flat_frame", "time_sec": ts, "message": f"Meget blød/flad frame (skarphed={m['sharpness']:.2f}) ved {ts:.2f}s."})
        small = _small_gray(png)
        if prev_small is not None and float(np.abs(small - prev_small).mean()) < 0.6:
            issues.append({"severity": "warning", "code": "frozen_or_duplicate", "time_sec": ts, "message": f"Næsten identisk med forrige sample ved {ts:.2f}s (mulig frossen frame)."})
        prev_small = small
    return issues


def ollama_available(model: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{_ollama_url()}/api/tags", timeout=timeout) as r:
            tags = json.loads(r.read().decode("utf-8"))
        names = {m.get("name", "").split(":")[0] for m in tags.get("models", [])}
        return model.split(":")[0] in names
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return False


def _contact_sheet(frames: list[tuple[float, Path]], cols: int = 4, cell_w: int = 320) -> bytes:
    thumbs = []
    for _, p in frames:
        with Image.open(p) as im:
            thumbs.append(im.convert("RGB").resize((cell_w, int(cell_w * im.height / im.width))))
    if not thumbs:
        return b""
    cols = min(cols, len(thumbs))
    rows = (len(thumbs) + cols - 1) // cols
    cw, ch = thumbs[0].size
    sheet = Image.new("RGB", (cw * cols, ch * rows), (20, 20, 20))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * cw, (i // cols) * ch))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    for t in thumbs:
        t.close()
    sheet.close()
    return buf.getvalue()


def critique_ollama(frames: list[tuple[float, Path]], model: str, timeout: float = 90.0) -> dict[str, Any]:
    prompt = (
        "You are a film editor reviewing a contact sheet of frames from a video edit. "
        "Judge composition, colour grade, exposure, cropped faces and visual consistency. "
        'Reply ONLY with JSON: {"score": <1-10>, "issues": [{"severity": "warning|error", "message": "..."}]}'
    )
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False, "format": "json",
        "images": [base64.b64encode(_contact_sheet(frames)).decode("ascii")],
    }).encode("utf-8")
    req = urllib.request.Request(f"{_ollama_url()}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with heavy_compute_guard("ollama_vision_critic", studio="cutstudio", timeout_sec=120.0):
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = json.loads(r.read().decode("utf-8")).get("response", "{}")
    parsed = json.loads(raw)
    return {"score": float(parsed.get("score", 0)), "issues": list(parsed.get("issues") or [])}


def critique_timeline(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    mp4_path: str | Path | None = None,
    sample_count: int = 8,
    backend: str = "auto",
    model: str = DEFAULT_VISION_MODEL,
    min_score: float = 6.0,
) -> dict[str, Any]:
    """Vurdér rendret video visuelt. Retter intet; eskalerer til menneske ved fejl/lav score."""
    pid, tid = slugify(project_id), slugify(timeline_id)
    root = store.resolve_project_root(pid)
    if mp4_path:
        raw_p = Path(mp4_path)
        if raw_p.is_absolute():
            mp4 = raw_p.resolve()
            root_abs = root.resolve()
            if mp4 != root_abs and not str(mp4).startswith(str(root_abs) + os.sep):
                raise ValueError(f"mp4_path uden for projektgrænsen: {mp4}")
        else:
            mp4 = safe_subpath(root, str(mp4_path))
    else:
        mp4 = safe_subpath(root, "exports", f"{tid}.mp4")
        if not mp4.exists():
            store.assert_writable(pid, mp4, is_edit=False)
            render_timeline(store.load_timeline(pid, tid), store.load_index(pid), root, mp4, use_cache=True, cache_root=store.project_cache_root(pid))
    if not mp4.exists():
        return {"ok": False, "verdict": "insufficient_data", "source": None, "confidence": None,
                "needs_human_review": True, "issues": [], "error": f"Video findes ikke: {mp4}"}

    with tempfile.TemporaryDirectory(prefix="cut_critic_") as tmp:
        frames = extract_sample_frames(mp4, Path(tmp), count=sample_count)
        if not frames:
            return {"ok": False, "verdict": "insufficient_data", "source": None, "confidence": None,
                    "needs_human_review": True, "issues": [], "mp4": str(mp4)}
        issues = critique_heuristic(frames)
        source, confidence, score, model_used = "heuristic_fallback", HEURISTIC_CONFIDENCE, None, None
        backend_note = None
        want_ollama = backend in ("auto", "ollama")
        if want_ollama and ollama_available(model):
            try:
                res = critique_ollama(frames, model)
                source, confidence, score, model_used = "ollama_local", 0.7, res["score"], model
                for it in res["issues"]:
                    issues.append({"severity": "error" if it.get("severity") == "error" else "warning",
                                   "code": "vision_model", "time_sec": None, "message": str(it.get("message", ""))})
            except Exception as exc:  # noqa: BLE001 - transparent fallback
                backend_note = f"Ollama fejlede ({exc}); bruger heuristik."
        elif backend == "ollama":
            backend_note = "Ollama/model ikke tilgængelig; bruger heuristik."

    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] == "warning"]
    if errors or (score is not None and score < min_score):
        verdict = "fail"
    elif warnings:
        verdict = "review"
    else:
        verdict = "pass"
    return {
        "ok": verdict == "pass",
        "verdict": verdict,
        "source": source,
        "confidence": confidence,
        "model": model_used,
        "score": score,
        "backend_note": backend_note,
        "frames_sampled": len(frames),
        "issues": issues,
        "needs_human_review": verdict != "pass",
        "mp4": str(mp4),
    }
