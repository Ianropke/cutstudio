"""CutStudio Semantisk Story-Søgemaskine & Person-Hukommelse (story_memory/1.0).

Lokal multimodal indeksering på tværs af klip i et projekt:
- Transskript-indeksering (eksisterende klip-transskripter + valgfri Whisper via heavy_compute_guard)
- Deterministisk ansigts-/person-klyngedannelse (stabile `person_001` ID'er m. navngivne aliasser)
- Scene-, stemnings- og energimetadata (warm, joyful, intimate, energetic, calm, dramatic)
- Hybrid TF-IDF cosinus + leksikal + person/mood/quote søgning
- Historie-skitse (`assemble_story_outline`) og inline PNG-kontaktark af matchende klip
"""

from __future__ import annotations

import collections
import datetime as dt
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cutstudio.mcp_envelope import StudioToolError, err_envelope, ok_envelope
from cutstudio.media_bin import get_ffmpeg_bin
from cutstudio.schema import ClipEntry, ClipsIndex
from cutstudio.studio_fabric import StudioLibrary, atomic_write_json as _atomic_write_json, heavy_compute_guard, slugify_id

STORY_MEMORY_SCHEMA_VERSION = "story_memory/1.0"
STORY_MEMORY_FILENAME = "story_memory.json"

MOOD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "joyful": ("smile", "laugh", "happy", "joy", "grin", "cheer", "toast", "dance", "glæde", "smil", "skål", "dans", "fest"),
    "intimate": ("hug", "kiss", "hold", "hand", "quiet", "soft", "love", "vow", "tear", "kram", "kys", "kærlighed", "tale", "løfte", "tåre"),
    "warm": ("sun", "sunset", "golden", "warm", "candle", "coffee", "home", "sol", "gylden", "varm", "lys", "kaffe", "hjem"),
    "energetic": ("run", "jump", "party", "drop", "beat", "fast", "crowd", "løb", "hop", "musik", "fart", "energi", "bravo"),
    "calm": ("sea", "sky", "mountain", "walk", "morning", "breeze", "still", "hav", "himmel", "bjerg", "morgen", "ro", "stille"),
    "dramatic": ("night", "rain", "storm", "shadow", "dark", "intense", "nat", "regn", "skygge", "mørk", "dramatisk"),
}

_MOOD_PATTERNS: dict[str, re.Pattern[str]] = {
    mood: re.compile(
        "|".join(rf"(?<!\w){re.escape(w)}(?!\w)" for w in words),
        re.IGNORECASE | re.UNICODE,
    )
    for mood, words in MOOD_KEYWORDS.items()
}

_TOKEN_RE = re.compile(r"[a-zæøå0-9]+", re.IGNORECASE)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _load_json(path: Path) -> dict[str, Any] | None:
    import json

    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(str(text or "")) if len(tok) >= 2]


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=max(10, int(size)))
            except Exception:
                pass
    return ImageFont.load_default()


def _extract_sample_frame_rgb(media_path: Path, time_sec: float = 0.0, size: tuple[int, int] = (160, 120)) -> np.ndarray | None:
    """Extract a single RGB thumbnail frame from a video or image file."""
    if not media_path.is_file():
        return None
    if media_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        try:
            with Image.open(media_path) as im:
                return np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
        except Exception:
            return None

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = Path(tf.name)
    try:
        cmd = [
            get_ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, float(time_sec)):.3f}",
            "-i", str(media_path),
            "-frames:v", "1",
            "-vf", f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=increase,crop={size[0]}:{size[1]}",
            str(tmp_png),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=20)
        if res.returncode != 0 or not tmp_png.is_file() or tmp_png.stat().st_size == 0:
            return None
        with Image.open(tmp_png) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None
    finally:
        try:
            tmp_png.unlink(missing_ok=True)
        except Exception:
            pass


def _detect_face_regions_fallback(rgb: np.ndarray) -> tuple[list[tuple[int, int, int, int]], str, bool]:
    """Deterministic skin-tone / central-portrait region heuristic (explicitly tagged fallback)."""
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    # Simple YCbCr skin-like mask
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (r > 60)
    frac = float(np.mean(skin))
    if frac >= 0.03:
        ys, xs = np.where(skin)
        y0, y1 = int(np.percentile(ys, 10)), int(np.percentile(ys, 90))
        x0, x1 = int(np.percentile(xs, 10)), int(np.percentile(xs, 90))
        if (x1 - x0) >= w * 0.12 and (y1 - y0) >= h * 0.12:
            return [(x0, y0, x1, y1)], "skin_cluster_fallback", True

    # Fallback portrait patch in upper center if contrast suggests a subject
    patch = rgb[int(h * 0.12):int(h * 0.65), int(w * 0.28):int(w * 0.72)]
    if patch.size > 0 and float(np.std(patch)) >= 10.0:
        return [(int(w * 0.28), int(h * 0.12), int(w * 0.72), int(h * 0.65))], "center_saliency_fallback", True
    return [], "none", True


def _compute_embedding(rgb: np.ndarray, box: tuple[int, int, int, int]) -> list[float]:
    """Compact deterministic 24-dim normalized appearance embedding (RGB hist + gradient + luma stats)."""
    x0, y0, x1, y1 = box
    crop = rgb[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    if crop.size == 0:
        crop = rgb
    crop_f = crop.astype(np.float32) / 255.0

    feats: list[float] = []
    # 3 channels x 6-bin color histogram = 18 dims
    for ch in range(3):
        hist, _ = np.histogram(crop_f[:, :, ch], bins=6, range=(0.0, 1.0))
        s = float(np.sum(hist)) or 1.0
        feats.extend([float(v / s) for v in hist])

    # Luma + saturation + simple gradient orientation energy = 6 dims
    luma = 0.2126 * crop_f[:, :, 0] + 0.7152 * crop_f[:, :, 1] + 0.0722 * crop_f[:, :, 2]
    sat = np.max(crop_f, axis=2) - np.min(crop_f, axis=2)
    gx = float(np.mean(np.abs(np.diff(luma, axis=1)))) if luma.shape[1] > 1 else 0.0
    gy = float(np.mean(np.abs(np.diff(luma, axis=0)))) if luma.shape[0] > 1 else 0.0
    feats.extend([
        float(np.mean(luma)),
        float(np.std(luma)),
        float(np.mean(sat)),
        float(np.std(sat)),
        gx,
        gy,
    ])
    vec = np.asarray(feats, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return [round(float(v), 5) for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _derive_visual_mood(rgb: np.ndarray | None, audio_peak_count: int, text_blob: str) -> tuple[list[str], dict[str, float]]:
    moods: set[str] = set()
    low_text = text_blob.lower()
    for mood, pat in _MOOD_PATTERNS.items():
        if pat.search(low_text):
            moods.add(mood)

    metrics = {"luma_mean": 0.5, "saturation_mean": 0.25, "warmth": 0.0, "energy": min(1.0, audio_peak_count / 5.0)}
    if rgb is not None and rgb.size > 0:
        f = rgb.astype(np.float32) / 255.0
        luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
        sat = np.max(f, axis=2) - np.min(f, axis=2)
        warmth = float(np.mean(f[:, :, 0] - f[:, :, 2]))
        lm = float(np.mean(luma))
        sm = float(np.mean(sat))
        metrics["luma_mean"] = round(lm, 3)
        metrics["saturation_mean"] = round(sm, 3)
        metrics["warmth"] = round(warmth, 3)

        if warmth > 0.08 and lm >= 0.35:
            moods.add("warm")
        if lm < 0.28:
            moods.add("dramatic")
        if sm >= 0.35 and lm >= 0.45:
            moods.add("joyful")
        if sm < 0.20 and audio_peak_count <= 1:
            moods.add("calm")
    if audio_peak_count >= 3:
        moods.add("energetic")
    if not moods:
        moods.add("calm")
    return sorted(moods), metrics


def _maybe_run_whisper(media_path: Path) -> tuple[list[dict[str, Any]], str, bool]:
    """Attempt local Whisper transcription if available; return explicit fallback metadata otherwise."""
    for pkg in ("faster_whisper", "whisper"):
        try:
            __import__(pkg)
            if pkg == "faster_whisper":
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                model = WhisperModel("tiny", device="cpu", compute_type="int8")
                segs, _ = model.transcribe(str(media_path))
                out = [{"start_sec": round(float(s.start), 2), "end_sec": round(float(s.end), 2), "text": s.text.strip()} for s in segs if s.text.strip()]
                return out, "faster_whisper", False
            if pkg == "whisper":
                import whisper  # type: ignore[import-not-found]

                model = whisper.load_model("tiny")
                res = model.transcribe(str(media_path))
                out = [{"start_sec": round(float(s["start"]), 2), "end_sec": round(float(s["end"]), 2), "text": s["text"].strip()} for s in res.get("segments", []) if s.get("text", "").strip()]
                return out, "whisper", False
        except Exception:
            continue
    return [], "unavailable", True


def _resolve_clip_media(clip: ClipEntry, project_root: Path) -> Path:
    for raw in (clip.proxy_path, clip.clean_path, clip.source_path):
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = project_root / p
        if p.is_file():
            return p
    return Path(clip.source_path)


def _cluster_persons(
    detections: list[dict[str, Any]],
    existing_persons: dict[str, dict[str, Any]],
    *,
    similarity_threshold: float = 0.88,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Deterministically assign appearance embeddings to stable person_IDs."""
    persons: dict[str, dict[str, Any]] = {}
    for pid, meta in existing_persons.items():
        persons[pid] = {
            "person_id": pid,
            "name": meta.get("name") or pid,
            "role": meta.get("role") or "",
            "centroid": list(meta.get("centroid") or []),
            "clip_ids": [],
            "sample_count": 0,
        }

    clip_to_persons: dict[str, set[str]] = collections.defaultdict(set)
    for det in detections:
        emb = det["embedding"]
        cid = det["clip_id"]
        best_pid: str | None = None
        best_sim = -1.0
        for pid, pmeta in persons.items():
            if not pmeta["centroid"]:
                continue
            sim = _cosine(emb, pmeta["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_pid = pid

        if best_pid is None or best_sim < similarity_threshold:
            idx = len(persons) + 1
            best_pid = f"person_{idx:03d}"
            while best_pid in persons:
                idx += 1
                best_pid = f"person_{idx:03d}"
            persons[best_pid] = {
                "person_id": best_pid,
                "name": best_pid,
                "role": "",
                "centroid": list(emb),
                "clip_ids": [],
                "sample_count": 1,
            }
        else:
            pmeta = persons[best_pid]
            n = int(pmeta["sample_count"])
            old_c = np.asarray(pmeta["centroid"], dtype=np.float32)
            new_e = np.asarray(emb, dtype=np.float32)
            merged = (old_c * max(1, n) + new_e) / float(max(1, n) + 1)
            norm = float(np.linalg.norm(merged))
            if norm > 1e-6:
                merged = merged / norm
            pmeta["centroid"] = [round(float(v), 5) for v in merged]
            pmeta["sample_count"] = n + 1

        if cid not in persons[best_pid]["clip_ids"]:
            persons[best_pid]["clip_ids"].append(cid)
        clip_to_persons[cid].add(best_pid)

    return persons, {cid: sorted(pids) for cid, pids in clip_to_persons.items()}


def _build_idf(docs: list[list[str]]) -> dict[str, float]:
    n = max(1, len(docs))
    df: dict[str, int] = collections.Counter()
    for toks in docs:
        for t in set(toks):
            df[t] += 1
    return {t: math.log((1.0 + n) / (1.0 + c)) + 1.0 for t, c in df.items()}


def _tfidf_vec(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf = collections.Counter(tokens)
    total = float(sum(tf.values()) or 1.0)
    return {t: (c / total) * idf.get(t, 1.0) for t, c in tf.items()}


def _sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    if not common:
        return 0.0
    num = sum(a[k] * b[k] for k in common)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    if da <= 1e-8 or db <= 1e-8:
        return 0.0
    return num / (da * db)


def story_memory_path(project_root: Path) -> Path:
    return project_root.resolve() / STORY_MEMORY_FILENAME


def index_project_story_memory(
    project_root: Path,
    media_index: ClipsIndex,
    *,
    run_whisper: bool = False,
    run_vision: bool = True,
    sync_studio_library: bool = False,
    similarity_threshold: float = 0.88,
) -> dict[str, Any]:
    """Index all clips into `<project_root>/story_memory.json`."""
    project_root = project_root.resolve()
    out_path = story_memory_path(project_root)
    existing = _load_json(out_path) or {}
    existing_persons = existing.get("persons") if isinstance(existing.get("persons"), dict) else {}

    detections: list[dict[str, Any]] = []
    clip_records: dict[str, dict[str, Any]] = {}
    used_whisper = False
    is_fallback_transcript = True
    is_fallback_vision = True
    vision_backend = "disabled"

    guard_ctx = (
        heavy_compute_guard("story_memory_index", studio="cutstudio", timeout_sec=120.0)
        if (run_whisper or run_vision)
        else None
    )
    if guard_ctx is not None:
        guard_ctx.__enter__()
    try:
        for clip in media_index.clips:
            media_p = _resolve_clip_media(clip, project_root)
            sample_t = min(max(0.0, clip.duration_sec * 0.35), max(0.0, clip.duration_sec - 0.1)) if clip.media_type == "video" else 0.0
            rgb = _extract_sample_frame_rgb(media_p, time_sec=sample_t) if run_vision else None

            transcript_entries = [
                {"start_sec": round(float(s.start_sec), 2), "end_sec": round(float(s.end_sec), 2), "text": s.text}
                for s in clip.transcript
            ]
            t_backend = "clips_index" if transcript_entries else "none"
            t_fallback = not bool(transcript_entries)
            if transcript_entries:
                is_fallback_transcript = False

            if run_whisper and not transcript_entries and clip.has_audio and media_p.is_file():
                w_segs, w_backend, w_fb = _maybe_run_whisper(media_p)
                if w_segs:
                    transcript_entries = w_segs
                    t_backend = w_backend
                    t_fallback = w_fb
                    used_whisper = True
                    is_fallback_transcript = False

            if run_vision and rgb is not None:
                boxes, v_backend, v_fb = _detect_face_regions_fallback(rgb)
                vision_backend = v_backend
                is_fallback_vision = is_fallback_vision and v_fb
                for box in boxes:
                    detections.append({
                        "clip_id": clip.clip_id,
                        "box": list(box),
                        "embedding": _compute_embedding(rgb, box),
                        "backend": v_backend,
                    })

            quotes = [
                {"start_sec": t["start_sec"], "end_sec": t["end_sec"], "text": t["text"]}
                for t in transcript_entries
                if t.get("text")
            ]
            text_blob = " ".join([
                clip.clip_id,
                clip.analysis.summary or "",
                clip.analysis.location or "",
                clip.analysis.scene_guess or "",
                " ".join(clip.analysis.tags),
                " ".join(clip.analysis.people),
                " ".join(clip.analysis.best_moments),
                clip.analysis.editorial_notes or "",
                " ".join(q["text"] for q in quotes),
            ])
            moods, visual_metrics = _derive_visual_mood(rgb, len(clip.audio_peaks), text_blob)
            known_names = [p.strip() for p in clip.analysis.people if p.strip()]

            clip_records[clip.clip_id] = {
                "clip_id": clip.clip_id,
                "source_path": str(media_p),
                "media_type": clip.media_type,
                "duration_sec": round(float(clip.duration_sec), 3),
                "orientation": clip.orientation,
                "location": clip.analysis.location,
                "summary": clip.analysis.summary,
                "tags": list(clip.analysis.tags),
                "known_names": known_names,
                "person_ids": [],
                "moods": moods,
                "metrics": visual_metrics,
                "quotes": quotes,
                "transcript_backend": t_backend,
                "transcript_is_fallback": t_fallback,
                "search_text": text_blob.strip(),
            }
    finally:
        if guard_ctx is not None:
            guard_ctx.__exit__(None, None, None)

    persons, clip_to_persons = _cluster_persons(
        detections, existing_persons, similarity_threshold=similarity_threshold
    )

    # Fold known analysis people labels into clip searchable text and person aliases if 1:1
    for cid, pids in clip_to_persons.items():
        if cid in clip_records:
            clip_records[cid]["person_ids"] = pids
            names = clip_records[cid]["known_names"]
            if len(pids) == 1 and len(names) == 1 and persons[pids[0]]["name"] == pids[0]:
                persons[pids[0]]["name"] = names[0]

    doc = {
        "schema_version": STORY_MEMORY_SCHEMA_VERSION,
        "updated_at": _utc_now(),
        "project_root": str(project_root),
        "clip_count": len(clip_records),
        "person_count": len(persons),
        "backends": {
            "transcript": "whisper" if used_whisper else ("clips_index" if not is_fallback_transcript else "none"),
            "transcriptIsFallback": is_fallback_transcript,
            "vision": vision_backend,
            "visionIsFallback": is_fallback_vision,
        },
        "persons": persons,
        "clips": clip_records,
    }
    _atomic_write_json(out_path, doc)

    lib_sync_errors: list[dict[str, str]] = []
    lib_synced_count = 0
    if sync_studio_library:
        lib = StudioLibrary()
        for pid, pmeta in persons.items():
            if pmeta.get("name") and pmeta["name"] != pid:
                try:
                    lib.upsert(
                        "character",
                        {
                            "id": slugify_id(pmeta["name"]),
                            "name": pmeta["name"],
                            "notes": f"StoryMemory alias for {pid} ({pmeta.get('role', '')})".strip(),
                        },
                    )
                    lib_synced_count += 1
                except Exception as exc:
                    lib_sync_errors.append({"person_id": pid, "name": str(pmeta["name"]), "error": f"{type(exc).__name__}: {exc}"})
    doc["studio_library_synced"] = lib_synced_count
    if lib_sync_errors:
        doc["studio_library_sync_errors"] = lib_sync_errors
    _atomic_write_json(out_path, doc)

    return doc


def assign_person_name(
    project_root: Path,
    person_id: str,
    name: str,
    role: str = "",
) -> dict[str, Any]:
    """Rename/annotate a clustered person_ID inside `story_memory.json`."""
    path = story_memory_path(project_root)
    doc = _load_json(path)
    if not doc:
        raise StudioToolError("TARGET_NOT_FOUND", f"story_memory.json mangler i {project_root}")
    persons = doc.get("persons") or {}
    if person_id not in persons:
        raise StudioToolError("TARGET_NOT_FOUND", f"Ukendt person_id '{person_id}'")
    clean_name = str(name or "").strip()
    if not clean_name:
        raise StudioToolError("INVALID_ARGUMENTS", "Person-navn må ikke være tomt.")
    persons[person_id]["name"] = clean_name
    if role:
        persons[person_id]["role"] = str(role).strip()
    doc["persons"] = persons
    doc["updated_at"] = _utc_now()
    _atomic_write_json(path, doc)
    return persons[person_id]


def list_story_persons(project_root: Path) -> list[dict[str, Any]]:
    doc = _load_json(story_memory_path(project_root)) or {}
    persons = doc.get("persons") or {}
    out = []
    for pid in sorted(persons):
        meta = persons[pid]
        out.append({
            "person_id": pid,
            "name": meta.get("name") or pid,
            "role": meta.get("role") or "",
            "clip_count": len(meta.get("clip_ids") or []),
            "clip_ids": list(meta.get("clip_ids") or []),
        })
    return out


def search_story_memory(
    project_root: Path,
    *,
    query: str = "",
    person: str | None = None,
    mood: str | None = None,
    quote: str | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Hybrid TF-IDF cosine + lexical + person/mood/quote search over story_memory.json."""
    doc = _load_json(story_memory_path(project_root))
    if not doc:
        raise StudioToolError("TARGET_NOT_FOUND", f"story_memory.json mangler i {project_root}. Kør action='index' først.")

    clips: dict[str, dict[str, Any]] = doc.get("clips") or {}
    persons: dict[str, dict[str, Any]] = doc.get("persons") or {}

    clip_ids = sorted(clips)
    tokenized_docs = [_tokenize(clips[cid].get("search_text", "")) for cid in clip_ids]
    idf = _build_idf(tokenized_docs)
    q_tokens = _tokenize(query)
    q_vec = _tfidf_vec(q_tokens, idf) if q_tokens else {}

    person_needle = (person or "").strip().lower()
    mood_needle = (mood or "").strip().lower()
    quote_needle = (quote or "").strip().lower()

    results: list[dict[str, Any]] = []
    for cid, c_toks in zip(clip_ids, tokenized_docs):
        rec = clips[cid]
        pids = list(rec.get("person_ids") or [])
        person_names = [str(persons.get(pid, {}).get("name") or pid) for pid in pids]
        all_names_low = {n.lower() for n in [*pids, *person_names, *(rec.get("known_names") or [])]}
        if person_needle:
            p_pat = re.compile(rf"(?<!\w){re.escape(person_needle)}(?!\w)", re.IGNORECASE | re.UNICODE)
            if person_needle not in all_names_low and not any(p_pat.search(n) for n in all_names_low):
                continue

        moods = [m.lower() for m in (rec.get("moods") or [])]
        if mood_needle and mood_needle not in moods:
            continue

        matched_quote: dict[str, Any] | None = None
        if quote_needle:
            for q_item in rec.get("quotes") or []:
                if quote_needle in str(q_item.get("text") or "").lower():
                    matched_quote = q_item
                    break
            if matched_quote is None:
                continue

        score = 1.0
        if q_tokens:
            c_vec = _tfidf_vec(c_toks, idf)
            cos = _sparse_cosine(q_vec, c_vec)
            lex = sum(1.0 for t in q_tokens if t in c_toks) / max(1.0, len(q_tokens))
            score = round(cos * 0.65 + lex * 0.35, 4)
            if score <= 0.0 and not (person_needle or mood_needle or quote_needle):
                continue
        if person_needle:
            score += 0.25
        if mood_needle:
            score += 0.2
        if matched_quote is not None:
            score += 0.35

        in_sec = float(matched_quote["start_sec"]) if matched_quote else 0.0
        out_sec = float(matched_quote["end_sec"]) if matched_quote else min(float(rec.get("duration_sec") or 3.0), 4.0)
        if out_sec <= in_sec:
            out_sec = min(float(rec.get("duration_sec") or in_sec + 2.0), in_sec + 2.5)

        results.append({
            "clip_id": cid,
            "source_path": rec.get("source_path"),
            "in_sec": round(in_sec, 2),
            "out_sec": round(out_sec, 2),
            "score": round(score, 4),
            "matched_persons": sorted(set(person_names or rec.get("known_names") or [])),
            "person_ids": pids,
            "matched_moods": moods,
            "quote_snippet": matched_quote["text"] if matched_quote else (
                rec["quotes"][0]["text"] if rec.get("quotes") else ""
            ),
            "energy": float((rec.get("metrics") or {}).get("energy") or 0.0),
        })

    results.sort(key=lambda r: (-r["score"], r["clip_id"]))
    return results[: max(1, int(limit))]


def build_story_contact_sheet(
    hits: list[dict[str, Any]],
    *,
    title: str = "Story Memory Matches",
    cols: int = 3,
    cell_w: int = 320,
    cell_h: int = 200,
) -> Image.Image:
    """Render an inline PNG contact sheet of matching story-memory clips."""
    items = hits[:9]
    n = max(1, len(items))
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    header_h = 42
    pad = 10
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = header_h + rows * (cell_h + 44) + (rows + 1) * pad
    img = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 28))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(18)
    label_font = _load_font(13)
    draw.text((pad, 11), title[:72], fill=(242, 236, 224), font=title_font)

    if not items:
        draw.text((pad, header_h + 40), "Ingen matchende klip", fill=(180, 185, 195), font=label_font)
        return img

    for idx, hit in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + 44 + pad)
        src = Path(hit.get("source_path") or "")
        rgb = _extract_sample_frame_rgb(src, time_sec=float(hit.get("in_sec") or 0.0), size=(cell_w, cell_h))
        if rgb is not None:
            thumb = Image.fromarray(rgb)
        else:
            thumb = Image.new("RGB", (cell_w, cell_h), (42, 46, 56))
            tdraw = ImageDraw.Draw(thumb)
            tdraw.text((16, cell_h // 2 - 8), str(hit.get("clip_id") or "?"), fill=(210, 214, 224), font=label_font)
        img.paste(thumb, (x0, y0))
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline=(90, 96, 112), width=1)
        caption = f"#{idx + 1} {hit['clip_id']} ({hit['score']:.2f})"
        meta = f"{','.join(hit.get('matched_moods') or [])} | {', '.join(hit.get('matched_persons') or [])}"[:44]
        draw.text((x0 + 2, y0 + cell_h + 4), caption[:42], fill=(245, 222, 150), font=label_font)
        draw.text((x0 + 2, y0 + cell_h + 22), meta, fill=(195, 200, 212), font=label_font)
    return img


def assemble_story_outline(
    project_root: Path,
    *,
    prompt: str = "",
    persons: list[str] | None = None,
    moods: list[str] | None = None,
    target_duration_sec: float = 30.0,
) -> tuple[dict[str, Any], Image.Image]:
    """Build a narrative beat outline and preview contact sheet from story_memory.json."""
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    if persons:
        for p in persons:
            for h in search_story_memory(project_root, query=prompt, person=p, limit=6):
                if h["clip_id"] not in seen:
                    seen.add(h["clip_id"])
                    hits.append(h)
    if moods:
        for m in moods:
            for h in search_story_memory(project_root, query=prompt, mood=m, limit=6):
                if h["clip_id"] not in seen:
                    seen.add(h["clip_id"])
                    hits.append(h)
    if not hits:
        hits = search_story_memory(project_root, query=prompt, limit=8)

    hits.sort(key=lambda h: (-h["score"], h["clip_id"]))
    beat_roles = ["hook", "setup", "build", "peak", "release", "outro"]
    per_beat = max(2.0, min(6.0, float(target_duration_sec) / max(1, min(len(hits), 6))))
    beats: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, h in enumerate(hits):
        if cursor >= float(target_duration_sec):
            break
        dur = min(per_beat, max(1.0, float(h["out_sec"]) - float(h["in_sec"])), float(target_duration_sec) - cursor)
        role = beat_roles[min(idx, len(beat_roles) - 1)]
        beats.append({
            "beat_index": idx,
            "role": role,
            "clip_id": h["clip_id"],
            "in_sec": round(float(h["in_sec"]), 2),
            "out_sec": round(float(h["in_sec"]) + dur, 2),
            "timeline_start_sec": round(cursor, 2),
            "duration_sec": round(dur, 2),
            "persons": h["matched_persons"],
            "moods": h["matched_moods"],
            "quote": h["quote_snippet"],
        })
        cursor += dur

    outline = {
        "schema_version": STORY_MEMORY_SCHEMA_VERSION,
        "prompt": prompt,
        "target_duration_sec": float(target_duration_sec),
        "actual_duration_sec": round(cursor, 2),
        "beat_count": len(beats),
        "beats": beats,
    }
    sheet = build_story_contact_sheet(hits[: len(beats) or 6], title=f"Story Outline: {prompt or 'All Clips'}")
    return outline, sheet


def mcp_story_memory(args: dict[str, Any], *, project_root: Path, media_index: ClipsIndex | None = None) -> tuple[dict[str, Any], Image.Image | None]:
    """Unified MCP dispatcher for `story_memory` tool."""
    action = str(args.get("action") or "search").strip().lower()
    try:
        if action == "index":
            if media_index is None:
                raise StudioToolError("INVALID_ARGUMENTS", "media_index mangler til action='index'.")
            doc = index_project_story_memory(
                project_root,
                media_index,
                run_whisper=bool(args.get("runWhisper", False)),
                run_vision=bool(args.get("runVision", True)),
                sync_studio_library=bool(args.get("syncStudioLibrary", False)),
            )
            return ok_envelope({
                "schema_version": STORY_MEMORY_SCHEMA_VERSION,
                "action": "index",
                "clip_count": doc["clip_count"],
                "person_count": doc["person_count"],
                "backends": doc["backends"],
                "index_path": str(story_memory_path(project_root)),
            }), None

        if action == "list_persons":
            persons = list_story_persons(project_root)
            return ok_envelope({
                "schema_version": STORY_MEMORY_SCHEMA_VERSION,
                "action": "list_persons",
                "persons": persons,
            }), None

        if action == "name_person":
            updated = assign_person_name(
                project_root,
                person_id=str(args.get("personId") or ""),
                name=str(args.get("name") or ""),
                role=str(args.get("role") or ""),
            )
            return ok_envelope({
                "schema_version": STORY_MEMORY_SCHEMA_VERSION,
                "action": "name_person",
                "person": updated,
            }), None

        if action == "search":
            hits = search_story_memory(
                project_root,
                query=str(args.get("query") or ""),
                person=args.get("person"),
                mood=args.get("mood"),
                quote=args.get("quote"),
                limit=int(args.get("limit", 12)),
            )
            sheet = build_story_contact_sheet(hits, title=f"Story Search: {args.get('query') or args.get('person') or args.get('mood') or 'all'}")
            return ok_envelope({
                "schema_version": STORY_MEMORY_SCHEMA_VERSION,
                "action": "search",
                "count": len(hits),
                "hits": hits,
            }), sheet

        if action == "assemble_outline":
            outline, sheet = assemble_story_outline(
                project_root,
                prompt=str(args.get("prompt") or args.get("query") or ""),
                persons=args.get("persons"),
                moods=args.get("moods"),
                target_duration_sec=float(args.get("targetDurationSec", 30.0)),
            )
            return ok_envelope({
                "schema_version": STORY_MEMORY_SCHEMA_VERSION,
                "action": "assemble_outline",
                "outline": outline,
            }), sheet

        return err_envelope("INVALID_ARGUMENTS", f"Ukendt story_memory action: {action}"), None
    except StudioToolError as exc:
        return exc.to_envelope(), None
    except Exception as exc:
        return err_envelope("INVALID_ARGUMENTS", str(exc)), None
