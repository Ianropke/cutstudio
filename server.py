#!/usr/bin/env python3
"""CutStudio v1.1 Hybrid Browser Studio Server (127.0.0.1) med smart sortering, live sync, lyd/titel-redigering & Finder-integration."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cutstudio import __version__
from cutstudio.audio_mix import generate_auto_duck_keyframes
from cutstudio.beats import analyze_music_profile, compute_waveform_envelope
from cutstudio.cache import SegmentCache
from cutstudio.exporters import export_fcpxml, export_otio, export_srt
from cutstudio.ingest import ingest_directory
from cutstudio.inspect import (
    extract_frame_anchor,
    extract_frame_image,
    render_strip_image,
    resolve_clip_media,
    resolve_project_path,
    to_png_bytes,
)
from cutstudio.media_bin import get_ffmpeg_bin, has_filter
from cutstudio.presets import EDIT_PRESETS, apply_edit_preset
from cutstudio.project_store import ProjectStore, atomic_write_text, next_split_segment_id, safe_subpath, slugify
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import render_timeline
from cutstudio.schema import aspect_dimensions
from cutstudio.schema import AudioClip, Timeline, TitleCard, VideoSegment, quantize_to_fps
from cutstudio.search import search_clips

STATIC_DIR = ROOT_DIR / "static"
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict] = {}
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".aac", ".flac"}


def create_server_context(workspace_root: Path | None = None) -> ProjectStore:
    ws = (workspace_root or Path(os.environ.get("CUTSTUDIO_WORKSPACE") or ROOT_DIR)).resolve()
    return ProjectStore(ws)


def _classify_timeline_group(stem: str, aspect: str) -> str:
    low = stem.lower()
    if "9x16" in low or aspect == "9:16":
        return "9:16 Mobil"
    if "4x5" in low or aspect == "4:5":
        return "4:5 Feed"
    if "trailer" in low or "master" in low:
        return "Master"
    return "Scener"


def _bump_version_str(ver: str) -> str:
    m = re.match(r"^(.*?)(\d+)$", ver.strip())
    if not m:
        return f"{ver}_v02"
    prefix, num = m.group(1), int(m.group(2))
    return f"{prefix}{num + 1:0{len(m.group(2))}d}"


def compute_project_fingerprint(store: ProjectStore, project_id: str) -> str:
    root = store.resolve_project_root(project_id)
    h = hashlib.sha256()
    if store.registry_file.exists():
        st = store.registry_file.stat()
        h.update(f"reg:{st.st_mtime_ns}:{st.st_size}".encode("utf-8"))
    for sub in ("edits", "exports", "index"):
        d = root / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("*")):
            if p.name.startswith("."):
                continue
            try:
                st = p.stat()
                h.update(f"{sub}/{p.name}:{st.st_mtime_ns}:{st.st_size};".encode("utf-8"))
            except OSError:
                continue
    return h.hexdigest()[:16]


def get_system_status(store: ProjectStore) -> dict:
    mcp_cfg = Path.home() / ".gemini" / "config" / "mcp_config.json"
    mcp_reg = False
    cel_reg = False
    mcp_cmd = None
    mcp_ws = None
    if mcp_cfg.exists():
        try:
            data = json.loads(mcp_cfg.read_text(encoding="utf-8"))
            servers = data.get("mcpServers") or {}
            entry = servers.get("cutstudio")
            if entry:
                mcp_reg = True
                mcp_cmd = entry.get("command")
                mcp_ws = (entry.get("env") or {}).get("CUTSTUDIO_WORKSPACE")
            cel_reg = bool(servers.get("celstudio"))
        except Exception:
            pass

    vision_paths = [ROOT_DIR / "bin" / "foreground_matte", store.workspace_root / "bin" / "foreground_matte"]
    vision_ok = any(p.exists() and os.access(p, os.X_OK) for p in vision_paths)
    return {
        "version": __version__,
        "workspace": str(store.workspace_root),
        "app_root": str(ROOT_DIR),
        "python": sys.executable,
        "ffmpeg_bin": get_ffmpeg_bin(),
        "has_ffmpeg_full": bool(has_filter("vidstabdetect") and has_filter("lut3d") and has_filter("zscale")),
        "vision_matte": vision_ok,
        "whisper_available": importlib.util.find_spec("mlx_whisper") is not None,
        "mcp_registered": mcp_reg,
        "celstudio_mcp_registered": cel_reg,
        "mcp_command": mcp_cmd,
        "mcp_workspace": mcp_ws,
        "mcp_config_path": str(mcp_cfg),
    }


def collect_project_state(store: ProjectStore, project_id: str) -> dict:
    cfg = store.get_config(project_id)
    root = store.resolve_project_root(project_id)
    idx = store.load_index(project_id)
    raw_dir = root / "raw"
    raw_count = 0
    if raw_dir.exists():
        raw_count = sum(
            1 for p in raw_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".mov", ".mp4", ".m4v", ".mkv", ".jpg", ".jpeg", ".png"}
        )

    versions = []
    edits_dir = root / "edits"
    exports_dir = root / "exports"
    if edits_dir.exists():
        for tl_file in edits_dir.glob("*.json"):
            if tl_file.name.startswith("feedback_") or tl_file.name.startswith("."):
                continue
            try:
                tl = Timeline.model_validate_json(tl_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            stem = tl_file.stem
            tl_stat = tl_file.stat()
            tl_mtime = tl_stat.st_mtime
            mp4 = exports_dir / f"{stem}.mp4"
            fcpxml = exports_dir / f"{stem}.fcpxml"
            otio = exports_dir / f"{stem}.otio"
            needs_render = (not mp4.exists()) or (tl_mtime > mp4.stat().st_mtime + 0.5)
            fb_file = edits_dir / f"feedback_{stem}.json"
            fb_notes = []
            if fb_file.exists():
                try:
                    fb_notes = json.loads(fb_file.read_text(encoding="utf-8")).get("notes", [])
                except Exception:
                    pass
            hist_dir = edits_dir / ".history" / stem
            undo_count = len(list(hist_dir.glob("*.json"))) if hist_dir.exists() else 0
            group = _classify_timeline_group(stem, tl.aspect_ratio)
            versions.append({
                "id": stem,
                "group": group,
                "updated_at_ms": int(tl_mtime * 1000),
                "_mtime_ns": tl_stat.st_mtime_ns,
                "needs_render": needs_render,
                "timeline_file": f"edits/{tl_file.name}",
                "timeline": tl.model_dump(),
                "total_duration_sec": round(tl.total_duration_sec, 3),
                "layout": [
                    {
                        "id": it["segment"].id,
                        "clip_id": it["segment"].clip_id,
                        "scene": it["segment"].scene,
                        "timeline_start": it["timeline_start"],
                        "timeline_end": it["timeline_end"],
                        "timeline_duration": it["timeline_duration"],
                    }
                    for it in tl.computed_v1_layout()
                ],
                "video_url": f"/media/{cfg.id}/exports/{mp4.name}" if mp4.exists() else None,
                "fcpxml_file": f"exports/{fcpxml.name}" if fcpxml.exists() else None,
                "otio_file": f"exports/{otio.name}" if otio.exists() else None,
                "undo_depth": undo_count,
                "feedback": fb_notes,
            })

    # Nyeste ændrede øverst (5s-vindue så parallel 16:9+9:16 samling altid sætter Master øverst, men hurtige redigeringer respekteres pr. nanosekund)
    group_rank = {"Master": 0, "9:16 Mobil": 1, "Scener": 2}
    versions.sort(
        key=lambda v: (
            -(int(v["_mtime_ns"]) // 5_000_000_000),
            group_rank.get(v["group"], 9),
            -int(v.pop("_mtime_ns", 0)),
            v["id"],
        )
    )

    seg_cache_dir = store.project_cache_dir(project_id, "segments")
    cache_stats = SegmentCache(seg_cache_dir).stats() if seg_cache_dir.exists() else {"entries": 0, "size_mb": 0.0}
    return {
        "project": cfg.model_dump(),
        "root": str(root),
        "raw_files_count": raw_count,
        "indexed_clips_count": len(idx.clips),
        "cache": cache_stats,
        "fingerprint": compute_project_fingerprint(store, project_id),
        "versions": versions,
    }


def make_handler(store: ProjectStore):
    class CutStudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def send_json(self, payload: object, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def serve_file_with_range(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Fil ikke fundet")
                return
            file_size = file_path.stat().st_size
            ctype, _ = mimetypes.guess_type(str(file_path))
            ctype = ctype or "application/octet-stream"
            range_hdr = self.headers.get("Range")

            start, end, status = 0, file_size - 1, HTTPStatus.OK
            if range_hdr and range_hdr.startswith("bytes="):
                try:
                    spec = range_hdr.replace("bytes=", "").split(",")[0]
                    s_str, e_str = spec.split("-", 1)
                    if s_str:
                        start = int(s_str)
                    if e_str:
                        end = min(int(e_str), file_size - 1)
                    if start > end or start >= file_size:
                        self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        return
                    status = HTTPStatus.PARTIAL_CONTENT
                except ValueError:
                    start, end = 0, file_size - 1

            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            with file_path.open("rb") as fh:
                fh.seek(start)
                rem = length
                while rem > 0:
                    chunk = fh.read(min(65536, rem))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        break
                    rem -= len(chunk)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            try:
                if path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                    return

                if path == "/api/health":
                    self.send_json({"ok": True, "app": "CutStudio", "version": __version__})
                    return

                if path == "/api/system":
                    self.send_json(get_system_status(store))
                    return

                if path == "/api/projects":
                    self.send_json({"projects": store.list_projects()})
                    return

                if path == "/api/fingerprint":
                    projs = store.list_projects()
                    pid = (qs.get("project") or [projs[0]["id"] if projs else ""])[0]
                    if not pid:
                        self.send_json({"project": None, "fingerprint": "empty"})
                        return
                    self.send_json({"project": pid, "fingerprint": compute_project_fingerprint(store, pid)})
                    return

                if path == "/api/state":
                    projs = store.list_projects()
                    pid = (qs.get("project") or [projs[0]["id"] if projs else ""])[0]
                    if not pid:
                        self.send_json({"projects": [], "empty": True})
                        return
                    state = collect_project_state(store, pid)
                    state["projects"] = projs
                    self.send_json(state)
                    return

                m_aud = re.fullmatch(r"/api/audio-files/([^/]+)", path)
                if m_aud:
                    pid = m_aud.group(1)
                    root = store.resolve_project_root(pid)
                    raw_dir = root / "raw"
                    files: list[str] = []
                    if raw_dir.exists():
                        for p in sorted(raw_dir.rglob("*")):
                            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS:
                                files.append(p.relative_to(root).as_posix())
                    self.send_json({"files": files})
                    return

                m_tl = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)", path)
                if m_tl:
                    pid, tid = m_tl.group(1), m_tl.group(2)
                    tl = store.load_timeline(pid, tid)
                    self.send_json({"timeline": tl.model_dump(), "total_duration_sec": tl.total_duration_sec})
                    return

                m_wf = re.fullmatch(r"/api/waveform/([^/]+)/([^/]+)", path)
                if m_wf:
                    pid, tid = m_wf.group(1), m_wf.group(2)
                    root = store.resolve_project_root(pid)
                    tl = store.load_timeline(pid, tid)
                    if not tl.a3_music:
                        self.send_json({"has_music": False, "total_duration_sec": tl.total_duration_sec})
                        return
                    mclip = tl.a3_music[0]
                    ap = resolve_project_path(root, mclip.source_path)
                    if not ap.exists():
                        self.send_json({"has_music": False, "error": f"Fil mangler: {mclip.source_path}"})
                        return
                    points = int((qs.get("points") or ["220"])[0])
                    dur_s = (
                        max(0.5, mclip.out_sec - mclip.in_sec)
                        if mclip.out_sec is not None
                        else max(1.0, tl.total_duration_sec - mclip.timeline_start_sec)
                    )
                    st_stat = ap.stat()
                    wf_key = hashlib.sha256(
                        f"{ap}:{st_stat.st_mtime_ns}:{mclip.in_sec:.3f}:{dur_s:.3f}:{points}".encode("utf-8")
                    ).hexdigest()[:16]
                    wf_dir = store.workspace_root / ".thumb_cache" / slugify(pid)
                    wf_dir.mkdir(parents=True, exist_ok=True)
                    wf_cache = wf_dir / f"wf_{wf_key}.json"
                    if wf_cache.exists():
                        env_data = json.loads(wf_cache.read_text(encoding="utf-8"))
                    else:
                        env_data = compute_waveform_envelope(
                            ap, offset_sec=mclip.in_sec, duration_sec=dur_s, points=points, include_beats=True
                        )
                        wf_cache.write_text(json.dumps(env_data), encoding="utf-8")
                    self.send_json({
                        "has_music": True,
                        "music_id": mclip.id,
                        "source_path": mclip.source_path,
                        "gain_db": mclip.gain_db,
                        "timeline_start_sec": mclip.timeline_start_sec,
                        "total_duration_sec": tl.total_duration_sec,
                        "volume_keyframes": [k.model_dump() for k in mclip.volume_keyframes],
                        **env_data,
                    })
                    return

                m_diff = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/diff", path)
                if m_diff:
                    pid, tid = m_diff.group(1), m_diff.group(2)
                    other = (qs.get("other") or [tid])[0]
                    tl_a = store.load_timeline(pid, tid)
                    tl_b = store.load_timeline(pid, other)
                    self.send_json(store.diff_timelines(tl_a, tl_b, tid, other).model_dump())
                    return

                m_search = re.fullmatch(r"/api/media/([^/]+)/search", path)
                if m_search:
                    pid = m_search.group(1)
                    idx = store.load_index(pid)
                    q = (qs.get("q") or [""])[0]
                    ori = (qs.get("orientation") or [None])[0]
                    hits = search_clips(idx, query=q or None, orientation=ori or None, limit=60)
                    self.send_json({"count": len(hits), "clips": hits})
                    return

                m_thumb = re.fullmatch(r"/api/thumb/([^/]+)/([^/]+)", path)
                if m_thumb:
                    pid, cid = m_thumb.group(1), m_thumb.group(2)
                    root = store.resolve_project_root(pid)
                    clip = store.load_index(pid).by_id().get(cid)
                    if clip is None:
                        self.send_error(HTTPStatus.NOT_FOUND, "Ukendt clip_id")
                        return
                    t_sec = float((qs.get("t") or [str(round(clip.duration_sec * 0.5, 2))])[0])
                    cache_dir = store.workspace_root / ".thumb_cache" / slugify(pid)
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    key = hashlib.sha256(f"{cid}:{t_sec:.2f}".encode("utf-8")).hexdigest()[:16]
                    jpg = cache_dir / f"{key}.jpg"
                    if not jpg.exists():
                        mpath = resolve_clip_media(clip, root, prefer_proxy=True)
                        im = extract_frame_image(mpath, t_sec, max_w=180, media_type=clip.media_type)
                        im.save(jpg, format="JPEG", quality=80)
                    self.serve_file_with_range(jpg)
                    return

                m_strip = re.fullmatch(r"/api/inspect/([^/]+)/strip", path)
                if m_strip:
                    pid = m_strip.group(1)
                    root = store.resolve_project_root(pid)
                    cid = (qs.get("clip_id") or [""])[0]
                    center = float((qs.get("center") or ["0"])[0])
                    clip = store.load_index(pid).by_id().get(cid)
                    if clip is None:
                        self.send_error(HTTPStatus.NOT_FOUND, "Ukendt clip_id")
                        return
                    png_bytes = to_png_bytes(render_strip_image(clip, root, center_sec=center))
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png_bytes)))
                    self.end_headers()
                    self.wfile.write(png_bytes)
                    return

                m_job = re.fullmatch(r"/api/jobs/([^/]+)", path)
                if m_job:
                    jid = m_job.group(1)
                    with JOBS_LOCK:
                        job = JOBS.get(jid)
                    if not job:
                        self.send_error(HTTPStatus.NOT_FOUND, "Job ikke fundet")
                        return
                    self.send_json(job)
                    return

                m_media = re.fullmatch(r"/media/([^/]+)/(exports|proxies)/(.+)", path)
                if m_media:
                    pid, sub, rel_name = m_media.group(1), m_media.group(2), m_media.group(3)
                    root = store.resolve_project_root(pid)
                    target = safe_subpath(root / sub, rel_name)
                    self.serve_file_with_range(target)
                    return

                rel_ui = "index.html" if path == "/" else path.lstrip("/")
                ui_target = safe_subpath(STATIC_DIR, rel_ui)
                if not ui_target.exists() or not ui_target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Ikke fundet")
                    return
                self.serve_file_with_range(ui_target)

            except PermissionError as exc:
                self.send_json({"error": str(exc)}, status=403)
            except FileNotFoundError as exc:
                self.send_json({"error": str(exc)}, status=404)
            except ValueError as exc:
                self.send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=500)

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                m_tl = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)", path)
                if not m_tl:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                pid, tid = m_tl.group(1), m_tl.group(2)
                body = self.read_json_body()
                tl = Timeline.model_validate(body.get("timeline") or body)
                store.save_timeline(pid, tid, tl, snapshot=True)
                self.send_json({"ok": True, "total_duration_sec": tl.total_duration_sec})
            except PermissionError as exc:
                self.send_json({"error": str(exc)}, status=403)
            except (ValueError, KeyError) as exc:
                self.send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=500)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                m_del = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/([^/]+)", path)
                if not m_del:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                pid, tid, sid = m_del.group(1), m_del.group(2), m_del.group(3)
                with store.timeline_lock(pid, tid):
                    tl = store.load_timeline(pid, tid)
                    data = tl.model_dump()
                    data["v1_segments"] = [s for s in data["v1_segments"] if s["id"] != sid]
                    new_tl = Timeline.model_validate(data)
                    store.save_timeline(pid, tid, new_tl, snapshot=True)
                self.send_json({"ok": True, "segments": len(new_tl.v1_segments), "total_duration_sec": new_tl.total_duration_sec})
            except PermissionError as exc:
                self.send_json({"error": str(exc)}, status=403)
            except FileNotFoundError as exc:
                self.send_json({"error": str(exc)}, status=404)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=500)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                body = self.read_json_body()

                if path == "/api/projects":
                    overwrite = bool(body.get("overwrite", False))
                    if body.get("external_path"):
                        cfg = store.register_external_project(
                            project_id=body.get("id") or body["name"],
                            root_path=Path(body["external_path"]),
                            name=body["name"],
                            description=body.get("description", ""),
                            read_only_edits=bool(body.get("read_only_edits", False)),
                            overwrite=overwrite,
                        )
                    else:
                        cfg = store.create_project(
                            name=body["name"],
                            project_id=body.get("id"),
                            description=body.get("description", ""),
                            default_fps=float(body.get("default_fps", 25.0)),
                            default_aspect=body.get("default_aspect", "16:9"),
                            overwrite=overwrite,
                        )
                    self.send_json({"ok": True, "project": cfg.model_dump()})
                    return

                if path == "/api/system/register-mcp":
                    from scripts.install_mcp import register_cutstudio_mcp

                    cfg_p = Path.home() / ".gemini" / "config" / "mcp_config.json"
                    _, entry = register_cutstudio_mcp(
                        cfg_p,
                        ROOT_DIR,
                        workspace_dir=store.workspace_root,
                        app_root=ROOT_DIR,
                        apply=True,
                    )
                    self.send_json({"ok": True, "mcp_config_path": str(cfg_p), "entry": entry})
                    return

                if path == "/api/reveal":
                    pid = body["project"]
                    rel_p = body.get("rel_path") or "exports"
                    root = store.resolve_project_root(pid)
                    target = safe_subpath(root, rel_p)
                    if not target.exists():
                        raise FileNotFoundError(f"Sti findes ikke: {target}")
                    if sys.platform == "darwin":
                        cmd = ["open", "-R", str(target)] if target.is_file() else ["open", str(target)]
                        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self.send_json({"ok": True, "path": str(target)})
                    return

                m_create_tl = re.fullmatch(r"/api/timeline/([^/]+)/create", path)
                if m_create_tl:
                    pid = m_create_tl.group(1)
                    clone_from = body.get("clone_from")
                    overwrite = bool(body.get("overwrite", False))
                    if clone_from:
                        src = store.load_timeline(pid, clone_from)
                        new_ver = body.get("version") or _bump_version_str(src.version)
                        new_id = slugify(body.get("timeline_id") or f"{src.name}_{new_ver}")
                        if store.timeline_path(pid, new_id).exists() and not overwrite:
                            new_id = slugify(f"{new_id}_{dt.datetime.now().strftime('%H%M%S')}")
                        new_tl = src.model_copy(update={"version": new_ver})
                    else:
                        cfg = store.get_config(pid)
                        new_ver = body.get("version", "v01")
                        name = slugify(body.get("name") or "ny_tidslinje")
                        new_id = slugify(body.get("timeline_id") or f"{name}_{new_ver}")
                        aspect = body.get("aspect", cfg.default_aspect)
                        w, h = aspect_dimensions(aspect)
                        new_tl = Timeline(
                            name=name, version=new_ver, description=body.get("description", ""),
                            fps=cfg.default_fps, aspect_ratio=aspect, width=w, height=h, look_lut=cfg.default_lut,
                        )
                    with store.timeline_lock(pid, new_id):
                        if store.timeline_path(pid, new_id).exists() and not overwrite:
                            raise FileExistsError(
                                f"Tidslinje '{new_id}' findes allerede i projekt '{pid}'. Brug overwrite=true for at overskrive."
                            )
                        store.save_timeline(pid, new_id, new_tl, snapshot=store.timeline_path(pid, new_id).exists(), reason="create_timeline_overwrite")
                    self.send_json({"ok": True, "timeline_id": new_id})
                    return

                m_music = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/music", path)
                if m_music:
                    pid, tid = m_music.group(1), m_music.group(2)
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        src_rel = str(body["source_path"])
                        in_s = max(0.0, float(body.get("in_sec", 0.0)))
                        gain_db = float(body.get("gain_db", -7.5))
                        fade_in = float(body.get("fade_in_sec", 0.12))
                        fade_out = float(body.get("fade_out_sec", 2.5))
                        dur = max(1.0, tl.total_duration_sec)
                        mclip = AudioClip(
                            id=body.get("id") or "music_main",
                            source_path=src_rel,
                            timeline_start_sec=0.0,
                            in_sec=in_s,
                            out_sec=round(in_s + dur, 3),
                            gain_db=gain_db,
                            fade_in_sec=fade_in,
                            fade_out_sec=fade_out,
                        )
                        data = tl.model_dump()
                        data["a3_music"] = [mclip.model_dump()]
                        new_tl = Timeline.model_validate(data)
                        if body.get("auto_duck", False):
                            kfs = generate_auto_duck_keyframes(new_tl, duck_db=float(body.get("duck_db", -5.5)))
                            data["a3_music"][0]["volume_keyframes"] = [k.model_dump() for k in kfs]
                            new_tl = Timeline.model_validate(data)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "keyframes": len(new_tl.a3_music[0].volume_keyframes)})
                    return

                m_title = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/title", path)
                if m_title:
                    pid, tid = m_title.group(1), m_title.group(2)
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        data = tl.model_dump()
                        card_id = body.get("id") or f"title_{len(data['v2_titles']) + 1:02d}"
                        card = TitleCard(
                            id=card_id,
                            start_sec=max(0.0, float(body.get("start_sec", 0.0))),
                            duration_sec=max(0.4, float(body.get("duration_sec", 3.4))),
                            title=str(body["title"]).strip(),
                            subtitle=(str(body["subtitle"]).strip() if body.get("subtitle") else None),
                            text_color=str(body.get("text_color") or "#6E5075"),
                            bg_color=str(body.get("bg_color") or "#F4EFE6"),
                            transparent_overlay=bool(body.get("transparent_overlay", True)),
                        )
                        data["v2_titles"].append(card.model_dump())
                        new_tl = Timeline.model_validate(data)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "card_id": card.id})
                    return

                m_trim = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/trim", path)
                if m_trim:
                    pid, tid = m_trim.group(1), m_trim.group(2)
                    sid = body["segment_id"]
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        data = tl.model_dump()
                        seg = next((s for s in data["v1_segments"] if s["id"] == sid), None)
                        if not seg:
                            raise FileNotFoundError(f"Segment '{sid}' ikke fundet.")
                        for fld in ("in_sec", "out_sec", "speed", "layout_mode", "audio_gain_db", "gamma", "brightness", "stabilize", "zoom_start", "zoom_end", "bg_color", "note", "scene"):
                            if fld in body and body[fld] is not None:
                                seg[fld] = body[fld]
                        new_tl = Timeline.model_validate(data)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "total_duration_sec": new_tl.total_duration_sec})
                    return

                m_preset = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/preset", path)
                if m_preset:
                    pid, tid = m_preset.group(1), m_preset.group(2)
                    preset_name = str(body["preset"])
                    seg_ids = body.get("segment_ids")
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        new_tl, touched = apply_edit_preset(tl, preset_name, segment_ids=seg_ids)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "preset": preset_name, "updated_ids": touched})
                    return

                m_anchor = re.fullmatch(r"/api/inspect/([^/]+)/anchor", path)
                if m_anchor:
                    pid = m_anchor.group(1)
                    root = store.resolve_project_root(pid)
                    cid = str(body["clip_id"])
                    clip = store.load_index(pid).by_id().get(cid)
                    if clip is None:
                        raise FileNotFoundError(f"Ukendt clip_id '{cid}'.")
                    t_sec = max(0.0, float(body.get("time_sec", 0.0)))
                    fname = f"anchor_{slugify(cid)}_{int(round(t_sec * 100)):05d}.png"
                    out_p = safe_subpath(root, "exports", "inspect", fname)
                    store.assert_writable(pid, out_p, is_edit=False)
                    _, info = extract_frame_anchor(clip, t_sec, root, out_path=out_p, max_w=960)
                    info["rel_path"] = f"exports/inspect/{fname}"
                    info["url"] = f"/media/{pid}/exports/inspect/{fname}"
                    self.send_json({"ok": True, **info})
                    return

                m_split = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/split", path)
                if m_split:
                    pid, tid = m_split.group(1), m_split.group(2)
                    sid = body["segment_id"]
                    at_sec = float(body["at_timeline_sec"])
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        it = next((x for x in tl.computed_v1_layout() if x["segment"].id == sid), None)
                        if not it:
                            raise FileNotFoundError(f"Segment '{sid}' ikke fundet.")
                        t0, t1 = float(it["timeline_start"]), float(it["timeline_end"])
                        if not (t0 + 0.08 < at_sec < t1 - 0.08):
                            raise ValueError(f"Split-tid {at_sec:.2f}s skal ligge inden for [{t0:.2f}, {t1:.2f}]s.")
                        seg: VideoSegment = it["segment"]
                        split_src = quantize_to_fps(seg.in_sec + (at_sec - t0) * seg.speed, tl.fps)
                        new_seg_id = next_split_segment_id(seg.id, {s.id for s in tl.v1_segments})
                        part_a = seg.model_copy(update={"out_sec": split_src})
                        part_b = seg.model_copy(update={"id": new_seg_id, "in_sec": split_src, "transition_in": "cut"})
                        data = tl.model_dump()
                        pos = next(i for i, s in enumerate(data["v1_segments"]) if s["id"] == sid)
                        data["v1_segments"][pos : pos + 1] = [part_a.model_dump(), part_b.model_dump()]
                        new_tl = Timeline.model_validate(data)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "segments": len(new_tl.v1_segments), "new_segment_id": new_seg_id})
                    return

                m_reord = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/reorder", path)
                if m_reord:
                    pid, tid = m_reord.group(1), m_reord.group(2)
                    order = list(body["order"])
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        by_id = {s.id: s for s in tl.v1_segments}
                        if set(order) != set(by_id.keys()):
                            raise ValueError("order skal matche eksisterende segment-ID'er.")
                        data = tl.model_dump()
                        data["v1_segments"] = [by_id[s].model_dump() for s in order]
                        new_tl = Timeline.model_validate(data)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True})
                    return

                m_add = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/add", path)
                if m_add:
                    pid, tid = m_add.group(1), m_add.group(2)
                    idx = store.load_index(pid)
                    clip = idx.by_id().get(body["clip_id"])
                    if not clip:
                        raise FileNotFoundError(f"Ukendt clip_id '{body['clip_id']}'.")
                    in_s = float(body.get("in_sec", 0.0))
                    out_s = float(body.get("out_sec", min(clip.duration_sec, in_s + 3.0)))
                    with store.timeline_lock(pid, tid):
                        tl = store.load_timeline(pid, tid)
                        new_id = body.get("id") or f"seg_{len(tl.v1_segments) + 1:02d}"
                        seg = VideoSegment(
                            id=new_id, clip_id=clip.clip_id,
                            scene=body.get("scene") or (clip.analysis.location or "Nyt klip"),
                            in_sec=in_s, out_sec=out_s, layout_mode=body.get("layout_mode", "postcard"),
                        )
                        data = tl.model_dump()
                        data["v1_segments"].append(seg.model_dump())
                        new_tl = Timeline.model_validate(data)
                        store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "segment_id": new_id})
                    return

                m_undo = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/undo", path)
                if m_undo:
                    pid, tid = m_undo.group(1), m_undo.group(2)
                    restored = store.undo_timeline(pid, tid)
                    self.send_json({"ok": True, "segments": len(restored.v1_segments), "total_duration_sec": restored.total_duration_sec})
                    return

                m_ingest = re.fullmatch(r"/api/ingest/([^/]+)", path)
                if m_ingest:
                    pid = m_ingest.group(1)
                    root = store.resolve_project_root(pid)
                    store.assert_writable(pid, root / "index" / "clips_index.json", is_edit=False)
                    jid = uuid.uuid4().hex[:12]
                    with JOBS_LOCK:
                        JOBS[jid] = {"id": jid, "status": "running", "stage": "ingest", "done": 0, "total": 1, "message": "Scanner raw/ for nye optagelser...", "result": None, "error": None}

                    def _bg_ingest() -> None:
                        try:
                            res_idx = ingest_directory(
                                root / "raw", root / "proxies", root / "index" / "clips_index.json",
                                processed_dir=root / "processed", merge=True,
                                skip_whisper=bool(body.get("skip_whisper", True)),
                                skip_gemini=bool(body.get("skip_gemini", True)),
                                detect_shots=True,
                            )
                            with JOBS_LOCK:
                                JOBS[jid].update({"status": "done", "done": 1, "message": f"Indekseret {len(res_idx.clips)} klip", "result": {"total_clips": len(res_idx.clips)}})
                        except Exception as exc:
                            with JOBS_LOCK:
                                JOBS[jid].update({"status": "error", "error": str(exc), "message": f"Ingest-fejl: {exc}"})

                    threading.Thread(target=_bg_ingest, daemon=True).start()
                    self.send_json({"ok": True, "job_id": jid})
                    return

                m_qa = re.fullmatch(r"/api/qa/([^/]+)/([^/]+)", path)
                if m_qa:
                    pid, tid = m_qa.group(1), m_qa.group(2)
                    root = store.resolve_project_root(pid)
                    tl = store.load_timeline(pid, tid)
                    idx = store.load_index(pid)
                    sib = store.load_timeline(pid, body["sibling_id"]) if body.get("sibling_id") else None
                    rep = validate_timeline_qa(tl, idx, root, timeline_id=tid, sibling_timeline=sib, cache_root=store.project_cache_root(pid))
                    self.send_json(rep.model_dump())
                    return

                m_beats = re.fullmatch(r"/api/beats/([^/]+)", path)
                if m_beats:
                    pid = m_beats.group(1)
                    root = store.resolve_project_root(pid)
                    ap = resolve_project_path(root, body["audio_path"])
                    self.send_json(analyze_music_profile(ap, target_bpm=float(body.get("target_bpm", 112.0))))
                    return

                m_export = re.fullmatch(r"/api/export/([^/]+)/([^/]+)", path)
                if m_export:
                    pid, tid = m_export.group(1), m_export.group(2)
                    root = store.resolve_project_root(pid)
                    tl = store.load_timeline(pid, tid)
                    idx = store.load_index(pid)
                    xml_p = safe_subpath(root, "exports", f"{slugify(tid)}.fcpxml")
                    otio_p = safe_subpath(root, "exports", f"{slugify(tid)}.otio")
                    srt_p = safe_subpath(root, "exports", f"{slugify(tid)}.srt")
                    store.assert_writable(pid, xml_p, is_edit=False)
                    export_fcpxml(tl, idx, root, xml_p, cache_root=store.project_cache_root(pid))
                    export_otio(tl, idx, root, otio_p, cache_root=store.project_cache_root(pid))
                    export_srt(tl, idx, srt_p)
                    self.send_json({
                        "ok": True,
                        "fcpxml": str(xml_p),
                        "otio": str(otio_p),
                        "srt": str(srt_p),
                        "fcpxml_rel": f"exports/{xml_p.name}",
                        "srt_rel": f"exports/{srt_p.name}",
                    })
                    return

                m_render = re.fullmatch(r"/api/render/([^/]+)/([^/]+)", path)
                if m_render:
                    pid, tid = m_render.group(1), m_render.group(2)
                    root = store.resolve_project_root(pid)
                    tl = store.load_timeline(pid, tid)
                    idx = store.load_index(pid)
                    out_p = safe_subpath(root, "exports", f"{slugify(tid)}.mp4")
                    store.assert_writable(pid, out_p, is_edit=False)
                    target_lufs = float(body["target_lufs"]) if body.get("target_lufs") is not None else None

                    jid = uuid.uuid4().hex[:12]
                    with JOBS_LOCK:
                        JOBS[jid] = {"id": jid, "status": "running", "stage": "init", "done": 0, "total": len(tl.v1_segments), "message": "Starter render...", "result": None, "error": None}

                    def _bg_worker() -> None:
                        def on_prog(stage: str, done: int, total: int, msg: str) -> None:
                            with JOBS_LOCK:
                                JOBS[jid].update({"stage": stage, "done": done, "total": total, "message": msg})
                        try:
                            res = render_timeline(tl, idx, root, out_p, use_cache=True, workers=2, target_lufs=target_lufs, progress_cb=on_prog, cache_root=store.project_cache_root(pid))
                            with JOBS_LOCK:
                                JOBS[jid].update({"status": "done", "message": f"Færdig på {res.elapsed_sec:.1f}s ({res.cache_hits}/{res.segments_total} cache hits)", "result": res.model_dump()})
                        except Exception as exc:
                            with JOBS_LOCK:
                                JOBS[jid].update({"status": "error", "error": str(exc), "message": f"Fejl: {exc}"})

                    threading.Thread(target=_bg_worker, daemon=True).start()
                    self.send_json({"ok": True, "job_id": jid})
                    return

                m_fb = re.fullmatch(r"/api/feedback/([^/]+)/([^/]+)", path)
                if m_fb:
                    pid, tid = m_fb.group(1), m_fb.group(2)
                    root = store.resolve_project_root(pid)
                    fb_path = safe_subpath(root / "edits", f"feedback_{slugify(tid)}.json")
                    store.assert_writable(pid, fb_path, is_edit=True)
                    notes = list(body.get("notes", []))
                    payload = {"version_id": tid, "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "notes": notes}
                    atomic_write_text(fb_path, json.dumps(payload, ensure_ascii=False, indent=2))
                    self.send_json({"ok": True, "file": str(fb_path), "count": len(notes)})
                    return

                self.send_error(HTTPStatus.NOT_FOUND, "Ukendt API-rute")
            except PermissionError as exc:
                self.send_json({"error": str(exc)}, status=403)
            except FileNotFoundError as exc:
                self.send_json({"error": str(exc)}, status=404)
            except (ValueError, KeyError) as exc:
                self.send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=500)

    return CutStudioHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start CutStudio Hybrid Browser Studio UI (127.0.0.1)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--workspace", type=Path, default=None)
    args = parser.parse_args()

    store = create_server_context(args.workspace)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"CutStudio v{__version__} Studio-UI kører på http://{args.host}:{args.port}/ (workspace: {store.workspace_root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLukker CutStudio-server ned...")
        server.server_close()


if __name__ == "__main__":
    main()
