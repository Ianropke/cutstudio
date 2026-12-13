#!/usr/bin/env python3
"""CutStudio Hybrid Browser Studio Server (127.0.0.1) med HTTP Range scrubbing, live QA, segment-edit & async cached render."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import mimetypes
import os
import re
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

from cutstudio.beats import analyze_music_profile
from cutstudio.cache import SegmentCache
from cutstudio.exporters import export_fcpxml, export_otio
from cutstudio.inspect import render_strip_image, resolve_project_path, to_png_bytes
from cutstudio.project_store import ProjectStore, atomic_write_text, safe_subpath, slugify
from cutstudio.qa import validate_timeline_qa
from cutstudio.renderer import render_timeline
from cutstudio.schema import Timeline, VideoSegment, quantize_to_fps
from cutstudio.search import search_clips

STATIC_DIR = ROOT_DIR / "static"
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict] = {}


def create_server_context(workspace_root: Path | None = None) -> ProjectStore:
    ws = (workspace_root or Path(os.environ.get("CUTSTUDIO_WORKSPACE") or ROOT_DIR)).resolve()
    return ProjectStore(ws)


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
        for tl_file in sorted(edits_dir.glob("*.json")):
            if tl_file.name.startswith("feedback_") or tl_file.name.startswith("."):
                continue
            try:
                tl = Timeline.model_validate_json(tl_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            stem = tl_file.stem
            mp4 = exports_dir / f"{stem}.mp4"
            fcpxml = exports_dir / f"{stem}.fcpxml"
            otio = exports_dir / f"{stem}.otio"
            fb_file = edits_dir / f"feedback_{stem}.json"
            fb_notes = []
            if fb_file.exists():
                try:
                    fb_notes = json.loads(fb_file.read_text(encoding="utf-8")).get("notes", [])
                except Exception:
                    pass
            hist_dir = edits_dir / ".history" / stem
            undo_count = len(list(hist_dir.glob("*.json"))) if hist_dir.exists() else 0
            versions.append({
                "id": stem,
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

    cache_stats = SegmentCache(root / ".segment_cache").stats() if (root / ".segment_cache").exists() else {"entries": 0, "size_mb": 0.0}
    return {
        "project": cfg.model_dump(),
        "root": str(root),
        "raw_files_count": raw_count,
        "indexed_clips_count": len(idx.clips),
        "cache": cache_stats,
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
                    self.send_json({"ok": True, "app": "CutStudio", "version": "1.0.0"})
                    return

                if path == "/api/projects":
                    self.send_json({"projects": store.list_projects()})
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

                m_tl = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)", path)
                if m_tl:
                    pid, tid = m_tl.group(1), m_tl.group(2)
                    tl = store.load_timeline(pid, tid)
                    self.send_json({"timeline": tl.model_dump(), "total_duration_sec": tl.total_duration_sec})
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
                    hits = search_clips(idx, query=q or None, orientation=ori or None, limit=50)
                    self.send_json({"count": len(hits), "clips": hits})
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

                # Statisk Studio UI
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
                    if body.get("external_path"):
                        cfg = store.register_external_project(
                            project_id=body.get("id") or body["name"],
                            root_path=Path(body["external_path"]),
                            name=body["name"],
                            description=body.get("description", ""),
                            read_only_edits=bool(body.get("read_only_edits", False)),
                        )
                    else:
                        cfg = store.create_project(
                            name=body["name"],
                            project_id=body.get("id"),
                            description=body.get("description", ""),
                            default_fps=float(body.get("default_fps", 25.0)),
                            default_aspect=body.get("default_aspect", "16:9"),
                        )
                    self.send_json({"ok": True, "project": cfg.model_dump()})
                    return

                m_trim = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/trim", path)
                if m_trim:
                    pid, tid = m_trim.group(1), m_trim.group(2)
                    tl = store.load_timeline(pid, tid)
                    data = tl.model_dump()
                    sid = body["segment_id"]
                    seg = next((s for s in data["v1_segments"] if s["id"] == sid), None)
                    if not seg:
                        raise FileNotFoundError(f"Segment '{sid}' ikke fundet.")
                    for fld in ("in_sec", "out_sec", "speed", "layout_mode", "audio_gain_db", "note", "scene"):
                        if fld in body and body[fld] is not None:
                            seg[fld] = body[fld]
                    new_tl = Timeline.model_validate(data)
                    store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "total_duration_sec": new_tl.total_duration_sec})
                    return

                m_split = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/split", path)
                if m_split:
                    pid, tid = m_split.group(1), m_split.group(2)
                    tl = store.load_timeline(pid, tid)
                    sid = body["segment_id"]
                    at_sec = float(body["at_timeline_sec"])
                    it = next((x for x in tl.computed_v1_layout() if x["segment"].id == sid), None)
                    if not it:
                        raise FileNotFoundError(f"Segment '{sid}' ikke fundet.")
                    t0, t1 = float(it["timeline_start"]), float(it["timeline_end"])
                    if not (t0 + 0.08 < at_sec < t1 - 0.08):
                        raise ValueError(f"Split-tid {at_sec:.2f}s skal ligge inden for [{t0:.2f}, {t1:.2f}]s.")
                    seg: VideoSegment = it["segment"]
                    split_src = quantize_to_fps(seg.in_sec + (at_sec - t0) * seg.speed, tl.fps)
                    part_a = seg.model_copy(update={"out_sec": split_src})
                    part_b = seg.model_copy(update={"id": f"{seg.id}_b", "in_sec": split_src, "transition_in": "cut"})
                    data = tl.model_dump()
                    pos = next(i for i, s in enumerate(data["v1_segments"]) if s["id"] == sid)
                    data["v1_segments"][pos : pos + 1] = [part_a.model_dump(), part_b.model_dump()]
                    new_tl = Timeline.model_validate(data)
                    store.save_timeline(pid, tid, new_tl, snapshot=True)
                    self.send_json({"ok": True, "segments": len(new_tl.v1_segments)})
                    return

                m_reord = re.fullmatch(r"/api/timeline/([^/]+)/([^/]+)/segment/reorder", path)
                if m_reord:
                    pid, tid = m_reord.group(1), m_reord.group(2)
                    tl = store.load_timeline(pid, tid)
                    by_id = {s.id: s for s in tl.v1_segments}
                    order = list(body["order"])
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
                    tl = store.load_timeline(pid, tid)
                    idx = store.load_index(pid)
                    clip = idx.by_id().get(body["clip_id"])
                    if not clip:
                        raise FileNotFoundError(f"Ukendt clip_id '{body['clip_id']}'.")
                    in_s = float(body.get("in_sec", 0.0))
                    out_s = float(body.get("out_sec", min(clip.duration_sec, in_s + 3.0)))
                    new_id = body.get("id") or f"seg_{len(tl.v1_segments) + 1:02d}"
                    seg = VideoSegment(
                        id=new_id,
                        clip_id=clip.clip_id,
                        scene=body.get("scene") or (clip.analysis.location or "Nyt klip"),
                        in_sec=in_s,
                        out_sec=out_s,
                        layout_mode=body.get("layout_mode", "postcard"),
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

                m_qa = re.fullmatch(r"/api/qa/([^/]+)/([^/]+)", path)
                if m_qa:
                    pid, tid = m_qa.group(1), m_qa.group(2)
                    root = store.resolve_project_root(pid)
                    tl = store.load_timeline(pid, tid)
                    idx = store.load_index(pid)
                    sib = store.load_timeline(pid, body["sibling_id"]) if body.get("sibling_id") else None
                    rep = validate_timeline_qa(tl, idx, root, timeline_id=tid, sibling_timeline=sib)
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
                    store.assert_writable(pid, xml_p, is_edit=False)
                    export_fcpxml(tl, idx, root, xml_p)
                    export_otio(tl, idx, root, otio_p)
                    self.send_json({"ok": True, "fcpxml": str(xml_p), "otio": str(otio_p)})
                    return

                m_render = re.fullmatch(r"/api/render/([^/]+)/([^/]+)", path)
                if m_render:
                    pid, tid = m_render.group(1), m_render.group(2)
                    root = store.resolve_project_root(pid)
                    tl = store.load_timeline(pid, tid)
                    idx = store.load_index(pid)
                    out_p = safe_subpath(root, "exports", f"{slugify(tid)}.mp4")
                    store.assert_writable(pid, out_p, is_edit=False)

                    jid = uuid.uuid4().hex[:12]
                    with JOBS_LOCK:
                        JOBS[jid] = {"id": jid, "status": "running", "stage": "init", "done": 0, "total": len(tl.v1_segments), "message": "Starter render...", "result": None, "error": None}

                    def _bg_worker() -> None:
                        def on_prog(stage: str, done: int, total: int, msg: str) -> None:
                            with JOBS_LOCK:
                                JOBS[jid].update({"stage": stage, "done": done, "total": total, "message": msg})
                        try:
                            res = render_timeline(tl, idx, root, out_p, use_cache=True, workers=2, progress_cb=on_prog)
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
                    payload = {
                        "version_id": tid,
                        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "notes": notes,
                    }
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
    print(f"CutStudio Studio-UI kører på http://{args.host}:{args.port}/ (workspace: {store.workspace_root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLukker CutStudio-server ned...")
        server.server_close()


if __name__ == "__main__":
    main()
