"""Tests for CutStudio HTTP Studio-API (GET state, trim/split/undo, QA, async render job, path traversal)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from cutstudio.ingest import ingest_directory
from cutstudio.project_store import ProjectStore
from cutstudio.schema import Timeline, VideoSegment
from server import make_handler
from tests.conftest import make_synthetic_video


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _req(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with _NO_PROXY_OPENER.open(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_http_studio_api_lifecycle(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project("HTTP Film", project_id="http_film")
    root = store.resolve_project_root("http_film")
    make_synthetic_video(root / "raw" / "shot_1.mov", 320, 180, 25, 2.4, 440)
    ingest_directory(root / "raw", root / "proxies", root / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    tl = Timeline(
        name="demo",
        version="v01",
        v1_segments=[VideoSegment(id="seg_01", clip_id="shot_1", in_sec=0.0, out_sec=2.0)],
    )
    store.save_timeline("http_film", "demo_v01", tl, snapshot=False)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        code, health = _req(f"{base}/api/health")
        assert code == 200 and health["ok"]

        _, st = _req(f"{base}/api/state?project=http_film")
        assert st["indexed_clips_count"] == 1
        assert st["versions"][0]["id"] == "demo_v01"

        # Split ved 1.0s
        _, split_res = _req(
            f"{base}/api/timeline/http_film/demo_v01/segment/split",
            method="POST",
            body={"segment_id": "seg_01", "at_timeline_sec": 1.0},
        )
        assert split_res["segments"] == 2

        # QA check
        _, qa = _req(f"{base}/api/qa/http_film/demo_v01", method="POST", body={})
        assert "issues" in qa

        # Async cached render
        _, job_resp = _req(f"{base}/api/render/http_film/demo_v01", method="POST", body={})
        jid = job_resp["job_id"]
        for _ in range(40):
            _, job = _req(f"{base}/api/jobs/{jid}")
            if job["status"] in ("done", "error"):
                break
            time.sleep(0.25)
        assert job["status"] == "done"
        assert Path(job["result"]["out_mp4"]).exists()

        # Undo tilbage til 1 segment
        _, undo_res = _req(f"{base}/api/timeline/http_film/demo_v01/undo", method="POST", body={})
        assert undo_res["segments"] == 1

        # Feedback
        _, fb = _req(
            f"{base}/api/feedback/http_film/demo_v01",
            method="POST",
            body={"notes": [{"time_sec": 0.5, "clip_id": "seg_01", "category": "timing", "text": "Godt smil"}]},
        )
        assert fb["count"] == 1

        # Path traversal afvises
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _req(f"{base}/media/http_film/exports/../../etc/passwd")
        assert exc_info.value.code == 400

        # v1.1 & v1.2 endpoints: /api/system, /api/fingerprint, clone, music, waveform, title, preset, anchor, thumb, ingest
        _, sys_info = _req(f"{base}/api/system")
        from cutstudio import __version__
        assert sys_info["version"] == __version__

        _, fp1 = _req(f"{base}/api/fingerprint?project=http_film")
        _, cloned = _req(
            f"{base}/api/timeline/http_film/create",
            method="POST",
            body={"clone_from": "demo_v01", "timeline_id": "demo_v02"},
        )
        assert cloned["timeline_id"] == "demo_v02"

        from tests.conftest import make_music_with_leading_silence
        make_music_with_leading_silence(root / "raw" / "bgm.m4a", silence_sec=1.5, music_sec=2.0)
        _, aud_files = _req(f"{base}/api/audio-files/http_film")
        assert "raw/bgm.m4a" in aud_files["files"]

        _, m_res = _req(
            f"{base}/api/timeline/http_film/demo_v02/music",
            method="POST",
            body={"source_path": "raw/bgm.m4a", "in_sec": 1.5, "gain_db": -6.0, "auto_duck": True},
        )
        assert m_res["keyframes"] >= 1

        _, t_res = _req(
            f"{base}/api/timeline/http_film/demo_v02/title",
            method="POST",
            body={"title": "København", "start_sec": 0.0, "duration_sec": 2.0},
        )
        assert t_res["card_id"] == "title_01"

        # Nyeste version demo_v02 skal ligge øverst og have needs_render=True
        _, st2 = _req(f"{base}/api/state?project=http_film")
        assert st2["versions"][0]["id"] == "demo_v02"
        assert st2["versions"][0]["needs_render"] is True
        assert st2["fingerprint"] != fp1["fingerprint"]

        # Waveform endpoint + isolation i .thumb_cache/
        _, wf_res = _req(f"{base}/api/waveform/http_film/demo_v02?points=80")
        assert wf_res["has_music"] is True
        assert len(wf_res["peaks"]) == 80
        assert (tmp_path / ".thumb_cache" / "http_film").is_dir()

        # Trim med VFX/farve + style preset + anchor frame + export m/SRT
        _, trim_vfx = _req(
            f"{base}/api/timeline/http_film/demo_v02/segment/trim",
            method="POST",
            body={"segment_id": "seg_01", "gamma": 1.15, "brightness": 0.06, "stabilize": False},
        )
        assert trim_vfx["ok"] is True

        _, preset_res = _req(
            f"{base}/api/timeline/http_film/demo_v02/preset",
            method="POST",
            body={"preset": "wes_anderson_postcard", "segment_ids": ["seg_01"]},
        )
        assert preset_res["updated_ids"] == ["seg_01"]

        _, anchor_res = _req(
            f"{base}/api/inspect/http_film/anchor",
            method="POST",
            body={"clip_id": "shot_1", "time_sec": 0.4},
        )
        assert anchor_res["ok"] is True and len(anchor_res["lighting"]["paletteHex"]) >= 1
        assert (root / anchor_res["rel_path"]).exists()

        _, exp_res = _req(f"{base}/api/export/http_film/demo_v02", method="POST", body={})
        assert exp_res["ok"] and Path(exp_res["srt"]).exists()

        # Thumbnail-endpoint returnerer JPEG bytes
        with _NO_PROXY_OPENER.open(f"{base}/api/thumb/http_film/shot_1?t=0.5", timeout=10) as resp:
            assert resp.status == 200
            assert resp.read(2) == b"\xff\xd8"

        # Baggrunds-ingest via /api/ingest
        _, ing_job = _req(f"{base}/api/ingest/http_film", method="POST", body={})
        for _ in range(120):
            _, ij = _req(f"{base}/api/jobs/{ing_job['job_id']}")
            if ij["status"] in ("done", "error"):
                break
            time.sleep(0.2)
        assert ij["status"] == "done" and ij["result"]["total_clips"] >= 1
    finally:
        srv.shutdown()
        srv.server_close()
