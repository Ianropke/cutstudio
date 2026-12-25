"""Tests for CutStudio v2.1: genoptagelig produktionspipeline & visuel kritiker."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from cutstudio.ingest import ingest_directory
from cutstudio.media_bin import get_ffmpeg_bin
from cutstudio.narrative import NarrativePlan, save_narrative_plan
from cutstudio.pipeline import pipeline_status, run_pipeline
from cutstudio.project_store import ProjectStore
from cutstudio.studio_fabric import BridgeSpanStore, StudioLibrary, sha256_file
from cutstudio.visual_critic import critique_timeline
from tests.conftest import make_synthetic_video


@pytest.fixture(autouse=True)
def _no_real_ollama(monkeypatch):
    # Port 9 (discard) er lukket → tvinger transparent heuristisk fallback i testene.
    monkeypatch.setenv("CUTSTUDIO_OLLAMA_URL", "http://127.0.0.1:9")


def _plan(plan_id: str, project_id: str) -> NarrativePlan:
    return NarrativePlan(
        id=plan_id,
        project_id=project_id,
        title="Pipeline Test",
        fps=25.0,
        acts=[
            {"id": "act1", "title": "Akt 1", "beats": [
                {"id": "b1", "clip_id": "a_roll", "in_sec": 0.0, "out_sec": 2.0},
                {"id": "b2", "clip_id": "a_roll", "in_sec": 2.0, "out_sec": 3.2,
                 "bridge_insert": {"enabled": True}},
            ]},
        ],
    )


def test_pipeline_waits_resumes_and_completes(tmp_path: Path) -> None:
    lib_root = tmp_path / "StudioLibrary"
    StudioLibrary(lib_root).ensure_layout()
    store = ProjectStore(tmp_path / "ws")
    store.create_project("Pipe", project_id="pipe", default_fps=25)
    root = store.resolve_project_root("pipe")
    make_synthetic_video(root / "raw" / "a_roll.mov", 320, 180, 25, 3.5, 440)
    ingest_directory(root / "raw", root / "proxies", root / "index" / "clips_index.json",
                     skip_whisper=True, skip_gemini=True, detect_shots=False)
    save_narrative_plan(store, _plan("p1", "pipe"))

    # Kørsel 1: compile + bridge_export, derefter stop ved await_inserts
    r1 = run_pipeline(store, "pipe", "p1", "master", library_root=lib_root)
    assert r1["status"] == "waiting" and r1["ok"] is False
    assert r1["steps"]["bridge_export"]["status"] == "done"
    assert r1["steps"]["await_inserts"]["status"] == "waiting"
    compile_at = r1["steps"]["compile"]["at"]
    span_id = r1["steps"]["await_inserts"]["pending_spans"][0]

    # Simulér CelStudio-levering af render med matchende varighed (1.2 s @ 25 fps)
    bstore = BridgeSpanStore(lib_root)
    render = tmp_path / "cel" / "insert.mp4"
    make_synthetic_video(render, 1920, 1080, 25, 1.2, 660)
    m = bstore.load_span(span_id)
    m["status"] = "rendered"
    m["delivery"] = {"renderPath": str(render), "renderSha256": sha256_file(render), "fps": 25, "take": "A"}
    bstore.save_span(m)

    # Kørsel 2: genoptager UDEN at kompilere igen, importerer, QA, render, eksport
    r2 = run_pipeline(store, "pipe", "p1", "master", library_root=lib_root)
    assert r2["status"] == "done", r2
    assert r2["steps"]["compile"]["at"] == compile_at  # compile blev ikke gentaget
    assert r2["steps"]["bridge_import"]["status"] == "done"
    assert r2["steps"]["qa"]["status"] == "done" and r2["steps"]["qa"]["attempts"] <= 3
    for fname in ("master.mp4", "master.fcpxml", "master.otio"):
        assert (root / "exports" / fname).exists()
    assert pipeline_status(store, "pipe", "p1", "master")["status"] == "done"

    # Kørsel 3: idempotent no-op
    r3 = run_pipeline(store, "pipe", "p1", "master", library_root=lib_root)
    assert r3["status"] == "done" and r3["steps"]["render"]["at"] == r2["steps"]["render"]["at"]


def test_pipeline_escalates_on_unfixable_qa_with_bounded_retries(tmp_path: Path) -> None:
    lib_root = tmp_path / "StudioLibrary"
    StudioLibrary(lib_root).ensure_layout()
    store = ProjectStore(tmp_path / "ws")
    store.create_project("Pipe", project_id="pipe", default_fps=25)
    root = store.resolve_project_root("pipe")
    make_synthetic_video(root / "raw" / "a_roll.mov", 320, 180, 25, 3.5, 440)
    ingest_directory(root / "raw", root / "proxies", root / "index" / "clips_index.json",
                     skip_whisper=True, skip_gemini=True, detect_shots=False)
    plan = _plan("p2", "pipe")
    plan.library_refs = ["studio://character/findes_ikke"]  # uløselig broken_studio_ref
    plan.acts[0].beats[1].bridge_insert = None
    save_narrative_plan(store, plan)

    res = run_pipeline(store, "pipe", "p2", "master", library_root=lib_root, max_qa_retries=99)
    assert res["status"] == "needs_human_review" and res["needs_human_review"] is True
    assert res["steps"]["qa"]["status"] == "failed"
    assert "broken_studio_ref" in res["steps"]["qa"]["remaining"]
    assert res["steps"]["qa"]["attempts"] <= 3
    assert not (root / "exports" / "master.mp4").exists()  # ingen render efter fejlet QA


def test_visual_critic_heuristic_flags_black_video_and_is_transparent(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "ws")
    store.create_project("Crit", project_id="crit")
    root = store.resolve_project_root("crit")

    black = root / "exports" / "black.mp4"
    black.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([get_ffmpeg_bin(), "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=320x180:r=25:d=2", "-pix_fmt", "yuv420p", str(black)], check=True)
    bad = critique_timeline(store, "crit", "x", mp4_path=black, sample_count=4)
    assert bad["verdict"] == "fail" and bad["needs_human_review"] is True
    assert bad["source"] == "heuristic_fallback" and bad["confidence"] == 0.35
    assert any(i["code"] == "black_frame" for i in bad["issues"])

    good = root / "exports" / "good.mp4"
    make_synthetic_video(good, 320, 180, 25, 2.0, 440)
    ok = critique_timeline(store, "crit", "x", mp4_path=good, sample_count=4)
    assert not any(i["code"] == "black_frame" for i in ok["issues"])
    assert ok["source"] == "heuristic_fallback"

    missing = critique_timeline(store, "crit", "x", mp4_path=root / "exports" / "nope.mp4")
    assert missing["verdict"] == "insufficient_data" and missing["confidence"] is None


def test_critic_rejects_non_local_ollama_and_path_traversal(tmp_path: Path, monkeypatch) -> None:
    from cutstudio.visual_critic import _ollama_url

    for bad_url in (
        "http://evil.example.com:11434",
        "http://localhost.evil.com:11434",
        "http://127.0.0.1@evil.com:11434",
        "http://user:pass@localhost:11434",
        "https://localhost:11434",
    ):
        monkeypatch.setenv("CUTSTUDIO_OLLAMA_URL", bad_url)
        with pytest.raises(ValueError):
            _ollama_url()

    store = ProjectStore(tmp_path / "ws")
    store.create_project("Trav", project_id="trav")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"fake")
    with pytest.raises(ValueError):
        critique_timeline(store, "trav", "x", mp4_path=outside)
    with pytest.raises(ValueError):
        critique_timeline(store, "trav", "x", mp4_path="../../outside.mp4")


def test_critic_ollama_mocked_ok_low_score_and_error_fallback(tmp_path: Path, monkeypatch) -> None:
    import io
    import urllib.request

    store = ProjectStore(tmp_path / "ws")
    store.create_project("Oll", project_id="oll")
    root = store.resolve_project_root("oll")
    good = root / "exports" / "good.mp4"
    make_synthetic_video(good, 320, 180, 25, 2.0, 440)
    monkeypatch.setenv("CUTSTUDIO_OLLAMA_URL", "http://127.0.0.1:11434")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _mock_factory(score: float | None, fail_gen: bool = False):
        def _fake_urlopen(req, timeout=0):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return _FakeResp(json.dumps({"models": [{"name": "llama3.2-vision:latest"}]}).encode("utf-8"))
            if fail_gen:
                raise OSError("boom")
            inner = json.dumps({"score": score, "issues": [{"severity": "warning", "message": "Slightly flat"}]})
            return _FakeResp(json.dumps({"response": inner}).encode("utf-8"))
        return _fake_urlopen

    monkeypatch.setattr(urllib.request, "urlopen", _mock_factory(8.5))
    r_ok = critique_timeline(store, "oll", "x", mp4_path=good, sample_count=2, backend="ollama", min_score=6.0)
    assert r_ok["source"] == "ollama_local" and r_ok["score"] == 8.5 and r_ok["model"] == "llama3.2-vision"

    monkeypatch.setattr(urllib.request, "urlopen", _mock_factory(4.0))
    r_low = critique_timeline(store, "oll", "x", mp4_path=good, sample_count=2, backend="ollama", min_score=6.0)
    assert r_low["verdict"] == "fail" and r_low["needs_human_review"] is True and r_low["score"] == 4.0

    monkeypatch.setattr(urllib.request, "urlopen", _mock_factory(None, fail_gen=True))
    r_fb = critique_timeline(store, "oll", "x", mp4_path=good, sample_count=2, backend="ollama")
    assert r_fb["source"] == "heuristic_fallback" and r_fb["backend_note"]


def test_pipeline_review_escalation_readonly_and_resume_critic(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "ws")
    store.create_project("Rev", project_id="rev", default_fps=25)
    root = store.resolve_project_root("rev")
    make_synthetic_video(root / "raw" / "a_roll.mov", 320, 180, 25, 3.5, 440)
    ingest_directory(root / "raw", root / "proxies", root / "index" / "clips_index.json",
                     skip_whisper=True, skip_gemini=True, detect_shots=False)
    plan = _plan("pr", "rev")
    plan.acts[0].beats[1].bridge_insert = None
    save_narrative_plan(store, plan)

    # First run with run_critic=False marks critic skipped
    r1 = run_pipeline(store, "rev", "pr", "m", run_critic=False)
    assert r1["status"] == "done" and r1["steps"]["critic"]["status"] == "skipped"

    # Re-run with run_critic=True & mocked 'review' verdict -> must NOT stay skipped, must escalate cleanly!
    import cutstudio.visual_critic as vc
    monkeypatch.setattr(vc, "critique_timeline", lambda *a, **kw: {
        "verdict": "review", "source": "heuristic_fallback", "issues": [{"code": "low_contrast"}],
    })
    r2 = run_pipeline(store, "rev", "pr", "m", resume=True, run_critic=True)
    assert r2["status"] == "needs_human_review" and r2["needs_human_review"] is True
    assert r2["steps"]["critic"]["status"] == "review"

    # read_only_edits=True must block pipeline state writes
    cfg_p = root / "project.json"
    cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_data["read_only_edits"] = True
    cfg_p.write_text(json.dumps(cfg_data), encoding="utf-8")
    with pytest.raises(PermissionError):
        run_pipeline(store, "rev", "pr", "m", resume=False)


def test_mcp_pipeline_and_critic_actions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CUTSTUDIO_WORKSPACE", str(tmp_path / "ws"))
    import mcp_server

    store = ProjectStore(tmp_path / "ws")
    store.create_project("M", project_id="mproj", default_fps=25)
    root = store.resolve_project_root("mproj")
    make_synthetic_video(root / "raw" / "a_roll.mov", 320, 180, 25, 3.5, 440)
    ingest_directory(root / "raw", root / "proxies", root / "index" / "clips_index.json",
                     skip_whisper=True, skip_gemini=True, detect_shots=False)
    plan = _plan("p3", "mproj")
    plan.acts[0].beats[1].bridge_insert = None
    save_narrative_plan(store, plan)

    def call(name: str, args: dict) -> dict:
        r = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                       "params": {"name": name, "arguments": args}})["result"]
        assert not r.get("isError"), r
        return json.loads(r["content"][0]["text"])

    run = call("narrative_plan", {"action": "run_pipeline", "projectId": "mproj", "planId": "p3",
                                  "timelineId": "m1", "runCritic": True, "criticBackend": "heuristic"})
    assert run["status"] in ("done", "needs_human_review")
    assert run["steps"]["critic"]["status"] in ("done", "review", "failed")
    st = call("narrative_plan", {"action": "pipeline_status", "projectId": "mproj", "planId": "p3", "timelineId": "m1"})
    assert st["plan_id"] == "p3"
    crit = call("narrative_qa", {"action": "visual_critic", "projectId": "mproj", "timelineId": "m1",
                                 "backend": "heuristic", "minScore": 7.0})
    assert crit["source"] == "heuristic_fallback"
    import os
    prev_prof = os.environ.get("STUDIO_MCP_PROFILE")
    os.environ["STUDIO_MCP_PROFILE"] = "full"
    try:
        tools = {t["name"]: t for t in mcp_server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})["result"]["tools"]}
    finally:
        if prev_prof is None:
            os.environ.pop("STUDIO_MCP_PROFILE", None)
        else:
            os.environ["STUDIO_MCP_PROFILE"] = prev_prof
    assert len(tools) == 39
    assert "minScore" in tools["narrative_qa"]["inputSchema"]["properties"]
