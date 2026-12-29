"""Tests for CutStudio v2.0 (Phase 3 — Narrative Editing, Dialogue/B-Roll, Batch Bridge & NLE Parity)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from cutstudio.bridge import bridge_batch_status, export_bridge_batch, import_bridge_batch
from cutstudio.exporters import export_fcpxml, export_otio
from cutstudio.ingest import ingest_directory
from cutstudio.media_bin import get_ffprobe_bin
from cutstudio.narrative import (
    NarrativePlan,
    compile_narrative_timeline,
    load_narrative_plan,
    save_narrative_plan,
)
from cutstudio.narrative_qa import auto_fix_narrative_qa, validate_narrative_qa
from cutstudio.project_store import ProjectStore
from cutstudio.renderer import render_timeline
from cutstudio.schema import AudioClip, CropBox, Timeline, TranscriptSegment, VideoSegment
from cutstudio.studio_fabric import BridgeSpanStore, StudioLibrary, sha256_file
from cutstudio.transcript_edit import cover_segment_with_broll, extract_dialogue_wav
from tests.conftest import make_music_with_leading_silence, make_synthetic_video


def _probe_video_meta(mp4_path: Path) -> dict:
    proc = subprocess.run(
        [
            get_ffprobe_bin(), "-v", "error",
            "-show_entries", "stream=codec_type,r_frame_rate:format=duration",
            "-of", "json", str(mp4_path),
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    v = next(s for s in streams if s.get("codec_type") == "video")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    num, den = v["r_frame_rate"].split("/")
    return {
        "fps": round(float(num) / float(den), 3),
        "duration": float((data.get("format") or {}).get("duration") or 0.0),
        "has_audio": a is not None,
    }


def _snapshot_tree(folder: Path) -> dict[str, tuple[int, str]]:
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, sha256_file(p))
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def _assert_rational_frame_aligned(val: str, fps: int) -> None:
    if val == "0s":
        return
    assert val.endswith("s"), f"Invalid FCPXML time string: {val}"
    frac = Fraction(val[:-1])
    frames = frac * fps
    assert frames.denominator == 1, f"Timestamp {val} is not frame-aligned for {fps} fps (frames={frames})"


def test_narrative_flow_broll_idempotency_and_raw_immutability(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    lib_root = tmp_path / "StudioLibrary"
    lib = StudioLibrary(lib_root)
    lib.upsert("character", {"id": "pooja", "name": "Pooja"})
    lib.upsert("location", {"id": "rosenborg", "name": "Rosenborg"})
    lib.upsert("style_preset", {"id": "toscana_film", "name": "Toscana Film", "cameraFps": 30})

    store = ProjectStore(ws)
    store.create_project("Narrative Doc", project_id="doc30", default_fps=30, default_aspect="16:9")
    root = store.resolve_project_root("doc30")
    raw = root / "raw"

    make_synthetic_video(raw / "a_roll.mov", 320, 180, 30, 3.2, 440)
    make_synthetic_video(raw / "b_roll.mov", 320, 180, 30, 2.4, 520)
    music_p = root / "processed" / "bgm.m4a"
    make_music_with_leading_silence(music_p, silence_sec=1.5, music_sec=6.0)

    raw_before = _snapshot_tree(raw)

    idx = ingest_directory(raw, root / "proxies", root / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)
    for c in idx.clips:
        if c.clip_id == "a_roll":
            c.transcript = [
                TranscriptSegment(start_sec=0.1, end_sec=1.4, text="Det hele startede med et smil."),
                TranscriptSegment(start_sec=1.5, end_sec=2.9, text="Derfor skal vi giftes i Toscana."),
            ]
    store.save_index("doc30", idx)

    # Idempotent dialogue WAV extraction check
    a_clip = idx.by_id()["a_roll"]
    dlg1, _ = extract_dialogue_wav(root, a_clip, 0.2, 2.0, store=store, project_id="doc30")
    dlg1_mtime = (root / dlg1).stat().st_mtime_ns
    dlg2, _ = extract_dialogue_wav(root, a_clip, 0.2, 2.0, store=store, project_id="doc30")
    assert dlg1 == dlg2 and dlg1.startswith("processed/dialogue/")
    assert (root / dlg1).stat().st_mtime_ns == dlg1_mtime

    plan = NarrativePlan(
        id="trailer",
        project_id="doc30",
        title="Pooja & Ian Trailer",
        fps=30.0,
        aspect_ratio="16:9",
        music_source_path="processed/bgm.m4a",
        audio_start_offset_ms=1500,
        planned_silent_tail_sec=0.4,
        library_refs=["studio://character/pooja", "studio://location/rosenborg"],
        acts=[
            {
                "id": "act1",
                "title": "Setup",
                "beats": [
                    {
                        "id": "b1",
                        "title": "Opening Smil",
                        "role": "setup",
                        "clip_id": "a_roll",
                        "in_sec": 0.0,
                        "out_sec": 2.4,
                        "b_roll": {"clip_id": "b_roll", "in_sec": 0.0, "cover_offset_sec": 0.6, "cover_duration_sec": 1.0},
                    }
                ],
            },
            {
                "id": "act2",
                "title": "Turn & Payoff",
                "beats": [
                    {
                        "id": "b2",
                        "title": "Slow-mo Turn",
                        "role": "turn",
                        "clip_id": "a_roll",
                        "in_sec": 1.6,
                        "out_sec": 2.6,
                        "speed": 0.5,
                        "bridge_insert": {"enabled": True, "style_preset_ref": "studio://style_preset/toscana_film"},
                    }
                ],
            },
        ],
    )
    save_narrative_plan(store, plan)
    comp = compile_narrative_timeline(store, "doc30", "trailer", "master_30")
    assert comp["ok"] and comp["fps"] == 30.0 and comp["dialogue_clips"] == 1

    tl = store.load_timeline("doc30", "master_30")
    # Every V1 piece covering B-roll dialogue MUST have use_source_audio=False!
    broll_family = [s for s in tl.v1_segments if s.id.startswith("act1_b1")]
    assert len(broll_family) == 3  # _a, _broll, _tail
    assert all(not s.use_source_audio for s in broll_family)
    assert tl.a1_voiceover[0].fade_in_sec >= 0.015 and tl.a1_voiceover[0].fade_out_sec >= 0.015

    # Simulate an existing bridge render on act2_b2 and verify compile_narrative_timeline preserves it + creates Undo snapshot
    dummy_ov = root / "processed" / "bridges" / "dummy.mp4"
    dummy_ov.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_video(dummy_ov, 320, 180, 30, 2.0, 440)
    data = tl.model_dump()
    data["v1_segments"][-1]["bridge_span_id"] = "keep_me_span"
    data["v1_segments"][-1]["video_override"] = "processed/bridges/dummy.mp4"
    data["v1_segments"][-1]["video_override_is_timeline_speed"] = True
    store.save_timeline("doc30", "master_30", Timeline.model_validate(data), snapshot=False)

    recomp = compile_narrative_timeline(store, "doc30", "trailer", "master_30", preserve_bridges=True)
    assert recomp["snapshot_saved"] is True and recomp["preserved_bridges"] == 1
    tl_after = store.load_timeline("doc30", "master_30")
    assert tl_after.v1_segments[-1].bridge_span_id == "keep_me_span"
    assert tl_after.v1_segments[-1].video_override == "processed/bridges/dummy.mp4"

    # Undo restores previous snapshot cleanly
    undone = store.undo_timeline("doc30", "master_30")
    assert len(undone.v1_segments) == len(tl_after.v1_segments)

    # Render master 30 fps MP4
    mp4_out = root / "exports" / "master_30.mp4"
    rr = render_timeline(tl_after, idx, root, mp4_out, use_cache=True)
    assert rr.out_mp4 and mp4_out.exists()
    meta = _probe_video_meta(mp4_out)
    assert meta["fps"] == 30.0 and meta["has_audio"] is True

    # Export FCPXML + OTIO + verify raw/ untouched
    xml_p = export_fcpxml(tl_after, idx, root, root / "exports" / "master_30.fcpxml")
    otio_p = export_otio(tl_after, idx, root, root / "exports" / "master_30.otio")
    assert "processed/dialogue/" in xml_p.read_text(encoding="utf-8")
    assert "processed/dialogue/" in otio_p.read_text(encoding="utf-8")
    assert _snapshot_tree(raw) == raw_before


def test_batch_bridge_roundtrip_speed_partial_and_cache_invalidation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    lib_root = tmp_path / "StudioLibrary"
    store = ProjectStore(ws)
    store.create_project("Batch Bridge", project_id="bproj", default_fps=25)
    root = store.resolve_project_root("bproj")
    raw = root / "raw"

    make_synthetic_video(raw / "clip1.mov", 320, 180, 25, 3.0, 440)
    make_synthetic_video(raw / "clip2.mov", 320, 180, 25, 3.0, 550)
    make_synthetic_video(raw / "clip3.mov", 320, 180, 25, 3.0, 660)
    idx = ingest_directory(raw, root / "proxies", root / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    tl = Timeline(
        name="BatchTest",
        fps=25.0,
        aspect_ratio="16:9",
        v1_segments=[
            VideoSegment(id="seg_override_0", clip_id="clip1", in_sec=0.0, out_sec=1.2, speed=1.0),
            VideoSegment(id="seg_keep", clip_id="clip2", in_sec=0.0, out_sec=1.2, speed=1.0),
            VideoSegment(id="seg_slowmo", clip_id="clip3", in_sec=0.4, out_sec=1.4, speed=0.5),  # 2.0s timeline dur!
        ],
    )
    store.save_timeline("bproj", "main", tl, snapshot=False)

    # Pre-render with cache so all 3 segments populate .segment_cache
    r1 = render_timeline(tl, idx, root, root / "exports" / "pre.mp4", use_cache=True)
    assert r1.cache_misses == 3

    exp_b = export_bridge_batch(store, "bproj", "main", segment_ids=["seg_override_0", "seg_slowmo"], library_root=lib_root)
    assert exp_b["exportedCount"] == 2

    bstore = BridgeSpanStore(lib_root)
    st1 = bridge_batch_status(store, "bproj", "main", library_root=lib_root)
    assert st1["total"] == 2 and st1["counts"]["pending"] == 2 and not st1["allImported"]

    # Render ONLY span 0 first and verify partial batch import behavior
    cel_dir = tmp_path / "cel_renders"
    cel_dir.mkdir()
    r_ov0 = cel_dir / "ov0.mp4"
    make_synthetic_video(r_ov0, 1920, 1080, 25, 1.2, 440)
    m0 = bstore.load_span("bproj_main_seg_override_0")
    m0["status"] = "rendered"
    m0["delivery"] = {"renderPath": str(r_ov0), "renderSha256": sha256_file(r_ov0), "fps": 25, "take": "A"}
    bstore.save_span(m0)

    # allow_partial=False blocks cleanly when span 1 is pending
    try:
        import_bridge_batch(store, "bproj", "main", library_root=lib_root, allow_partial=False)
        raise AssertionError("Expected ValueError for partial batch with allow_partial=False")
    except ValueError:
        pass

    # allow_partial=True imports span 0 cleanly and skips span 1
    part = import_bridge_batch(store, "bproj", "main", library_root=lib_root, allow_partial=True)
    assert part["importedCount"] == 1 and part["skippedPendingCount"] == 1
    assert len(part["invalidatedCacheKeys"]) >= 1

    # Deliver span 1 (2.0s already slowed down to match seg_slowmo's 2.0s timeline_duration)
    r_slow = cel_dir / "slow2s.mp4"
    make_synthetic_video(r_slow, 1920, 1080, 25, 2.0, 660)
    m1 = bstore.load_span("bproj_main_seg_slowmo")
    m1["status"] = "rendered"
    m1["delivery"] = {"renderPath": str(r_slow), "renderSha256": sha256_file(r_slow), "fps": 25, "take": "B"}
    bstore.save_span(m1)

    fin = import_bridge_batch(store, "bproj", "main", library_root=lib_root, allow_partial=True)
    assert fin["importedCount"] == 1 and fin["alreadyImportedCount"] == 1 and fin["skippedPendingCount"] == 0

    st2 = bridge_batch_status(store, "bproj", "main", library_root=lib_root)
    assert st2["allImported"] is True

    # Re-render: untouched seg_keep MUST hit .segment_cache while the 2 overridden segments re-render (4.4s total, no double-speeding!)
    tl2 = store.load_timeline("bproj", "main")
    r2 = render_timeline(tl2, idx, root, root / "exports" / "post.mp4", use_cache=True)
    assert r2.cache_hits == 1 and r2.cache_misses == 2
    meta = _probe_video_meta(root / "exports" / "post.mp4")
    assert abs(meta["duration"] - 4.4) < 0.12, f"Expected 1.2 + 1.2 + 2.0 = 4.4s without double-speeding, got {meta['duration']}"


def test_narrative_qa_mute_music_and_bounded_autofix(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    lib_root = tmp_path / "StudioLibrary"
    StudioLibrary(lib_root).ensure_layout()
    store = ProjectStore(ws)
    store.create_project("QA Doc", project_id="qadoc", default_fps=25)
    root = store.resolve_project_root("qadoc")
    raw = root / "raw"

    # Silent video clip (has_audio=False) to trigger deterministic dead_air_gap when muted music is on
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=#223344:s=320x180:r=25:d=4.0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(raw / "silent_clip.mov"),
    ]
    subprocess.run(cmd, check=True)
    make_synthetic_video(raw / "talk_clip.mov", 320, 180, 25, 3.0, 440)
    music_p = root / "processed" / "bgm.m4a"
    make_music_with_leading_silence(music_p, silence_sec=0.0, music_sec=4.0)

    idx = ingest_directory(raw, root / "proxies", root / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)

    # Timeline with injected errors: flash_frame, dead_air_gap (masked ONLY if muted music were falsely counted),
    # unresolved_bridge_span, audio_clipping_risk, broken_studio_ref
    tl_bad = Timeline(
        name="QA",
        fps=25.0,
        mute_music_track_on_export=True,
        auto_duck_music_db=0.0,
        v1_segments=[
            VideoSegment(id="s_flash", clip_id="talk_clip", in_sec=0.0, out_sec=0.08, audio_gain_db=15.0, library_refs=["studio://character/missing_id"]),
            VideoSegment(id="s_dead", clip_id="silent_clip", in_sec=0.0, out_sec=2.0, use_source_audio=False, bridge_span_id="nonexistent_span"),
        ],
        a3_music=[
            AudioClip(id="bgm", source_path="processed/bgm.m4a", timeline_start_sec=0.0, in_sec=0.0, out_sec=2.0, gain_db=14.0),
        ],
    )
    store.save_timeline("qadoc", "qa_tl", tl_bad, snapshot=False)

    rep1 = validate_narrative_qa(store, "qadoc", "qa_tl", library_root=lib_root)
    assert not rep1["ok"]
    codes1 = {i["code"] for i in rep1["issues"]}
    assert "flash_frame" in codes1
    assert "dead_air_gap" in codes1  # Muted music MUST NOT mask dead air!
    assert "unresolved_bridge_span" in codes1
    assert "broken_studio_ref" in codes1
    assert "audio_clipping_risk" in codes1  # From s_flash (+15dB)
    # Specifically verify muted a3_music ("bgm") itself did NOT trigger unducked_vo or high_gain
    bgm_errors = [i for i in rep1["issues"] if i.get("target_id") == "bgm"]
    assert not bgm_errors, f"Muted music must not produce false audio errors: {bgm_errors}"

    fix_res = auto_fix_narrative_qa(store, "qadoc", "qa_tl", library_root=lib_root, max_retries=99)
    assert fix_res["max_retries"] == 3 and fix_res["attempts"] <= 3
    assert fix_res["needs_human_review"] is True and fix_res["escalated"] is True
    rem_codes = {i["code"] for i in fix_res["remaining_errors"]}
    assert "flash_frame" not in rem_codes and "audio_clipping_risk" not in rem_codes
    assert "unresolved_bridge_span" in rem_codes and "broken_studio_ref" in rem_codes


def test_frame_aligned_fcpxml_and_otio_across_24_25_30_fps(tmp_path: Path) -> None:
    for fps in (24, 25, 30):
        sub = tmp_path / f"proj_{fps}"
        store = ProjectStore(sub)
        store.create_project(f"P{fps}", project_id=f"p{fps}", default_fps=fps)
        root = store.resolve_project_root(f"p{fps}")
        raw = root / "raw"

        make_synthetic_video(raw / "src.mov", 320, 180, fps, 4.0, 440)
        ov0 = root / "processed" / "bridges" / "seg0_ov.mp4"
        ov1 = root / "processed" / "bridges" / "seg1_ov.mp4"
        make_synthetic_video(ov0, 320, 180, fps, 1.0, 440)
        make_synthetic_video(ov1, 320, 180, fps, 2.0, 440)
        bgm = root / "processed" / "bgm.m4a"
        make_music_with_leading_silence(bgm, silence_sec=0.5, music_sec=4.0)

        idx = ingest_directory(raw, root / "proxies", root / "index" / "clips_index.json", skip_whisper=True, skip_gemini=True, detect_shots=False)
        dlg_rel, _ = extract_dialogue_wav(root, idx.by_id()["src"], 0.0, 1.0, store=store, project_id=f"p{fps}")

        tl = Timeline(
            name=f"NLE_{fps}",
            fps=float(fps),
            audio_start_offset_ms=500,
            mute_music_track_on_export=True,
            planned_silent_tail_sec=0.5,
            v1_segments=[
                # Seg 0 has video_override starting at 0s even though seg.in_sec=1.0 -> tests anchor_start fix!
                VideoSegment(
                    id="seg0", clip_id="src", in_sec=1.0, out_sec=2.0, use_source_audio=False,
                    video_override="processed/bridges/seg0_ov.mp4", video_override_offset_sec=1.0, video_override_is_timeline_speed=True,
                ),
                # Seg 1 has speed=0.5 override -> NO timeMap/LinearTimeWarp!
                VideoSegment(
                    id="seg1", clip_id="src", in_sec=0.0, out_sec=1.0, speed=0.5, use_source_audio=False,
                    video_override="processed/bridges/seg1_ov.mp4", video_override_offset_sec=0.0, video_override_is_timeline_speed=True,
                ),
            ],
            a1_voiceover=[AudioClip(id="dlg0", source_path=dlg_rel, timeline_start_sec=0.0, in_sec=0.0, out_sec=1.0, fade_in_sec=0.025, fade_out_sec=0.025)],
            a3_music=[AudioClip(id="bgm", source_path="processed/bgm.m4a", timeline_start_sec=0.0, in_sec=0.0)],
        )
        xml_p = export_fcpxml(tl, idx, root, root / "exports" / f"out_{fps}.fcpxml")
        otio_p = export_otio(tl, idx, root, root / "exports" / f"out_{fps}.otio")

        xml_root = ET.fromstring(xml_p.read_text(encoding="utf-8").split("<!DOCTYPE fcpxml>\n", 1)[1])
        fmt = xml_root.find(".//format")
        assert fmt is not None and fmt.attrib["frameDuration"] == f"1/{fps}s"

        # Every spine/connected asset-clip RationalTime must align to integer frames at fps
        for el in xml_root.findall(".//asset-clip"):
            for attr in ("offset", "start", "duration"):
                if attr in el.attrib:
                    _assert_rational_frame_aligned(el.attrib[attr], fps)
        # No <timeMap> on video_override_is_timeline_speed seg1
        seg1_el = next(el for el in xml_root.findall("./library/event/project/sequence/spine/asset-clip") if el.attrib["name"].startswith("seg1"))
        assert seg1_el.find("./timeMap") is None, "Double-speeding timeMap found on video_override_is_timeline_speed segment!"
        # Muted music disabled cleanly & offset=0s (because seg0 v_src_start == 0s, NOT seg0.in_sec == 1s!)
        bgm_el = next(el for el in xml_root.findall(".//asset-clip") if el.attrib.get("name") == "bgm")
        assert bgm_el.attrib.get("enabled") == "0" and bgm_el.attrib["offset"] == "0s"
        dlg_el = next(el for el in xml_root.findall(".//asset-clip") if el.attrib.get("name") == "dlg0")
        assert dlg_el.attrib["offset"] == "0s"

        otio_doc = json.loads(otio_p.read_text(encoding="utf-8"))
        assert otio_doc["metadata"]["cutstudio"]["fps"] == float(fps)
        v1_clips = otio_doc["tracks"]["children"][0]["children"]
        assert v1_clips[1]["effects"] == [], "Double-speeding LinearTimeWarp found in OTIO!"
        a1_clips = otio_doc["tracks"]["children"][1]["children"]
        assert any("processed/dialogue/" in c["media_reference"]["target_url"] for c in a1_clips if c["OTIO_SCHEMA"] == "Clip.2")


def test_mcp_stdio_v20_narrative_and_packaging_hygiene(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    lib_root = tmp_path / "StudioLibrary"
    StudioLibrary(lib_root).upsert("character", {"id": "ian", "name": "Ian"})

    proj_dir = ws / "projects" / "mcp20"
    make_synthetic_video(proj_dir / "raw" / "a_roll.mov", 320, 180, 25, 3.0, 440)
    make_synthetic_video(proj_dir / "raw" / "b_roll.mov", 320, 180, 25, 2.0, 520)

    # Save transcript directly after ingest via MCP
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "ingest_media", "arguments": {"projectId": "mcp20", "skipWhisper": True, "skipGemini": True, "detectShots": False},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "narrative_plan",
            "arguments": {
                "action": "create",
                "projectId": "mcp20",
                "plan": {
                    "id": "p_main",
                    "title": "MCP V2 Narrative",
                    "fps": 25,
                    "acts": [{"id": "a1", "title": "Opening", "beats": [
                        {"id": "b1", "clip_id": "a_roll", "in_sec": 0.0, "out_sec": 2.0, "bridge_insert": {"enabled": True}},
                    ]}],
                },
            },
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "narrative_plan", "arguments": {"action": "compile_timeline", "projectId": "mcp20", "planId": "p_main", "timelineId": "tl_main"},
        }},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "dialogue_edit",
            "arguments": {"action": "cover_with_broll", "projectId": "mcp20", "timelineId": "tl_main", "segmentId": "a1_b1", "brollClipId": "b_roll", "coverOffsetSec": 0.6},
        }},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "bridge_span",
            "arguments": {"action": "batch_export", "projectId": "mcp20", "timelineId": "tl_main", "segmentIds": ["a1_b1_broll"], "libraryRoot": str(lib_root)},
        }},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
            "name": "bridge_span",
            "arguments": {"action": "batch_status", "projectId": "mcp20", "timelineId": "tl_main", "libraryRoot": str(lib_root)},
        }},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
            "name": "narrative_qa",
            "arguments": {"action": "validate", "projectId": "mcp20", "timelineId": "tl_main", "libraryRoot": str(lib_root)},
        }},
    ]
    payload = "\n".join(json.dumps(m) for m in msgs) + "\n"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "mcp_server.py")],
        input=payload,
        env={**os.environ, "CUTSTUDIO_ROOT": str(repo_root), "CUTSTUDIO_WORKSPACE": str(ws), "STUDIO_MCP_PROFILE": "full"},
        capture_output=True, text=True, timeout=90,
    )
    assert proc.returncode == 0, f"MCP stderr: {proc.stderr}"
    resps = {r["id"]: r for r in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip())}

    from cutstudio import __version__
    assert resps[1]["result"]["serverInfo"]["version"] == __version__
    tools = {t["name"] for t in resps[2]["result"]["tools"]}
    assert len(tools) == 45
    assert {"narrative_plan", "dialogue_edit", "narrative_qa", "bridge_span"} <= tools

    for rid in (3, 4, 5, 6, 7, 8, 9):
        assert not resps[rid]["result"].get("isError"), f"Call id={rid} failed: {resps[rid]}"

    cov = json.loads(resps[6]["result"]["content"][0]["text"])
    assert cov["ok"] and cov["v1_source_audio_disabled"] is True
    bexp = json.loads(resps[7]["result"]["content"][0]["text"])
    assert bexp["ok"] and bexp["exportedCount"] == 1
    bst = json.loads(resps[8]["result"]["content"][0]["text"])
    assert bst["counts"]["pending"] == 1
    qa = json.loads(resps[9]["result"]["content"][0]["text"])
    assert not qa["ok"] and any(i["code"] == "unresolved_bridge_span" for i in qa["issues"])

    # Packaging build.sh syntax & exclusions check
    build_sh = (repo_root / "packaging" / "build.sh").read_text(encoding="utf-8")
    for excl in ("--exclude .venv", "--exclude .segment_cache", "--exclude .audio_cache", "--exclude .thumb_cache", "--exclude .rollback", "--exclude projects"):
        assert excl in build_sh, f"Missing packaging exclusion {excl}"
    syn = subprocess.run(["bash", "-n", str(repo_root / "packaging" / "build.sh")], capture_output=True, text=True)
    assert syn.returncode == 0, f"build.sh syntax error: {syn.stderr}"
