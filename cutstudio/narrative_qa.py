"""CutStudio v2.0 Deterministisk narrativ + teknisk QA & begrænset auto-fix m. eskalering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cutstudio.audio_mix import generate_auto_duck_keyframes
from cutstudio.bridge import bridge_batch_status
from cutstudio.project_store import ProjectStore, slugify
from cutstudio.qa import validate_timeline_qa
from cutstudio.schema import QAIssue, Timeline, quantize_to_fps
from cutstudio.studio_fabric import StudioLibrary

MAX_NARRATIVE_FIX_RETRIES = 3


def _merge_intervals(intervals: list[tuple[float, float]], eps: float = 0.05) -> list[tuple[float, float]]:
    clean = sorted((max(0.0, s), max(0.0, e)) for s, e in intervals if e > s + 1e-4)
    if not clean:
        return []
    merged: list[list[float]] = [[clean[0][0], clean[0][1]]]
    for s, e in clean[1:]:
        if s <= merged[-1][1] + eps:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 4), round(e, 4)) for s, e in merged]


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) > max(a0, b0) + 1e-4


def validate_narrative_qa(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    plan_id: str | None = None,
    library_root: str | Path | None = None,
    dead_air_threshold_sec: float = 1.5,
    max_uncovered_dialogue_sec: float = 8.0,
    strict_flash_frames: bool = True,
) -> dict[str, Any]:
    """Kør fuld teknisk + narrativ QA (bridge spans, studio://-refs, dead air, clipping, B-roll-dækning)."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    root = store.resolve_project_root(pid)
    cfg = store.get_config(pid)
    tl = store.load_timeline(pid, tid)
    idx = store.load_index(pid)
    clips_map = idx.by_id()
    layout = tl.computed_v1_layout()
    total_dur = tl.total_duration_sec

    base_report = validate_timeline_qa(
        tl, idx, root, timeline_id=tid, check_music_silence=(not tl.mute_music_track_on_export)
    )
    music_ids = {m.id for m in tl.a3_music}
    issues: list[dict[str, Any]] = []
    for it in base_report.issues:
        # Når mute_music_track_on_export=True må A3-musik ikke udløse unducked_vo eller music high_gain
        if tl.mute_music_track_on_export and (
            it.code == "unducked_vo" or (it.code == "high_gain" and it.target_id in music_ids)
        ):
            continue
        # Narrativ QA opgraderer evt. flash_frame til error nedenfor
        if strict_flash_frames and it.code == "flash_frame":
            issues.append({**it.model_dump(), "severity": "error"})
            continue
        issues.append(it.model_dump())

    def add_issue(
        severity: str,
        code: str,
        message: str,
        *,
        target_id: str | None = None,
        time_sec: float | None = None,
    ) -> None:
        issues.append(
            QAIssue(
                severity=severity,  # type: ignore[arg-type]
                code=code,
                message=message,
                target_id=target_id,
                time_sec=time_sec,
            ).model_dump()
        )

    # 1. Uafsluttede eller manglende BridgeSpan-leverancer
    bridge_summary = bridge_batch_status(store, pid, tid, library_root=library_root)
    for b_it in bridge_summary.get("spans") or []:
        if b_it["status"] != "imported" or not b_it["hasVideoOverride"]:
            add_issue(
                "error",
                "unresolved_bridge_span",
                f"Segment '{b_it['segmentId']}' afventer stadig BridgeSpan '{b_it['spanId']}' (status={b_it['status']}).",
                target_id=b_it["segmentId"],
            )

    # 2. StudioLibrary reference-integritet (projekt, segmenter og evt. narrativ plan)
    lib = StudioLibrary(library_root)
    uris_to_check: list[tuple[str | None, str]] = []
    for ref in cfg.library_refs:
        uris_to_check.append((None, ref))
    for seg in tl.v1_segments:
        for ref in seg.library_refs:
            uris_to_check.append((seg.id, ref))
    if plan_id:
        from cutstudio.narrative import load_narrative_plan

        plan = load_narrative_plan(store, pid, plan_id)
        for ref in plan.library_refs:
            uris_to_check.append((plan.id, ref))
        for act in plan.acts:
            for beat in act.beats:
                for ref in beat.library_refs:
                    uris_to_check.append((beat.id, ref))
                if beat.bridge_insert and beat.bridge_insert.style_preset_ref:
                    uris_to_check.append((beat.id, beat.bridge_insert.style_preset_ref))

    seen_ref_checks: set[tuple[str | None, str]] = set()
    for tid_ref, uri in uris_to_check:
        if not str(uri).startswith("studio://"):
            continue
        key = (tid_ref, str(uri))
        if key in seen_ref_checks:
            continue
        seen_ref_checks.add(key)
        res = lib.resolve_ref(str(uri))
        if not res.get("exists"):
            add_issue(
                "error",
                "broken_studio_ref",
                f"Ugyldig/manglende StudioLibrary-reference '{uri}' på '{tid_ref or pid}'.",
                target_id=tid_ref,
            )

    # 3. Dead-air huller (respekterer planned_silent_tail_sec og mute_music_track_on_export)
    effective_audio_end = max(0.0, total_dur - max(0.0, float(tl.planned_silent_tail_sec)))
    active_intervals: list[tuple[float, float]] = []
    dialogue_intervals: list[tuple[float, float]] = []

    for item in layout:
        seg = item["segment"]
        clip = clips_map.get(seg.clip_id)
        if clip and clip.has_audio and seg.use_source_audio and not seg.video_override:
            s0 = max(0.0, float(item["timeline_start"]) + min(0.0, seg.audio_in_offset) / seg.speed)
            s1 = max(s0, float(item["timeline_end"]) + max(0.0, seg.audio_out_offset) / seg.speed)
            active_intervals.append((s0, s1))
            if clip.transcript:
                dialogue_intervals.append((float(item["timeline_start"]), float(item["timeline_end"])))

    for vo in tl.a1_voiceover:
        dur = (vo.out_sec - vo.in_sec) if vo.out_sec else max(0.2, total_dur - vo.timeline_start_sec)
        iv = (vo.timeline_start_sec, min(total_dur, vo.timeline_start_sec + max(0.1, dur)))
        active_intervals.append(iv)
        dialogue_intervals.append(iv)

    for sfx in tl.a2_sfx:
        dur = (sfx.out_sec - sfx.in_sec) if sfx.out_sec else 0.4
        active_intervals.append((sfx.timeline_start_sec, min(total_dur, sfx.timeline_start_sec + max(0.1, dur))))

    # A3 musik tæller KUN som aktiv lyd når mute_music_track_on_export=False!
    if not tl.mute_music_track_on_export:
        for m in tl.a3_music:
            dur = (m.out_sec - m.in_sec) if m.out_sec else max(0.2, effective_audio_end - m.timeline_start_sec)
            active_intervals.append((m.timeline_start_sec, min(effective_audio_end, m.timeline_start_sec + max(0.1, dur))))

    if effective_audio_end > float(dead_air_threshold_sec):
        merged_audio = _merge_intervals(active_intervals, eps=0.05)
        cursor_a = 0.0
        for s, e in merged_audio:
            s_c = min(effective_audio_end, s)
            if s_c - cursor_a >= float(dead_air_threshold_sec):
                add_issue(
                    "error",
                    "dead_air_gap",
                    f"Utilsigtet stilhedshul (dead air) på {s_c - cursor_a:.2f}s fra {cursor_a:.2f}s til {s_c:.2f}s.",
                    time_sec=round(cursor_a, 3),
                )
            cursor_a = max(cursor_a, min(effective_audio_end, e))
        if effective_audio_end - cursor_a >= float(dead_air_threshold_sec):
            add_issue(
                "error",
                "dead_air_gap",
                f"Utilsigtet stilhedshul (dead air) på {effective_audio_end - cursor_a:.2f}s ved {cursor_a:.2f}s–{effective_audio_end:.2f}s.",
                time_sec=round(cursor_a, 3),
            )

    # 4. Lydclipping & udæmpet tale+musik-kollision (kun aktiv når A3 ikke er mutet)
    for item in layout:
        seg = item["segment"]
        if seg.use_source_audio and seg.audio_gain_db > 12.0:
            add_issue(
                "error",
                "audio_clipping_risk",
                f"V1-segment '{seg.id}' har kritisk gain ({seg.audio_gain_db:+.1f} dB > +12 dB).",
                target_id=seg.id,
                time_sec=float(item["timeline_start"]),
            )
    for aclip in [*tl.a1_voiceover, *tl.a2_sfx]:
        if aclip.gain_db > 12.0:
            add_issue(
                "error",
                "audio_clipping_risk",
                f"Lydklip '{aclip.id}' har kritisk gain ({aclip.gain_db:+.1f} dB > +12 dB).",
                target_id=aclip.id,
                time_sec=aclip.timeline_start_sec,
            )
    if not tl.mute_music_track_on_export:
        for m in tl.a3_music:
            if m.gain_db > 12.0:
                add_issue(
                    "error",
                    "audio_clipping_risk",
                    f"Musikspor '{m.id}' har kritisk gain ({m.gain_db:+.1f} dB > +12 dB).",
                    target_id=m.id,
                    time_sec=m.timeline_start_sec,
                )
            m_end = m.timeline_start_sec + ((m.out_sec - m.in_sec) if m.out_sec else effective_audio_end)
            if not m.volume_keyframes and m.gain_db > -3.0 and tl.auto_duck_music_db > -3.0:
                if any(_intervals_overlap(m.timeline_start_sec, m_end, d0, d1) for d0, d1 in dialogue_intervals):
                    add_issue(
                        "error",
                        "audio_clipping_risk",
                        f"Musikspor '{m.id}' ({m.gain_db:+.1f} dB) kolliderer med tale uden ducking.",
                        target_id=m.id,
                        time_sec=m.timeline_start_sec,
                    )

    # 5. For lange udækkede taleblokke (samme clip_id i > max_uncovered_dialogue_sec)
    merged_dlg = _merge_intervals(dialogue_intervals, eps=0.05)
    run_clip_id: str | None = None
    run_start: float = 0.0
    run_end: float = 0.0
    run_seg_id: str | None = None

    def _flush_dialogue_run() -> None:
        if run_clip_id and (run_end - run_start) > float(max_uncovered_dialogue_sec):
            has_speech = any(_intervals_overlap(run_start, run_end, d0, d1) for d0, d1 in merged_dlg)
            if has_speech:
                add_issue(
                    "warning",
                    "uncovered_long_dialogue",
                    f"Udækket taleblok på '{run_clip_id}' varer {run_end - run_start:.2f}s (> {max_uncovered_dialogue_sec:.1f}s) uden B-roll eller beskæringsskift.",
                    target_id=run_seg_id,
                    time_sec=round(run_start, 3),
                )

    prev_crop_key = None
    for item in layout:
        seg = item["segment"]
        t0, t1 = float(item["timeline_start"]), float(item["timeline_end"])
        crop_key = seg.crop.model_dump_json() if seg.crop else None
        if seg.clip_id == run_clip_id and crop_key == prev_crop_key:
            run_end = t1
        else:
            _flush_dialogue_run()
            run_clip_id = seg.clip_id
            run_seg_id = seg.id
            run_start = t0
            run_end = t1
            prev_crop_key = crop_key
    _flush_dialogue_run()

    err_n = sum(1 for i in issues if i["severity"] == "error")
    warn_n = sum(1 for i in issues if i["severity"] == "warning")
    info_n = sum(1 for i in issues if i["severity"] == "info")

    return {
        "ok": err_n == 0,
        "project_id": pid,
        "timeline_id": tid,
        "error_count": err_n,
        "warning_count": warn_n,
        "info_count": info_n,
        "issues": issues,
        "bridge_summary": bridge_summary,
    }


def auto_fix_narrative_qa(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    plan_id: str | None = None,
    library_root: str | Path | None = None,
    max_retries: int = 2,
    dead_air_threshold_sec: float = 1.5,
    max_uncovered_dialogue_sec: float = 8.0,
) -> dict[str, Any]:
    """Deterministisk, begrænset auto-fix (max 3 forsøg) med Undo-snapshot og eskalering til menneske."""
    pid = slugify(project_id)
    tid = slugify(timeline_id)
    cap = max(1, min(MAX_NARRATIVE_FIX_RETRIES, int(max_retries)))
    idx = store.load_index(pid)
    clips_map = idx.by_id()

    attempts = 0
    actions_taken: list[str] = []
    report = validate_narrative_qa(
        store,
        pid,
        tid,
        plan_id=plan_id,
        library_root=library_root,
        dead_air_threshold_sec=dead_air_threshold_sec,
        max_uncovered_dialogue_sec=max_uncovered_dialogue_sec,
    )

    while not report["ok"] and attempts < cap:
        attempts += 1
        tl = store.load_timeline(pid, tid)
        data = tl.model_dump()
        mutated = False
        error_codes = {it["code"] for it in report["issues"] if it["severity"] == "error"}

        # 1. Fix flash frames inden for råklippets grænser
        if "flash_frame" in error_codes:
            min_dur = max(4.0 / max(1.0, tl.fps), 0.24)
            for sdata in data["v1_segments"]:
                clip = clips_map.get(sdata["clip_id"])
                spd = float(sdata.get("speed", 1.0))
                tl_dur = (float(sdata["out_sec"]) - float(sdata["in_sec"])) / spd
                if tl_dur < min_dur - 1e-4 and clip is not None:
                    req_src = quantize_to_fps(min_dur * spd, tl.fps)
                    new_out = min(clip.duration_sec, float(sdata["in_sec"]) + req_src)
                    new_in = float(sdata["in_sec"])
                    if new_out - new_in < req_src - 1e-4 and new_in > 0.0:
                        new_in = max(0.0, new_out - req_src)
                    if new_out - new_in > float(sdata["out_sec"]) - float(sdata["in_sec"]) + 1e-4:
                        sdata["in_sec"] = quantize_to_fps(new_in, tl.fps)
                        sdata["out_sec"] = quantize_to_fps(new_out, tl.fps)
                        mutated = True
                        actions_taken.append(f"extend_flash_frame:{sdata['id']}")

        # 2. Fix over-hot gain & manglende musik-ducking (respekterer mute_music_track_on_export)
        if "audio_clipping_risk" in error_codes:
            for sdata in data["v1_segments"]:
                if sdata.get("use_source_audio") and float(sdata.get("audio_gain_db", 0.0)) > 12.0:
                    sdata["audio_gain_db"] = 6.0
                    mutated = True
                    actions_taken.append(f"clamp_v1_gain:{sdata['id']}")
            for key in ("a1_voiceover", "a2_sfx"):
                for adata in data[key]:
                    if float(adata.get("gain_db", 0.0)) > 12.0:
                        adata["gain_db"] = 6.0
                        mutated = True
                        actions_taken.append(f"clamp_{key}_gain:{adata['id']}")
            if not tl.mute_music_track_on_export:
                if float(data.get("auto_duck_music_db", -8.0)) > -3.0:
                    data["auto_duck_music_db"] = -8.5
                    mutated = True
                    actions_taken.append("lower_auto_duck_db")
                for mdata in data["a3_music"]:
                    if float(mdata.get("gain_db", -8.0)) > -3.0:
                        mdata["gain_db"] = -6.0
                        mutated = True
                        actions_taken.append(f"clamp_music_gain:{mdata['id']}")
                    if not mdata.get("volume_keyframes"):
                        cand_tl = Timeline.model_validate(data)
                        kfs = generate_auto_duck_keyframes(cand_tl, duck_db=min(-6.0, cand_tl.auto_duck_music_db))
                        if len(kfs) > 1:
                            mdata["volume_keyframes"] = [k.model_dump() for k in kfs]
                            mutated = True
                            actions_taken.append(f"apply_auto_duck:{mdata['id']}")

        # 3. Forsøg sikker genaktivering af kildelyd ved utilsigtet dead_air_gap (hvis A1 ikke ejer segmentet)
        if "dead_air_gap" in error_codes:
            a1_spans = [
                (float(a["timeline_start_sec"]), float(a.get("out_sec") or tl.total_duration_sec))
                for a in data["a1_voiceover"]
            ]
            layout_cur = Timeline.model_validate(data).computed_v1_layout()
            for item, sdata in zip(layout_cur, data["v1_segments"]):
                clip = clips_map.get(sdata["clip_id"])
                if not sdata.get("use_source_audio") and clip and clip.has_audio and not sdata.get("video_override"):
                    t0, t1 = float(item["timeline_start"]), float(item["timeline_end"])
                    covered_by_a1 = any(_intervals_overlap(t0, t1, a0, a1) for a0, a1 in a1_spans)
                    if not covered_by_a1:
                        sdata["use_source_audio"] = True
                        mutated = True
                        actions_taken.append(f"restore_source_audio:{sdata['id']}")

        if mutated:
            new_tl = Timeline.model_validate(data)
            store.save_timeline(pid, tid, new_tl, snapshot=True)

        report = validate_narrative_qa(
            store,
            pid,
            tid,
            plan_id=plan_id,
            library_root=library_root,
            dead_air_threshold_sec=dead_air_threshold_sec,
            max_uncovered_dialogue_sec=max_uncovered_dialogue_sec,
        )
        if not mutated:
            break

    escalated = not report["ok"]
    remaining_errors = [it for it in report["issues"] if it["severity"] == "error"]
    return {
        "ok": report["ok"],
        "project_id": pid,
        "timeline_id": tid,
        "attempts": attempts,
        "max_retries": cap,
        "actions_taken": actions_taken,
        "needs_human_review": escalated,
        "escalated": escalated,
        "remaining_errors": remaining_errors,
        "qa_report": report,
    }
