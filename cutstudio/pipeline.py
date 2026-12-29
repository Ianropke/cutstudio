"""CutStudio v2.1 Genoptagelig produktionspipeline (narrativ plan → master + FCPXML/OTIO).

Hvert kald kører hvert trin højst én gang og stopper ved `waiting` (afventer CelStudio-renders)
eller `needs_human_review`. Ingen loops: QA-auto-fix er hårdt begrænset (<= 3 forsøg).
Tilstand gemmes atomisk i `<project>/edits/pipeline_<plan_id>_<timeline_id>.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cutstudio.bridge import bridge_batch_status, export_bridge_batch, import_bridge_batch
from cutstudio.exporters import export_fcpxml, export_otio
from cutstudio.narrative import compile_narrative_timeline, load_narrative_plan
from cutstudio.narrative_qa import MAX_NARRATIVE_FIX_RETRIES, auto_fix_narrative_qa
from cutstudio.project_store import ProjectStore, atomic_write_text, safe_subpath, slugify
from cutstudio.renderer import render_timeline
from cutstudio.studio_fabric import utc_now_iso

PIPELINE_SCHEMA = "production_run/1.0"
PIPELINE_STEPS = ("compile", "bridge_export", "await_inserts", "bridge_import", "qa", "render", "critic", "export")


def _state_path(store: ProjectStore, pid: str, plan_id: str, tid: str) -> Path:
    root = store.resolve_project_root(pid)
    return safe_subpath(root / "edits", f"pipeline_{slugify(plan_id)}_{slugify(tid)}.json")


def _fresh_state(plan_id: str, tid: str) -> dict[str, Any]:
    return {
        "schema": PIPELINE_SCHEMA,
        "plan_id": plan_id,
        "timeline_id": tid,
        "status": "new",
        "steps": {s: {"status": "pending"} for s in PIPELINE_STEPS},
        "runs": 0,
    }


def _load_state(path: Path, plan_id: str, tid: str) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return _fresh_state(plan_id, tid)


def _save_state(store: ProjectStore, pid: str, path: Path, state: dict[str, Any]) -> None:
    store.assert_writable(pid, path, is_edit=True)
    state["updated_at"] = utc_now_iso()
    atomic_write_text(path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")


def pipeline_status(store: ProjectStore, project_id: str, plan_id: str, timeline_id: str) -> dict[str, Any]:
    pid, tid = slugify(project_id), slugify(timeline_id)
    st = _load_state(_state_path(store, pid, plan_id, tid), plan_id, tid)
    return {"ok": True, **st}


def run_pipeline(
    store: ProjectStore,
    project_id: str,
    plan_id: str,
    timeline_id: str,
    *,
    library_root: str | Path | None = None,
    resume: bool = True,
    max_qa_retries: int = 2,
    run_critic: bool = False,
    critic_backend: str = "auto",
    export_formats: tuple[str, ...] = ("fcpxml", "otio"),
    workers: int = 2,
) -> dict[str, Any]:
    pid, tid = slugify(project_id), slugify(timeline_id)
    root = store.resolve_project_root(pid)
    plan = load_narrative_plan(store, pid, plan_id)
    path = _state_path(store, pid, plan.id, tid)
    store.assert_writable(pid, path, is_edit=True)
    state = _load_state(path, plan.id, tid) if resume else _fresh_state(plan.id, tid)
    state["runs"] = int(state.get("runs", 0)) + 1
    steps = state["steps"]
    qa_cap = max(1, min(MAX_NARRATIVE_FIX_RETRIES, int(max_qa_retries)))

    def done(name: str) -> bool:
        return steps[name]["status"] in ("done", "skipped")

    def mark(name: str, status: str, **detail: Any) -> None:
        steps[name] = {"status": status, "at": utc_now_iso(), **detail}
        _save_state(store, pid, path, state)

    def finish(status: str) -> dict[str, Any]:
        state["status"] = status
        _save_state(store, pid, path, state)
        return {"ok": status == "done", "status": status, "needs_human_review": status == "needs_human_review",
                "state_path": str(path), **state}

    # 1. compile (idempotent; bevarer eksisterende bridges)
    if not done("compile"):
        res = compile_narrative_timeline(store, pid, plan.id, tid, preserve_bridges=True)
        mark("compile", "done", segments=res["segment_count"], preserved_bridges=res["preserved_bridges"])

    # 2. bridge_export (kun segmenter uden færdig video_override)
    if not done("bridge_export"):
        tl = store.load_timeline(pid, tid)
        spec_ids: set[str] = set()
        for act in plan.acts:
            for beat in act.beats:
                if beat.bridge_insert and beat.bridge_insert.enabled:
                    base = f"{slugify(act.id)}_{slugify(beat.id)}"
                    spec_ids.update({base, f"{base}_broll"})
        targets = [s.id for s in tl.v1_segments if (s.id in spec_ids or s.bridge_span_id) and not s.video_override]
        if targets:
            res = export_bridge_batch(store, pid, tid, segment_ids=targets, plan_id=plan.id, library_root=library_root)
            mark("bridge_export", "done", exported=res["exportedCount"], batch_id=res["batchId"])
        else:
            mark("bridge_export", "skipped", reason="ingen åbne inserts")

    # 3. await_inserts (stopper hvis CelStudio-renders mangler)
    if not done("await_inserts"):
        bs = bridge_batch_status(store, pid, tid, library_root=library_root)
        pending = [s["spanId"] for s in bs["spans"] if s["status"] not in ("rendered", "imported")]
        if pending:
            mark("await_inserts", "waiting", pending_spans=pending)
            return finish("waiting")
        mark("await_inserts", "done", spans=bs["total"])

    # 4. bridge_import
    if not done("bridge_import"):
        bs = bridge_batch_status(store, pid, tid, library_root=library_root)
        if bs["counts"]["rendered"] > 0:
            res = import_bridge_batch(store, pid, tid, library_root=library_root, allow_partial=False)
            mark("bridge_import", "done", imported=res["importedCount"], invalidated=len(res["invalidatedCacheKeys"]))
        else:
            mark("bridge_import", "skipped", reason="intet nyt at importere")

    # 5. qa (begrænset auto-fix → eskalering)
    if not done("qa"):
        qa = auto_fix_narrative_qa(store, pid, tid, plan_id=plan.id, library_root=library_root, max_retries=qa_cap)
        if not qa["ok"]:
            mark("qa", "failed", attempts=qa["attempts"], remaining=[e["code"] for e in qa["remaining_errors"]])
            return finish("needs_human_review")
        mark("qa", "done", attempts=qa["attempts"], actions=qa["actions_taken"])

    # 6. render
    out_mp4 = safe_subpath(root, "exports", f"{tid}.mp4")
    if not done("render"):
        store.assert_writable(pid, out_mp4, is_edit=False)
        rr = render_timeline(store.load_timeline(pid, tid), store.load_index(pid), root, out_mp4,
                             use_cache=True, workers=workers, cache_root=store.project_cache_root(pid))
        mark("render", "done", out_mp4=str(out_mp4), cache_hits=rr.cache_hits, cache_misses=rr.cache_misses)

    # 7. critic (valgfri, rapporterende; køres også hvis den tidligere var skipped)
    if run_critic and steps["critic"]["status"] != "done":
        from cutstudio.visual_critic import critique_timeline

        cr = critique_timeline(store, pid, tid, mp4_path=out_mp4, backend=critic_backend)
        if cr["verdict"] == "pass":
            mark("critic", "done", verdict="pass", source=cr["source"], issues=[])
        elif cr["verdict"] == "review":
            mark("critic", "review", verdict="review", source=cr["source"],
                 issues=[i["code"] for i in cr["issues"]])
            return finish("needs_human_review")
        else:
            mark("critic", "failed", verdict=cr["verdict"], source=cr["source"],
                 issues=[i["code"] for i in cr["issues"]])
            return finish("needs_human_review")
    elif not run_critic and not done("critic"):
        mark("critic", "skipped", reason="ikke aktiveret")

    # 8. export (NLE)
    if not done("export"):
        tl = store.load_timeline(pid, tid)
        idx = store.load_index(pid)
        outs: dict[str, str] = {}
        if "fcpxml" in export_formats:
            outs["fcpxml"] = str(export_fcpxml(tl, idx, root, safe_subpath(root, "exports", f"{tid}.fcpxml"), cache_root=store.project_cache_root(pid)))
        if "otio" in export_formats:
            outs["otio"] = str(export_otio(tl, idx, root, safe_subpath(root, "exports", f"{tid}.otio"), cache_root=store.project_cache_root(pid)))
        mark("export", "done", **outs)

    return finish("done")
