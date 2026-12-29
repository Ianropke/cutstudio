"""F1: Headless non-destructive timeline history, undo, rollback, and visual diff.

Modeled on CelStudio's `engine/headless_history.py`, returning standard
`{"ok": True, "data": ...}` / `{"ok": False, "error": ...}` envelopes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from cutstudio.inspect import render_timeline_visual_diff
from cutstudio.mcp_envelope import StudioToolError, ok_envelope, safe_join_root
from cutstudio.project_store import ProjectStore, slugify


def _flat_diff_keys(before: Any, after: Any, prefix: str = "") -> list[str]:
    """Return sorted flat dot-notation keys that differ between two JSON values."""
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        keys: list[str] = []
        for k in sorted(set(before.keys()) | set(after.keys())):
            if k == "revision":
                continue
            sub = f"{prefix}.{k}" if prefix else str(k)
            if k not in before or k not in after:
                keys.append(sub)
            else:
                keys.extend(_flat_diff_keys(before[k], after[k], sub))
        return keys
    return [prefix] if prefix else ["root"]


def _load_snapshot_json(hist_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    snap_id = str(entry.get("snapshot_id") or "")
    snap_path = safe_join_root(hist_dir, f"{snap_id}.json")
    if not snap_path.is_file():
        raise StudioToolError(
            "HISTORY_ENTRY_NOT_FOUND",
            f"History snapshot file missing for '{snap_id}'",
            details={"history_id": snap_id},
        )
    try:
        data = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise StudioToolError(
            "CORRUPT_HISTORY_SNAPSHOT",
            f"Corrupt history snapshot '{snap_id}': {exc}",
            details={"history_id": snap_id},
        ) from exc
    if not isinstance(data, dict):
        raise StudioToolError(
            "CORRUPT_HISTORY_SNAPSHOT",
            f"History snapshot '{snap_id}' is not a JSON object",
            details={"history_id": snap_id},
        )
    return data


def _resolve_existing_timeline(store: ProjectStore, project_id: str, timeline_id: str) -> tuple[str, str, Path, Path]:
    pid = str(project_id or "").strip()
    tid = str(timeline_id or "").strip()
    if not pid or not tid:
        raise StudioToolError("INVALID_ARGUMENTS", "projectId and timelineId are required")
    try:
        root = store.resolve_project_root(pid)
    except FileNotFoundError as exc:
        raise StudioToolError("TARGET_NOT_FOUND", str(exc), details={"project_id": pid}) from exc
    except KeyError as exc:
        raise StudioToolError("TARGET_NOT_FOUND", f"Project '{pid}' not found", details={"project_id": pid}) from exc

    tl_path = store.timeline_path(pid, tid)
    if not tl_path.is_file():
        raise StudioToolError(
            "TARGET_NOT_FOUND",
            f"Timeline '{tid}' not found in project '{pid}'",
            details={"project_id": pid, "timeline_id": slugify(tid)},
        )
    return slugify(pid), slugify(tid), root, tl_path


def timeline_history(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    action: str = "history",
    snapshot_id: str | None = None,
    from_snapshot_id: str | None = None,
    to_snapshot_id: str | None = None,
    other_timeline_id: str | None = None,
    limit: int = 20,
    include_diff_keys: bool = True,
    times_sec: list[float] | None = None,
    width: int = 420,
    out_path: str | None = None,
) -> tuple[dict[str, Any], Image.Image | None]:
    """Unified headless history tool returning `(envelope_dict, optional_pil_image)`."""
    try:
        act = str(action or "history").strip().lower()
        if act not in {"history", "undo", "rollback", "visual_diff"}:
            raise StudioToolError(
                "INVALID_ARGUMENTS",
                f"Invalid action '{action}'. Expected one of: history, undo, rollback, visual_diff.",
            )

        pid, tid, root, tl_path = _resolve_existing_timeline(store, project_id, timeline_id)

        if act == "history":
            try:
                lim = max(1, min(100, int(limit)))
            except (TypeError, ValueError) as exc:
                raise StudioToolError("INVALID_ARGUMENTS", f"Invalid limit: {limit!r}") from exc

            hist_dir = store._history_dir(pid, tid)
            raw_entries = list(store._read_history_index(hist_dir)) if hist_dir.is_dir() else []
            selected = raw_entries[-lim:]
            start_idx = len(raw_entries) - len(selected)

            out_entries: list[dict[str, Any]] = []
            for offset, entry in enumerate(selected):
                abs_idx = start_idx + offset
                hid = str(entry.get("snapshot_id") or "")
                changed_keys: list[str] = []
                if include_diff_keys:
                    try:
                        cur_snap = _load_snapshot_json(hist_dir, entry)
                        if abs_idx > 0:
                            prev_snap = _load_snapshot_json(hist_dir, raw_entries[abs_idx - 1])
                            changed_keys = _flat_diff_keys(prev_snap, cur_snap)
                        else:
                            changed_keys = sorted(k for k in cur_snap.keys() if k != "revision")
                    except StudioToolError:
                        changed_keys = []

                out_entries.append({
                    "history_id": hid,
                    "timestamp_utc": str(entry.get("timestamp") or ""),
                    "source": str(entry.get("reason") or "edit"),
                    "version": entry.get("version"),
                    "segments": entry.get("segments"),
                    "bytes": entry.get("bytes"),
                    "changed_keys": changed_keys,
                })

            out_entries.reverse()
            return ok_envelope({
                "action": "history",
                "project_id": pid,
                "timeline_id": tid,
                "count": len(out_entries),
                "entries": out_entries,
            }), None

        if act in {"undo", "rollback"}:
            sid_arg = str(snapshot_id or "").strip() or None
            if act == "rollback" and not sid_arg:
                raise StudioToolError(
                    "INVALID_ARGUMENTS",
                    "rollback requires snapshotId or historyId",
                    details={"project_id": pid, "timeline_id": tid},
                )

            try:
                before_dict = json.loads(tl_path.read_text(encoding="utf-8"))
            except Exception:
                before_dict = {}

            try:
                res = store.rollback_timeline(pid, tid, snapshot_id=sid_arg)
            except FileNotFoundError as exc:
                raise StudioToolError(
                    "HISTORY_ENTRY_NOT_FOUND",
                    str(exc),
                    details={"project_id": pid, "timeline_id": tid, "history_id": sid_arg},
                ) from exc
            except PermissionError as exc:
                raise StudioToolError("READ_ONLY_PROJECT", str(exc), details={"project_id": pid}) from exc

            restored = res["restored"]
            after_dict = json.loads(restored.model_dump_json())
            changed_keys = _flat_diff_keys(before_dict, after_dict)
            return ok_envelope({
                "action": act,
                "project_id": pid,
                "timeline_id": tid,
                "restored_from_history_id": res["restored_snapshot_id"],
                "pre_rollback_history_id": res["pre_rollback_snapshot_id"],
                "history_count": res["history_count"],
                "duration_sec": round(restored.total_duration_sec, 3),
                "segments": len(restored.v1_segments),
                "restored_keys_changed": changed_keys,
            }), None

        # act == "visual_diff"
        idx = store.load_index(pid)
        cur_tl = store.load_timeline(pid, tid)
        try:
            if from_snapshot_id:
                tl_a = store.load_timeline_snapshot(pid, tid, str(from_snapshot_id))
                lbl_a = str(from_snapshot_id)
            elif other_timeline_id:
                tl_a = store.load_timeline(pid, str(other_timeline_id))
                lbl_a = str(other_timeline_id)
            else:
                raw_cur = tl_path.read_text(encoding="utf-8")
                resolved_id = store.resolve_snapshot_id(pid, tid, current_raw=raw_cur)
                tl_a = store.load_timeline_snapshot(pid, tid, resolved_id)
                lbl_a = resolved_id

            if to_snapshot_id:
                tl_b = store.load_timeline_snapshot(pid, tid, str(to_snapshot_id))
                lbl_b = str(to_snapshot_id)
            else:
                tl_b = cur_tl
                lbl_b = "current"
        except FileNotFoundError as exc:
            raise StudioToolError(
                "HISTORY_ENTRY_NOT_FOUND",
                str(exc),
                details={"project_id": pid, "timeline_id": tid},
            ) from exc

        struct_diff = store.diff_timelines(tl_a, tl_b, lbl_a, lbl_b).model_dump()
        sheet, vis_metrics = render_timeline_visual_diff(
            tl_a,
            tl_b,
            idx,
            root,
            times_sec=times_sec,
            width=int(width or 420),
            from_label=lbl_a,
            to_label=lbl_b,
            cache_root=store.project_cache_root(pid),
        )
        if out_path:
            dest = safe_join_root(root, str(out_path))
            try:
                store.assert_writable(pid, dest, is_edit=False)
            except PermissionError as exc:
                raise StudioToolError("READ_ONLY_PROJECT", str(exc), details={"project_id": pid}) from exc
            dest.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(dest, format="PNG")
            vis_metrics["outPath"] = str(dest)

        return ok_envelope({
            "action": "visual_diff",
            "project_id": pid,
            "timeline_id": tid,
            "from_label": lbl_a,
            "to_label": lbl_b,
            "structural_diff": struct_diff,
            "visual_diff": vis_metrics,
        }), sheet

    except StudioToolError as exc:
        return exc.to_envelope(), None
    except PermissionError as exc:
        return StudioToolError("READ_ONLY_PROJECT", str(exc)).to_envelope(), None
    except Exception as exc:
        return StudioToolError("INVALID_ARGUMENTS", str(exc)).to_envelope(), None
