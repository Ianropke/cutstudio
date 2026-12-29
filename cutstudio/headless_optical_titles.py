"""F3: Headless CRUD and single-frame preview for V2 Optical Titles (`optical_title` MCP tool).

Returns standard `{"ok": True, "data": ...}` / `{"ok": False, "error": ...}` envelopes
aligned with CelStudio's `engine/mcp_envelope.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
from PIL import Image
from pydantic import ValidationError

from cutstudio.inspect import render_timeline_frame_preview
from cutstudio.mcp_envelope import StudioToolError, ok_envelope, safe_join_root
from cutstudio.optical_titles import (
    OpticalTitleInstance,
    _gaussian_blur,
    _load_static_mask_01,
    estimate_frame_depth_01,
    estimate_frame_matte_01,
    refine_depth_occlusion_mask,
)
from cutstudio.project_store import ProjectStore, slugify
from cutstudio.schema import OpticalTitleSpec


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


def _save_png_atomic(image: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.png"
    try:
        image.save(tmp, format="PNG")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def mcp_optical_title(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    *,
    action: str = "list",
    title_id: str | None = None,
    title: dict[str, Any] | None = None,
    time_sec: float | None = None,
    width: int | None = None,
    out_path: str | None = None,
    proxy_fast: bool = False,
) -> tuple[dict[str, Any], Image.Image | None]:
    """Unified headless optical title CRUD + single-frame preview returning `(envelope, optional_pil_image)`."""
    try:
        act = str(action or "list").strip().lower()
        if act not in {"list", "add", "edit", "delete", "preview"}:
            raise StudioToolError(
                "INVALID_ARGUMENTS",
                f"Invalid action '{action}'. Expected one of: list, add, edit, delete, preview.",
            )

        pid, tid, root, _tl_path = _resolve_existing_timeline(store, project_id, timeline_id)

        resolved_out_path: Path | None = None
        if out_path:
            resolved_out_path = safe_join_root(root, str(out_path))

        if act == "list":
            tl = store.load_timeline(pid, tid)
            items = [t.model_dump() for t in tl.v2_optical_titles]
            return ok_envelope({
                "action": "list",
                "project_id": pid,
                "timeline_id": tid,
                "count": len(items),
                "optical_titles": items,
            }), None

        if act == "add":
            if not isinstance(title, dict):
                raise StudioToolError("INVALID_ARGUMENTS", "add requires a 'title' object")
            payload = dict(title)
            if not str(payload.get("id") or "").strip():
                payload["id"] = f"opt_{uuid.uuid4().hex[:8]}"
            try:
                spec = OpticalTitleSpec.model_validate(payload)
            except ValidationError as exc:
                raise StudioToolError("INVALID_ARGUMENTS", f"Invalid OpticalTitleSpec: {exc}") from exc

            with store.timeline_lock(pid, tid):
                tl = store.load_timeline(pid, tid)
                if any(t.id == spec.id for t in tl.v2_optical_titles):
                    raise StudioToolError(
                        "INVALID_ARGUMENTS",
                        f"Optical title '{spec.id}' already exists in timeline '{tid}'",
                        details={"project_id": pid, "timeline_id": tid, "title_id": spec.id},
                    )
                data = tl.model_dump()
                data["v2_optical_titles"].append(spec.model_dump())
                from cutstudio.schema import Timeline

                new_tl = Timeline.model_validate(data)
                store.save_timeline(pid, tid, new_tl, snapshot=True, reason="optical_title_add")

            return ok_envelope({
                "action": "add",
                "project_id": pid,
                "timeline_id": tid,
                "title": spec.model_dump(),
                "count": len(new_tl.v2_optical_titles),
            }), None

        if act == "edit":
            if not isinstance(title, dict):
                raise StudioToolError("INVALID_ARGUMENTS", "edit requires a 'title' object")
            target_id = str(title_id or title.get("id") or "").strip()
            if not target_id:
                raise StudioToolError("INVALID_ARGUMENTS", "edit requires titleId (or title.id)")

            with store.timeline_lock(pid, tid):
                tl = store.load_timeline(pid, tid)
                match_idx = next((i for i, t in enumerate(tl.v2_optical_titles) if t.id == target_id), None)
                if match_idx is None:
                    raise StudioToolError(
                        "TARGET_NOT_FOUND",
                        f"Optical title '{target_id}' not found in timeline '{tid}'",
                        details={"project_id": pid, "timeline_id": tid, "title_id": target_id},
                    )
                before = tl.v2_optical_titles[match_idx].model_dump()
                merged = {**before, **title, "id": target_id}
                try:
                    updated = OpticalTitleSpec.model_validate(merged)
                except ValidationError as exc:
                    raise StudioToolError("INVALID_ARGUMENTS", f"Invalid OpticalTitleSpec: {exc}") from exc
                after = updated.model_dump()
                changed_keys = sorted(k for k in (set(before) | set(after)) if before.get(k) != after.get(k))

                data = tl.model_dump()
                data["v2_optical_titles"][match_idx] = after
                from cutstudio.schema import Timeline

                new_tl = Timeline.model_validate(data)
                store.save_timeline(pid, tid, new_tl, snapshot=True, reason="optical_title_edit")

            return ok_envelope({
                "action": "edit",
                "project_id": pid,
                "timeline_id": tid,
                "title": after,
                "changed_keys": changed_keys,
                "count": len(new_tl.v2_optical_titles),
            }), None

        if act == "delete":
            target_id = str(title_id or "").strip()
            if not target_id:
                raise StudioToolError("INVALID_ARGUMENTS", "delete requires titleId")

            with store.timeline_lock(pid, tid):
                tl = store.load_timeline(pid, tid)
                if not any(t.id == target_id for t in tl.v2_optical_titles):
                    raise StudioToolError(
                        "TARGET_NOT_FOUND",
                        f"Optical title '{target_id}' not found in timeline '{tid}'",
                        details={"project_id": pid, "timeline_id": tid, "title_id": target_id},
                    )
                data = tl.model_dump()
                data["v2_optical_titles"] = [t for t in data["v2_optical_titles"] if t["id"] != target_id]
                from cutstudio.schema import Timeline

                new_tl = Timeline.model_validate(data)
                store.save_timeline(pid, tid, new_tl, snapshot=True, reason="optical_title_delete")

            return ok_envelope({
                "action": "delete",
                "project_id": pid,
                "timeline_id": tid,
                "deleted_id": target_id,
                "count": len(new_tl.v2_optical_titles),
            }), None

        # act == "preview"
        idx = store.load_index(pid)
        tl = store.load_timeline(pid, tid)
        target_id_opt = str(title_id or "").strip() or None
        if target_id_opt is not None:
            matched = next((t for t in tl.v2_optical_titles if t.id == target_id_opt), None)
            if matched is None:
                raise StudioToolError(
                    "TARGET_NOT_FOUND",
                    f"Optical title '{target_id_opt}' not found in timeline '{tid}'",
                    details={"project_id": pid, "timeline_id": tid, "title_id": target_id_opt},
                )
            target_specs = [matched]
        elif isinstance(title, dict) and title:
            payload = dict(title)
            if not str(payload.get("id") or "").strip():
                payload["id"] = "preview_adhoc"
            try:
                target_specs = [OpticalTitleSpec.model_validate(payload)]
            except ValidationError as exc:
                raise StudioToolError("INVALID_ARGUMENTS", f"Invalid OpticalTitleSpec: {exc}") from exc
        else:
            target_specs = list(tl.v2_optical_titles)

        if time_sec is not None:
            try:
                t_sec = max(0.0, float(time_sec))
            except (TypeError, ValueError) as exc:
                raise StudioToolError("INVALID_ARGUMENTS", f"Invalid timeSec: {time_sec!r}") from exc
        elif target_specs:
            t_sec = float(target_specs[0].start_sec) + float(target_specs[0].duration_sec) * 0.5
        else:
            t_sec = 0.0

        raw_w = int(width) if width is not None else min(720, tl.width)
        eff_w = max(64, min(tl.width, raw_w))
        eff_w = max(64, (eff_w // 2) * 2)

        base_im = render_timeline_frame_preview(
            tl,
            idx,
            root,
            t_sec,
            width=eff_w,
            cache_root=store.project_cache_root(pid),
        )
        frame_rgb = np.asarray(base_im.convert("RGB"), dtype=np.uint8).copy()
        h_actual, w_actual = frame_rgb.shape[:2]

        composited_ids: list[str] = []
        depth_backends: set[str] = set()
        matte_backends: set[str] = set()
        frame_idx = int(round(t_sec * tl.fps))

        for spec in target_specs:
            inst = OpticalTitleInstance(spec, w_actual, h_actual)
            if not inst.is_active(t_sec):
                continue

            occ_mask: np.ndarray | None = None
            if spec.occlusion_mode in ("depth", "depth_and_matte"):
                if spec.depth_map_path:
                    dp = safe_join_root(root, spec.depth_map_path)
                    if not dp.is_file():
                        raise StudioToolError(
                            "TARGET_NOT_FOUND",
                            f"Depth map not found: {spec.depth_map_path}",
                            details={"title_id": spec.id},
                        )
                    d01 = _load_static_mask_01(dp, w_actual, h_actual)
                    depth_backends.add("static_depth_map")
                else:
                    d01, d_bk = estimate_frame_depth_01(frame_rgb, cache_png=None)
                    depth_backends.add(d_bk)
                occ_mask = refine_depth_occlusion_mask(
                    d01,
                    frame_rgb,
                    threshold=float(spec.depth_threshold),
                    softness=float(spec.depth_softness),
                    edge_refine=bool(spec.occlusion_edge_refine) and not proxy_fast,
                    feather_px=float(spec.occlusion_feather_px),
                )

            if spec.occlusion_mode in ("foreground_matte", "depth_and_matte"):
                if spec.matte_path:
                    mp = safe_join_root(root, spec.matte_path)
                    if not mp.is_file():
                        raise StudioToolError(
                            "TARGET_NOT_FOUND",
                            f"Matte file not found: {spec.matte_path}",
                            details={"title_id": spec.id},
                        )
                    m01 = _load_static_mask_01(mp, w_actual, h_actual)
                    matte_backends.add("static_matte")
                else:
                    m01, m_bk = estimate_frame_matte_01(frame_rgb, cache_png=None)
                    matte_backends.add(m_bk)
                occ_m = m01
                if spec.occlusion_feather_px > 0.2:
                    occ_m = _gaussian_blur(occ_m, float(spec.occlusion_feather_px) * 0.55)
                occ_mask = occ_m if occ_mask is None else np.maximum(occ_mask, occ_m)

            frame_rgb = inst.composite_on_frame(
                frame_rgb,
                t_sec,
                frame_idx=frame_idx,
                track_dx=0.0,
                track_dy=0.0,
                occlusion_mask_full=occ_mask,
                proxy_fast=proxy_fast,
            )
            composited_ids.append(spec.id)

        if resolved_out_path is not None:
            dest = resolved_out_path
        else:
            ms = int(round(t_sec * 1000))
            dest = safe_join_root(
                root,
                "renders",
                "previews",
                f"optical_{tid}_{slugify(target_id_opt or 'all')}_{ms}ms.png",
            )

        store.assert_writable(pid, dest, is_edit=False)
        preview_im = Image.fromarray(frame_rgb, mode="RGB")
        _save_png_atomic(preview_im, dest)

        return ok_envelope({
            "action": "preview",
            "project_id": pid,
            "timeline_id": tid,
            "time_sec": round(t_sec, 4),
            "width": w_actual,
            "height": h_actual,
            "preview_path": str(dest),
            "titles_composited": composited_ids,
            "depth_backends": sorted(depth_backends),
            "matte_backends": sorted(matte_backends),
        }), preview_im

    except StudioToolError as exc:
        return exc.to_envelope(), None
    except PermissionError as exc:
        return StudioToolError("READ_ONLY_PROJECT", str(exc)).to_envelope(), None
    except Exception as exc:
        return StudioToolError("INVALID_ARGUMENTS", str(exc)).to_envelope(), None
