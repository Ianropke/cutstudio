"""CutStudio Character Bridge (character_rig/1.0 -> Timeline overlay_layers).

Reads StudioLibrary character assets created by CelStudio's character_engine,
renders 3-pose preview contact sheets, and places characters cleanly onto
CutStudio timeline segments with optional MotionAnchor occlusion & lighting match.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cutstudio.mcp_envelope import StudioToolError, err_envelope, ok_envelope
from cutstudio.project_store import ProjectStore
from cutstudio.studio_fabric import (
    StudioLibrary,
    from_library_relative_path,
    slugify_id,
)


def _load_font(size: int = 15) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _checkerboard(size_wh: tuple[int, int], cell: int = 16) -> Image.Image:
    w, h = size_wh
    yy, xx = np.mgrid[0:h, 0:w]
    pat = (((xx // cell) + (yy // cell)) % 2).astype(np.uint8)
    arr = np.where(
        pat[:, :, None] == 0,
        np.array([224, 224, 228], dtype=np.uint8),
        np.array([196, 196, 204], dtype=np.uint8),
    )
    return Image.fromarray(arr, mode="RGB")


def list_library_characters(
    *,
    query: str | None = None,
    resolve_paths: bool = False,
    library_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    lib = StudioLibrary(library_root)
    return lib.list_assets("character", query=query, resolve_paths=resolve_paths)


def get_library_character(
    character_id: str,
    *,
    resolve_paths: bool = True,
    library_root: str | Path | None = None,
) -> dict[str, Any]:
    lib = StudioLibrary(library_root)
    cid = slugify_id(str(character_id).removeprefix("studio://character/"))
    return lib.get("character", cid, resolve_paths=resolve_paths)


def _resolve_pose_map(char_doc: dict[str, Any], lib_root: Path) -> dict[str, Path]:
    rig = char_doc.get("characterRig") or {}
    pose_bank = rig.get("poseBank") or char_doc.get("poseBank") or {}
    raw_map = (
        {f"pose_{i}": p for i, p in enumerate(pose_bank)}
        if isinstance(pose_bank, list)
        else dict(pose_bank)
    )
    out: dict[str, Path] = {}
    for k, v in raw_map.items():
        if not v:
            continue
        p = Path(from_library_relative_path(str(v), lib_root))
        if p.is_file():
            out[str(k)] = p.resolve()
    return out


def render_character_preview_sheet(
    char_doc: dict[str, Any],
    *,
    library_root: str | Path | None = None,
    poses: tuple[str, ...] = ("idle", "bounce", "celebrate"),
) -> Image.Image:
    lib = StudioLibrary(library_root)
    pose_map = _resolve_pose_map(char_doc, lib.root)
    rig = char_doc.get("characterRig") or {}
    cell_w, cell_h, hdr = 320, 420, 52
    sheet = Image.new("RGB", (cell_w * len(poses), cell_h + hdr), (24, 26, 30))
    dr = ImageDraw.Draw(sheet)
    font = _load_font(15)
    small = _load_font(12)
    dr.text(
        (14, 16),
        f"Character · {char_doc.get('id', '?')} · style={rig.get('style', 'legacy')}",
        fill=(242, 238, 228),
        font=font,
    )
    for i, pname in enumerate(poses):
        bg = _checkerboard((cell_w - 12, cell_h - 38))
        fp = pose_map.get(pname) or next(iter(pose_map.values()), None)
        if fp is not None and fp.is_file():
            with Image.open(fp) as im:
                sp = im.convert("RGBA")
            sp.thumbnail((cell_w - 32, cell_h - 60), Image.Resampling.LANCZOS)
            bg_rgba = bg.convert("RGBA")
            bg_rgba.alpha_composite(sp, ((bg.size[0] - sp.size[0]) // 2, bg.size[1] - sp.size[1] - 8))
            bg = bg_rgba.convert("RGB")
        sheet.paste(bg, (i * cell_w + 6, hdr + 6))
        dr.text((i * cell_w + 14, hdr + cell_h - 26), f"pose: {pname}", fill=(220, 224, 232), font=small)
    return sheet


def place_character_on_timeline(
    store: ProjectStore,
    project_id: str,
    timeline_id: str,
    character_id: str,
    *,
    segment_id: str | None = None,
    start_sec: float = 0.0,
    duration_sec: float = 2.0,
    pose: str = "idle",
    scale: float = 0.45,
    x_norm: float = 0.5,
    y_norm: float = 0.72,
    motion_anchor_id: str | None = None,
    match_lighting: bool = True,
    contact_shadow: bool = True,
    library_root: str | Path | None = None,
) -> tuple[dict[str, Any], Image.Image]:
    """Attach a StudioLibrary character pose onto a timeline segment's overlay_layers."""
    lib = StudioLibrary(library_root)
    char_doc = get_library_character(character_id, resolve_paths=True, library_root=lib.root)
    pose_map = _resolve_pose_map(char_doc, lib.root)
    if not pose_map:
        raise StudioToolError("INVALID_MEDIA", f"Karakter '{char_doc['id']}' har ingen tilgængelige pose-PNG'er.")
    pose_key = pose if pose in pose_map else ("idle" if "idle" in pose_map else next(iter(pose_map.keys())))
    pose_path = pose_map[pose_key]

    tl = store.load_timeline(project_id, timeline_id)
    if not tl.v1_segments:
        raise StudioToolError("INVALID_ARGUMENTS", f"Tidslinje '{timeline_id}' har ingen V1-segmenter.")

    seg = None
    if segment_id:
        seg = next((s for s in tl.v1_segments if s.id == segment_id), None)
        if seg is None:
            raise StudioToolError("TARGET_NOT_FOUND", f"Segment '{segment_id}' findes ikke i '{timeline_id}'.")
    else:
        seg = tl.v1_segments[0]

    layer_entry: dict[str, Any] = {
        "id": f"char_{char_doc['id']}_{pose_key}",
        "type": "character_rig",
        "characterId": char_doc["id"],
        "pose": pose_key,
        "path": str(pose_path),
        "t_start": max(0.0, float(start_sec)),
        "t_end": max(0.05, float(start_sec) + float(duration_sec)),
        "x": float(x_norm),
        "y": float(y_norm),
        "scale": max(0.05, float(scale)),
        "opacity": 1.0,
        "matchLighting": bool(match_lighting),
        "contactShadow": bool(contact_shadow),
        "full_canvas": False,
    }
    if motion_anchor_id:
        layer_entry["motion_anchor"] = str(motion_anchor_id)
        if lib_root := (str(library_root) if library_root else None):
            layer_entry["libraryRoot"] = lib_root

    existing = list(getattr(seg, "overlay_layers", None) or [])
    existing.append(layer_entry)
    seg.overlay_layers = existing
    store.save_timeline(project_id, timeline_id, tl, snapshot=True)

    sheet = render_character_preview_sheet(char_doc, library_root=lib.root)
    return (
        {
            "projectId": project_id,
            "timelineId": timeline_id,
            "segmentId": seg.id,
            "characterId": char_doc["id"],
            "pose": pose_key,
            "overlayLayer": layer_entry,
            "overlayCount": len(seg.overlay_layers),
        },
        sheet,
    )


def mcp_character_studio(args: dict[str, Any], store: ProjectStore) -> tuple[dict[str, Any], Image.Image | None]:
    action = str(args.get("action") or "list").strip().lower()
    lib_root = args.get("libraryRoot")
    try:
        if action == "list":
            items = list_library_characters(
                query=args.get("query"),
                resolve_paths=bool(args.get("resolvePaths", False)),
                library_root=lib_root,
            )
            return ok_envelope({"count": len(items), "characters": items}), None
        if action == "get":
            cid = str(args.get("characterId") or "").strip()
            if not cid:
                raise StudioToolError("INVALID_ARGUMENTS", "characterId er påkrævet for action='get'.")
            doc = get_library_character(cid, resolve_paths=bool(args.get("resolvePaths", True)), library_root=lib_root)
            return ok_envelope({"character": doc}), None
        if action == "preview":
            cid = str(args.get("characterId") or "").strip()
            if not cid:
                raise StudioToolError("INVALID_ARGUMENTS", "characterId er påkrævet for action='preview'.")
            doc = get_library_character(cid, resolve_paths=True, library_root=lib_root)
            sheet = render_character_preview_sheet(doc, library_root=lib_root)
            return ok_envelope({"characterId": doc["id"], "uri": f"studio://character/{doc['id']}"}), sheet
        if action == "place_on_timeline":
            pid = str(args.get("projectId") or "").strip()
            tid = str(args.get("timelineId") or "").strip()
            cid = str(args.get("characterId") or "").strip()
            if not pid or not tid or not cid:
                raise StudioToolError("INVALID_ARGUMENTS", "projectId, timelineId og characterId er påkrævet.")
            data, sheet = place_character_on_timeline(
                store,
                pid,
                tid,
                cid,
                segment_id=args.get("segmentId"),
                start_sec=float(args.get("startSec", 0.0)),
                duration_sec=float(args.get("durationSec", 2.0)),
                pose=str(args.get("pose") or "idle"),
                scale=float(args.get("scale", 0.45)),
                x_norm=float(args.get("xNorm", 0.5)),
                y_norm=float(args.get("yNorm", 0.72)),
                motion_anchor_id=args.get("motionAnchorId"),
                match_lighting=bool(args.get("matchLighting", True)),
                contact_shadow=bool(args.get("contactShadow", True)),
                library_root=lib_root,
            )
            return ok_envelope(data), sheet
        raise StudioToolError("INVALID_ARGUMENTS", f"Ukendt action '{action}'.")
    except StudioToolError as exc:
        return exc.to_envelope(), None
    except FileNotFoundError as exc:
        return err_envelope("TARGET_NOT_FOUND", str(exc)), None
    except Exception as exc:
        return err_envelope("INVALID_ARGUMENTS", str(exc)), None
