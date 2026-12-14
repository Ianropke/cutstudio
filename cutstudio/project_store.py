"""Multi-projekt lager med read-only beskyttelse af raw/, atomisk JSON-skrivning og snapshot/undo-historik."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path

from cutstudio.schema import (
    ClipsIndex,
    ProjectConfig,
    Timeline,
    TimelineDiff,
)

SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def slugify(raw: str) -> str:
    s = SLUG_RE.sub("_", (raw or "").strip().lower()).strip("_")
    if not s:
        raise ValueError("Ugyldigt ID (tomt efter normalisering).")
    return s


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def safe_subpath(base: Path, *parts: str) -> Path:
    base_abs = base.resolve()
    target = (base_abs / Path(*parts)).resolve()
    if target != base_abs and not str(target).startswith(str(base_abs) + os.sep):
        raise ValueError(f"Sti uden for projektgrænsen: {target}")
    return target


class ProjectStore:
    """Styrer lokale projekter i workspace/projects/ samt eksterne projekter via projects.json."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root.resolve()
        self.projects_dir = self.workspace_root / "projects"
        self.registry_file = self.workspace_root / "projects.json"

    def _load_registry(self) -> dict[str, dict]:
        if not self.registry_file.exists():
            return {}
        try:
            data = json.loads(self.registry_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_registry(self, reg: dict[str, dict]) -> None:
        atomic_write_text(self.registry_file, json.dumps(reg, ensure_ascii=False, indent=2))

    def list_projects(self) -> list[dict]:
        found: dict[str, dict] = {}
        if self.projects_dir.exists():
            for pdir in sorted(self.projects_dir.iterdir()):
                if not pdir.is_dir() or pdir.name.startswith("."):
                    continue
                cfg = self._load_config_from_root(pdir, default_id=pdir.name)
                found[cfg.id] = {
                    "id": cfg.id,
                    "name": cfg.name,
                    "description": cfg.description,
                    "root": str(pdir),
                    "external": False,
                    "read_only_edits": cfg.read_only_edits,
                }
        reg = self._load_registry()
        for pid, meta in reg.items():
            rpath = Path(meta["root"]).resolve()
            if not rpath.exists():
                continue
            cfg = self._load_config_from_root(rpath, default_id=pid, override=meta)
            found[pid] = {
                "id": pid,
                "name": cfg.name,
                "description": cfg.description,
                "root": str(rpath),
                "external": True,
                "read_only_edits": cfg.read_only_edits,
            }
        return list(found.values())

    def _load_config_from_root(
        self,
        root: Path,
        default_id: str,
        override: dict | None = None,
    ) -> ProjectConfig:
        cfg_file = root / "project.json"
        if cfg_file.exists():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
                data.setdefault("id", default_id)
                if override and "read_only_edits" in override:
                    data["read_only_edits"] = bool(override["read_only_edits"])
                return ProjectConfig.model_validate(data)
            except Exception:
                pass
        return ProjectConfig(
            id=default_id,
            name=(override or {}).get("name") or default_id.replace("_", " ").title(),
            description=(override or {}).get("description") or "",
            read_only_edits=bool((override or {}).get("read_only_edits", False)),
        )

    def resolve_project_root(self, project_id: str) -> Path:
        pid = slugify(project_id)
        reg = self._load_registry()
        if pid in reg:
            p = Path(reg[pid]["root"]).resolve()
            if p.exists():
                return p
            raise FileNotFoundError(f"Eksternt projekt '{pid}' findes ikke længere: {p}")
        local = safe_subpath(self.projects_dir, pid)
        if local.exists():
            return local
        raise FileNotFoundError(f"Projektet '{pid}' findes ikke.")

    def get_config(self, project_id: str) -> ProjectConfig:
        pid = slugify(project_id)
        root = self.resolve_project_root(pid)
        reg = self._load_registry()
        return self._load_config_from_root(root, default_id=pid, override=reg.get(pid))

    def create_project(
        self,
        name: str,
        project_id: str | None = None,
        description: str = "",
        default_fps: float = 25.0,
        default_aspect: str = "16:9",
    ) -> ProjectConfig:
        pid = slugify(project_id or name)
        root = safe_subpath(self.projects_dir, pid)
        for sub in ("raw", "proxies", "processed", "index", "edits", "exports"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        cfg = ProjectConfig(
            id=pid,
            name=name,
            description=description,
            default_fps=default_fps,
            default_aspect=default_aspect,  # type: ignore[arg-type]
        )
        atomic_write_text(root / "project.json", cfg.model_dump_json(indent=2))
        idx_file = root / "index" / "clips_index.json"
        if not idx_file.exists():
            empty_idx = ClipsIndex(generated_at=dt.datetime.now(dt.timezone.utc).isoformat(), clips=[])
            atomic_write_text(idx_file, empty_idx.model_dump_json(indent=2))
        return cfg

    def register_external_project(
        self,
        project_id: str,
        root_path: Path,
        name: str | None = None,
        description: str = "",
        read_only_edits: bool = False,
    ) -> ProjectConfig:
        pid = slugify(project_id)
        resolved = root_path.resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise FileNotFoundError(f"Projektmappe findes ikke: {resolved}")
        reg = self._load_registry()
        reg[pid] = {
            "root": str(resolved),
            "name": name or pid.replace("_", " ").title(),
            "description": description,
            "read_only_edits": bool(read_only_edits),
        }
        self._save_registry(reg)
        return self.get_config(pid)

    def assert_writable(self, project_id: str, target_path: Path, is_edit: bool = True) -> None:
        root = self.resolve_project_root(project_id)
        t_abs = target_path.resolve()
        raw_abs = (root / "raw").resolve()
        if t_abs == raw_abs or str(t_abs).startswith(str(raw_abs) + os.sep):
            raise PermissionError(f"Skriveforbud brudt: 'raw/' er strengt read-only ({t_abs}).")
        cfg = self.get_config(project_id)
        if is_edit and cfg.read_only_edits:
            raise PermissionError(f"Projekt '{cfg.id}' er markeret som read_only_edits=True.")

    def index_path(self, project_id: str) -> Path:
        root = self.resolve_project_root(project_id)
        return root / "index" / "clips_index.json"

    def load_index(self, project_id: str) -> ClipsIndex:
        p = self.index_path(project_id)
        if not p.exists():
            return ClipsIndex(generated_at=dt.datetime.now(dt.timezone.utc).isoformat(), clips=[])
        return ClipsIndex.model_validate_json(p.read_text(encoding="utf-8"))

    def save_index(self, project_id: str, index: ClipsIndex) -> Path:
        p = self.index_path(project_id)
        self.assert_writable(project_id, p, is_edit=False)
        atomic_write_text(p, index.model_dump_json(indent=2))
        return p

    def list_timelines(self, project_id: str) -> list[dict]:
        root = self.resolve_project_root(project_id)
        edits_dir = root / "edits"
        exports_dir = root / "exports"
        if not edits_dir.exists():
            return []
        items: list[dict] = []
        for f in sorted(edits_dir.glob("*.json")):
            if f.name.startswith("feedback_") or f.name.startswith("."):
                continue
            try:
                tl = Timeline.model_validate_json(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            stem = f.stem
            mp4 = exports_dir / f"{stem}.mp4"
            fcpxml = exports_dir / f"{stem}.fcpxml"
            otio = exports_dir / f"{stem}.otio"
            items.append(
                {
                    "id": stem,
                    "name": tl.name,
                    "version": tl.version,
                    "aspect_ratio": tl.aspect_ratio,
                    "duration_sec": round(tl.total_duration_sec, 2),
                    "segments": len(tl.v1_segments),
                    "has_mp4": mp4.exists(),
                    "has_fcpxml": fcpxml.exists(),
                    "has_otio": otio.exists(),
                }
            )
        return items

    def timeline_path(self, project_id: str, timeline_id: str) -> Path:
        root = self.resolve_project_root(project_id)
        tid = slugify(timeline_id)
        return safe_subpath(root / "edits", f"{tid}.json")

    def load_timeline(self, project_id: str, timeline_id: str) -> Timeline:
        p = self.timeline_path(project_id, timeline_id)
        if not p.exists():
            raise FileNotFoundError(f"Tidslinje '{timeline_id}' findes ikke i projekt '{project_id}'.")
        return Timeline.model_validate_json(p.read_text(encoding="utf-8"))

    def save_timeline(
        self,
        project_id: str,
        timeline_id: str,
        timeline: Timeline,
        snapshot: bool = True,
    ) -> Path:
        p = self.timeline_path(project_id, timeline_id)
        self.assert_writable(project_id, p, is_edit=True)
        if snapshot and p.exists():
            root = self.resolve_project_root(project_id)
            hist_dir = safe_subpath(root / "edits" / ".history", slugify(timeline_id))
            hist_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            atomic_write_text(hist_dir / f"{stamp}.json", p.read_text(encoding="utf-8"))
        atomic_write_text(p, timeline.model_dump_json(indent=2))
        return p

    def undo_timeline(self, project_id: str, timeline_id: str) -> Timeline:
        root = self.resolve_project_root(project_id)
        tid = slugify(timeline_id)
        p = self.timeline_path(project_id, tid)
        self.assert_writable(project_id, p, is_edit=True)
        hist_dir = safe_subpath(root / "edits" / ".history", tid)
        if not hist_dir.exists():
            raise FileNotFoundError(f"Ingen snapshot-historik at fortryde for '{tid}'.")
        snaps = sorted(hist_dir.glob("*.json"))
        if not snaps:
            raise FileNotFoundError(f"Ingen snapshot-historik at fortryde for '{tid}'.")
        latest = snaps[-1]
        restored = Timeline.model_validate_json(latest.read_text(encoding="utf-8"))
        atomic_write_text(p, restored.model_dump_json(indent=2))
        latest.unlink()
        return restored

    def diff_timelines(self, tl_a: Timeline, tl_b: Timeline, from_label: str = "A", to_label: str = "B") -> TimelineDiff:
        map_a = {s.id: s for s in tl_a.v1_segments}
        map_b = {s.id: s for s in tl_b.v1_segments}
        ids_a = list(map_a.keys())
        ids_b = list(map_b.keys())

        added = [sid for sid in ids_b if sid not in map_a]
        removed = [sid for sid in ids_a if sid not in map_b]
        modified: list[dict] = []
        for sid in ids_b:
            if sid not in map_a:
                continue
            sa, sb = map_a[sid], map_b[sid]
            changes: dict = {}
            for fld in (
                "clip_id",
                "in_sec",
                "out_sec",
                "speed",
                "layout_mode",
                "audio_gain_db",
                "transition_in",
                "video_override",
                "video_override_offset_sec",
                "video_override_is_timeline_speed",
                "bridge_span_id",
            ):
                va, vb = getattr(sa, fld), getattr(sb, fld)
                if va != vb:
                    changes[fld] = {"from": va, "to": vb}
            if changes:
                modified.append({"id": sid, "changes": changes})

        audio_changes: list[str] = []
        if len(tl_a.a1_voiceover) != len(tl_b.a1_voiceover):
            audio_changes.append(f"A1 VO: {len(tl_a.a1_voiceover)} -> {len(tl_b.a1_voiceover)} klip")
        if len(tl_a.a2_sfx) != len(tl_b.a2_sfx):
            audio_changes.append(f"A2 SFX: {len(tl_a.a2_sfx)} -> {len(tl_b.a2_sfx)} klip")
        if [m.model_dump() for m in tl_a.a3_music] != [m.model_dump() for m in tl_b.a3_music]:
            audio_changes.append(f"A3 Musik ændret ({len(tl_a.a3_music)} -> {len(tl_b.a3_music)} spor)")

        return TimelineDiff(
            from_version=from_label,
            to_version=to_label,
            duration_delta_sec=round(tl_b.total_duration_sec - tl_a.total_duration_sec, 3),
            added_segments=added,
            removed_segments=removed,
            modified_segments=modified,
            audio_changes=audio_changes,
        )
