"""Multi-projekt lager med read-only beskyttelse af raw/, atomisk JSON-skrivning og snapshot/undo-historik."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from cutstudio.schema import (
    ClipsIndex,
    ProjectConfig,
    Timeline,
    TimelineDiff,
)
from cutstudio.studio_fabric import evict_lru_dir_cache

DEFAULT_MAX_TIMELINE_SNAPSHOTS = 50
DEFAULT_MAX_HISTORY_BYTES = 128 * 1024 * 1024

SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}
_THREAD_FLOCKS = threading.local()


def _get_path_rlock(key: str) -> threading.RLock:
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


@contextmanager
def acquire_file_lock(lock_path: Path) -> Iterator[None]:
    """Re-entrant in-process (threading.RLock) + cross-process (fcntl.flock) exclusive lock."""
    resolved = lock_path.resolve()
    key = str(resolved)
    rlock = _get_path_rlock(key)
    with rlock:
        held: dict[str, tuple[int, int | None]] = getattr(_THREAD_FLOCKS, "held", None)  # type: ignore[assignment]
        if held is None:
            held = {}
            _THREAD_FLOCKS.held = held
        count, fd = held.get(key, (0, None))
        if count == 0:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            new_fd: int | None = None
            try:
                new_fd = os.open(str(resolved), os.O_CREAT | os.O_RDWR, 0o644)
                if fcntl is not None:
                    fcntl.flock(new_fd, fcntl.LOCK_EX)
                held[key] = (1, new_fd)
            except Exception:
                if new_fd is not None:
                    try:
                        os.close(new_fd)
                    except OSError:
                        pass
                raise
        else:
            held[key] = (count + 1, fd)
        try:
            yield
        finally:
            cur_count, cur_fd = held[key]
            if cur_count <= 1:
                del held[key]
                if cur_fd is not None:
                    try:
                        if fcntl is not None:
                            fcntl.flock(cur_fd, fcntl.LOCK_UN)
                    finally:
                        try:
                            os.close(cur_fd)
                        except OSError:
                            pass
            else:
                held[key] = (cur_count - 1, cur_fd)


def next_split_segment_id(base_id: str, existing_ids: set[str]) -> str:
    """Generér unikt segment-ID ved split (f.eks. s1 -> s1_b -> s1_b2 -> s1_b3)."""
    candidate = f"{base_id}_b"
    if candidate not in existing_ids:
        return candidate
    idx = 2
    while f"{base_id}_b{idx}" in existing_ids:
        idx += 1
    return f"{base_id}_b{idx}"


def slugify(raw: str) -> str:
    s = SLUG_RE.sub("_", (raw or "").strip().lower()).strip("_")
    if not s:
        raise ValueError("Ugyldigt ID (tomt efter normalisering).")
    return s


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=f".{os.getpid()}.tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def safe_subpath(base: Path, *parts: str) -> Path:
    base_abs = base.resolve()
    target = (base_abs / Path(*parts)).resolve()
    if target != base_abs and not str(target).startswith(str(base_abs) + os.sep):
        raise ValueError(f"Sti uden for projektgrænsen: {target}")
    return target


def resolve_render_cache_root(project_root: Path, cache_root: Path | None = None) -> Path:
    """Returnér isoleret render-cache-rod under workspace_root/.thumb_cache/<project_slug>/."""
    if cache_root is not None:
        return Path(cache_root).resolve()
    p_abs = project_root.resolve()
    slug = slugify(p_abs.name)
    if p_abs.parent.name == "projects":
        return p_abs.parent.parent / ".thumb_cache" / slug
    env_ws = os.environ.get("CUTSTUDIO_WORKSPACE")
    if env_ws:
        return Path(env_ws).resolve() / ".thumb_cache" / slug
    return p_abs.parent / ".thumb_cache" / slug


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

    def registry_lock(self):
        return acquire_file_lock(self.workspace_root / ".locks" / "registry.lock")

    def project_lock(self, project_id: str):
        pid = slugify(project_id)
        return acquire_file_lock(self.workspace_root / ".locks" / f"project_{pid}.lock")

    def timeline_lock(self, project_id: str, timeline_id: str):
        root = self.resolve_project_root(project_id)
        tid = slugify(timeline_id)
        return acquire_file_lock(safe_subpath(root / "edits" / ".locks", f"{tid}.lock"))

    def project_cache_root(self, project_id: str) -> Path:
        return self.workspace_root / ".thumb_cache" / slugify(project_id)

    def project_cache_dir(self, project_id: str, kind: str) -> Path:
        return safe_subpath(self.project_cache_root(project_id), slugify(kind))

    def create_project(
        self,
        name: str,
        project_id: str | None = None,
        description: str = "",
        default_fps: float = 25.0,
        default_aspect: str = "16:9",
        overwrite: bool = False,
    ) -> ProjectConfig:
        pid = slugify(project_id or name)
        with self.project_lock(pid):
            root = safe_subpath(self.projects_dir, pid)
            cfg_file = root / "project.json"
            if cfg_file.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"Projektet '{pid}' findes allerede ({cfg_file}). Brug overwrite=true for at overskrive (gemmer snapshot)."
                    )
                hist_dir = root / ".project_history"
                hist_dir.mkdir(parents=True, exist_ok=True)
                ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                atomic_write_text(hist_dir / f"project_{ts}.json", cfg_file.read_text(encoding="utf-8"))
            for sub in ("raw", "proxies", "processed", "index", "edits", "exports"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            cfg = ProjectConfig(
                id=pid,
                name=name,
                description=description,
                default_fps=default_fps,
                default_aspect=default_aspect,  # type: ignore[arg-type]
            )
            atomic_write_text(cfg_file, cfg.model_dump_json(indent=2))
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
        overwrite: bool = False,
    ) -> ProjectConfig:
        pid = slugify(project_id)
        resolved = root_path.resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise FileNotFoundError(f"Projektmappe findes ikke: {resolved}")
        with self.registry_lock():
            reg = self._load_registry()
            if pid in reg and not overwrite:
                raise FileExistsError(
                    f"Eksternt projekt '{pid}' er allerede registreret. Brug overwrite=true for at opdatere registreringen."
                )
            if pid in reg and overwrite:
                hist_dir = self.workspace_root / ".project_history"
                hist_dir.mkdir(parents=True, exist_ok=True)
                ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                atomic_write_text(
                    hist_dir / f"registry_{pid}_{ts}.json",
                    json.dumps(reg[pid], ensure_ascii=False, indent=2),
                )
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

    def _history_dir(self, project_id: str, timeline_id: str) -> Path:
        root = self.resolve_project_root(project_id)
        return safe_subpath(root / "edits" / ".history", slugify(timeline_id))

    def _max_snapshots(self) -> int:
        raw = os.environ.get("CUTSTUDIO_MAX_TIMELINE_SNAPSHOTS")
        if raw and raw.isdigit():
            return max(2, int(raw))
        return DEFAULT_MAX_TIMELINE_SNAPSHOTS

    def _read_history_index(self, hist_dir: Path) -> list[dict]:
        ip = hist_dir / "index.json"
        if ip.exists():
            try:
                data = json.loads(ip.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [e for e in data if (hist_dir / f"{e.get('snapshot_id')}.json").is_file()]
            except Exception:
                pass
        # Backwards-compatible fallback for pre-v2.3 directories without index.json
        entries: list[dict] = []
        if hist_dir.is_dir():
            for f in sorted(hist_dir.glob("*.json")):
                if f.name == "index.json":
                    continue
                txt = f.read_text(encoding="utf-8")
                entries.append({
                    "snapshot_id": f.stem,
                    "timestamp": f.stem,
                    "reason": "legacy",
                    "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                    "bytes": len(txt.encode("utf-8")),
                })
        return entries

    def _record_timeline_snapshot(
        self,
        project_id: str,
        timeline_id: str,
        raw_text: str,
        reason: str = "edit",
        rolled_back_from: str | None = None,
    ) -> dict:
        hist_dir = self._history_dir(project_id, timeline_id)
        self.assert_writable(project_id, hist_dir, is_edit=True)
        hist_dir.mkdir(parents=True, exist_ok=True)
        entries = self._read_history_index(hist_dir)
        existing_ids = {str(e.get("snapshot_id")) for e in entries}
        base = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        snap_id = base
        counter = 1
        while snap_id in existing_ids:
            snap_id = f"{base}_{counter:02d}"
            counter += 1

        snap_path = hist_dir / f"{snap_id}.json"
        atomic_write_text(snap_path, raw_text)
        meta: dict = {
            "snapshot_id": snap_id,
            "timeline_id": slugify(timeline_id),
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "reason": str(reason or "edit"),
            "sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
            "bytes": snap_path.stat().st_size if snap_path.exists() else len(raw_text.encode("utf-8")),
        }
        try:
            parsed = json.loads(raw_text)
            meta["version"] = parsed.get("version")
            meta["segments"] = len(parsed.get("v1_segments") or [])
        except Exception:
            pass
        if rolled_back_from:
            meta["rolled_back_from"] = str(rolled_back_from)

        entries.append(meta)
        cap = self._max_snapshots()
        while len(entries) > cap:
            dropped = entries.pop(0)
            old_p = hist_dir / f"{dropped.get('snapshot_id')}.json"
            if old_p.exists():
                try:
                    old_p.unlink()
                except Exception:
                    pass
        atomic_write_text(hist_dir / "index.json", json.dumps(entries, ensure_ascii=False, indent=2))
        return meta

    def save_timeline(
        self,
        project_id: str,
        timeline_id: str,
        timeline: Timeline,
        snapshot: bool = True,
        reason: str = "edit",
    ) -> Path:
        with self.timeline_lock(project_id, timeline_id):
            p = self.timeline_path(project_id, timeline_id)
            self.assert_writable(project_id, p, is_edit=True)
            if snapshot and p.exists():
                self._record_timeline_snapshot(project_id, timeline_id, p.read_text(encoding="utf-8"), reason=reason)
            atomic_write_text(p, timeline.model_dump_json(indent=2))
            return p

    def list_timeline_history(self, project_id: str, timeline_id: str, limit: int = 20) -> list[dict]:
        hist_dir = self._history_dir(project_id, timeline_id)
        if not hist_dir.is_dir():
            return []
        entries = self._read_history_index(hist_dir)
        return list(reversed(entries[-max(1, int(limit or 20)) :]))

    def load_timeline_snapshot(self, project_id: str, timeline_id: str, snapshot_id: str) -> Timeline:
        hist_dir = self._history_dir(project_id, timeline_id)
        clean_id = slugify(snapshot_id)
        sp = safe_subpath(hist_dir, f"{clean_id}.json")
        if not sp.is_file():
            # Preserve exact filename stem match for legacy stamps containing underscores/case
            alt = safe_subpath(hist_dir, f"{Path(snapshot_id).stem}.json")
            if alt.is_file():
                sp = alt
            else:
                raise FileNotFoundError(f"Snapshot '{snapshot_id}' findes ikke for '{timeline_id}'.")
        return Timeline.model_validate_json(sp.read_text(encoding="utf-8"))

    def resolve_snapshot_id(
        self,
        project_id: str,
        timeline_id: str,
        snapshot_id: str | None = None,
        current_raw: str | None = None,
    ) -> str:
        hist_dir = self._history_dir(project_id, timeline_id)
        if not hist_dir.is_dir():
            raise FileNotFoundError(f"Ingen snapshot-historik at fortryde for '{slugify(timeline_id)}'.")
        entries = self._read_history_index(hist_dir)
        if not entries:
            raise FileNotFoundError(f"Ingen snapshot-historik at fortryde for '{slugify(timeline_id)}'.")
        if snapshot_id:
            target = Path(snapshot_id).stem.lower()
            for e in entries:
                if str(e.get("snapshot_id", "")).lower() == target:
                    return str(e["snapshot_id"])
            raise FileNotFoundError(f"Snapshot '{snapshot_id}' findes ikke for '{slugify(timeline_id)}'.")
        if current_raw is not None:
            cur_hash = hashlib.sha256(current_raw.encode("utf-8")).hexdigest()
            for e in reversed(entries):
                if e.get("sha256") != cur_hash:
                    return str(e["snapshot_id"])
        return str(entries[-1]["snapshot_id"])

    def rollback_timeline(
        self,
        project_id: str,
        timeline_id: str,
        snapshot_id: str | None = None,
    ) -> dict:
        """Non-destructive reversible rollback: records current timeline as `pre_rollback` before restoring."""
        tid = slugify(timeline_id)
        with self.timeline_lock(project_id, tid):
            p = self.timeline_path(project_id, tid)
            self.assert_writable(project_id, p, is_edit=True)
            current_raw = p.read_text(encoding="utf-8") if p.exists() else None
            target_id = self.resolve_snapshot_id(project_id, tid, snapshot_id=snapshot_id, current_raw=current_raw)
            restored = self.load_timeline_snapshot(project_id, tid, target_id)

            pre_meta = None
            if current_raw is not None:
                pre_meta = self._record_timeline_snapshot(
                    project_id,
                    tid,
                    current_raw,
                    reason="pre_rollback",
                    rolled_back_from=target_id,
                )
            atomic_write_text(p, restored.model_dump_json(indent=2))
            hist_dir = self._history_dir(project_id, tid)
            return {
                "restored": restored,
                "restored_snapshot_id": target_id,
                "pre_rollback_snapshot_id": pre_meta["snapshot_id"] if pre_meta else None,
                "history_count": len(self._read_history_index(hist_dir)),
            }

    def undo_timeline(self, project_id: str, timeline_id: str, snapshot_id: str | None = None) -> Timeline:
        """Backwards-compatible non-destructive undo wrapper (never unlinks snapshot history)."""
        res = self.rollback_timeline(project_id, timeline_id, snapshot_id=snapshot_id)
        return res["restored"]

    def prune_timeline_history(
        self,
        project_id: str,
        timeline_id: str | None = None,
        max_snapshots: int | None = None,
        max_bytes: int = DEFAULT_MAX_HISTORY_BYTES,
    ) -> dict:
        root = self.resolve_project_root(project_id)
        hist_root = safe_subpath(root, "edits", ".history")
        self.assert_writable(project_id, hist_root, is_edit=True)
        if not hist_root.is_dir():
            return {"removed": 0, "remaining_bytes": 0, "max_bytes": max_bytes}
        cap = max(2, int(max_snapshots)) if max_snapshots is not None else self._max_snapshots()
        removed = 0
        dirs = [safe_subpath(hist_root, slugify(timeline_id))] if timeline_id else [d for d in sorted(hist_root.iterdir()) if d.is_dir()]
        for d in dirs:
            if not d.is_dir():
                continue
            entries = self._read_history_index(d)
            while len(entries) > cap:
                dropped = entries.pop(0)
                old_p = d / f"{dropped.get('snapshot_id')}.json"
                if old_p.exists():
                    old_p.unlink()
                    removed += 1
            atomic_write_text(d / "index.json", json.dumps(entries, ensure_ascii=False, indent=2))
        ev = evict_lru_dir_cache(hist_root, max_bytes)
        removed += int(ev.get("removed", 0))
        # Re-sync index.json files after byte-cap eviction
        for d in dirs:
            if not d.is_dir():
                continue
            entries = self._read_history_index(d)
            atomic_write_text(d / "index.json", json.dumps(entries, ensure_ascii=False, indent=2))
        return {"removed": removed, "remaining_bytes": ev.get("remainingBytes", 0), "max_bytes": max_bytes}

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

        overlay_changes: list[str] = []
        ta = {t.id: t.model_dump() for t in tl_a.v2_titles}
        tb = {t.id: t.model_dump() for t in tl_b.v2_titles}
        if ta != tb:
            overlay_changes.append(f"V2 Titelkort ændret ({len(ta)} -> {len(tb)})")
        oa = {o.id: o.model_dump() for o in tl_a.v2_overlays}
        ob = {o.id: o.model_dump() for o in tl_b.v2_overlays}
        for oid in ob:
            if oid not in oa:
                overlay_changes.append(f"V2 Overlay tilføjet: {oid}")
            elif oa[oid] != ob[oid]:
                overlay_changes.append(f"V2 Overlay ændret: {oid}")
        for oid in oa:
            if oid not in ob:
                overlay_changes.append(f"V2 Overlay fjernet: {oid}")

        return TimelineDiff(
            from_version=from_label,
            to_version=to_label,
            duration_delta_sec=round(tl_b.total_duration_sec - tl_a.total_duration_sec, 3),
            added_segments=added,
            removed_segments=removed,
            modified_segments=modified,
            audio_changes=audio_changes,
            overlay_changes=overlay_changes,
        )
