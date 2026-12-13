#!/usr/bin/env python3
"""Vis eller opdatér CutStudio som lokal MCP-server i ~/.gemini/config/mcp_config.json (--dry-run er standard)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_mcp_entry(repo_root: Path, workspace_dir: Path | None = None, app_root: Path | None = None) -> dict:
    ws = (workspace_dir or repo_root).resolve()
    # Foretræk selvstændig app-installation hvis workspace (f.eks. ~/CutStudio) indeholder mcp_server.py
    resolved_app = app_root.resolve() if app_root else (ws if (ws / "mcp_server.py").exists() else repo_root.resolve())
    py_bin = resolved_app / ".venv" / "bin" / "python"
    command = str(py_bin if py_bin.exists() else Path(sys.executable))
    return {
        "command": command,
        "args": [str((resolved_app / "mcp_server.py").resolve())],
        "env": {
            "CUTSTUDIO_ROOT": str(resolved_app),
            "CUTSTUDIO_WORKSPACE": str(ws),
        },
    }


def register_cutstudio_mcp(
    cfg_path: Path,
    repo_root: Path,
    workspace_dir: Path | None = None,
    app_root: Path | None = None,
    apply: bool = True,
) -> tuple[Path, dict]:
    entry = build_mcp_entry(repo_root, workspace_dir=workspace_dir, app_root=app_root)
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        data = {"mcpServers": {}}
    data.setdefault("mcpServers", {})["cutstudio"] = entry
    if apply:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cfg_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, cfg_path)
    return cfg_path, entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Registrér CutStudio MCP-server (dry-run som standard)")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path.home() / ".gemini" / "config" / "mcp_config.json",
        help="Sti til mcp_config.json",
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Projekt-workspace rod (standard: repo-rod)")
    parser.add_argument("--app-root", type=Path, default=None, help="App-kode rod (auto: workspace hvis mcp_server.py findes dér)")
    parser.add_argument("--apply", action="store_true", help="Skriv ændringen atomisk til mcp_config.json")
    args = parser.parse_args()

    cfg_path, entry = register_cutstudio_mcp(
        args.config.expanduser().resolve(),
        ROOT_DIR,
        workspace_dir=args.workspace,
        app_root=args.app_root,
        apply=args.apply,
    )

    print(f"Målfil: {cfg_path}")
    print("Foreslået 'cutstudio' MCP-post:")
    print(json.dumps({"mcpServers": {"cutstudio": entry}}, ensure_ascii=False, indent=2))

    if not args.apply:
        print("\n[DRY-RUN] Ingen filer ændret. Kør med --apply for at gemme.")
    else:
        print(f"\n✓ Skrev 'cutstudio' til {cfg_path} (genstart evt. klienten for at indlæse nye tools).")


if __name__ == "__main__":
    main()
