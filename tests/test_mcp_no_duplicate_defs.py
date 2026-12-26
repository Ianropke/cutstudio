"""Regression test: mcp_server.py must not define duplicate top-level functions."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_mcp_server_has_no_duplicate_top_level_defs() -> None:
    source = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="mcp_server.py")
    fn_names = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    counts = Counter(fn_names)
    duplicates = {name: cnt for name, cnt in counts.items() if cnt > 1}
    assert not duplicates, f"Duplicate top-level functions in mcp_server.py: {duplicates}"
    assert counts["tool_add_web_overlay"] == 1
