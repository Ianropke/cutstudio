"""Apple Vision face detection helper (`VNDetectFaceRectanglesRequest`).

Compiles `swift/face_detect.swift` lazily into `bin/face_detect` on macOS.
Returns explicit `backend="unavailable"` with `isFallback=True` on non-macOS hosts
or when `swiftc` is unavailable.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from cutstudio.studio_fabric import heavy_compute_guard

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SWIFT_SRC = _REPO_ROOT / "swift" / "face_detect.swift"
_BIN_PATH = _REPO_ROOT / "bin" / "face_detect"


def ensure_face_detect_bin() -> Path | None:
    """Return path to compiled `bin/face_detect` on macOS, compiling lazily if needed."""
    if platform.system() != "Darwin":
        return None
    if not _SWIFT_SRC.is_file():
        return None
    if _BIN_PATH.is_file() and _BIN_PATH.stat().st_mtime >= _SWIFT_SRC.stat().st_mtime:
        return _BIN_PATH
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    _BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            swiftc, "-O",
            "-framework", "Vision",
            "-framework", "CoreGraphics",
            "-framework", "ImageIO",
            "-framework", "Foundation",
            str(_SWIFT_SRC),
            "-o", str(_BIN_PATH),
        ],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if res.returncode != 0 or not _BIN_PATH.is_file():
        return None
    return _BIN_PATH


def detect_faces_in_images(
    image_paths: list[str | Path],
    *,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Run Apple Vision `VNDetectFaceRectanglesRequest` across a batch of image paths."""
    paths = [str(Path(p).resolve()) for p in image_paths if p]
    if not paths:
        return {"backend": "apple_vision_faces", "isFallback": False, "results": []}

    bin_p = ensure_face_detect_bin()
    if bin_p is None:
        return {
            "backend": "unavailable",
            "isFallback": True,
            "reason": "apple_vision_not_available",
            "results": [{"path": p, "faces": [], "error": "unavailable"} for p in paths],
        }

    with heavy_compute_guard("apple_vision_faces", studio="cutstudio", timeout_sec=timeout_sec):
        proc = subprocess.run(
            [str(bin_p), *paths],
            capture_output=True, text=True, timeout=timeout_sec, check=False,
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "backend": "unavailable",
            "isFallback": True,
            "reason": f"face_detect_exit_{proc.returncode}",
            "stderr": (proc.stderr or "")[-400:],
            "results": [{"path": p, "faces": [], "error": "exec_failed"} for p in paths],
        }
    try:
        parsed = json.loads(proc.stdout)
        if not isinstance(parsed, list):
            raise ValueError("face_detect output is not a JSON list")
    except Exception as exc:
        return {
            "backend": "unavailable",
            "isFallback": True,
            "reason": f"invalid_json:{type(exc).__name__}",
            "results": [{"path": p, "faces": [], "error": "invalid_json"} for p in paths],
        }
    return {
        "backend": "apple_vision_faces",
        "isFallback": False,
        "results": parsed,
    }
