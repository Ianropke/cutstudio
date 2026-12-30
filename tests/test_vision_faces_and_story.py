"""Red-green tests for Point 3: Apple Vision VNDetectFaceRectanglesRequest & removing histogram person search."""

from __future__ import annotations

import datetime as dt
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from cutstudio.best_moments import score_best_moments
from cutstudio.reframe import compute_face_tracked_reframe
from cutstudio.schema import ClipEntry, ClipsIndex, TranscriptSegment
from cutstudio.story_memory import (
    index_project_story_memory,
    mcp_story_memory,
)


def _make_dummy_video(dst: Path, w: int = 640, h: int = 360, dur: float = 1.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=0x404854:s={w}x{h}:r=24:d={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(dst),
        ],
        check=True,
    )
    return dst


def test_story_memory_person_search_returns_not_supported(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    img = proj / "raw" / "a.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (320, 240), (220, 180, 120))
    ImageDraw.Draw(im).ellipse([100, 40, 220, 180], fill=(215, 165, 130))
    im.save(img)

    idx = ClipsIndex(
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        clips=[ClipEntry(
            clip_id="c1", media_type="image", source_path=str(img),
            duration_sec=4.0, width=320, height=240, display_width=320, display_height=240,
            orientation="horizontal", fps=25.0, avg_fps=25.0,
            transcript=[TranscriptSegment(start_sec=0.0, end_sec=3.0, text="Skål og smil i haven")],
        )],
    )
    doc = index_project_story_memory(proj, idx, run_whisper=False, run_vision=False)
    assert doc["person_count"] == 0
    assert doc["persons"] == {}
    assert doc["backends"]["persons"] == "not_supported"

    for payload in (
        {"action": "list_persons"},
        {"action": "name_person", "personId": "person_001", "name": "Ian"},
        {"action": "search", "person": "Ian"},
        {"action": "assemble_outline", "persons": ["Ian"]},
    ):
        env, _ = mcp_story_memory(payload, project_root=proj, media_index=idx)
        assert env["ok"] is False, f"Expected NOT_SUPPORTED for {payload}, got {env}"
        assert env["error"]["code"] == "NOT_SUPPORTED"

    # Mood / quote search continues to work
    env_ok, _ = mcp_story_memory({"action": "search", "mood": "joyful"}, project_root=proj, media_index=idx)
    assert env_ok["ok"] is True and env_ok["data"]["count"] == 1


def test_reframe_and_best_moments_use_vision_faces_when_available(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cutstudio.vision_faces as vf

    vid = _make_dummy_video(tmp_path / "face_test.mp4")

    def _fake_detect(image_paths):
        return {
            "backend": "apple_vision_faces",
            "isFallback": False,
            "results": [
                {"path": str(p), "faces": [{"box": [0.65, 0.20, 0.85, 0.55], "confidence": 0.96}]}
                for p in image_paths
            ],
        }

    monkeypatch.setattr(vf, "detect_faces_in_images", _fake_detect)

    rep, _ = compute_face_tracked_reframe(vid, "9:16", sample_fps=2.0)
    assert rep["backend"] == "apple_vision_faces"
    assert rep["isFallback"] is False
    # Face box center x is 0.75 (right side of frame)
    assert rep["center"]["cx"] > 0.68

    bm = score_best_moments(vid, audio_peaks_sec=[0.5], sample_fps=2.0)
    assert bm["backend"] == "apple_vision_faces"
    assert bm["isFallback"] is False
    assert any("face_detected" in m["reason"] for m in bm["moments"])


@pytest.mark.macos_only
def test_apple_vision_face_detection_on_real_iphone_frame(tmp_path: Path) -> None:
    import cutstudio.vision_faces as vf

    src = Path("/Users/ianropke/Downloads/50 år/IMG_1813.MOV")
    if not src.is_file():
        pytest.skip("Real iPhone clip IMG_1813.MOV not present")
    frame_png = tmp_path / "real_frame.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "12.0", "-i", str(src), "-frames:v", "1", str(frame_png)],
        check=True,
    )
    res = vf.detect_faces_in_images([frame_png])
    assert res["backend"] == "apple_vision_faces"
    assert res["isFallback"] is False
    faces = res["results"][0]["faces"]
    assert len(faces) >= 1, f"Expected Apple Vision to detect real faces in IMG_1813.MOV frame, got {res}"
    for f in faces:
        x0, y0, x1, y1 = f["box"]
        assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0
    assert os.path.isfile(frame_png)
