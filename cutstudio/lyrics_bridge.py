"""Ordpræcis lyrik-bro (CelStudio aligned JSON/LRC -> CutStudio WebOverlay + preview-kontaktark)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from cutstudio.schema import Timeline, WebOverlay

LYRICS_BRIDGE_SCHEMA_VERSION = "lyrics_bridge/1.0"


def _load_font(size: int = 18) -> ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=max(10, int(size)))
            except Exception:
                pass
    return ImageFont.load_default()


def parse_lyrics_lrc(lrc_text: str) -> dict[str, Any]:
    """Parse standard or enhanced word-timed LRC text into `lyrics_map/1.0` format."""
    line_re = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$")
    word_re = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>([^<\s]+)")
    lines: list[dict[str, Any]] = []
    for raw in str(lrc_text or "").splitlines():
        m = line_re.match(raw.strip())
        if not m:
            continue
        t0 = int(m.group(1)) * 60.0 + float(m.group(2))
        body = m.group(3).strip()
        words: list[dict[str, Any]] = []
        for wm in word_re.finditer(body):
            ws = int(wm.group(1)) * 60.0 + float(wm.group(2))
            words.append({"word": wm.group(3), "start_sec": round(ws, 3), "end_sec": round(ws + 0.35, 3), "prob": 1.0})
        for i in range(len(words) - 1):
            words[i]["end_sec"] = max(words[i]["start_sec"] + 0.05, words[i + 1]["start_sec"])
        plain = word_re.sub(r"\3", body).strip() if words else body
        t1 = words[-1]["end_sec"] if words else round(t0 + 2.0, 3)
        lines.append({
            "id": f"l{len(lines) + 1:02d}",
            "text": plain,
            "start_sec": round(t0, 3),
            "end_sec": round(max(t0 + 0.1, t1), 3),
            "words": words,
        })
    return {
        "schemaVersion": "lyrics_map/1.0",
        "mode": "lrc_import",
        "lineCount": len(lines),
        "wordCount": sum(len(ln["words"]) for ln in lines),
        "lines": lines,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    import os

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{id(text)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _safe_json_for_script(obj: Any) -> str:
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _validate_hex_color(val: str, default: str) -> str:
    s = str(val or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{3,8}", s):
        return s
    return default


def build_lyrics_web_overlay(
    aligned_data: dict[str, Any],
    *,
    style: str = "kinetic_karaoke",
    accent_color: str = "#E6B84C",
    text_color: str = "#FFFFFF",
    out_html: str | Path | None = None,
) -> str:
    """Compile aligned lyrics JSON into a deterministic offline HTML/SVG Web Overlay."""
    import html as _html

    lines_json = _safe_json_for_script(aligned_data.get("lines") or [])
    safe_style = _html.escape(str(style or "kinetic_karaoke"), quote=True)
    safe_accent = _validate_hex_color(accent_color, "#E6B84C")
    safe_text = _validate_hex_color(text_color, "#FFFFFF")
    html = f"""<!DOCTYPE html>
<html lang="da">
<head><meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; overflow: hidden; background: transparent; width: 100%; height: 100%; font-family: system-ui, -apple-system, sans-serif; }}
  #cap {{ position: absolute; left: 6%; right: 6%; bottom: 11%; text-align: center; font-weight: 800; font-size: clamp(24px, 5vw, 56px); line-height: 1.18; color: {safe_text}; text-shadow: 0 3px 14px rgba(0,0,0,0.72); }}
  .w {{ display: inline-block; margin: 0 0.14em; }}
  .active {{ color: {safe_accent}; transform: scale(1.08); }}
  .past {{ opacity: 0.92; }}
  .future {{ opacity: 0.45; }}
</style>
</head>
<body data-style="{safe_style}">
<div id="cap"></div>
<script>
const LINES = {lines_json};
window.__setTime = function(tSec) {{
  const el = document.getElementById("cap");
  const t = Number(tSec || 0);
  const ln = LINES.find(l => t >= l.start_sec - 0.08 && t <= l.end_sec + 0.12);
  if (!ln) {{ el.innerHTML = ""; return; }}
  if (ln.words && ln.words.length) {{
    el.innerHTML = ln.words.map(w => {{
      const cls = t >= w.start_sec && t <= w.end_sec ? "active" : (t > w.end_sec ? "past" : "future");
      const esc = String(w.word || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
      return `<span class="w ${{cls}}">${{esc}}</span>`;
    }}).join("");
  }} else {{
    el.textContent = String(ln.text || "");
  }}
}};
window.__STUDIO_RENDER_FRAME__ = function(ctx) {{
  window.__setTime(((ctx && ctx.tMs) || 0) / 1000.0);
}};
window.__setTime(0);
</script>
</body></html>
"""
    if out_html is not None:
        _atomic_write_text(Path(out_html), html)
    return html


def render_lyrics_preview_sheet(aligned_data: dict[str, Any], *, out_png: str | Path | None = None) -> Image.Image:
    """Render a compact 3-line visual preview card of imported lyrics timing."""
    lines = list(aligned_data.get("lines") or [])[:6]
    w, h = 640, max(160, 64 + max(1, len(lines)) * 46)
    im = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(im)
    f_hdr = _load_font(16)
    f_ln = _load_font(14)
    draw.text((16, 12), f"Lyrics Bridge Preview ({len(aligned_data.get('lines') or [])} lines)", fill=(230, 184, 76), font=f_hdr)
    if not lines:
        draw.text((16, 56), "Ingen lyrik-linjer importeret", fill=(180, 185, 195), font=f_ln)
    for i, ln in enumerate(lines):
        y = 52 + i * 44
        tc = f"[{float(ln.get('start_sec') or 0.0):.2f}s - {float(ln.get('end_sec') or 0.0):.2f}s]"
        draw.text((16, y), tc, fill=(140, 205, 255), font=f_ln)
        draw.text((170, y), str(ln.get("text") or "")[:48], fill=(242, 238, 228), font=f_ln)
    if out_png:
        p = Path(out_png).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        im.save(p)
    return im


def import_lyrics_to_timeline(
    timeline: Timeline,
    lyrics_source: dict[str, Any] | str | Path,
    *,
    overlay_id: str = "lyrics_overlay",
    style: str = "kinetic_karaoke",
    out_dir: str | Path | None = None,
) -> tuple[Timeline, dict[str, Any], Image.Image]:
    """Import CelStudio aligned JSON/LRC into a CutStudio Timeline as a `WebOverlay` layer."""
    if isinstance(lyrics_source, dict):
        data = lyrics_source
    else:
        p = Path(lyrics_source)
        if p.is_file():
            raw = p.read_text(encoding="utf-8")
            data = json.loads(raw) if p.suffix.lower() == ".json" else parse_lyrics_lrc(raw)
        else:
            raw = str(lyrics_source)
            data = json.loads(raw) if raw.lstrip().startswith("{") else parse_lyrics_lrc(raw)

    lines = list(data.get("lines") or [])
    if not lines:
        raise ValueError("Ingen gyldige lyrik-linjer fundet i kilden.")

    t_start = max(0.0, min(float(ln.get("start_sec") or 0.0) for ln in lines))
    t_end = max(t_start + 0.5, max(float(ln.get("end_sec") or 1.0) for ln in lines))
    if out_dir is None:
        raise ValueError("out_dir er påkrævet til import_lyrics_to_timeline for at skrive en renderbar HTML-skabelon.")
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    html_path = target_dir / f"{overlay_id}.html"
    html = build_lyrics_web_overlay(data, style=style, out_html=html_path)

    ov = WebOverlay(
        id=overlay_id,
        start_sec=round(t_start, 3),
        duration_sec=round(t_end - t_start, 3),
        template=str(html_path),
        props={"style": style, "line_count": len(lines), "lines": lines},
        role="lyrics",
        render_scale=1,
    )
    tl_data = timeline.model_dump()
    tl_data["v2_overlays"] = [o for o in tl_data.get("v2_overlays", []) if o.get("id") != overlay_id] + [ov.model_dump()]
    updated_tl = Timeline.model_validate(tl_data)
    sheet = render_lyrics_preview_sheet(data, out_png=(Path(out_dir).resolve() / f"{overlay_id}_preview.png") if out_dir else None)
    return updated_tl, {
        "schema_version": LYRICS_BRIDGE_SCHEMA_VERSION,
        "overlay_id": overlay_id,
        "line_count": len(lines),
        "word_count": sum(len(ln.get("words") or []) for ln in lines),
        "html_path": str(html_path) if html_path else None,
        "html_len": len(html),
    }, sheet
