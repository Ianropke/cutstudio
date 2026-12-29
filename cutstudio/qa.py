"""Pre-render kvalitetskontrol (QA-gate) før render og eksport i CutStudio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cutstudio.beats import detect_leading_silence
from cutstudio.inspect import resolve_project_path
from cutstudio.project_store import resolve_render_cache_root
from cutstudio.schema import (
    ClipsIndex,
    QAIssue,
    QAReport,
    Timeline,
    validate_timeline_against_index,
)
from cutstudio.web_overlay import probe_web_overlay_qa

# Instagram 2026 Universal Safe Zones (Reels UI + 4:5 feed + 3:4 profile grid intersection, 1080x1920)
SAFE_ZONE_PROFILES: dict[str, dict[str, Any]] = {
    "instagram_9x16": {
        "name": "instagram_9x16",
        "universal_box": {"x_min": 0.04, "x_max": 0.90, "y_min": 0.12, "y_max": 0.80},
        "primary_text_y": (0.45, 0.75),
        "opening_hook_y_min": 0.14,
    },
    "universal_ig_2026": {
        "name": "universal_ig_2026",
        # x in [60, 950] px / 1080 (clears right 130 px action column), y in [285, 1500] px / 1920
        "universal_box": {"x_min": 0.056, "x_max": 0.880, "y_min": 0.148, "y_max": 0.781},
        "universal_box_px_1080x1920": {"x_min": 60, "x_max": 950, "y_min": 285, "y_max": 1500},
        # Primary subtitle / lyrics band: y in [1050, 1350] px / 1920
        "primary_text_y": (0.547, 0.703),
        "primary_text_y_px_1920": (1050, 1350),
        # Opening hooks: y >= 300 px / 1920
        "opening_hook_y_min": 0.156,
        "opening_hook_y_min_px_1920": 300,
    },
}


def check_universal_ig_2026_box(
    bbox_norm: tuple[float, float, float, float] | list[float],
    *,
    role: str = "overlay",
) -> list[dict[str, Any]]:
    """Validate a normalized [x0, y0, x1, y1] bounding box against the universal_ig_2026 profile."""
    if not bbox_norm or len(bbox_norm) != 4:
        return []
    x0, y0, x1, y1 = [float(v) for v in bbox_norm]
    prof = SAFE_ZONE_PROFILES["universal_ig_2026"]
    ub = prof["universal_box"]
    out: list[dict[str, Any]] = []
    if x0 < ub["x_min"] - 0.004 or x1 > ub["x_max"] + 0.004:
        out.append({
            "severity": "warning",
            "code": "universal_ig_2026_x_overflow",
            "message": (
                f"Element ({role}) x=[{x0:.3f}, {x1:.3f}] overskrider universal_ig_2026 sikkerhedsbånd "
                f"[{ub['x_min']:.3f}, {ub['x_max']:.3f}] (60–950 px; risiko for højre 130 px knapkolonne)."
            ),
        })
    if y0 < ub["y_min"] - 0.004 or y1 > ub["y_max"] + 0.004:
        out.append({
            "severity": "warning",
            "code": "universal_ig_2026_y_overflow",
            "message": (
                f"Element ({role}) y=[{y0:.3f}, {y1:.3f}] overskrider universal_ig_2026 sikkerhedsbånd "
                f"[{ub['y_min']:.3f}, {ub['y_max']:.3f}] (285–1500 px; Reels/4:5/3:4 crop-risiko)."
            ),
        })
    r_low = str(role or "").strip().lower()
    if r_low in ("lyrics", "subtitle", "subtitles", "caption"):
        ty0, ty1 = prof["primary_text_y"]
        if y0 < ty0 - 0.02 or y1 > ty1 + 0.02:
            out.append({
                "severity": "warning",
                "code": "universal_ig_2026_text_band",
                "message": (
                    f"Undertekst/lyrics ({role}) y=[{y0:.3f}, {y1:.3f}] ligger uden for universal_ig_2026 "
                    f"primær tekstzone [{ty0:.3f}, {ty1:.3f}] (1050–1350 px)."
                ),
            })
    elif r_low in ("hook", "opening_hook", "title_hook"):
        hy = float(prof["opening_hook_y_min"])
        if y0 < hy - 0.004:
            out.append({
                "severity": "warning",
                "code": "universal_ig_2026_hook_top",
                "message": f"Åbnings-hook y0={y0:.3f} ligger over universal_ig_2026 top-grænse {hy:.3f} (300 px).",
            })
    return out


def validate_timeline_qa(
    timeline: Timeline,
    index: ClipsIndex,
    project_root: Path,
    timeline_id: str | None = None,
    sibling_timeline: Timeline | None = None,
    check_music_silence: bool = True,
    safe_zone_profile: str = "instagram_9x16",
    cache_root: Path | None = None,
) -> QAReport:
    """Kør fuld redaktionel & teknisk QA på tidslinjen (mangler, jump-cuts, Safe Zones, stilhed, lyd)."""
    issues: list[QAIssue] = []
    tid = timeline_id or f"{timeline.name}_{timeline.version}"

    for err in validate_timeline_against_index(timeline, index):
        issues.append(QAIssue(severity="error", code="index_validation", message=err))

    clips_map = index.by_id()
    layout = timeline.computed_v1_layout()

    # 0. Portal-chain specifik QA (hvis aktiv)
    if timeline.portal_chain is not None and timeline.portal_chain.enabled:
        pc = timeline.portal_chain
        for idx_n, node in enumerate(pc.nodes):
            clip = clips_map.get(node.clip_id)
            if clip is not None:
                src_p = resolve_project_path(project_root, clip.source_path)
                if not src_p.exists():
                    issues.append(
                        QAIssue(
                            severity="error",
                            code="missing_portal_source_file",
                            message=f"Portal-node '{node.id}' mangler kildefil: {src_p}",
                            target_id=node.id,
                            time_sec=node.target_time_sec,
                        )
                    )
            if node.depth_map_path:
                dm_p = resolve_project_path(project_root, node.depth_map_path)
                if not dm_p.exists():
                    issues.append(
                        QAIssue(
                            severity="error",
                            code="missing_portal_depth_map",
                            message=f"Portal-node '{node.id}' mangler dybdekort: {dm_p}",
                            target_id=node.id,
                            time_sec=node.target_time_sec,
                        )
                    )
            if node.portal is not None and idx_n < len(pc.nodes) - 1:
                if node.portal.mask_shape == "custom_alpha" and node.portal.mask_path:
                    mp = resolve_project_path(project_root, node.portal.mask_path)
                    if not mp.exists():
                        issues.append(
                            QAIssue(
                                severity="error",
                                code="missing_portal_mask",
                                message=f"Portal-node '{node.id}' mangler brugerdefineret maskefil: {mp}",
                                target_id=node.id,
                                time_sec=node.target_time_sec,
                            )
                        )
                upscale = 1.0 / max(0.02, float(node.portal.portal_scale))
                next_is_bridge = pc.nodes[idx_n + 1].role == "macro_bridge"
                if upscale > 5.0 and not next_is_bridge:
                    issues.append(
                        QAIssue(
                            severity="warning",
                            code="portal_high_upscale",
                            message=(
                                f"Portal-node '{node.id}' opskaleres {upscale:.1f}x (> 5.0x) uden makro-bridge "
                                f"mellemlag — overvej en 2K/4K makro-bridge for at undgå pixelering."
                            ),
                            target_id=node.id,
                            time_sec=node.target_time_sec,
                        )
                    )
                if (
                    node.portal.anchor_x < 0.08
                    or node.portal.anchor_x > 0.92
                    or node.portal.anchor_y < 0.08
                    or node.portal.anchor_y > 0.92
                ):
                    issues.append(
                        QAIssue(
                            severity="warning",
                            code="portal_edge_proximity",
                            message=(
                                f"Portal-node '{node.id}' har anker ({node.portal.anchor_x:.2f}, {node.portal.anchor_y:.2f}) "
                                f"tæt på billedkanten (< 8 % margen), hvilket begrænser retlinet centrering."
                            ),
                            target_id=node.id,
                            time_sec=node.target_time_sec,
                        )
                    )
                if clip is not None:
                    from cutstudio.portal_chain import check_portal_cover_bounds

                    oob_msg = check_portal_cover_bounds(
                        clip.display_width,
                        clip.display_height,
                        timeline.width,
                        timeline.height,
                        node.portal.anchor_x,
                        node.portal.anchor_y,
                        node.portal.portal_scale,
                    )
                    if oob_msg is not None:
                        issues.append(
                            QAIssue(
                                severity="error",
                                code="portal_out_of_cover_bounds",
                                message=f"Portal-node '{node.id}': {oob_msg}",
                                target_id=node.id,
                                time_sec=node.target_time_sec,
                            )
                        )

    # 1. Tjek eksistens af filer og video_override + flash frames + jump-cuts
    prev_seg = None
    prev_time = 0.0
    for item in layout:
        seg = item["segment"]
        tl_start = float(item["timeline_start"])
        tl_dur = float(item["timeline_duration"])
        clip = clips_map.get(seg.clip_id)

        if clip is not None:
            src_p = resolve_project_path(project_root, clip.source_path)
            if not src_p.exists():
                issues.append(
                    QAIssue(
                        severity="error",
                        code="missing_source_file",
                        message=f"Råfil mangler for '{seg.id}': {src_p}",
                        target_id=seg.id,
                        time_sec=tl_start,
                    )
                )

        if seg.video_override:
            ov_p = resolve_project_path(project_root, seg.video_override)
            if not ov_p.exists():
                issues.append(
                    QAIssue(
                        severity="error",
                        code="missing_video_override",
                        message=f"video_override mangler for '{seg.id}': {ov_p}",
                        target_id=seg.id,
                        time_sec=tl_start,
                    )
                )

        min_flash_dur = 4.0 / max(1.0, timeline.fps)
        if tl_dur < min_flash_dur - 1e-4:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="flash_frame",
                    message=f"Segment '{seg.id}' varer kun {tl_dur:.2f}s (< 4 frames ved {int(round(timeline.fps))} fps).",
                    target_id=seg.id,
                    time_sec=tl_start,
                )
            )

        if seg.use_source_audio and seg.audio_gain_db > 12.0:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="high_gain",
                    message=f"Segment '{seg.id}' har høj lydforstærkning ({seg.audio_gain_db:+.1f} dB) — risiko for clipping.",
                    target_id=seg.id,
                    time_sec=tl_start,
                )
            )

        if prev_seg is not None and prev_seg.clip_id == seg.clip_id:
            zoom_diff = abs(prev_seg.zoom_end - seg.zoom_start)
            if prev_seg.crop == seg.crop and zoom_diff < 0.08 and prev_seg.rotate_deg == seg.rotate_deg:
                issues.append(
                    QAIssue(
                        severity="warning",
                        code="jump_cut",
                        message=f"Muligt utilsigtet jump-cut mellem '{prev_seg.id}' og '{seg.id}' (samme clip_id uden zoom/crop-skift).",
                        target_id=seg.id,
                        time_sec=tl_start,
                    )
                )

        # 9:16 split_2v / split_2h safe-zone & divider warning (universal_ig_2026)
        if timeline.aspect_ratio == "9:16" and seg.layout_mode in ("split_2h", "split_2v"):
            if seg.layout_mode == "split_2h":
                issues.append(
                    QAIssue(
                        severity="warning",
                        code="split_9x16_divider_risk",
                        message=(
                            f"Segment '{seg.id}' bruger 50/50 lodret split ('split_2h') i 9:16 — "
                            "risiko for at motiv klippes ved midterlinjen eller rammer højre 130 px IG-knapkolonne. "
                            "Overvej stacked top/bund ('split_2v') i universal_ig_2026 sikkerhedsbåndet."
                        ),
                        target_id=seg.id,
                        time_sec=tl_start,
                    )
                )
            elif safe_zone_profile == "universal_ig_2026" and (seg.zoom_anchor_x < 0.15 or seg.zoom_anchor_x > 0.82):
                issues.append(
                    QAIssue(
                        severity="warning",
                        code="split_2v_anchor_edge",
                        message=(
                            f"Segment '{seg.id}' ('split_2v') har zoom_anchor_x={seg.zoom_anchor_x:.2f} nær safe-zone-kanten "
                            "(anbefalet 0.15..0.82 i universal_ig_2026)."
                        ),
                        target_id=seg.id,
                        time_sec=tl_start,
                    )
                )
        prev_seg = seg
        prev_time = tl_start

    # 2. V2 titelkort: læsehastighed & 9:16 safe zones
    for card in timeline.v2_titles:
        all_txt = " ".join([card.title, card.subtitle or "", *(card.lines or [])])
        words = len([w for w in all_txt.split() if w.strip()])
        wps = words / max(0.2, card.duration_sec)
        if wps > 3.5 or card.duration_sec < 1.8:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="reading_speed",
                    message=f"Titelkort '{card.id}' har {words} ord på {card.duration_sec:.2f}s ({wps:.1f} ord/s) — anbefalet <= 3.5 ord/s og >= 1.8s.",
                    target_id=card.id,
                    time_sec=card.start_sec,
                )
            )
        if timeline.aspect_ratio == "9:16" and card.transparent_overlay:
            if card.style == "cinema_70s":
                yr = float(card.y_ratio if card.y_ratio is not None else 0.44)
                if yr < 0.16 or yr > 0.72:
                    issues.append(
                        QAIssue(
                            severity="warning",
                            code="safe_zone",
                            message=f"70'er-titelkort '{card.id}' ved y_ratio={yr:.2f} ligger uden for 9:16 Safe Zone (0.16..0.72).",
                            target_id=card.id,
                            time_sec=card.start_sec,
                        )
                    )
            else:
                issues.append(
                    QAIssue(
                        severity="warning",
                        code="safe_zone",
                        message=f"Overlay-titelkort '{card.id}' i 9:16 nederste tredjedel kan kollidere med Reels/Shorts UI-bund.",
                        target_id=card.id,
                        time_sec=card.start_sec,
                    )
                )
        elif timeline.aspect_ratio == "4:5" and card.transparent_overlay:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="linkedin_4x5_safe_zone",
                    message=f"Overlay-titelkort '{card.id}' i 4:5 nederste tredjedel kan kollidere med LinkedIn mobil-UI; placer tekster i y: 140..340.",
                    target_id=card.id,
                    time_sec=card.start_sec,
                )
            )

    # 2a. V2 filmiske 16mm Optical Titles: manglende statiske masker & 9:16 Safe Zones
    for ot in getattr(timeline, "v2_optical_titles", []):
        if ot.depth_map_path:
            dp = resolve_project_path(project_root, ot.depth_map_path)
            if not dp.exists():
                issues.append(
                    QAIssue(
                        severity="error",
                        code="missing_optical_depth_map",
                        message=f"OpticalTitle '{ot.id}' mangler depth_map_path: {dp}",
                        target_id=ot.id,
                        time_sec=ot.start_sec,
                    )
                )
        if ot.matte_path:
            mp = resolve_project_path(project_root, ot.matte_path)
            if not mp.exists():
                issues.append(
                    QAIssue(
                        severity="error",
                        code="missing_optical_matte",
                        message=f"OpticalTitle '{ot.id}' mangler matte_path: {mp}",
                        target_id=ot.id,
                        time_sec=ot.start_sec,
                    )
                )
        if timeline.aspect_ratio == "9:16" and (ot.y_ratio < 0.12 or ot.y_ratio > 0.76):
            issues.append(
                QAIssue(
                    severity="warning",
                    code="optical_title_safe_zone",
                    message=f"OpticalTitle '{ot.id}' ved y_ratio={ot.y_ratio:.2f} ligger tæt på 9:16 UI-kanten (anbefalet 0.12..0.76).",
                    target_id=ot.id,
                    time_sec=ot.start_sec,
                )
            )

    # 2b. V2 deterministiske HTML/SVG web overlays: manglende template, JS-fejl, tom alpha & Safe Zones
    ig26_box = SAFE_ZONE_PROFILES["universal_ig_2026"]["universal_box"]
    for ov in timeline.v2_overlays:
        eff_safe_box = ov.safe_box
        if eff_safe_box is None and timeline.aspect_ratio == "9:16" and safe_zone_profile == "universal_ig_2026":
            eff_safe_box = [
                int(round(ig26_box["x_min"] * timeline.width)),
                int(round(ig26_box["y_min"] * timeline.height)),
                int(round(ig26_box["x_max"] * timeline.width)),
                int(round(ig26_box["y_max"] * timeline.height)),
            ]
        ov_issues = probe_web_overlay_qa(
            template_ref=ov.template,
            width=timeline.width,
            height=timeline.height,
            fps=int(round(timeline.fps)),
            duration_ms=ov.duration_sec * 1000.0,
            props=ov.props,
            cache_dir=resolve_render_cache_root(project_root, cache_root) / "overlays",
            aspect=timeline.aspect_ratio,
            role=ov.role,
            safe_box=eff_safe_box,
            require_non_empty=ov.require_non_empty,
            base_dirs=[project_root],
            layer_id=ov.id,
        )
        for oi in ov_issues:
            issues.append(
                QAIssue(
                    severity=oi["severity"],
                    code=oi["code"],
                    message=oi["message"],
                    target_id=ov.id,
                    time_sec=ov.start_sec,
                )
            )

    # 3. Lydspor: manglende filer, clipping, auto-ducking og indledende musikstilhed
    for aclip in [*timeline.a1_voiceover, *timeline.a2_sfx, *timeline.a3_music]:
        if not aclip.source_path.startswith("preset:"):
            ap = resolve_project_path(project_root, aclip.source_path)
            if not ap.exists():
                issues.append(
                    QAIssue(
                        severity="error",
                        code="missing_audio_file",
                        message=f"Lydfil mangler for '{aclip.id}': {ap}",
                        target_id=aclip.id,
                        time_sec=aclip.timeline_start_sec,
                    )
                )
                continue
        if aclip.gain_db > 12.0:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="high_gain",
                    message=f"Lydklip '{aclip.id}' har høj gain ({aclip.gain_db:+.1f} dB).",
                    target_id=aclip.id,
                    time_sec=aclip.timeline_start_sec,
                )
            )

    if timeline.a1_voiceover and timeline.a3_music:
        for mclip in timeline.a3_music:
            if not mclip.volume_keyframes and timeline.auto_duck_music_db > -3.0:
                issues.append(
                    QAIssue(
                        severity="warning",
                        code="unducked_vo",
                        message=f"Musikspor '{mclip.id}' mangler ducking-keyframes, og auto_duck_music_db ({timeline.auto_duck_music_db:.1f} dB) er svag.",
                        target_id=mclip.id,
                        time_sec=mclip.timeline_start_sec,
                    )
                )

    if timeline.mute_music_track_on_export:
        issues.append(
            QAIssue(
                severity="info",
                code="music_muted_on_export",
                message="A3 musikspor udelades deterministisk ved eksport (mute_music_track_on_export=True).",
            )
        )
    elif check_music_silence:
        for mclip in timeline.a3_music:
            if mclip.source_path.startswith("preset:"):
                continue
            mp = resolve_project_path(project_root, mclip.source_path)
            if mp.exists() and mclip.in_sec < 0.25:
                try:
                    lead = detect_leading_silence(mp)
                    if lead >= 1.0:
                        issues.append(
                            QAIssue(
                                severity="warning",
                                code="music_leading_silence",
                                message=(
                                    f"Musikspor '{mclip.id}' starter ved in_sec={mclip.in_sec:.2f}s, "
                                    f"men første hørbare tone er målt til {lead:.2f}s. Overvej at flytte in_sec frem."
                                ),
                                target_id=mclip.id,
                                time_sec=mclip.timeline_start_sec,
                            )
                        )
                except Exception:
                    pass

    if timeline.planned_silent_tail_sec > 0.0:
        tail_start = max(0.0, timeline.total_duration_sec - timeline.planned_silent_tail_sec)
        issues.append(
            QAIssue(
                severity="info",
                code="planned_silent_tail",
                message=(
                    f"Planlagt stille eftertekst-hale på {timeline.planned_silent_tail_sec:.2f}s "
                    f"(musik afskæres ved {tail_start:.2f}s)."
                ),
                time_sec=tail_start,
            )
        )
        for sclip in timeline.a2_sfx:
            if sclip.timeline_start_sec >= tail_start - 1e-3:
                issues.append(
                    QAIssue(
                        severity="warning",
                        code="audio_in_silent_tail",
                        message=f"SFX '{sclip.id}' starter ved {sclip.timeline_start_sec:.2f}s inde i den planlagte stille hale (>= {tail_start:.2f}s).",
                        target_id=sclip.id,
                        time_sec=sclip.timeline_start_sec,
                    )
                )

    # 4. Eventuel 16:9 <-> 9:16 paritetskontrol
    if sibling_timeline is not None:
        dur_diff = abs(timeline.total_duration_sec - sibling_timeline.total_duration_sec)
        if dur_diff > 0.5:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="aspect_parity",
                    message=(
                        f"Varighedsafvigelse mellem {timeline.aspect_ratio} ({timeline.total_duration_sec:.2f}s) "
                        f"og {sibling_timeline.aspect_ratio} ({sibling_timeline.total_duration_sec:.2f}s)."
                    ),
                )
            )
        if len(timeline.v1_segments) != len(sibling_timeline.v1_segments):
            issues.append(
                QAIssue(
                    severity="warning",
                    code="aspect_parity",
                    message=(
                        f"Antal V1-klip afviger mellem {timeline.aspect_ratio} ({len(timeline.v1_segments)}) "
                        f"og {sibling_timeline.aspect_ratio} ({len(sibling_timeline.v1_segments)})."
                    ),
                )
            )

    err_n = sum(1 for i in issues if i.severity == "error")
    warn_n = sum(1 for i in issues if i.severity == "warning")
    info_n = sum(1 for i in issues if i.severity == "info")
    return QAReport(
        ok=(err_n == 0),
        timeline_id=tid,
        error_count=err_n,
        warning_count=warn_n,
        info_count=info_n,
        issues=issues,
    )
