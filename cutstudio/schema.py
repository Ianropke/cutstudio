"""Pydantic-datamodeller og tidskode-hjælpere for CutStudio (100 % bagudkompatibel med bryllupsvideo)."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

from cutstudio.studio_fabric import validate_fps


def format_tc(seconds: float, fps: float = 25.0) -> str:
    """Formatér sekunder som MM:SS.ff (25 fps standard)."""
    if seconds < 0:
        seconds = 0.0
    total_frames = round(seconds * fps)
    fps_int = max(1, round(fps))
    frames = total_frames % fps_int
    total_secs = total_frames // fps_int
    mins = total_secs // 60
    secs = total_secs % 60
    return f"{mins:02d}:{secs:02d}.{frames:02d}"


def quantize_to_fps(seconds: float, fps: float = 25.0) -> float:
    """Kvantisér tidspunkt til nærmeste hele frame på projektets basistidslinje."""
    return round(seconds * fps) / fps


class AudioPeak(BaseModel):
    time_sec: float = Field(ge=0.0)
    level_db: float
    label: str | None = None


class TranscriptSegment(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str


class ReactionWindow(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    person: str = Field(description="f.eks. Pooja, Ian, Begge")
    description: str
    timing_type: Literal["pre_action", "action", "post_action", "spontaneous"] = "action"


class MotionAnchor(BaseModel):
    time_sec: float = Field(ge=0.0)
    subject: str = Field(description="f.eks. Rødt tørklæde, Blikretning, AeroPress")
    direction_or_color: str = Field(description="f.eks. venstre->højre, rød, nedad")
    cut_potential: str | None = None


class GeminiAnalysis(BaseModel):
    location: str | None = None
    people: list[str] = Field(default_factory=list)
    summary: str = ""
    scene_guess: str | None = None
    tags: list[str] = Field(default_factory=list)
    framing: str | None = None
    usable_ambient_sound: str | None = None
    reactions: list[ReactionWindow] = Field(default_factory=list)
    motion_anchors: list[MotionAnchor] = Field(default_factory=list)
    best_moments: list[str] = Field(default_factory=list)
    editorial_notes: str | None = None
    source: Literal["gemini", "unindexed"] = "unindexed"


class ClipEntry(BaseModel):
    clip_id: str
    media_type: Literal["video", "image"] = "video"
    source_path: str
    proxy_path: str | None = None
    clean_path: str | None = None
    duration_sec: float = Field(gt=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    display_width: int = Field(gt=0)
    display_height: int = Field(gt=0)
    rotation: int = 0
    orientation: Literal["vertical", "horizontal", "square"]
    fps: float = Field(gt=0.0)
    avg_fps: float = Field(gt=0.0)
    is_vfr: bool = False
    is_hdr: bool = False
    color_transfer: str | None = None
    color_primaries: str | None = None
    codec_name: str | None = None
    has_audio: bool = False
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    audio_peaks: list[AudioPeak] = Field(default_factory=list)
    analysis: GeminiAnalysis = Field(default_factory=GeminiAnalysis)


class ClipsIndex(BaseModel):
    version: str = "1.0"
    generated_at: str
    clips: list[ClipEntry] = Field(default_factory=list)

    def by_id(self) -> dict[str, ClipEntry]:
        return {c.clip_id: c for c in self.clips}


class CropBox(BaseModel):
    """Normaliseret udsnit (0..1) til at fjerne uønskede elementer i billedkanten."""

    x: float = Field(ge=0.0, lt=1.0)
    y: float = Field(ge=0.0, lt=1.0)
    w: float = Field(gt=0.05, le=1.0)
    h: float = Field(gt=0.05, le=1.0)

    @model_validator(mode="after")
    def check_bounds(self) -> "CropBox":
        if self.x + self.w > 1.001:
            raise ValueError(f"CropBox x + w ({self.x + self.w:.3f}) må ikke overstige 1.0.")
        if self.y + self.h > 1.001:
            raise ValueError(f"CropBox y + h ({self.y + self.h:.3f}) må ikke overstige 1.0.")
        return self


class CompanionPanel(BaseModel):
    """Sidepanel til diptykon/triptykon/split/grid i 16:9 og 9:16."""

    clip_id: str
    in_sec: float = Field(default=0.0, ge=0.0)
    speed: float = Field(default=1.0, gt=0.05, le=8.0)
    crop: CropBox | None = None
    stabilize: bool | None = None
    stabilize_smoothing: int = Field(default=16, ge=1, le=60)


class StutterEvent(BaseModel):
    """Rytmisk beat-stutter: gentager et kort frame-vindue N gange på et slag uden A/V-drift."""

    at_sec: float = Field(ge=0.0)
    window_frames: int = Field(default=3, ge=1, le=12)
    repeats: int = Field(default=3, ge=2, le=8)


class FrameEchoConfig(BaseModel):
    """Temporal step-printing / frame-echo ring-buffer (Wong Kar-wai effekt, 8 GB RAM-sikker maks. 6 frames)."""

    frames: int = Field(default=4, ge=2, le=6)
    decay: float = Field(default=0.65, gt=0.05, lt=0.98)
    blend_mode: Literal["alpha", "screen", "lighten"] = "screen"
    step_frames: int = Field(default=1, ge=1, le=4)


class VideoSegment(BaseModel):
    """Et klip på hovedbilledsporet V1 (med valgfri tilknyttet reallyd på A2)."""

    id: str
    clip_id: str
    scene: str = "Hovedscene"
    in_sec: float = Field(ge=0.0)
    out_sec: float = Field(gt=0.0)
    speed: float = Field(default=1.0, gt=0.05, le=8.0)
    optical_flow: bool = False
    layout_mode: Literal[
        "fill", "postcard", "fit", "diptych", "triptych",
        "split_2h", "split_2v", "grid_2x2", "frame_4x3",
    ] = "postcard"
    bg_color: str = "#F4EFE6"
    crop: CropBox | None = None
    rotate_deg: Literal[0, 90, 180, 270] = 0
    gamma: float = Field(default=1.0, ge=0.5, le=1.8)
    brightness: float = Field(default=0.0, ge=-0.3, le=0.3)
    zoom_start: float = Field(default=1.0, ge=1.0, le=2.0)
    zoom_end: float = Field(default=1.0, ge=1.0, le=2.0)
    zoom_ease: Literal["linear", "ease_in", "ease_out", "ease_in_out", "punch_in", "punch_out"] = "ease_in_out"
    zoom_anchor_x: float = Field(default=0.5, ge=0.0, le=1.0)
    zoom_anchor_y: float = Field(default=0.5, ge=0.0, le=1.0)
    speed_ramp: Literal["none", "ramp_in", "ramp_out", "pulse_dip", "burst_mid"] = "none"
    speed_ramp_strength: float = Field(default=0.5, ge=0.0, le=0.85)
    stutter_events: list[StutterEvent] = Field(default_factory=list)
    output_stepped_fps: float | None = Field(default=None, gt=0.0, le=30.0)
    frame_echo: FrameEchoConfig | None = None
    stabilize: bool | None = None
    stabilize_smoothing: int = Field(default=16, ge=1, le=60)
    video_override: str | None = None
    video_override_offset_sec: float = Field(default=0.0, ge=0.0)
    video_override_is_timeline_speed: bool = False
    bridge_span_id: str | None = None
    library_refs: list[str] = Field(default_factory=list)
    companion_panels: list[CompanionPanel] = Field(default_factory=list)
    source_type: Literal["photo", "video", "blender_3d"] = "video"
    overlay_layers: list[dict[str, Any]] = Field(default_factory=list)
    use_source_audio: bool = True
    audio_gain_db: float = 0.0
    audio_in_offset: float = 0.0
    audio_out_offset: float = 0.0
    transition_in: Literal[
        "cut", "whip_left", "whip_right", "dip_cream", "dissolve",
        "flash_white", "flash_invert", "dip_black", "zoom_in", "smooth_left", "smooth_right", "hblur",
    ] = "cut"
    transition_duration_sec: float = Field(default=0.24, ge=0.06, le=1.5)
    transition_note: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def check_in_out(self) -> "VideoSegment":
        if self.out_sec <= self.in_sec:
            raise ValueError(
                f"Segment '{self.id}': out_sec ({self.out_sec}) skal være større end in_sec ({self.in_sec})."
            )
        return self

    @property
    def timeline_duration_sec(self) -> float:
        return (self.out_sec - self.in_sec) / self.speed


class TitleCard(BaseModel):
    """V2 grafisk kort (f.eks. kapitelkort, 70'er-ekspeditionstitel eller slutkort)."""

    id: str
    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    title: str
    subtitle: str | None = None
    lines: list[str] | None = None
    bg_color: str = "#F4EFE6"
    text_color: str = "#1F2421"
    accent_color: str = "#B5382A"
    transparent_overlay: bool = False
    style: Literal["default", "cinema_70s"] = "default"
    font_family: Literal["futura_bold", "helvetica_bold", "baskerville_bold"] = "futura_bold"
    y_ratio: float | None = Field(default=None, ge=0.08, le=0.90)
    letter_spacing: float = Field(default=0.0, ge=0.0, le=0.8)
    title_size: int | None = Field(default=None, ge=18, le=180)
    subtitle_size: int | None = Field(default=None, ge=14, le=120)
    fade_in_sec: float = Field(default=0.0, ge=0.0, le=2.0)
    fade_out_sec: float = Field(default=0.0, ge=0.0, le=2.0)
    bloom: float = Field(default=0.0, ge=0.0, le=0.8)
    film_grain: float = Field(default=0.0, ge=0.0, le=0.15)
    shadow_opacity: float = Field(default=0.55, ge=0.0, le=1.0)
    scrim_opacity: float = Field(default=0.0, ge=0.0, le=0.85)


class WebOverlay(BaseModel):
    """V2 deterministisk HTML/SVG/Canvas motion overlay (post-grade, content-addressed cache)."""

    id: str
    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    template: str
    props: dict[str, Any] = Field(default_factory=dict)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    role: str = "overlay"
    safe_box: list[int] | None = None
    require_non_empty: bool = True
    render_scale: Literal[1, 2] = 2


class OpticalTitleSpec(BaseModel):
    """V2 filmisk 16mm Optical Title (dybde-okklusion, optical flow-lock, per-glyph korn-erosion, cv2.remap, halation)."""

    id: str
    text: str
    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    preset: Literal["nfb_optical_print", "emulsion_drift", "emulsion_drift_plus", "sub_luma_watermark", "custom"] = "nfb_optical_print"
    font_family: str | None = None
    font_size: int | None = Field(default=None, ge=16, le=240)
    letter_spacing_em: float | None = Field(default=None, ge=-0.08, le=1.2)
    tracking_expand_em: float | None = Field(default=None, ge=-0.10, le=0.60)
    x_ratio: float = Field(default=0.50, ge=0.05, le=0.95)
    y_ratio: float = Field(default=0.18, ge=0.06, le=0.90)
    align: Literal["left", "center", "right"] = "center"
    text_color: str | None = None
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    blend_mode: Literal["screen", "luma_reactive", "soft_light", "sub_luma", "emulsion_hybrid", "normal"] | None = None
    contrast_bed_strength: float | None = Field(default=None, ge=0.0, le=0.35)
    contrast_bed_radius_px: float | None = Field(default=None, ge=8.0, le=120.0)
    fade_in_sec: float | None = Field(default=None, ge=0.0, le=4.0)
    fade_out_sec: float | None = Field(default=None, ge=0.0, le=4.0)
    glyph_stagger_sec: float | None = Field(default=None, ge=0.0, le=2.5)
    glyph_order: Literal["left_to_right", "center_out", "organic", "right_to_left"] | None = None
    glyph_drift_px: float | None = Field(default=None, ge=-60.0, le=60.0)
    erosion_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    refraction_strength: float | None = Field(default=None, ge=0.0, le=30.0)
    refraction_hold_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    dissolve_blur_px: float | None = Field(default=None, ge=0.0, le=16.0)
    halation_strength: float | None = Field(default=None, ge=0.0, le=1.8)
    halation_anisotropy: float | None = Field(default=None, ge=1.0, le=6.0)
    halation_color: str | None = None
    halation_light_wrap: float | None = Field(default=None, ge=0.0, le=0.6)
    optical_mtf_blur_px: float | None = Field(default=None, ge=0.0, le=4.0)
    ink_bleed: float | None = Field(default=None, ge=0.0, le=1.0)
    gate_weave_px: float | None = Field(default=None, ge=0.0, le=2.0)
    chromatic_aberration_px: float | None = Field(default=None, ge=0.0, le=3.0)
    grain_amount: float | None = Field(default=None, ge=0.0, le=0.25)
    scene_color_bleed: float | None = Field(default=None, ge=0.0, le=0.7)
    occlusion_mode: Literal["none", "depth", "foreground_matte", "depth_and_matte"] = "none"
    depth_threshold: float = Field(default=0.035, ge=0.0, le=1.0)
    depth_softness: float = Field(default=0.020, ge=0.002, le=0.25)
    occlusion_feather_px: float = Field(default=1.5, ge=0.0, le=12.0)
    occlusion_edge_refine: bool = True
    occlusion_stride: int = Field(default=6, ge=1, le=24)
    occlusion_invert: bool = False
    depth_map_path: str | None = None
    matte_path: str | None = None
    optical_flow_lock: bool = True
    parallax_factor: float = Field(default=0.78, ge=-1.5, le=2.0)


class VolumeKeyframe(BaseModel):
    time_sec: float = Field(ge=0.0)
    gain_db: float


class AudioClip(BaseModel):
    """Uafhængigt lydklip til A1 (Voiceover), A2 (ekstra reallyd) eller A3 (Musik)."""

    id: str
    source_path: str
    timeline_start_sec: float = Field(ge=0.0)
    in_sec: float = Field(default=0.0, ge=0.0)
    out_sec: float | None = Field(default=None, gt=0.0)
    gain_db: float = 0.0
    fade_in_sec: float = Field(default=0.0, ge=0.0)
    fade_out_sec: float = Field(default=0.0, ge=0.0)
    volume_keyframes: list[VolumeKeyframe] = Field(default_factory=list)
    note: str | None = None


class Marker(BaseModel):
    """Tidslinje-markør til beats, kapitler eller review-nedslag."""

    id: str
    time_sec: float = Field(ge=0.0)
    label: str
    kind: Literal["note", "beat", "chapter", "review"] = "note"
    color: str = "#6E5075"


class PortalReflectionConfig(BaseModel):
    """Valgfri refleksions-overgang: starter som screen/lighten ved lav skala og fader til normal."""

    enabled: bool = False
    mode: Literal["screen", "lighten"] = "screen"
    min_opacity: float = Field(default=0.30, ge=0.0, le=1.0)
    fade_start_screen_frac: float = Field(default=0.15, ge=0.02, le=0.95)
    fade_end_screen_frac: float = Field(default=0.50, ge=0.05, le=1.0)

    @model_validator(mode="after")
    def check_fade_range(self) -> "PortalReflectionConfig":
        if self.fade_end_screen_frac <= self.fade_start_screen_frac:
            raise ValueError(
                f"PortalReflectionConfig: fade_end_screen_frac ({self.fade_end_screen_frac}) "
                f"skal være større end fade_start_screen_frac ({self.fade_start_screen_frac})."
            )
        return self


class PortalSpec(BaseModel):
    """Portalkoordinater i kildebilledets normaliserede rum [0..1] for overgang til næste lag."""

    kind: Literal["pupil", "sunglasses", "glass", "window", "doorway", "luma", "screen", "custom"] = "pupil"
    anchor_x: float = Field(default=0.5, ge=0.02, le=0.98)
    anchor_y: float = Field(default=0.5, ge=0.02, le=0.98)
    portal_scale: float = Field(default=0.22, ge=0.02, le=0.65)
    aspect_ratio_xy: float = Field(default=1.0, ge=0.25, le=4.0)
    rotation_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    mask_shape: Literal["ellipse", "circle", "rect", "custom_alpha", "full_dissolve"] = "ellipse"
    mask_path: str | None = None
    aperture_mask_path: str | None = None
    occlusion_mask_path: str | None = None
    exit_alpha_fade: bool = True
    feather_px: float = Field(default=28.0, ge=0.0, le=200.0)
    reflection_blend: PortalReflectionConfig = Field(default_factory=PortalReflectionConfig)


class PortalNode(BaseModel):
    """Ét lag i en kontinuerlig portal_chain (foto, 2.5D-foto, makro-bridge, Live Photo eller 3D-videobro)."""

    id: str
    clip_id: str
    role: Literal["photo", "macro_bridge", "video_bridge", "live_photo"] = "photo"
    optional_in_animatic: bool = False
    target_time_sec: float | None = Field(default=None, ge=0.0)
    portal: PortalSpec | None = None
    focus_x: float | None = Field(default=None, ge=0.0, le=1.0)
    focus_y: float | None = Field(default=None, ge=0.0, le=1.0)
    depth_map_path: str | None = None
    depth_parallax_strength: float = Field(default=0.0, ge=0.0, le=0.08)
    video_in_sec: float = Field(default=0.0, ge=0.0)
    video_out_sec: float | None = Field(default=None, gt=0.0)
    video_speed: float = Field(default=1.0, gt=0.1, le=4.0)
    video_tail_speed_mult: float = Field(default=1.0, ge=1.0, le=3.5)
    video_tail_start_frac: float = Field(default=0.68, ge=0.30, le=0.95)
    entry_zoom_scale: float = Field(default=1.0, ge=1.0, le=2.0)
    exit_zoom_scale: float = Field(default=1.0, ge=1.0, le=2.0)
    zoom_pivot_y: float = Field(default=0.5, ge=0.05, le=0.95)
    zoom_ease: Literal["linear", "ease_in", "ease_in_cubic", "ease_out", "ease_in_out"] = "linear"
    crossfade_in_sec: float = Field(default=0.0, ge=0.0, le=1.0)
    crossfade_follow_motion: bool = True
    luma_offset: float = Field(default=0.0, ge=-40.0, le=40.0)
    contrast_scale: float = Field(default=1.0, ge=0.6, le=1.5)
    note: str | None = None


class PortalBeatPulse(BaseModel):
    """Blød musikalsk hastighedsmodulation på dybdekurven Z(t) (uden kameraet stopper)."""

    enabled: bool = False
    bpm: float = Field(default=84.0, ge=30.0, le=240.0)
    offset_sec: float = Field(default=0.0, ge=0.0)
    amplitude: float = Field(default=0.06, ge=0.0, le=0.25)


class PortalDepthCurve(BaseModel):
    """Global dybdekurve-opsætning for portal_chain."""

    easing: Literal["linear_log", "smooth_log", "c1_hermite"] = "linear_log"
    intro_hold_sec: float = Field(default=0.0, ge=0.0, le=15.0)
    outro_ma_hold_sec: float = Field(default=0.0, ge=0.0, le=15.0)
    outro_ease_out_scale: float = Field(default=0.05, ge=0.0, le=0.25)
    outro_match_velocity: bool = False
    beat_pulse: PortalBeatPulse = Field(default_factory=PortalBeatPulse)


class PortalPostFxConfig(BaseModel):
    """Skærmrums-effekter der påføres EFTER zoom-transform for ensartet analog tekstur."""

    grain_amount: float = Field(default=0.03, ge=0.0, le=0.20)
    grain_size_px: Literal[1, 2] = 2
    halation_amount: float = Field(default=0.0, ge=0.0, le=0.80)
    halation_threshold: float = Field(default=0.78, ge=0.30, le=0.99)
    halation_radius_px: float = Field(default=14.0, ge=2.0, le=60.0)
    vignette_amount: float = Field(default=0.14, ge=0.0, le=0.75)
    color_bridge_strength: float = Field(default=0.0, ge=0.0, le=0.80)
    tunnel_depth_shadow: float = Field(default=0.45, ge=0.0, le=0.90)
    foreground_exit_blur_px: float = Field(default=3.0, ge=0.0, le=12.0)
    resample_quality: Literal["bilinear", "bicubic", "lanczos"] = "lanczos"
    radial_motion_blur: float = Field(default=0.0, ge=0.0, le=1.0)
    camera_micro_float: float = Field(default=0.0, ge=0.0, le=1.0)
    film_grade_preset: Literal["none", "boc_16mm"] = "none"
    chromatic_aberration_px: float = Field(default=0.0, ge=0.0, le=4.0)


class PortalMemoryConfig(BaseModel):
    """Apple M1 8 GB RAM-sikring: sliding-window lagcache og kilde-opskaleringsloft."""

    max_resident_layers: int = Field(default=3, ge=2, le=4)
    max_source_long_edge_px: int = Field(default=3840, ge=720, le=8192)


class PortalChainConfig(BaseModel):
    """Deklarativ konfiguration for kontinuerlig 'infinite portal zoom'-sekvens på V1."""

    enabled: bool = True
    duration_sec: float = Field(gt=0.0)
    skip_macro_bridges_in_proxy: bool = True
    allow_nested_grandchild: bool = False
    depth_curve: PortalDepthCurve = Field(default_factory=PortalDepthCurve)
    post_fx: PortalPostFxConfig = Field(default_factory=PortalPostFxConfig)
    memory: PortalMemoryConfig = Field(default_factory=PortalMemoryConfig)
    nodes: list[PortalNode] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_nodes(self) -> "PortalChainConfig":
        if not self.enabled:
            return self
        if len(self.nodes) < 2:
            raise ValueError("portal_chain kræver mindst 2 noder, når enabled=True.")
        seen_ids: set[str] = set()
        prev_t: float | None = None
        for node in self.nodes:
            if node.id in seen_ids:
                raise ValueError(f"Duplikeret portal_chain node-id: '{node.id}'.")
            seen_ids.add(node.id)
            if node.target_time_sec is not None:
                if prev_t is not None and node.target_time_sec <= prev_t:
                    raise ValueError(
                        f"Portal-node '{node.id}': target_time_sec ({node.target_time_sec}) "
                        f"skal være strengt stigende efter {prev_t}."
                    )
                if node.target_time_sec > self.duration_sec + 1e-3:
                    raise ValueError(
                        f"Portal-node '{node.id}': target_time_sec ({node.target_time_sec}) "
                        f"overstiger duration_sec ({self.duration_sec})."
                    )
                prev_t = node.target_time_sec
        return self


ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
}

UHD_4K_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (3840, 2160),
    "9:16": (2160, 3840),
    "4:5": (2160, 2700),
    "1:1": (2160, 2160),
}


def aspect_dimensions(aspect: str) -> tuple[int, int]:
    """Returnér standard (width, height) for et billedformat."""
    return ASPECT_DIMENSIONS.get(aspect, (1920, 1080))


def uhd_4k_dimensions(aspect: str) -> tuple[int, int]:
    """Returnér 4K UHD (width, height) for et billedformat."""
    return UHD_4K_DIMENSIONS.get(aspect, (3840, 2160))


class Timeline(BaseModel):
    name: str
    version: str = "v01"
    description: str = ""
    fps: float = Field(default=25.0, gt=0.0)
    aspect_ratio: Literal["16:9", "9:16", "4:5", "1:1"] = "16:9"
    width: int = Field(default=1920, gt=0)
    height: int = Field(default=1080, gt=0)
    v1_segments: list[VideoSegment] = Field(default_factory=list)
    v2_titles: list[TitleCard] = Field(default_factory=list)
    v2_optical_titles: list[OpticalTitleSpec] = Field(default_factory=list)
    v2_overlays: list[WebOverlay] = Field(default_factory=list)
    a1_voiceover: list[AudioClip] = Field(default_factory=list)
    a2_sfx: list[AudioClip] = Field(default_factory=list)
    a3_music: list[AudioClip] = Field(default_factory=list)
    markers: list[Marker] = Field(default_factory=list)
    auto_duck_music_db: float = -10.0
    target_lufs: float | None = Field(default=None, ge=-24.0, le=-8.0)
    style_pack: str | None = None
    look_lut: str | None = None
    film_grain: float = Field(default=0.0, ge=0.0, le=12.0)
    default_stabilize: bool = False
    audio_start_offset_ms: int = Field(default=0, ge=0)
    mute_music_track_on_export: bool = False
    planned_silent_tail_sec: float = Field(default=0.0, ge=0.0)
    beat_map_path: str | None = None
    visual_glue: dict[str, Any] | None = None
    ducking_config: dict[str, Any] | None = None
    portal_chain: PortalChainConfig | None = None
    speech_chain_enabled: bool = False
    room_tone_path: str | None = None
    room_tone_gain_db: float = Field(default=-34.0, ge=-60.0, le=-6.0)

    @field_validator("fps")
    @classmethod
    def check_fps(cls, v: float) -> float:
        return float(validate_fps(v, default=25))

    @model_validator(mode="after")
    def sync_dimensions(self) -> "Timeline":
        target = ASPECT_DIMENSIONS.get(self.aspect_ratio)
        if target is not None:
            other_defaults = {v for k, v in ASPECT_DIMENSIONS.items() if k != self.aspect_ratio}
            wrong_orient = (
                (self.aspect_ratio == "16:9" and self.height > self.width)
                or (self.aspect_ratio in ("9:16", "4:5") and self.width > self.height)
            )
            if (self.width, self.height) in other_defaults or wrong_orient:
                self.width, self.height = target
        return self

    def computed_v1_layout(self) -> list[dict]:
        """Returnér start/slut på tidslinjen for hvert V1-segment (inkl. evt. xfade-overlap)."""
        cursor = 0.0
        prev_dur = 0.0
        layout = []
        for idx, seg in enumerate(self.v1_segments):
            dur = quantize_to_fps(seg.timeline_duration_sec, self.fps)
            overlap = 0.0
            if idx > 0 and seg.transition_in != "cut":
                max_ov = min(seg.transition_duration_sec, prev_dur * 0.4, dur * 0.4)
                overlap = quantize_to_fps(max(0.0, max_ov), self.fps)
            start = quantize_to_fps(max(0.0, cursor - overlap), self.fps)
            end = quantize_to_fps(start + dur, self.fps)
            layout.append(
                {
                    "segment": seg,
                    "timeline_start": start,
                    "timeline_end": end,
                    "timeline_duration": quantize_to_fps(end - start, self.fps),
                    "transition_overlap": overlap,
                }
            )
            cursor = end
            prev_dur = quantize_to_fps(end - start, self.fps)
        return layout

    @property
    def total_duration_sec(self) -> float:
        layout = self.computed_v1_layout()
        v1_end = layout[-1]["timeline_end"] if layout else 0.0
        if self.portal_chain is not None and self.portal_chain.enabled:
            v1_end = max(v1_end, quantize_to_fps(float(self.portal_chain.duration_sec), self.fps))
        title_end = max((t.start_sec + t.duration_sec for t in self.v2_titles), default=0.0)
        opt_end = max((o.start_sec + o.duration_sec for o in self.v2_optical_titles), default=0.0)
        ov_end = max((o.start_sec + o.duration_sec for o in self.v2_overlays), default=0.0)
        return max(v1_end, title_end, opt_end, ov_end)


class ProjectConfig(BaseModel):
    """Konfiguration for et videoprojekt i CutStudio."""

    id: str
    name: str
    description: str = ""
    default_fps: float = Field(default=25.0, gt=0.0)
    default_aspect: Literal["16:9", "9:16", "4:5", "1:1"] = "16:9"
    default_lut: str | None = None
    brand_colors: dict[str, str] = Field(
        default_factory=lambda: {"bg": "#F4EFE6", "accent": "#6E5075", "ink": "#1F2421"}
    )
    safe_zone_preset: Literal["instagram_9x16", "linkedin_4x5", "cinema_16x9", "none"] = "instagram_9x16"
    read_only_edits: bool = False
    library_refs: list[str] = Field(default_factory=list)

    @field_validator("default_fps")
    @classmethod
    def check_default_fps(cls, v: float) -> float:
        return float(validate_fps(v, default=25))


class QAIssue(BaseModel):
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    target_id: str | None = None
    time_sec: float | None = None


class QAReport(BaseModel):
    ok: bool
    timeline_id: str
    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    issues: list[QAIssue] = Field(default_factory=list)


class TimelineDiff(BaseModel):
    from_version: str
    to_version: str
    duration_delta_sec: float
    added_segments: list[str] = Field(default_factory=list)
    removed_segments: list[str] = Field(default_factory=list)
    modified_segments: list[dict] = Field(default_factory=list)
    audio_changes: list[str] = Field(default_factory=list)
    overlay_changes: list[str] = Field(default_factory=list)


class RenderResult(BaseModel):
    out_mp4: str
    duration_sec: float
    segments_total: int
    cache_hits: int
    cache_misses: int
    elapsed_sec: float
    silent_out_mp4: str | None = None
    audio_streams_preview: int | None = None
    audio_streams_silent: int | None = None
    instagram_sync_guide: dict | None = None
    render_profile: Literal["proxy", "master"] = "master"
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    used_originals: bool | None = None
    uhd_4k: bool = False
    seam_metrics_json: str | None = None


def validate_timeline_against_index(timeline: Timeline, index: ClipsIndex) -> list[str]:
    """Returnér en liste af fejlbeskeder; tom liste betyder fuldt gyldig tidslinje."""
    errors: list[str] = []
    clips_map = index.by_id()
    has_portal_chain = timeline.portal_chain is not None and timeline.portal_chain.enabled
    if not timeline.v1_segments and not has_portal_chain:
        errors.append("Tidslinjen har ingen klip på V1.")
        return errors

    if has_portal_chain and timeline.portal_chain is not None:
        if len(timeline.portal_chain.nodes) < 2:
            errors.append("portal_chain kræver mindst 2 noder.")
        for node in timeline.portal_chain.nodes:
            if node.clip_id not in clips_map:
                errors.append(f"Portal-node '{node.id}' refererer til ukendt clip_id '{node.clip_id}'.")

    for seg in timeline.v1_segments:
        clip = clips_map.get(seg.clip_id)
        if clip is None:
            errors.append(f"Segment '{seg.id}' refererer til ukendt clip_id '{seg.clip_id}'.")
            continue
        if clip.media_type != "image" and seg.out_sec > clip.duration_sec + 0.05:
            errors.append(
                f"Segment '{seg.id}' ({seg.clip_id}): out_sec={seg.out_sec:.2f}s overstiger klippets længde ({clip.duration_sec:.2f}s)."
            )
        if seg.audio_in_offset < 0 and (seg.in_sec + seg.audio_in_offset) < -0.05:
            errors.append(
                f"Segment '{seg.id}': J-cut audio_in_offset={seg.audio_in_offset:.2f}s rækker før 0.0s i kilden (in_sec={seg.in_sec:.2f}s)."
            )
        if clip.media_type != "image" and seg.audio_out_offset > 0 and (seg.out_sec + seg.audio_out_offset) > clip.duration_sec + 0.05:
            errors.append(
                f"Segment '{seg.id}': L-cut audio_out_offset={seg.audio_out_offset:.2f}s rækker ud over klippets slutning ({clip.duration_sec:.2f}s)."
            )
        for p_idx, panel in enumerate(seg.companion_panels):
            pclip = clips_map.get(panel.clip_id)
            if pclip is None:
                errors.append(f"Segment '{seg.id}' companion_panel[{p_idx}] refererer til ukendt clip_id '{panel.clip_id}'.")
                continue
            if pclip.media_type != "image":
                req_end = panel.in_sec + seg.timeline_duration_sec * panel.speed
                if req_end > pclip.duration_sec + 0.05:
                    errors.append(
                        f"Segment '{seg.id}' companion_panel[{p_idx}] ({panel.clip_id}): kræver til {req_end:.2f}s, men klippet er kun {pclip.duration_sec:.2f}s."
                    )
    return errors
