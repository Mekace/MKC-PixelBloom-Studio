"""ModernGL tabanlı HDR + 2 Aşamalı Ping-Pong Bloom, 2.5D Kamera ve Offscreen Render Motoru."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import moderngl
import numpy as np

from core.code_overlay import CodeReelOverlay
from core.image_processor import ProcessedImage
from effects import BaseEffect, RenderState, create_effect_registry
from effects.base_effect import DEFAULT_INTRO_MODE, SHADERS_DIR

ASPECT_PRESETS: dict[str, Optional[float]] = {
    "9:16 Reels": 9.0 / 16.0,
    "1:1 Kare": 1.0,
    "16:9 Yatay": 16.0 / 9.0,
    "Serbest": None,
}


@dataclass
class CameraState:
    """2.5D orbit, zoom ve otomatik salınım (Auto-Sway) kamera durumu."""

    yaw: float = 0.0  # radyan
    pitch: float = 0.0  # radyan
    zoom: float = 1.0  # 1.0 = otomatik kadraj uyumu, <1 yakın, >1 uzak
    fov_deg: float = 42.0
    auto_sway: bool = False
    sway_speed: float = 0.65
    sway_amount: float = 0.32

    def copy(self) -> CameraState:
        return CameraState(
            yaw=self.yaw,
            pitch=self.pitch,
            zoom=self.zoom,
            fov_deg=self.fov_deg,
            auto_sway=self.auto_sway,
            sway_speed=self.sway_speed,
            sway_amount=self.sway_amount,
        )


@dataclass
class TypographyOverlayConfig:
    """Katman Kompozitörü: Herhangi bir arka plan efektinin üstüne binen canlı Tipografi/Logo katmanı."""

    enabled: bool = False
    sub_mode: str = "glass_chrome"
    source_mode: str = "text"
    logo_path: str = ""
    text_content: str = "PIXELBLOOM"
    font_path: str = ""
    font_size: int = 240
    scale: float = 0.78
    offset_y: float = -0.32
    opacity: float = 1.0
    blend_mode: str = "normal"  # "normal" | "add"
    color_primary: str = "#F2EDE4"
    color_secondary: str = "#E86A17"
    bloom_boost: float = 0.45

    def copy(self) -> TypographyOverlayConfig:
        return TypographyOverlayConfig(
            enabled=bool(self.enabled),
            sub_mode=str(self.sub_mode),
            source_mode=str(self.source_mode),
            logo_path=str(self.logo_path),
            text_content=str(self.text_content),
            font_path=str(self.font_path),
            font_size=int(self.font_size),
            scale=float(self.scale),
            offset_y=float(self.offset_y),
            opacity=float(self.opacity),
            blend_mode=str(self.blend_mode),
            color_primary=str(self.color_primary),
            color_secondary=str(self.color_secondary),
            bloom_boost=float(self.bloom_boost),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "sub_mode": str(self.sub_mode),
            "source_mode": str(self.source_mode),
            "logo_path": str(self.logo_path),
            "text_content": str(self.text_content),
            "font_path": str(self.font_path),
            "font_size": int(self.font_size),
            "scale": float(self.scale),
            "offset_y": float(self.offset_y),
            "opacity": float(self.opacity),
            "blend_mode": str(self.blend_mode),
            "color_primary": str(self.color_primary),
            "color_secondary": str(self.color_secondary),
            "bloom_boost": float(self.bloom_boost),
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> TypographyOverlayConfig:
        if not isinstance(data, dict):
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            sub_mode=str(data.get("sub_mode", "glass_chrome")),
            source_mode=str(data.get("source_mode", "text")),
            logo_path=str(data.get("logo_path", "")),
            text_content=str(data.get("text_content", "PIXELBLOOM")),
            font_path=str(data.get("font_path", "")),
            font_size=int(data.get("font_size", 240)),
            scale=float(data.get("scale", 0.78)),
            offset_y=float(data.get("offset_y", -0.32)),
            opacity=float(data.get("opacity", 1.0)),
            blend_mode=str(data.get("blend_mode", "normal")),
            color_primary=str(data.get("color_primary", "#F2EDE4")),
            color_secondary=str(data.get("color_secondary", "#E86A17")),
            bloom_boost=float(data.get("bloom_boost", 0.45)),
        )


def _perspective(fov_y_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fov_y_rad * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f_norm = np.linalg.norm(f)
    if f_norm < 1e-6:
        f = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        f = f / f_norm

    s = np.cross(f, up)
    s_norm = np.linalg.norm(s)
    if s_norm < 1e-6:
        s = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        s = s / s_norm

    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


class BloomRenderer:
    """HDR FBO, 2 aşamalı Ping-Pong Gaussian Bloom ve efekt yöneticisi."""

    def __init__(self, ctx: moderngl.Context, effects: Optional[dict[str, BaseEffect]] = None) -> None:
        self.ctx = ctx
        self.effects: dict[str, BaseEffect] = effects if effects is not None else create_effect_registry()
        self.active_effect_id: str = next(iter(self.effects.keys()))

        self.camera = CameraState()
        self.processed_image: Optional[ProcessedImage] = None

        # Katman Kompozitörü: Üst Tipografi/Logo katmanı
        self.typo_overlay = TypographyOverlayConfig()
        self._overlay_typo_fx: Optional[BaseEffect] = None

        # GPU görsel kaynakları
        self._point_vbo: Optional[moderngl.Buffer] = None
        self._point_count: int = 0
        self._image_tex: Optional[moderngl.Texture] = None
        self._depth_tex: Optional[moderngl.Texture] = None

        # Post-processing (Bloom) kaynakları
        self._quad_vbo: Optional[moderngl.Buffer] = None
        self._bright_prog: Optional[moderngl.Program] = None
        self._blur_prog: Optional[moderngl.Program] = None
        self._composite_prog: Optional[moderngl.Program] = None
        self._overlay_prog: Optional[moderngl.Program] = None
        self._bright_vao: Optional[moderngl.VertexArray] = None
        self._blur_vao: Optional[moderngl.VertexArray] = None
        self._composite_vao: Optional[moderngl.VertexArray] = None
        self._overlay_vao: Optional[moderngl.VertexArray] = None
        self._code_overlay = CodeReelOverlay(self.ctx)

        # FBO boyutları ve nesneleri
        self._fbo_size: tuple[int, int] = (0, 0)
        self._scene_tex: Optional[moderngl.Texture] = None
        self._scene_depth: Optional[moderngl.Renderbuffer] = None
        self._scene_fbo: Optional[moderngl.Framebuffer] = None
        self._bloom_tex_a: Optional[moderngl.Texture] = None
        self._bloom_fbo_a: Optional[moderngl.Framebuffer] = None
        self._bloom_tex_b: Optional[moderngl.Texture] = None
        self._bloom_fbo_b: Optional[moderngl.Framebuffer] = None
        self._bloom_tex_q_a: Optional[moderngl.Texture] = None
        self._bloom_fbo_q_a: Optional[moderngl.Framebuffer] = None
        self._bloom_tex_q_b: Optional[moderngl.Texture] = None
        self._bloom_fbo_q_b: Optional[moderngl.Framebuffer] = None

        self._init_post_processing()
        for effect in self.effects.values():
            effect.initialize(self.ctx)

    def _init_post_processing(self) -> None:
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._quad_vbo = self.ctx.buffer(quad.tobytes())

        vert = (SHADERS_DIR / "fullscreen.vert").read_text(encoding="utf-8")
        bright_frag = (SHADERS_DIR / "bloom_bright.frag").read_text(encoding="utf-8")
        blur_frag = (SHADERS_DIR / "bloom_blur.frag").read_text(encoding="utf-8")
        comp_frag = (SHADERS_DIR / "bloom_composite.frag").read_text(encoding="utf-8")
        overlay_frag = (SHADERS_DIR / "overlay_blit.frag").read_text(encoding="utf-8")

        self._bright_prog = self.ctx.program(vertex_shader=vert, fragment_shader=bright_frag)
        self._blur_prog = self.ctx.program(vertex_shader=vert, fragment_shader=blur_frag)
        self._composite_prog = self.ctx.program(vertex_shader=vert, fragment_shader=comp_frag)
        self._overlay_prog = self.ctx.program(vertex_shader=vert, fragment_shader=overlay_frag)

        self._bright_vao = self.ctx.vertex_array(self._bright_prog, [(self._quad_vbo, "2f", "aPos")])
        self._blur_vao = self.ctx.vertex_array(self._blur_prog, [(self._quad_vbo, "2f", "aPos")])
        self._composite_vao = self.ctx.vertex_array(self._composite_prog, [(self._quad_vbo, "2f", "aPos")])
        self._overlay_vao = self.ctx.vertex_array(self._overlay_prog, [(self._quad_vbo, "2f", "aPos")])

    @property
    def active_effect(self) -> BaseEffect:
        return self.effects[self.active_effect_id]

    def set_active_effect(self, effect_id: str) -> BaseEffect:
        if effect_id not in self.effects:
            raise KeyError(f"Efekt bulunamadı: {effect_id}")
        self.active_effect_id = effect_id
        effect = self.effects[effect_id]
        if self.processed_image is not None:
            effect.on_image_updated(
                self.ctx, self.processed_image, self._point_vbo, self._image_tex, self._depth_tex
            )
        return effect

    def upload_image(self, image: ProcessedImage) -> None:
        """İşlenmiş görselin nokta bulutu VBO'sunu ve RGBA/derinlik dokularını GPU'ya yükler."""
        self.processed_image = image
        self._release_image_resources()

        if image.point_count > 0:
            self._point_vbo = self.ctx.buffer(np.ascontiguousarray(image.vertex_data, dtype=np.float32).tobytes())
            self._point_count = image.point_count
        else:
            self._point_vbo = None
            self._point_count = 0

        # OpenGL'de (0, 0) sol-alt olduğu için görsel satırlarını dikey çevir
        h, w = image.rgba_image.shape[:2]
        rgba_gl = np.ascontiguousarray(image.rgba_image[::-1, :, :])
        self._image_tex = self.ctx.texture((w, h), 4, rgba_gl.tobytes())
        self._image_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._image_tex.repeat_x = False
        self._image_tex.repeat_y = False

        depth_gl = np.ascontiguousarray(image.depth_map[::-1, :])
        self._depth_tex = self.ctx.texture((w, h), 1, depth_gl.tobytes())
        self._depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._depth_tex.repeat_x = False
        self._depth_tex.repeat_y = False

        for effect in self.effects.values():
            effect.on_image_updated(self.ctx, image, self._point_vbo, self._image_tex, self._depth_tex)

    def _release_image_resources(self) -> None:
        for obj in (self._point_vbo, self._image_tex, self._depth_tex):
            if obj is not None:
                obj.release()
        self._point_vbo = None
        self._image_tex = None
        self._depth_tex = None
        self._point_count = 0

    def _release_fbos(self) -> None:
        for obj in (
            self._scene_fbo,
            self._scene_tex,
            self._scene_depth,
            self._bloom_fbo_a,
            self._bloom_tex_a,
            self._bloom_fbo_b,
            self._bloom_tex_b,
            self._bloom_fbo_q_a,
            self._bloom_tex_q_a,
            self._bloom_fbo_q_b,
            self._bloom_tex_q_b,
        ):
            if obj is not None:
                obj.release()
        self._scene_fbo = None
        self._scene_tex = None
        self._scene_depth = None
        self._bloom_fbo_a = None
        self._bloom_tex_a = None
        self._bloom_fbo_b = None
        self._bloom_tex_b = None
        self._bloom_fbo_q_a = None
        self._bloom_tex_q_a = None
        self._bloom_fbo_q_b = None
        self._bloom_tex_q_b = None
        self._fbo_size = (0, 0)

    def _ensure_fbos(self, width: int, height: int) -> None:
        width = max(16, int(width))
        height = max(16, int(height))
        if self._fbo_size == (width, height) and self._scene_fbo is not None:
            return

        self._release_fbos()

        def make_hdr_target(w: int, h: int) -> tuple[moderngl.Texture, moderngl.Framebuffer]:
            tex = self.ctx.texture((max(4, w), max(4, h)), 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = self.ctx.framebuffer(color_attachments=[tex])
            return tex, fbo

        self._scene_tex = self.ctx.texture((width, height), 4, dtype="f2")
        self._scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._scene_tex.repeat_x = False
        self._scene_tex.repeat_y = False
        self._scene_depth = self.ctx.depth_renderbuffer((width, height))
        self._scene_fbo = self.ctx.framebuffer(
            color_attachments=[self._scene_tex],
            depth_attachment=self._scene_depth,
        )
        hw, hh = max(8, width // 2), max(8, height // 2)
        qw, qh = max(8, width // 4), max(8, height // 4)
        self._bloom_tex_a, self._bloom_fbo_a = make_hdr_target(hw, hh)
        self._bloom_tex_b, self._bloom_fbo_b = make_hdr_target(hw, hh)
        self._bloom_tex_q_a, self._bloom_fbo_q_a = make_hdr_target(qw, qh)
        self._bloom_tex_q_b, self._bloom_fbo_q_b = make_hdr_target(qw, qh)
        self._fbo_size = (width, height)

    def compute_mvp(
        self,
        viewport_w: int,
        viewport_h: int,
        time_sec: float = 0.0,
        code_overlay: bool = False,
    ) -> np.ndarray:
        """Aktif görselin en-boy oranına göre kadrajı tam sığdıran (ve Auto-Sway destekli) MVP matrisi."""
        view_aspect = float(max(viewport_w, 1)) / float(max(viewport_h, 1))
        fov_rad = math.radians(self.camera.fov_deg)
        tan_half_y = math.tan(fov_rad * 0.5)

        if self.active_effect_id == "typography_fx":
            half_w, half_h = (0.95, 0.95)
        elif self.processed_image is not None:
            half_w, half_h = self.processed_image.world_half_size
        else:
            half_w, half_h = (1.0, 0.62)
        # Kod çerçevesi açıkken eseri üst terminal ve alt kod panelinin tam ortasına yerleştir
        margin = 1.48 if code_overlay else 1.14
        dist_v = (half_h * margin) / max(tan_half_y, 1e-4)
        dist_h = (half_w * (1.16 if code_overlay else 1.14)) / max(tan_half_y * view_aspect, 1e-4)
        base_dist = max(dist_v, dist_h)

        yaw = self.camera.yaw
        pitch = self.camera.pitch
        zoom = self.camera.zoom
        roll = 0.0
        if self.camera.auto_sway:
            s = self.camera.sway_speed
            amp = self.camera.sway_amount
            yaw += math.sin(time_sec * s) * amp
            pitch += math.sin(time_sec * s * 0.68 + 0.8) * (amp * 0.24)
            zoom *= 1.0 + 0.025 * math.sin(time_sec * s * 0.85)
            roll = math.sin(time_sec * s * 1.15) * 0.036

        dist = max(0.55, base_dist * zoom)
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        cp = math.cos(pitch)
        sp = math.sin(pitch)

        target_y = -0.14 if code_overlay else 0.0
        eye = np.array([dist * cp * sy, target_y + dist * sp, dist * cp * cy], dtype=np.float32)
        target = np.array([0.0, target_y, 0.0], dtype=np.float32)
        up = np.array([math.sin(roll), math.cos(roll), 0.0], dtype=np.float32)

        proj = _perspective(fov_rad, view_aspect, 0.08, 40.0)
        view = _look_at(eye, target, up)
        return (proj @ view).astype(np.float32)

    def unproject_mouse_to_plane(
        self,
        ndc_x: float,
        ndc_y: float,
        viewport_w: int,
        viewport_h: int,
        time_sec: float = 0.0,
        code_overlay: bool = False,
    ) -> tuple[float, float, float]:
        """NDC fare konumunu sahnenin z=0 düzlemindeki 3B dünya koordinatına izdüşürür."""
        mvp = self.compute_mvp(viewport_w, viewport_h, time_sec=time_sec, code_overlay=code_overlay)
        try:
            inv_mvp = np.linalg.inv(mvp)
        except np.linalg.LinAlgError:
            return (0.0, 0.0, 0.0)

        p_near = inv_mvp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float32)
        p_far = inv_mvp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float32)
        if abs(float(p_near[3])) < 1e-6 or abs(float(p_far[3])) < 1e-6:
            return (0.0, 0.0, 0.0)

        near3 = p_near[:3] / p_near[3]
        far3 = p_far[:3] / p_far[3]
        dz = float(far3[2] - near3[2])
        if abs(dz) < 1e-6:
            return (0.0, 0.0, 0.0)

        t = -float(near3[2]) / dz
        hit = near3 + t * (far3 - near3)
        return (float(hit[0]), float(hit[1]), 0.0)

    def _compute_overlay_mvp(self, width: int, height: int, scale: float, offset_y: float) -> np.ndarray:
        """Üst Tipografi/Logo katmanını kamera dönüşünden bağımsız düz ve kadraja orantılı konumlandırır."""
        aspect = max(float(width) / max(float(height), 1.0), 0.1)
        fov_rad = math.radians(42.0)
        tan_half = math.tan(fov_rad * 0.5)
        # Kare [-1, 1] tipografi düzleminin her kadraj oranında (9:16, 1:1, 16:9) taşmadan sığması için mesafe
        fit_z = max(1.0 / tan_half, 1.0 / max(tan_half * aspect, 1e-4))
        proj = _perspective(fov_rad, aspect, 0.1, 40.0)
        view = _look_at(
            np.array([0.0, 0.0, fit_z], dtype=np.float32),
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        s = max(0.15, min(1.8, float(scale)))
        ty = float(offset_y) * (fit_z * tan_half * 0.85)
        model = np.eye(4, dtype=np.float32)
        model[0, 0] = s
        model[1, 1] = s
        model[2, 2] = s
        model[1, 3] = ty
        return (proj @ view @ model).astype(np.float32)

    def _render_typo_overlay_layer(
        self,
        vw: int,
        vh: int,
        time_sec: float,
        intro: float,
        intro_mode: int,
        audio_bass: float,
        audio_mid: float,
        audio_treble: float,
    ) -> None:
        """Katman Kompozitöründe aktif efektin üstüne canlı Typography FX / SVG Logo katmanını işler."""
        from effects.typography_fx import TypographyFXEffect

        cfg = self.typo_overlay
        if self._overlay_typo_fx is None:
            fx = TypographyFXEffect()
            fx.initialize(self.ctx)
            self._overlay_typo_fx = fx
        assert isinstance(self._overlay_typo_fx, TypographyFXEffect)
        fx = self._overlay_typo_fx

        fx.set_param("sub_mode", cfg.sub_mode)
        fx.set_param("source_mode", cfg.source_mode)
        fx.set_param("logo_path", cfg.logo_path)
        fx.set_param("text_content", cfg.text_content or "PIXELBLOOM")
        if cfg.font_path:
            fx.set_param("font_path", cfg.font_path)
        fx.set_param("font_size", int(cfg.font_size))
        fx.set_param("color_primary", cfg.color_primary)
        fx.set_param("color_secondary", cfg.color_secondary)
        fx.set_param("grain_dust", 0.0)  # Üst katmanda arka plan tozu olmasın
        fx.set_overlay_mode(True, opacity=cfg.opacity, additive=(cfg.blend_mode == "add"))

        assert self._scene_fbo is not None
        self._scene_fbo.use()
        self.ctx.viewport = (0, 0, vw, vh)

        ov_mvp = self._compute_overlay_mvp(vw, vh, scale=cfg.scale, offset_y=cfg.offset_y)
        ov_state = RenderState(
            mvp=ov_mvp,
            time=time_sec,
            intro=intro,
            intro_mode=intro_mode,
            resolution=(vw, vh),
            image_aspect=1.0,
            world_half_size=(1.0, 1.0),
            mouse_world=(0.0, 0.0, 0.0),
            mouse_active=0.0,
            point_vbo=self._point_vbo,
            point_count=self._point_count,
            image_texture=self._image_tex,
            depth_texture=self._depth_tex,
            audio_bass=audio_bass,
            audio_mid=audio_mid,
            audio_treble=audio_treble,
            camera_yaw=0.0,
            camera_pitch=0.0,
        )
        fx.render(self.ctx, ov_state)

    def render_to_framebuffer(
        self,
        target_fbo: moderngl.Framebuffer,
        viewport: tuple[int, int, int, int],
        time_sec: float,
        intro: float,
        intro_mode: int = DEFAULT_INTRO_MODE,
        mouse_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mouse_active: float = 0.0,
        audio_bass: float = 0.0,
        audio_mid: float = 0.0,
        audio_treble: float = 0.0,
        code_overlay: bool = False,
        transparent_output: Optional[bool] = None,
        preview_checkerboard: bool = True,
    ) -> None:
        """Sahneyi HDR + 2 aşamalı Ping-Pong Bloom ile hedef FBO'daki belirtilen alana çizer."""
        vx, vy, vw, vh = viewport
        vw = max(16, int(vw))
        vh = max(16, int(vh))
        self._ensure_fbos(vw, vh)

        effect = self.active_effect
        typo_layer_active = bool(self.typo_overlay.enabled and effect.effect_id != "typography_fx")
        can_render = (self.processed_image is not None) or (not effect.requires_image()) or typo_layer_active
        use_transparent = (
            bool(transparent_output)
            if transparent_output is not None
            else effect.wants_transparent_background()
        )

        # 1. HDR Sahne Geçişi (Siyah #000000 veya Şeffaf Alpha 0.0)
        assert self._scene_fbo is not None
        self._scene_fbo.use()
        self.ctx.viewport = (0, 0, vw, vh)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0 if use_transparent else 1.0, depth=1.0)

        base_can_render = (self.processed_image is not None) or (not effect.requires_image())
        if base_can_render:
            mvp = self.compute_mvp(vw, vh, time_sec=time_sec, code_overlay=code_overlay)
            eff_yaw = self.camera.yaw
            eff_pitch = self.camera.pitch
            if self.camera.auto_sway:
                s = self.camera.sway_speed
                amp = self.camera.sway_amount
                eff_yaw += math.sin(time_sec * s) * amp
                eff_pitch += math.sin(time_sec * s * 0.68 + 0.8) * (amp * 0.24)
            img_aspect = self.processed_image.aspect_ratio if self.processed_image else (1280.0 / 768.0)
            world_half = self.processed_image.world_half_size if self.processed_image else (1.0, 0.6)
            state = RenderState(
                mvp=mvp,
                time=time_sec,
                intro=intro,
                intro_mode=intro_mode,
                resolution=(vw, vh),
                image_aspect=img_aspect,
                world_half_size=world_half,
                mouse_world=mouse_world,
                mouse_active=mouse_active,
                point_vbo=self._point_vbo,
                point_count=self._point_count,
                image_texture=self._image_tex,
                depth_texture=self._depth_tex,
                audio_bass=audio_bass,
                audio_mid=audio_mid,
                audio_treble=audio_treble,
                camera_yaw=eff_yaw,
                camera_pitch=eff_pitch,
            )
            effect.render(self.ctx, state)

        # 1B. Katman Kompozitörü: Aktif efektin üstüne canlı Tipografi / SVG Logo katmanını bindir
        if typo_layer_active:
            self._render_typo_overlay_layer(
                vw=vw,
                vh=vh,
                time_sec=time_sec,
                intro=intro,
                intro_mode=intro_mode,
                audio_bass=audio_bass,
                audio_mid=audio_mid,
                audio_treble=audio_treble,
            )

        bloom_intensity, bloom_threshold = effect.get_bloom_settings()
        if typo_layer_active:
            bloom_intensity = max(bloom_intensity, float(self.typo_overlay.bloom_boost))

        # 2. Aşama 1 Bloom: Bright-Pass (Yarı çözünürlük)
        self.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        assert self._bloom_fbo_a is not None and self._bloom_fbo_b is not None
        assert self._bloom_tex_a is not None and self._bloom_tex_b is not None
        assert self._bloom_fbo_q_a is not None and self._bloom_fbo_q_b is not None
        assert self._bloom_tex_q_a is not None and self._bloom_tex_q_b is not None
        assert self._scene_tex is not None

        if bloom_intensity > 0.001 and can_render:
            hw, hh = self._bloom_fbo_a.size
            self._bloom_fbo_a.use()
            self.ctx.viewport = (0, 0, hw, hh)
            self._scene_tex.use(location=0)
            self._bright_prog["uSceneTex"].value = 0
            self._bright_prog["uThreshold"].value = float(bloom_threshold)
            self._bright_prog["uKnee"].value = 0.55
            self._bright_vao.render(moderngl.TRIANGLE_STRIP)

            # 3. Aşama 2 Bloom: Ping-Pong Gaussian Blur (Yarı + Çeyrek kademeli kadife hale)
            # Yarı çözünürlükte 2 ping-pong geçişi
            self._blur_prog["uImage"].value = 0
            for spread in (1.0, 1.8):
                # Yatay
                self._bloom_fbo_b.use()
                self.ctx.viewport = (0, 0, hw, hh)
                self._bloom_tex_a.use(location=0)
                self._blur_prog["uDirection"].value = (1.0, 0.0)
                self._blur_prog["uSpread"].value = spread
                self._blur_vao.render(moderngl.TRIANGLE_STRIP)

                # Dikey
                self._bloom_fbo_a.use()
                self.ctx.viewport = (0, 0, hw, hh)
                self._bloom_tex_b.use(location=0)
                self._blur_prog["uDirection"].value = (0.0, 1.0)
                self._blur_prog["uSpread"].value = spread
                self._blur_vao.render(moderngl.TRIANGLE_STRIP)

            # Çeyrek çözünürlüğe geniş hale yayılımı
            qw, qh = self._bloom_fbo_q_a.size
            self._bloom_fbo_q_a.use()
            self.ctx.viewport = (0, 0, qw, qh)
            self._bloom_tex_a.use(location=0)
            self._blur_prog["uDirection"].value = (1.0, 0.0)
            self._blur_prog["uSpread"].value = 1.6
            self._blur_vao.render(moderngl.TRIANGLE_STRIP)

            self._bloom_fbo_q_b.use()
            self.ctx.viewport = (0, 0, qw, qh)
            self._bloom_tex_q_a.use(location=0)
            self._blur_prog["uDirection"].value = (0.0, 1.0)
            self._blur_prog["uSpread"].value = 1.6
            self._blur_vao.render(moderngl.TRIANGLE_STRIP)

            # Geniş çeyrek haleyi yarı çözünürlüklü sıkı haleyle additive harmanla
            self._bloom_fbo_a.use()
            self.ctx.viewport = (0, 0, hw, hh)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self._bloom_tex_q_b.use(location=0)
            self._blur_prog["uDirection"].value = (0.0, 0.0)
            self._blur_prog["uSpread"].value = 0.0
            self._blur_vao.render(moderngl.TRIANGLE_STRIP)
            self.ctx.disable(moderngl.BLEND)
        else:
            self._bloom_fbo_a.use()
            self.ctx.clear(0.0, 0.0, 0.0, 1.0)

        # 4. Son Birleştirme ve ACES Filmic Ton Haritalama -> Hedef FBO
        target_fbo.use()
        self.ctx.viewport = (vx, vy, vw, vh)
        self._scene_tex.use(location=0)
        self._bloom_tex_a.use(location=1)
        self._composite_prog["uSceneTex"].value = 0
        self._composite_prog["uBloomTex"].value = 1
        self._composite_prog["uBloomIntensity"].value = float(bloom_intensity)
        self._composite_prog["uExposure"].value = 1.15
        if "uTransparentMode" in self._composite_prog:
            self._composite_prog["uTransparentMode"].value = 1.0 if use_transparent else 0.0
        if "uShowCheckerboard" in self._composite_prog:
            self._composite_prog["uShowCheckerboard"].value = (
                1.0 if (use_transparent and preview_checkerboard) else 0.0
            )
        self._composite_vao.render(moderngl.TRIANGLE_STRIP)

        # 5. İsteğe Bağlı Viral Kod / Terminal Çerçevesi (Canlı + Offscreen Export'ta birebir!)
        if code_overlay and self._overlay_prog is not None and self._overlay_vao is not None:
            elem_cnt = int(effect.get_param("stroke_count", self._point_count))
            ov_tex = self._code_overlay.get_texture(
                viewport_w=vw,
                viewport_h=vh,
                effect_id=effect.effect_id,
                time_sec=time_sec,
                element_count=elem_cnt,
                sway_on=self.camera.auto_sway,
                audio_active=(audio_bass + audio_mid + audio_treble) > 0.001,
            )
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ov_tex.use(location=0)
            self._overlay_prog["uOverlayTex"].value = 0
            self._overlay_vao.render(moderngl.TRIANGLE_STRIP)
            self.ctx.disable(moderngl.BLEND)

    def render_offscreen_rgb(
        self,
        width: int,
        height: int,
        time_sec: float,
        intro: float,
        intro_mode: int = DEFAULT_INTRO_MODE,
        output_fbo: Optional[moderngl.Framebuffer] = None,
        audio_bass: float = 0.0,
        audio_mid: float = 0.0,
        audio_treble: float = 0.0,
        code_overlay: bool = False,
    ) -> np.ndarray:
        """Belirtilen çözünürlükte offscreen RGB uint8 (H, W, 3) kare üretir (PNG/MP4/GIF için)."""
        owns_fbo = output_fbo is None
        out_tex = None
        if owns_fbo:
            out_tex = self.ctx.texture((width, height), 3)
            output_fbo = self.ctx.framebuffer(color_attachments=[out_tex])

        try:
            self.render_to_framebuffer(
                target_fbo=output_fbo,
                viewport=(0, 0, width, height),
                time_sec=time_sec,
                intro=intro,
                intro_mode=intro_mode,
                mouse_world=(0.0, 0.0, 0.0),
                mouse_active=0.0,
                audio_bass=audio_bass,
                audio_mid=audio_mid,
                audio_treble=audio_treble,
                code_overlay=code_overlay,
                transparent_output=False,
                preview_checkerboard=False,
            )
            raw = output_fbo.read(components=3, alignment=1)
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            return np.ascontiguousarray(frame[::-1, :, :])
        finally:
            if owns_fbo:
                if output_fbo is not None:
                    output_fbo.release()
                if out_tex is not None:
                    out_tex.release()

    def render_offscreen_rgba(
        self,
        width: int,
        height: int,
        time_sec: float,
        intro: float,
        intro_mode: int = DEFAULT_INTRO_MODE,
        audio_bass: float = 0.0,
        audio_mid: float = 0.0,
        audio_treble: float = 0.0,
        code_overlay: bool = False,
    ) -> np.ndarray:
        """Şeffaf alfa kanalı korunmuş RGBA uint8 (H, W, 4) offscreen kare üretir (Transparent PNG için)."""
        out_tex = self.ctx.texture((width, height), 4)
        output_fbo = self.ctx.framebuffer(color_attachments=[out_tex])
        try:
            output_fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)
            self.render_to_framebuffer(
                target_fbo=output_fbo,
                viewport=(0, 0, width, height),
                time_sec=time_sec,
                intro=intro,
                intro_mode=intro_mode,
                mouse_world=(0.0, 0.0, 0.0),
                mouse_active=0.0,
                audio_bass=audio_bass,
                audio_mid=audio_mid,
                audio_treble=audio_treble,
                code_overlay=code_overlay,
                transparent_output=True,
                preview_checkerboard=False,
            )
            raw = output_fbo.read(components=4, alignment=1)
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))
            return np.ascontiguousarray(frame[::-1, :, :])
        finally:
            output_fbo.release()
            out_tex.release()

    def release(self) -> None:
        self._code_overlay.release()
        if self._overlay_typo_fx is not None:
            self._overlay_typo_fx.release()
            self._overlay_typo_fx = None
        for effect in self.effects.values():
            effect.release()
        self._release_image_resources()
        self._release_fbos()
        for obj in (
            self._bright_vao,
            self._blur_vao,
            self._composite_vao,
            self._overlay_vao,
            self._bright_prog,
            self._blur_prog,
            self._composite_prog,
            self._overlay_prog,
            self._quad_vbo,
        ):
            if obj is not None:
                obj.release()
