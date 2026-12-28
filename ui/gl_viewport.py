"""ModernGL canlı 60 FPS önizleme viewport bileşeni (2.5D orbit, zoom, fare itme, sürükle-bırak)."""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

import moderngl
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from core.audio_analyzer import AudioAnalyzer, AudioTrackData
from core.image_processor import ImageProcessor, ProcessedImage
from core.renderer import ASPECT_PRESETS, BloomRenderer, CameraState, TypographyOverlayConfig
from effects import BaseEffect, MultiImageMorphEffect, SeamlessZoomTunnelEffect
from effects.base_effect import DEFAULT_INTRO_MODE


class GLViewport(QOpenGLWidget):
    """QOpenGLWidget üzerinde güvenli ModernGL 3.3 Core Profile canlı stüdyo tuvali."""

    renderer_ready = Signal()
    file_dropped = Signal(str)
    files_dropped = Signal(list)
    audio_file_dropped = Signal(str)
    svg_file_dropped = Signal(str)
    fps_updated = Signal(float)
    audio_levels_updated = Signal(float, float, float)  # (bass, mid, treble)
    morph_timeline_updated = Signal(int, int, float, float, float)  # (idx_a, idx_b, morph_t, norm, total_dur)
    tunnel_portal_picked = Signal(int, float, float)  # (stage_idx, u_img, v_img)
    tunnel_portal_info_updated = Signal(int, float, float, bool, bool)  # (idx, u, v, is_manual, manual_mode)
    gl_error = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._ctx: Optional[moderngl.Context] = None
        self._renderer: Optional[BloomRenderer] = None
        self._pending_image: Optional[ProcessedImage] = None
        self._pending_morph_images: Optional[list[ProcessedImage]] = None
        self._pending_tunnel_images: Optional[list[ProcessedImage]] = None
        self._pending_effect_id: Optional[str] = None

        # Canlı Ses Tepkisi durumu (dosya FFT veya canlı mikrofon/sistem sesi)
        self._audio_track: Optional[AudioTrackData] = None
        self._audio_sensitivity: float = 1.2
        self._audio_time_provider: Optional[Callable[[], Optional[float]]] = None
        self._live_audio_provider: Optional[Callable[[float], tuple[float, float, float]]] = None
        self._cur_audio_levels: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ui_sync_accum: float = 0.0
        self._typo_overlay = TypographyOverlayConfig()

        self._aspect_preset: str = "9:16 Reels"
        self._intro_mode: int = DEFAULT_INTRO_MODE
        self._auto_sway: bool = False
        self._code_overlay: bool = False
        self._canvas_rect_phys: tuple[int, int, int, int] = (0, 0, 100, 100)

        # Zaman ve animasyon durumu
        self._playing: bool = True
        self._time_sec: float = 0.0
        self._intro_elapsed: float = 0.0
        self._last_tick: float = time.perf_counter()

        # Kamera yumuşatma hedefleri
        self._target_yaw: float = 0.0
        self._target_pitch: float = 0.0
        self._target_zoom: float = 1.0
        self._dragging: bool = False
        self._press_mouse_pos: QPointF = QPointF()
        self._last_mouse_pos: QPointF = QPointF()

        # Fare itme durumu (yalnızca aktif hareket sırasında çalışır, durunca zarifçe söner)
        self._cursor_inside: bool = False
        self._cursor_logical: QPointF = QPointF()
        self._last_mouse_move: float = 0.0
        self._mouse_world: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._mouse_active: float = 0.0

        # FPS ölçümü
        self._fps_frames: int = 0
        self._fps_accum: float = 0.0

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(16)  # ~60 FPS

    # ------------------------------------------------------------------
    # OpenGL Yaşam Döngüsü
    # ------------------------------------------------------------------
    def initializeGL(self) -> None:
        try:
            try:
                self._ctx = moderngl.create_context(require=330)
            except Exception:
                self._ctx = moderngl.create_context()

            self._renderer = BloomRenderer(self._ctx)
            self._renderer.camera.auto_sway = self._auto_sway
            self._renderer.typo_overlay = self._typo_overlay.copy()
            if self._pending_effect_id is not None:
                self._renderer.set_active_effect(self._pending_effect_id)
                self._pending_effect_id = None
            if self._pending_image is not None:
                self._renderer.upload_image(self._pending_image)
                self._pending_image = None
            if self._pending_morph_images is not None:
                morph_fx = self._renderer.effects.get("multi_morph")
                if isinstance(morph_fx, MultiImageMorphEffect):
                    morph_fx.upload_morph_images(self._ctx, self._pending_morph_images)
                self._pending_morph_images = None
            if self._pending_tunnel_images is not None:
                tunnel_fx = self._renderer.effects.get("seamless_zoom")
                if isinstance(tunnel_fx, SeamlessZoomTunnelEffect):
                    tunnel_fx.upload_tunnel_images(self._ctx, self._pending_tunnel_images)
                self._pending_tunnel_images = None
            self.renderer_ready.emit()
        except Exception as exc:  # noqa: BLE001
            self.gl_error.emit(f"OpenGL / ModernGL başlatılamadı: {exc}")

    def resizeGL(self, w: int, h: int) -> None:
        self._update_canvas_rect()

    def paintGL(self) -> None:
        if self._ctx is None or self._renderer is None:
            return

        dpr = max(1.0, float(self.devicePixelRatioF()))
        phys_w = max(1, int(round(self.width() * dpr)))
        phys_h = max(1, int(round(self.height() * dpr)))
        self._update_canvas_rect()
        fx, fy, fw, fh = self._canvas_rect_phys

        # Qt'nin iç FBO'sunu güvenli şekilde yakala (FBO 0 varsayımı yapma!)
        screen_fbo = self._ctx.detect_framebuffer()
        screen_fbo.use()
        self._ctx.viewport = (0, 0, phys_w, phys_h)
        self._ctx.scissor = None
        # Stüdyo dış kadraj arka planı (Space Black #0B0C10)
        self._ctx.clear(0.043, 0.047, 0.063, 1.0)

        # Aktif kadraj etrafında 1px ince stüdyo çerçevesi
        if fw < phys_w or fh < phys_h:
            bx = max(0, fx - 1)
            by = max(0, fy - 1)
            bw = min(phys_w - bx, fw + 2)
            bh = min(phys_h - by, fh + 2)
            self._ctx.scissor = (bx, by, bw, bh)
            self._ctx.clear(0.18, 0.16, 0.15, 1.0)
            self._ctx.scissor = None

        intro = self.current_intro
        bass, mid, treble = self._cur_audio_levels
        self._renderer.render_to_framebuffer(
            target_fbo=screen_fbo,
            viewport=(fx, fy, fw, fh),
            time_sec=self._time_sec,
            intro=intro,
            intro_mode=self._intro_mode,
            mouse_world=self._mouse_world,
            mouse_active=self._mouse_active,
            audio_bass=bass,
            audio_mid=mid,
            audio_treble=treble,
            code_overlay=self._code_overlay,
        )

    def cleanup_gl(self) -> None:
        self._timer.stop()
        if self._renderer is not None:
            self.makeCurrent()
            try:
                self._renderer.release()
            finally:
                self._renderer = None
                self.doneCurrent()

    # ------------------------------------------------------------------
    # Zamanlama & Durum Kontrolü
    # ------------------------------------------------------------------
    def _on_tick(self) -> None:
        now = time.perf_counter()
        dt = min(0.05, max(0.0, now - self._last_tick))
        self._last_tick = now

        if self._playing:
            self._time_sec += dt
            self._intro_elapsed += dt

        # Yumuşak kamera sönümleme
        if self._renderer is not None:
            cam = self._renderer.camera
            alpha = 1.0 - math.exp(-12.0 * dt)
            cam.yaw += (self._target_yaw - cam.yaw) * alpha
            cam.pitch += (self._target_pitch - cam.pitch) * alpha
            cam.zoom += (self._target_zoom - cam.zoom) * alpha

            # Fare etkileşimini yalnızca imleç hareket ederken aktif tut, durunca yumuşakça söndür
            recently_moved = (now - self._last_mouse_move) < 0.85
            target_mouse = 1.0 if (self._cursor_inside and recently_moved and not self._dragging) else 0.0
            m_alpha = 1.0 - math.exp(-(10.0 if target_mouse > 0.5 else 3.2) * dt)
            self._mouse_active += (target_mouse - self._mouse_active) * m_alpha
            if self._mouse_active > 0.005:
                self._update_mouse_world()

        # Canlı ses FFT seviyelerini hesapla (canlı mikrofon/sistem sesi öncelikli, yoksa yüklü dosya)
        if self._live_audio_provider is not None:
            self._cur_audio_levels = self._live_audio_provider(self._audio_sensitivity)
        elif self._audio_track is not None:
            audio_t: Optional[float] = None
            if self._audio_time_provider is not None:
                audio_t = self._audio_time_provider()
            if audio_t is None:
                audio_t = self._time_sec
            if self._playing:
                self._cur_audio_levels = self._audio_track.sample_at(
                    audio_t, sensitivity=self._audio_sensitivity, loop=True
                )
            else:
                self._cur_audio_levels = (0.0, 0.0, 0.0)
        else:
            self._cur_audio_levels = (0.0, 0.0, 0.0)

        # ~20 Hz UI göstergeleri (ses barları + morph zaman çizelgesi)
        self._ui_sync_accum += dt
        if self._ui_sync_accum >= 0.05:
            self._ui_sync_accum = 0.0
            if self._live_audio_provider is not None or self._audio_track is not None:
                self.audio_levels_updated.emit(*self._cur_audio_levels)
            if self._renderer is not None and isinstance(
                self._renderer.active_effect, MultiImageMorphEffect
            ):
                mfx = self._renderer.active_effect
                idx_a, idx_b, morph_t, norm = mfx.last_timeline_info
                self.morph_timeline_updated.emit(
                    idx_a, idx_b, morph_t, norm, mfx.total_cycle_duration()
                )
            elif self._renderer is not None and isinstance(
                self._renderer.active_effect, SeamlessZoomTunnelEffect
            ):
                tfx = self._renderer.active_effect
                idx_a, idx_b, seg_t, norm = tfx.last_timeline_info
                self.morph_timeline_updated.emit(
                    idx_a, idx_b, seg_t, norm, tfx.total_cycle_duration()
                )
                p_idx, pu, pv, is_man = tfx.active_portal_summary()
                self.tunnel_portal_info_updated.emit(
                    p_idx, pu, pv, is_man, tfx.is_manual_portal_mode()
                )

        self._fps_frames += 1
        self._fps_accum += dt
        if self._fps_accum >= 0.5:
            fps = self._fps_frames / max(self._fps_accum, 1e-4)
            self.fps_updated.emit(fps)
            self._fps_frames = 0
            self._fps_accum = 0.0

        self.update()

    def _update_canvas_rect(self) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        phys_w = max(16, int(round(self.width() * dpr)))
        phys_h = max(16, int(round(self.height() * dpr)))

        ratio = ASPECT_PRESETS.get(self._aspect_preset)
        if ratio is None:
            self._canvas_rect_phys = (0, 0, phys_w, phys_h)
            return

        pad = int(round(16 * dpr))
        avail_w = max(16, phys_w - 2 * pad)
        avail_h = max(16, phys_h - 2 * pad)

        if avail_w / float(avail_h) > ratio:
            fh = avail_h
            fw = max(16, int(round(fh * ratio)))
        else:
            fw = avail_w
            fh = max(16, int(round(fw / ratio)))

        fx = (phys_w - fw) // 2
        fy = (phys_h - fh) // 2
        self._canvas_rect_phys = (fx, fy, fw, fh)

    def _update_mouse_world(self) -> None:
        if self._renderer is None:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        phys_h = max(1, int(round(self.height() * dpr)))
        fx, fy, fw, fh = self._canvas_rect_phys
        if fw <= 1 or fh <= 1:
            return

        mx_phys = self._cursor_logical.x() * dpr
        my_phys_gl = phys_h - (self._cursor_logical.y() * dpr)

        nx = ((mx_phys - fx) / float(fw)) * 2.0 - 1.0
        ny = ((my_phys_gl - fy) / float(fh)) * 2.0 - 1.0
        if abs(nx) > 1.35 or abs(ny) > 1.35:
            return

        self._mouse_world = self._renderer.unproject_mouse_to_plane(
            nx, ny, fw, fh, time_sec=self._time_sec, code_overlay=self._code_overlay
        )

    # ------------------------------------------------------------------
    # Genel API
    # ------------------------------------------------------------------
    @property
    def renderer(self) -> Optional[BloomRenderer]:
        return self._renderer

    @property
    def current_time(self) -> float:
        return self._time_sec

    @property
    def current_intro(self) -> float:
        if self._renderer is None:
            return 1.0
        dur = max(0.1, self._renderer.active_effect.get_intro_duration())
        return min(1.0, self._intro_elapsed / dur)

    @property
    def canvas_pixel_size(self) -> tuple[int, int]:
        _, _, fw, fh = self._canvas_rect_phys
        return (fw, fh)

    @property
    def aspect_preset(self) -> str:
        return self._aspect_preset

    @property
    def intro_mode(self) -> int:
        return self._intro_mode

    @property
    def auto_sway(self) -> bool:
        return self._auto_sway

    @property
    def code_overlay(self) -> bool:
        return self._code_overlay

    def set_intro_mode(self, mode: int, replay: bool = True) -> None:
        self._intro_mode = int(mode)
        if replay:
            self.replay_intro()
        self.update()

    def set_auto_sway(self, enabled: bool) -> None:
        self._auto_sway = bool(enabled)
        if self._renderer is not None:
            self._renderer.camera.auto_sway = self._auto_sway
        self.update()

    def set_code_overlay(self, enabled: bool) -> None:
        self._code_overlay = bool(enabled)
        self.update()

    @property
    def typo_overlay(self) -> TypographyOverlayConfig:
        if self._renderer is not None:
            return self._renderer.typo_overlay.copy()
        return self._typo_overlay.copy()

    def set_typo_overlay(self, config: TypographyOverlayConfig) -> None:
        self._typo_overlay = config.copy()
        if self._renderer is not None:
            self._renderer.typo_overlay = self._typo_overlay.copy()
        self.update()

    def set_live_audio_provider(
        self, provider: Optional[Callable[[float], tuple[float, float, float]]]
    ) -> None:
        self._live_audio_provider = provider
        if provider is None and self._audio_track is None:
            self._cur_audio_levels = (0.0, 0.0, 0.0)
            self.audio_levels_updated.emit(0.0, 0.0, 0.0)

    def is_playing(self) -> bool:
        return self._playing

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        self._last_tick = time.perf_counter()

    def replay_intro(self) -> None:
        self._intro_elapsed = 0.0
        self._playing = True
        self._last_tick = time.perf_counter()

    def reset_camera(self) -> None:
        self._target_yaw = 0.0
        self._target_pitch = 0.0
        self._target_zoom = 1.0

    def get_camera_copy(self) -> CameraState:
        if self._renderer is not None:
            return self._renderer.camera.copy()
        return CameraState(yaw=self._target_yaw, pitch=self._target_pitch, zoom=self._target_zoom)

    def set_aspect_preset(self, preset_name: str) -> None:
        if preset_name in ASPECT_PRESETS:
            self._aspect_preset = preset_name
            self._update_canvas_rect()
            self.update()

    def set_processed_image(self, image: ProcessedImage, replay_intro: bool = False) -> None:
        if self._renderer is None:
            self._pending_image = image
            return
        self.makeCurrent()
        try:
            self._renderer.upload_image(image)
        finally:
            self.doneCurrent()
        if replay_intro:
            self.replay_intro()
        self.update()

    def set_active_effect(self, effect_id: str) -> Optional[BaseEffect]:
        if self._renderer is None:
            self._pending_effect_id = effect_id
            return None
        self.makeCurrent()
        try:
            effect = self._renderer.set_active_effect(effect_id)
        finally:
            self.doneCurrent()
        self.update()
        return effect

    def set_effect_param(self, key: str, value) -> None:
        if self._renderer is None:
            return
        self._renderer.active_effect.set_param(key, value)
        self.update()

    def reset_active_effect_params(self) -> Optional[BaseEffect]:
        if self._renderer is None:
            return None
        effect = self._renderer.active_effect
        effect.reset_params()
        self.update()
        return effect

    def set_audio_track(
        self,
        track: Optional[AudioTrackData],
        time_provider: Optional[Callable[[], Optional[float]]] = None,
    ) -> None:
        self._audio_track = track
        self._audio_time_provider = time_provider
        if track is None:
            self._cur_audio_levels = (0.0, 0.0, 0.0)
            self.audio_levels_updated.emit(0.0, 0.0, 0.0)

    def set_audio_sensitivity(self, sensitivity: float) -> None:
        self._audio_sensitivity = max(0.0, min(3.0, float(sensitivity)))

    def set_morph_images(
        self, images: list[ProcessedImage], replay_intro: bool = False
    ) -> None:
        if self._renderer is None or self._ctx is None:
            self._pending_morph_images = list(images)
            return
        morph_fx = self._renderer.effects.get("multi_morph")
        if not isinstance(morph_fx, MultiImageMorphEffect):
            return
        self.makeCurrent()
        try:
            morph_fx.upload_morph_images(self._ctx, images)
        finally:
            self.doneCurrent()
        if replay_intro:
            self._time_sec = 0.0
            self.replay_intro()
        self.update()

    def set_morph_manual_progress(self, progress: Optional[float]) -> None:
        if self._renderer is None:
            return
        active = self._renderer.active_effect
        if isinstance(active, SeamlessZoomTunnelEffect):
            active.set_manual_progress(progress)
            if progress is not None:
                self._time_sec = progress * active.total_cycle_duration()
            self.update()
            return
        morph_fx = self._renderer.effects.get("multi_morph")
        if isinstance(morph_fx, MultiImageMorphEffect):
            morph_fx.set_manual_progress(progress)
            if progress is not None:
                self._time_sec = progress * morph_fx.total_cycle_duration()
            self.update()

    def set_tunnel_images(
        self,
        images: list[ProcessedImage],
        replay_intro: bool = False,
        manual_portals: Optional[dict[int, tuple[float, float]]] = None,
    ) -> None:
        if self._renderer is None or self._ctx is None:
            self._pending_tunnel_images = list(images)
            return
        tunnel_fx = self._renderer.effects.get("seamless_zoom")
        if not isinstance(tunnel_fx, SeamlessZoomTunnelEffect):
            return
        self.makeCurrent()
        try:
            tunnel_fx.upload_tunnel_images(self._ctx, images, manual_portals=manual_portals)
        finally:
            self.doneCurrent()
        if replay_intro:
            self._time_sec = 0.0
            self.replay_intro()
        self.update()

    def reset_tunnel_manual_portals(self) -> None:
        if self._renderer is None:
            return
        tunnel_fx = self._renderer.effects.get("seamless_zoom")
        if isinstance(tunnel_fx, SeamlessZoomTunnelEffect):
            tunnel_fx.reset_manual_portals()
            self.update()

    def jump_to_stage(self, stage_idx: int) -> None:
        """Çoklu görsel efektlerinde belirtilen görselin başlangıç anına atlar."""
        if self._renderer is None:
            return
        active = self._renderer.active_effect
        if isinstance(active, SeamlessZoomTunnelEffect) and active.stage_count > 0:
            idx = max(0, min(active.stage_count - 1, int(stage_idx)))
            trans = max(0.2, float(active.get_param("transition_duration", 3.2)))
            self._time_sec = float(idx) * trans
            self.update()
        elif isinstance(active, MultiImageMorphEffect) and active.stage_count > 0:
            idx = max(0, min(active.stage_count - 1, int(stage_idx)))
            seg = max(0.2, float(active.get_param("hold_duration", 1.6)) + float(active.get_param("transition_duration", 2.4)))
            self._time_sec = float(idx) * seg
            self.update()

    # ------------------------------------------------------------------
    # Fare & Sürükle-Bırak Etkileşimleri
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._press_mouse_pos = event.position()
            self._last_mouse_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            was_click = (pos - self._press_mouse_pos).manhattanLength() < 6.0
            self._dragging = False
            self.unsetCursor()
            if was_click and self._renderer is not None:
                active = self._renderer.active_effect
                if isinstance(active, SeamlessZoomTunnelEffect) and active.is_manual_portal_mode():
                    dpr = max(1.0, float(self.devicePixelRatioF()))
                    phys_h = max(1, int(round(self.height() * dpr)))
                    fx, fy, fw, fh = self._canvas_rect_phys
                    if fw > 1 and fh > 1:
                        mx_phys = pos.x() * dpr
                        my_phys_gl = phys_h - (pos.y() * dpr)
                        cu = (mx_phys - fx) / float(fw)
                        cv = (my_phys_gl - fy) / float(fh)
                        if 0.0 <= cu <= 1.0 and 0.0 <= cv <= 1.0:
                            picked = active.set_manual_portal_from_viewport_uv(
                                cu, cv, view_aspect=float(fw) / float(fh)
                            )
                            if picked is not None:
                                self.tunnel_portal_picked.emit(*picked)
                                p_idx, pu, pv, is_man = active.active_portal_summary()
                                self.tunnel_portal_info_updated.emit(
                                    p_idx, pu, pv, is_man, True
                                )
                                self.update()
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._cursor_inside = True
        self._cursor_logical = pos
        self._last_mouse_move = time.perf_counter()

        if self._dragging:
            dx = pos.x() - self._last_mouse_pos.x()
            dy = pos.y() - self._last_mouse_pos.y()
            self._last_mouse_pos = pos
            self._target_yaw = max(-1.15, min(1.15, self._target_yaw - dx * 0.0055))
            self._target_pitch = max(-0.85, min(0.85, self._target_pitch + dy * 0.0055))
        elif self._renderer is not None:
            active = self._renderer.active_effect
            if isinstance(active, SeamlessZoomTunnelEffect) and active.is_manual_portal_mode():
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_camera()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            factor = math.pow(0.999, delta)
            self._target_zoom = max(0.40, min(2.65, self._target_zoom * factor))
        event.accept()

    def leaveEvent(self, event) -> None:
        self._cursor_inside = False
        super().leaveEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    if (
                        ImageProcessor.is_supported_file(local)
                        or AudioAnalyzer.is_supported_audio(local)
                        or local.lower().endswith(".svg")
                    ):
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            images: list[str] = []
            audios: list[str] = []
            svgs: list[str] = []
            for url in event.mimeData().urls():
                if not url.isLocalFile():
                    continue
                local = url.toLocalFile()
                if local.lower().endswith(".svg"):
                    svgs.append(local)
                elif ImageProcessor.is_supported_file(local):
                    images.append(local)
                elif AudioAnalyzer.is_supported_audio(local):
                    audios.append(local)
            if svgs:
                self.svg_file_dropped.emit(svgs[0])
            if audios:
                self.audio_file_dropped.emit(audios[0])
            if len(images) > 1:
                self.files_dropped.emit(images)
            elif len(images) == 1:
                self.file_dropped.emit(images[0])
            if images or audios or svgs:
                event.acceptProposedAction()
                return
        event.ignore()
