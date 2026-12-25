"""Faz 4 Efekt 6: Fırça & Tüy Çizgileri — Kokina.js Stili 60K Kontur Çizgi Sanatı."""

from __future__ import annotations

from typing import Optional

import cv2
import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState


class BrushStrokesEffect(BaseEffect):
    """Görseli Sobel kontur yönlerini takip eden on binlerce ince, rüzgarda salınan fırça/tüy çizgisine dönüştürür."""

    effect_id = "brush_strokes"
    display_name = "Fırça & Tüy Çizgileri"
    description = "Konturları takip eden on binlerce ince dokulu fırça/saçak çizgisi ve rüzgar salınımı."

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0
        self._cached_image: Optional[ProcessedImage] = None
        self._last_count: int = -1

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="stroke_count",
                label="Çizgi Sayısı",
                param_type="int",
                default=52_000,
                min_val=16_000,
                max_val=80_000,
                step=4_000,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Görseli ören kısa fırça/saçak çizgilerinin toplam sayısı.",
            ),
            ParamSpec(
                key="stroke_length",
                label="Çizgi Uzunluğu",
                param_type="float",
                default=1.45,
                min_val=0.45,
                max_val=3.20,
                step=0.05,
                decimals=2,
                tooltip="Her fırça/tüy lifinin uzunluğu.",
            ),
            ParamSpec(
                key="stroke_thickness",
                label="Çizgi Kalınlığı",
                param_type="float",
                default=1.10,
                min_val=0.40,
                max_val=2.60,
                step=0.05,
                decimals=2,
                tooltip="Fırça/tüy liflerinin incelik veya dolgunluğu.",
            ),
            ParamSpec(
                key="bristle_jitter",
                label="Saçak / Doku Dağınıklığı",
                param_type="float",
                default=0.72,
                min_val=0.0,
                max_val=2.40,
                step=0.05,
                decimals=2,
                tooltip="Kenarlarda tüy/fırça kıllarının organik açılma miktarı.",
            ),
            ParamSpec(
                key="sway_strength",
                label="Rüzgar Salınımı",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Alttan sabitlenen yumuşak buket/yaprak rüzgar esintisi.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.42,
                min_val=0.0,
                max_val=1.40,
                step=0.02,
                decimals=2,
                tooltip="2.5D kabartma derinliği.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.18,
                min_val=0.45,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="Fırça çizgilerinin renk canlılığı ve parlaklığı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.38,
                min_val=0.0,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="Parlak uçlardaki yumuşak stüdyo parıltısı.",
            ),
            ParamSpec(
                key="mouse_force",
                label="Fare İtme Gücü",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="İmleç yaklaşımında liflerin tepki şiddeti.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.65)

    def _rebuild_strokes(self, ctx: moderngl.Context, image: ProcessedImage) -> None:
        """Görselin Sobel kontur tanjantlarını çıkarıp arkadan öne sıralı fırça çizgileri üretir."""
        rgba = image.rgba_image
        depth_u8 = image.depth_map
        h, w = rgba.shape[:2]
        rgb = rgba[:, :, :3].astype(np.float32) / 255.0
        mask = rgba[:, :, 3].astype(np.float32) / 255.0
        depth = depth_u8.astype(np.float32) / 255.0

        # Yumuşatılmış parlaklık + maske üzerinden Sobel gradyanı -> kontur tanjantı (-gy, gx)
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        smooth = cv2.GaussianBlur(lum * 0.7 + mask * 0.3, (5, 5), 1.2)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)

        # OpenGL Y ekseni yukarı olduğu için gy işaretini çevir
        mag = np.sqrt(gx * gx + gy * gy)
        # Kontur tanjantı: (-(-gy), gx) = (gy, gx) veya kenarlara teğet
        tx = gy / (mag + 1e-4)
        ty = gx / (mag + 1e-4)
        # Düz bölgelerde yumuşak varsayılan eğik fırça açısı
        flat = mag < 0.04
        tx[flat] = 0.65
        ty[flat] = 0.76

        # Maske kenarı tespiti (dış konturlarda ince saçak/tüy açılımı için)
        m_gx = cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=3)
        m_gy = cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=3)
        edge_map = np.clip(np.sqrt(m_gx * m_gx + m_gy * m_gy) * 1.6 + mag * 1.4, 0.0, 1.0)

        target_n = int(self.params["stroke_count"])
        active = mask > 0.08
        active_idx = np.flatnonzero(active)
        if active_idx.size == 0:
            self._vertex_count = 0
            self._geometry_dirty = False
            return

        rng = np.random.default_rng(2025)
        fg_pixels = float(active_idx.size)
        step = max(0.5, float(np.sqrt(fg_pixels / float(target_n))))

        xs = np.arange(0.5 * step, w, step, dtype=np.float32)
        ys = np.arange(0.5 * step, h, step, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)
        px = np.clip(
            grid_x.ravel() + rng.uniform(-0.48 * step, 0.48 * step, size=grid_x.size).astype(np.float32),
            0.0,
            w - 1.001,
        )
        py = np.clip(
            grid_y.ravel() + rng.uniform(-0.48 * step, 0.48 * step, size=grid_y.size).astype(np.float32),
            0.0,
            h - 1.001,
        )
        ix = px.astype(np.int32)
        iy = py.astype(np.int32)
        valid = active[iy, ix]
        px, py = px[valid], py[valid]

        if px.size > target_n:
            keep = rng.choice(px.size, size=target_n, replace=False)
            px, py = px[keep], py[keep]
        elif px.size < target_n:
            missing = target_n - px.size
            pick = rng.choice(active_idx.size, size=missing, replace=True)
            ay = (active_idx[pick] // w).astype(np.float32)
            ax = (active_idx[pick] % w).astype(np.float32)
            ex = np.clip(ax + rng.uniform(-0.45, 0.45, size=missing).astype(np.float32), 0.0, w - 1.001)
            ey = np.clip(ay + rng.uniform(-0.45, 0.45, size=missing).astype(np.float32), 0.0, h - 1.001)
            px = np.concatenate([px, ex])
            py = np.concatenate([py, ey])

        ix = px.astype(np.int32)
        iy = py.astype(np.int32)

        half_w, half_h = image.world_half_size
        wx = ((px / max(w - 1.0, 1.0)) * 2.0 - 1.0) * half_w
        wy = (1.0 - (py / max(h - 1.0, 1.0)) * 2.0) * half_h
        wz = depth[iy, ix] - 0.5

        # Arkadan öne (Painter's Algorithm) sıralama: parlak ön yapraklar koyu arka yaprakların üstüne biner!
        order = np.argsort(wz + rng.uniform(-0.04, 0.04, size=wz.size).astype(np.float32))
        wx, wy, wz = wx[order], wy[order], wz[order]
        ix, iy = ix[order], iy[order]

        cols = rgb[iy, ix]
        t_x = tx[iy, ix]
        t_y = ty[iy, ix]
        e_v = edge_map[iy, ix]
        n = wx.size
        rand4 = rng.random((n, 4), dtype=np.float32)

        locals_quad = np.array(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            dtype=np.float32,
        )
        # (N, 6, 15): aPos(3) aColor(3) aTangentEdge(3) aLocal(2) aRandom(4)
        verts = np.empty((n, 6, 15), dtype=np.float32)
        verts[:, :, 0] = wx[:, None]
        verts[:, :, 1] = wy[:, None]
        verts[:, :, 2] = wz[:, None]
        verts[:, :, 3:6] = cols[:, None, :]
        verts[:, :, 6] = t_x[:, None]
        verts[:, :, 7] = t_y[:, None]
        verts[:, :, 8] = e_v[:, None]
        verts[:, :, 9:11] = locals_quad[None, :, :]
        verts[:, :, 11:15] = rand4[:, None, :]

        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None

        self._vbo = ctx.buffer(np.ascontiguousarray(verts.reshape(-1, 15)).tobytes())
        self._vao = ctx.vertex_array(
            self._program,
            [(self._vbo, "3f 3f 3f 2f 4f", "aPos", "aColor", "aTangentEdge", "aLocal", "aRandom")],
        )
        self._vertex_count = n * 6
        self._last_count = target_n
        self._geometry_dirty = False

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("brush_strokes.vert"),
            fragment_shader=self.load_shader_source("brush_strokes.frag"),
        )
        self._initialized = True

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        if not self._initialized:
            self.initialize(ctx)
        self._cached_image = image
        self._rebuild_strokes(ctx, image)

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if self._cached_image is None or self._program is None:
            return

        target_n = int(self.params["stroke_count"])
        if self._geometry_dirty or self._vao is None or target_n != self._last_count:
            self._rebuild_strokes(ctx, self._cached_image)

        if self._vao is None or self._vertex_count <= 0:
            return

        prog = self._program
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uIntro", float(state.intro))
        self.set_uniform_if_present(prog, "uIntroMode", int(state.intro_mode))
        self.set_uniform_if_present(prog, "uWorldHalfSize", state.world_half_size)

        self.set_uniform_if_present(prog, "uStrokeLength", float(self.params["stroke_length"]))
        self.set_uniform_if_present(prog, "uStrokeThickness", float(self.params["stroke_thickness"]))
        self.set_uniform_if_present(prog, "uBristleJitter", float(self.params["bristle_jitter"]))
        self.set_uniform_if_present(prog, "uSwayStrength", float(self.params["sway_strength"]))
        self.set_uniform_if_present(prog, "uDepthScale", float(self.params["depth_scale"]))
        self.set_uniform_if_present(prog, "uBrightness", float(self.params["brightness"]))

        self.set_uniform_if_present(prog, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(prog, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(prog, "uMouseRadius", 0.28)
        self.set_uniform_if_present(prog, "uMouseForce", float(self.params["mouse_force"]))

        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(prog, "uAudioTreble", float(state.audio_treble))

        ctx.enable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        # Normal alfa harmanlama -> koyu gölgeler ve doygun kırmızı/yeşil renkler patlamadan resimsel görünür!
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self._vao.render(moderngl.TRIANGLES, vertices=self._vertex_count)

    def release(self) -> None:
        for obj in (self._vao, self._vbo, self._program):
            if obj is not None:
                obj.release()
        self._vao = None
        self._vbo = None
        self._program = None
        self._cached_image = None
        self._initialized = False
