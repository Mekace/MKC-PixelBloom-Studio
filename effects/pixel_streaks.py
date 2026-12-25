"""Faz 2 Efekt 4: 2 Katmanlı GPU Pixel Sorting + İnce Anamorfik Işık Çizgileri."""

from __future__ import annotations

from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

DIRECTION_MAP: dict[str, int] = {
    "horizontal": 0,
    "vertical": 1,
    "both": 2,
}


class PixelStreaksEffect(BaseEffect):
    """Görselin siluetini koruyan 2.5D GPU Pixel Sorting ve parlak vurgulara ince ışık çizgileri ekler."""

    effect_id = "pixel_streaks"
    display_name = "Işık Çizgileri & Pixel Sort"
    description = "2.5D yönlü GPU pixel sorting + parlaklık eşiğinin üzerindeki vurgulara ince kinetik ışık çizgileri."

    def __init__(self) -> None:
        super().__init__()
        self._base_prog: Optional[moderngl.Program] = None
        self._base_vbo: Optional[moderngl.Buffer] = None
        self._base_ibo: Optional[moderngl.Buffer] = None
        self._base_vao: Optional[moderngl.VertexArray] = None

        self._streak_prog: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0
        self._cell_step: float = 0.015
        self._last_aspect: float = 1.0
        self._last_density: int = -1

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="direction",
                label="Çizgi Yönü",
                param_type="choice",
                default="horizontal",
                choices=(
                    ("horizontal", "Yatay Işık Çizgileri"),
                    ("vertical", "Dikey Işık Çizgileri"),
                    ("both", "Çift Eksen (Kesişen)"),
                ),
                tooltip="Pixel sorting ve ışık çizgilerinin uzama ekseni.",
            ),
            ParamSpec(
                key="base_clarity",
                label="Görsel Netliği",
                param_type="float",
                default=0.88,
                min_val=0.0,
                max_val=1.25,
                step=0.02,
                decimals=2,
                tooltip="Alttaki görsel silueti ve detaylarının görünürlük oranı.",
            ),
            ParamSpec(
                key="streak_threshold",
                label="Parlaklık Eşiği",
                param_type="float",
                default=0.38,
                min_val=0.08,
                max_val=0.88,
                step=0.01,
                decimals=2,
                tooltip="Bu parlaklığın üzerindeki vurgular ışık çizgilerine ve pixel-sort akışına dönüşür.",
            ),
            ParamSpec(
                key="streak_length",
                label="Çizgi Uzunluğu",
                param_type="float",
                default=1.10,
                min_val=0.10,
                max_val=2.80,
                step=0.05,
                decimals=2,
                tooltip="Parlak vurguların ışık izi ve pixel-sort uzama mesafesi.",
            ),
            ParamSpec(
                key="streak_speed",
                label="Akış Hızı",
                param_type="float",
                default=1.00,
                min_val=0.0,
                max_val=3.5,
                step=0.05,
                decimals=2,
                tooltip="Işık çizgilerinin akış ve titreşim hızı.",
            ),
            ParamSpec(
                key="streak_density",
                label="Çizgi Yoğunluğu",
                param_type="int",
                default=110,
                min_val=48,
                max_val=160,
                step=2,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Üst katmandaki ince ışık iplikçiklerinin örnekleme çözünürlüğü.",
            ),
            ParamSpec(
                key="streak_thickness",
                label="Çizgi Kalınlığı",
                param_type="float",
                default=0.85,
                min_val=0.30,
                max_val=2.2,
                step=0.05,
                decimals=2,
                tooltip="Işık iplikçiklerinin incelik/kalınlık oranı.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.36,
                min_val=0.0,
                max_val=1.4,
                step=0.02,
                decimals=2,
                tooltip="2.5D kabartma derinliği.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Parlak ışık çizgileri etrafındaki HDR Bloom parıltısı.",
            ),
            ParamSpec(
                key="mouse_force",
                label="Fare İtme Gücü",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="İmleç yaklaştığında ışık çizgilerinin tepki şiddeti.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.56)

    def _build_base_mesh(self, ctx: moderngl.Context, segs: int = 64) -> None:
        us = np.linspace(0.0, 1.0, segs + 1, dtype=np.float32)
        vs = np.linspace(0.0, 1.0, segs + 1, dtype=np.float32)
        gu, gv = np.meshgrid(us, vs)
        uvs = np.column_stack([gu.ravel(), gv.ravel()]).astype(np.float32)

        idx_list = []
        stride = segs + 1
        for y in range(segs):
            row0 = y * stride
            row1 = (y + 1) * stride
            for x in range(segs):
                i0 = row0 + x
                i1 = i0 + 1
                i2 = row1 + x
                i3 = i2 + 1
                idx_list.extend([i0, i1, i2, i1, i3, i2])
        indices = np.asarray(idx_list, dtype=np.int32)

        self._base_vbo = ctx.buffer(uvs.tobytes())
        self._base_ibo = ctx.buffer(indices.tobytes())
        self._base_vao = ctx.vertex_array(
            self._base_prog,
            [(self._base_vbo, "2f", "aUv")],
            index_buffer=self._base_ibo,
        )

    def _rebuild_streak_mesh(self, ctx: moderngl.Context, aspect: float) -> None:
        density = int(self.params["streak_density"])
        aspect = max(0.2, min(5.0, float(aspect)))
        if aspect >= 1.0:
            cols = density
            rows = max(20, int(round(density / aspect)))
            self._cell_step = 2.0 / float(cols)
        else:
            rows = density
            cols = max(20, int(round(density * aspect)))
            self._cell_step = 2.0 / float(rows)

        # Organik titreşimli örnekleme — yapay kareli ızgara (plaid) artefaktını tamamen yok eder!
        rng = np.random.default_rng(777)
        us = (np.arange(cols, dtype=np.float32) + 0.5) / float(cols)
        vs = (np.arange(rows, dtype=np.float32) + 0.5) / float(rows)
        gu, gv = np.meshgrid(us, vs)
        cell_u = np.clip(gu.ravel() + rng.uniform(-0.45 / cols, 0.45 / cols, size=cols * rows).astype(np.float32), 0.002, 0.998)
        cell_v = np.clip(gv.ravel() + rng.uniform(-0.45 / rows, 0.45 / rows, size=cols * rows).astype(np.float32), 0.002, 0.998)
        n = cell_u.size

        rand4 = rng.random((n, 4), dtype=np.float32)

        locals_quad = np.array(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            dtype=np.float32,
        )
        verts = np.empty((n, 6, 8), dtype=np.float32)
        verts[:, :, 0] = cell_u[:, None]
        verts[:, :, 1] = cell_v[:, None]
        verts[:, :, 2:4] = locals_quad[None, :, :]
        verts[:, :, 4:8] = rand4[:, None, :]

        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None

        self._vbo = ctx.buffer(np.ascontiguousarray(verts.reshape(-1, 8)).tobytes())
        self._vao = ctx.vertex_array(
            self._streak_prog,
            [(self._vbo, "2f 2f 4f", "aCellUv", "aLocal", "aRandom")],
        )
        self._vertex_count = n * 6
        self._last_aspect = aspect
        self._last_density = density
        self._geometry_dirty = False

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._base_prog = ctx.program(
            vertex_shader=self.load_shader_source("pixel_streaks_base.vert"),
            fragment_shader=self.load_shader_source("pixel_streaks_base.frag"),
        )
        self._streak_prog = ctx.program(
            vertex_shader=self.load_shader_source("pixel_streaks.vert"),
            fragment_shader=self.load_shader_source("pixel_streaks.frag"),
        )
        self._build_base_mesh(ctx, segs=64)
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
        self._rebuild_streak_mesh(ctx, image.aspect_ratio)

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if state.image_texture is None or state.depth_texture is None:
            return

        density = int(self.params["streak_density"])
        if (
            self._geometry_dirty
            or self._vao is None
            or density != self._last_density
            or abs(state.image_aspect - self._last_aspect) > 1e-4
        ):
            self._rebuild_streak_mesh(ctx, state.image_aspect)

        state.image_texture.use(location=0)
        state.depth_texture.use(location=1)

        mvp_bytes = state.mvp.T.tobytes()
        dir_int = DIRECTION_MAP.get(str(self.params["direction"]), 0)

        ctx.enable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)

        # Katman 1: Tam çözünürlüklü 2.5D Siluet + GPU Pixel Sorting akışı
        if self._base_prog is not None and self._base_vao is not None:
            bp = self._base_prog
            self.set_uniform_if_present(bp, "uMVP", mvp_bytes)
            self.set_uniform_if_present(bp, "uImageTex", 0)
            self.set_uniform_if_present(bp, "uDepthTex", 1)
            self.set_uniform_if_present(bp, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(bp, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(bp, "uTime", float(state.time))
            self.set_uniform_if_present(bp, "uIntro", float(state.intro))
            self.set_uniform_if_present(bp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(bp, "uDirection", dir_int)
            self.set_uniform_if_present(bp, "uStreakThreshold", float(self.params["streak_threshold"]))
            self.set_uniform_if_present(bp, "uStreakLength", float(self.params["streak_length"]))
            self.set_uniform_if_present(bp, "uStreakSpeed", float(self.params["streak_speed"]))
            self.set_uniform_if_present(bp, "uBaseClarity", float(self.params["base_clarity"]))
            self.set_uniform_if_present(bp, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(bp, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(bp, "uMouseRadius", 0.28)
            self.set_uniform_if_present(bp, "uMouseForce", float(self.params["mouse_force"]))
            self.set_uniform_if_present(bp, "uAudioBass", float(state.audio_bass))

            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._base_vao.render(moderngl.TRIANGLES)

        # Katman 2: Yalnızca parlak vurguların ucundan uzanan ince anamorfik ışık iplikçikleri
        if self._streak_prog is not None and self._vao is not None and self._vertex_count > 0:
            sp = self._streak_prog
            density_energy = max(0.18, min(0.85, 0.34 * (110.0 / max(float(density), 48.0))))

            self.set_uniform_if_present(sp, "uMVP", mvp_bytes)
            self.set_uniform_if_present(sp, "uImageTex", 0)
            self.set_uniform_if_present(sp, "uDepthTex", 1)
            self.set_uniform_if_present(sp, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(sp, "uTime", float(state.time))
            self.set_uniform_if_present(sp, "uIntro", float(state.intro))
            self.set_uniform_if_present(sp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(sp, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(sp, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(sp, "uMouseRadius", 0.28)
            self.set_uniform_if_present(sp, "uMouseForce", float(self.params["mouse_force"]))

            self.set_uniform_if_present(sp, "uDirection", dir_int)
            self.set_uniform_if_present(sp, "uStreakThreshold", float(self.params["streak_threshold"]))
            self.set_uniform_if_present(sp, "uStreakLength", float(self.params["streak_length"]))
            self.set_uniform_if_present(sp, "uStreakSpeed", float(self.params["streak_speed"]))
            self.set_uniform_if_present(sp, "uStreakThickness", float(self.params["streak_thickness"]))
            self.set_uniform_if_present(sp, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(sp, "uCellStep", float(self._cell_step))
            self.set_uniform_if_present(sp, "uDensityEnergy", density_energy)
            self.set_uniform_if_present(sp, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(sp, "uAudioMid", float(state.audio_mid))

            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
            self._vao.render(moderngl.TRIANGLES, vertices=self._vertex_count)

    def release(self) -> None:
        for obj in (
            self._vao,
            self._vbo,
            self._streak_prog,
            self._base_vao,
            self._base_vbo,
            self._base_ibo,
            self._base_prog,
        ):
            if obj is not None:
                obj.release()
        self._vao = None
        self._vbo = None
        self._streak_prog = None
        self._base_vao = None
        self._base_vbo = None
        self._base_ibo = None
        self._base_prog = None
        self._initialized = False
