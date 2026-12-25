"""Faz 1 Efekt 2: Parlak 4 Köşeli Elmas/Yıldız Izgarası ve fBM Duman Dalgası."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState


class DiamondGlowEffect(BaseEffect):
    """Görseli 4 köşeli parlayan elmas/yıldız ızgarasına ve fBM ışık/duman dalgasına dönüştürür."""

    effect_id = "diamond_glow"
    display_name = "Elmas Izgara & Duman"
    description = "4 köşeli kristal elmas ızgarası ve fBM gürültü tabanlı renkli duman/ışık dalgası."

    def __init__(self) -> None:
        super().__init__()
        self._diamond_prog: Optional[moderngl.Program] = None
        self._smoke_prog: Optional[moderngl.Program] = None
        self._grid_vbo: Optional[moderngl.Buffer] = None
        self._grid_vao: Optional[moderngl.VertexArray] = None
        self._grid_vertex_count: int = 0
        self._smoke_vbo: Optional[moderngl.Buffer] = None
        self._smoke_ibo: Optional[moderngl.Buffer] = None
        self._smoke_vao: Optional[moderngl.VertexArray] = None
        self._last_aspect: float = 1.0
        self._last_density: int = -1

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="grid_density",
                label="Izgara Yoğunluğu",
                param_type="int",
                default=96,
                min_val=36,
                max_val=190,
                step=2,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Elmas ızgarasının uzun eksen boyunca sütun/satır çözünürlüğü.",
            ),
            ParamSpec(
                key="diamond_size",
                label="Elmas Boyutu",
                param_type="float",
                default=14.5,
                min_val=4.0,
                max_val=34.0,
                step=0.5,
                decimals=1,
                tooltip="4 köşeli kristal elmas/yıldızların temel boyutu.",
            ),
            ParamSpec(
                key="sparkle",
                label="Parıltı & Işınlar",
                param_type="float",
                default=1.15,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Yıldız ışınlarının keskinliği ve parıltı yanıp sönme şiddeti.",
            ),
            ParamSpec(
                key="wave_speed",
                label="Dalga Hızı",
                param_type="float",
                default=0.90,
                min_val=0.0,
                max_val=3.5,
                step=0.05,
                decimals=2,
                tooltip="fBM duman ve ışık dalgasının akış hızı.",
            ),
            ParamSpec(
                key="smoke_intensity",
                label="Duman Dalgası",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.2,
                step=0.05,
                decimals=2,
                tooltip="Elmas ızgarası ardındaki fBM ışık/duman katmanının yoğunluğu.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.35,
                min_val=0.0,
                max_val=1.4,
                step=0.02,
                decimals=2,
                tooltip="Elmas ızgarası ve duman katmanının 2.5D kabartma derinliği.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=1.10,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Elmas çekirdekleri etrafındaki HDR Bloom hale yoğunluğu.",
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
                tooltip="İmleç yaklaştığında elmasların ve dumanın tepki şiddeti.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.54)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._diamond_prog = ctx.program(
            vertex_shader=self.load_shader_source("diamond_glow.vert"),
            fragment_shader=self.load_shader_source("diamond_glow.frag"),
        )
        self._smoke_prog = ctx.program(
            vertex_shader=self.load_shader_source("diamond_smoke.vert"),
            fragment_shader=self.load_shader_source("diamond_smoke.frag"),
        )
        self._build_smoke_mesh(ctx, segs=48)
        self._initialized = True

    def _build_smoke_mesh(self, ctx: moderngl.Context, segs: int = 48) -> None:
        """2.5D kabartmalı fBM duman katmanı için bölünmüş ızgara düzlemi oluşturur."""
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

        self._smoke_vbo = ctx.buffer(uvs.tobytes())
        self._smoke_ibo = ctx.buffer(indices.tobytes())
        self._smoke_vao = ctx.vertex_array(
            self._smoke_prog,
            [(self._smoke_vbo, "2f", "aUv")],
            index_buffer=self._smoke_ibo,
        )

    def _rebuild_diamond_grid(self, ctx: moderngl.Context, aspect: float) -> None:
        """Görsel en-boy oranına tam uyan düzenli 2B elmas/yıldız ızgarası üretir."""
        density = int(self.params["grid_density"])
        aspect = max(0.15, min(6.0, float(aspect)))
        if aspect >= 1.0:
            cols = density
            rows = max(12, int(round(density / aspect)))
        else:
            rows = density
            cols = max(12, int(round(density * aspect)))

        us = (np.arange(cols, dtype=np.float32) + 0.5) / float(cols)
        vs = (np.arange(rows, dtype=np.float32) + 0.5) / float(rows)
        gu, gv = np.meshgrid(us, vs)
        gu_flat = gu.ravel()
        gv_flat = gv.ravel()

        n = gu_flat.size
        rng = np.random.default_rng(1337)
        randoms = rng.random((n, 4), dtype=np.float32)

        data = np.empty((n, 6), dtype=np.float32)
        data[:, 0] = gu_flat
        data[:, 1] = gv_flat
        data[:, 2:6] = randoms

        if self._grid_vao is not None:
            self._grid_vao.release()
            self._grid_vao = None
        if self._grid_vbo is not None:
            self._grid_vbo.release()
            self._grid_vbo = None

        self._grid_vbo = ctx.buffer(np.ascontiguousarray(data).tobytes())
        self._grid_vao = ctx.vertex_array(
            self._diamond_prog,
            [(self._grid_vbo, "2f 4f", "aGridUv", "aRandom")],
        )
        self._grid_vertex_count = n
        self._last_aspect = aspect
        self._last_density = density
        self._geometry_dirty = False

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
        self._rebuild_diamond_grid(ctx, image.aspect_ratio)

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if state.image_texture is None or state.depth_texture is None:
            return

        density = int(self.params["grid_density"])
        if (
            self._geometry_dirty
            or self._grid_vao is None
            or density != self._last_density
            or abs(state.image_aspect - self._last_aspect) > 1e-4
        ):
            self._rebuild_diamond_grid(ctx, state.image_aspect)

        state.image_texture.use(location=0)
        state.depth_texture.use(location=1)

        mvp_bytes = state.mvp.T.tobytes()
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)

        # Katman 1: fBM gürültü tabanlı renkli duman / ışık dalgası
        smoke_intensity = float(self.params["smoke_intensity"])
        if smoke_intensity > 0.002 and self._smoke_prog is not None and self._smoke_vao is not None:
            sp = self._smoke_prog
            self.set_uniform_if_present(sp, "uMVP", mvp_bytes)
            self.set_uniform_if_present(sp, "uImageTex", 0)
            self.set_uniform_if_present(sp, "uDepthTex", 1)
            self.set_uniform_if_present(sp, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(sp, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(sp, "uTime", float(state.time))
            self.set_uniform_if_present(sp, "uIntro", float(state.intro))
            self.set_uniform_if_present(sp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(sp, "uWaveSpeed", float(self.params["wave_speed"]))
            self.set_uniform_if_present(sp, "uSmokeIntensity", smoke_intensity)
            self.set_uniform_if_present(sp, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(sp, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(sp, "uMouseRadius", 0.38)
            self.set_uniform_if_present(sp, "uMouseForce", float(self.params["mouse_force"]))
            self.set_uniform_if_present(sp, "uAudioBass", float(state.audio_bass))
            self._smoke_vao.render(moderngl.TRIANGLES)

        # Katman 2: Parlak 4 köşeli elmas / yıldız ızgarası
        if self._diamond_prog is not None and self._grid_vao is not None and self._grid_vertex_count > 0:
            dp = self._diamond_prog
            diamond_size = float(self.params["diamond_size"])
            # Izgara yoğunlaştıkça parlamayı dengede tut
            density_energy = max(
                0.22,
                min(1.35, 0.52 * (96.0 / max(float(density), 36.0)) * math.pow(14.5 / max(diamond_size, 4.0), 0.48)),
            )

            self.set_uniform_if_present(dp, "uMVP", mvp_bytes)
            self.set_uniform_if_present(dp, "uImageTex", 0)
            self.set_uniform_if_present(dp, "uDepthTex", 1)
            self.set_uniform_if_present(dp, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(
                dp, "uResolution", (float(state.resolution[0]), float(state.resolution[1]))
            )
            self.set_uniform_if_present(dp, "uTime", float(state.time))
            self.set_uniform_if_present(dp, "uIntro", float(state.intro))
            self.set_uniform_if_present(dp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(dp, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(dp, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(dp, "uMouseRadius", 0.28)
            self.set_uniform_if_present(dp, "uMouseForce", float(self.params["mouse_force"]))

            self.set_uniform_if_present(dp, "uDiamondSize", diamond_size)
            self.set_uniform_if_present(dp, "uSparkle", float(self.params["sparkle"]))
            self.set_uniform_if_present(dp, "uWaveSpeed", float(self.params["wave_speed"]))
            self.set_uniform_if_present(dp, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(dp, "uDensityEnergy", density_energy)

            self.set_uniform_if_present(dp, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(dp, "uAudioMid", float(state.audio_mid))
            self.set_uniform_if_present(dp, "uAudioTreble", float(state.audio_treble))

            self._grid_vao.render(moderngl.POINTS, vertices=self._grid_vertex_count)

    def release(self) -> None:
        for obj in (
            self._grid_vao,
            self._grid_vbo,
            self._smoke_vao,
            self._smoke_vbo,
            self._smoke_ibo,
            self._diamond_prog,
            self._smoke_prog,
        ):
            if obj is not None:
                obj.release()
        self._grid_vao = None
        self._grid_vbo = None
        self._smoke_vao = None
        self._smoke_vbo = None
        self._smoke_ibo = None
        self._diamond_prog = None
        self._smoke_prog = None
        self._initialized = False
