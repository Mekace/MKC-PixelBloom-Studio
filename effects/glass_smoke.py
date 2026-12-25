"""Faz 4 Efekt 7: Cam Işıltı & İpek Duman — Glass Lily (diamondart.dev) Stili."""

from __future__ import annotations

from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState


class GlassSmokeEffect(BaseEffect):
    """Yarı saydam cam dolgu, parlayan Sobel kristal kenar/damarlar, dışa taşan ipek duman ve kıvılcımlar."""

    effect_id = "glass_smoke"
    display_name = "Cam Işıltı & İpek Duman"
    description = "Parlayan kristal cam kenar/damarlar, dışarı kıvrılan ipek duman ve süzülen kıvılcımlar."

    def __init__(self) -> None:
        super().__init__()
        self._body_prog: Optional[moderngl.Program] = None
        self._body_vbo: Optional[moderngl.Buffer] = None
        self._body_ibo: Optional[moderngl.Buffer] = None
        self._body_vao: Optional[moderngl.VertexArray] = None

        self._spark_prog: Optional[moderngl.Program] = None
        self._spark_vbo: Optional[moderngl.Buffer] = None
        self._spark_vao: Optional[moderngl.VertexArray] = None
        self._spark_count: int = 0

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="edge_glow",
                label="Cam Kenar Parıltısı",
                param_type="float",
                default=1.45,
                min_val=0.0,
                max_val=3.0,
                step=0.05,
                decimals=2,
                tooltip="Taç yaprak kenarları ve ince damarların neon kristal parlaklığı.",
            ),
            ParamSpec(
                key="glass_opacity",
                label="Cam Dolgu Yoğunluğu",
                param_type="float",
                default=0.72,
                min_val=0.0,
                max_val=1.4,
                step=0.02,
                decimals=2,
                tooltip="İç yüzeyin yarı saydam cam renk dolgunluğu.",
            ),
            ParamSpec(
                key="smoke_intensity",
                label="İpek Duman Yoğunluğu",
                param_type="float",
                default=1.15,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Görselin çevresine doğru kıvrılan renkli ipek duman şeritleri.",
            ),
            ParamSpec(
                key="smoke_speed",
                label="Duman & Akış Hızı",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=3.0,
                step=0.05,
                decimals=2,
                tooltip="Duman tülleri ve süzülen kıvılcımların hareket hızı.",
            ),
            ParamSpec(
                key="caustic_shimmer",
                label="Kristal Dalgalanma",
                param_type="float",
                default=0.80,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
                decimals=2,
                tooltip="Cam yüzeyindeki kostik ışık yansımaları.",
            ),
            ParamSpec(
                key="spark_amount",
                label="Kıvılcım Parlaklığı",
                param_type="float",
                default=1.15,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Yukarı süzülen 4 köşeli kristal parıltıların şiddeti.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.40,
                min_val=0.0,
                max_val=1.4,
                step=0.02,
                decimals=2,
                tooltip="Cam yüzeyin 2.5D kabartma derinliği.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=1.05,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Kristal kenarlar etrafındaki HDR Bloom parıltısı.",
            ),
            ParamSpec(
                key="mouse_force",
                label="Fare İtme Gücü",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="İmleç hareketiyle ipek dumanı ve cam ışıltısını bükme gücü.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.48)

    def _build_body_mesh(self, ctx: moderngl.Context, segs: int = 72) -> None:
        # [-0.18 .. 1.18] genişletilmiş UV ağı -> renkli ipek duman görselin DIŞINA taşabilir!
        us = np.linspace(-0.18, 1.18, segs + 1, dtype=np.float32)
        vs = np.linspace(-0.18, 1.18, segs + 1, dtype=np.float32)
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

        self._body_vbo = ctx.buffer(uvs.tobytes())
        self._body_ibo = ctx.buffer(indices.tobytes())
        self._body_vao = ctx.vertex_array(
            self._body_prog,
            [(self._body_vbo, "2f", "aMeshUv")],
            index_buffer=self._body_ibo,
        )

    def _build_sparks(self, ctx: moderngl.Context, count: int = 4_500) -> None:
        rng = np.random.default_rng(4040)
        uvs = rng.random((count, 2), dtype=np.float32)
        rand4 = rng.random((count, 4), dtype=np.float32)
        data = np.hstack([uvs, rand4]).astype(np.float32)

        if self._spark_vao is not None:
            self._spark_vao.release()
        if self._spark_vbo is not None:
            self._spark_vbo.release()

        self._spark_vbo = ctx.buffer(np.ascontiguousarray(data).tobytes())
        self._spark_vao = ctx.vertex_array(
            self._spark_prog,
            [(self._spark_vbo, "2f 4f", "aSparkUv", "aRandom")],
        )
        self._spark_count = count

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._body_prog = ctx.program(
            vertex_shader=self.load_shader_source("glass_body.vert"),
            fragment_shader=self.load_shader_source("glass_body.frag"),
        )
        self._spark_prog = ctx.program(
            vertex_shader=self.load_shader_source("glass_sparks.vert"),
            fragment_shader=self.load_shader_source("glass_sparks.frag"),
        )
        self._build_body_mesh(ctx, segs=72)
        self._build_sparks(ctx, count=4_500)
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

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if state.image_texture is None or state.depth_texture is None:
            return

        state.image_texture.use(location=0)
        state.depth_texture.use(location=1)
        mvp_bytes = state.mvp.T.tobytes()

        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.DEPTH_TEST)

        # Katman 1: Cam gövde + Neon Sobel kristal kenar/damarlar + Dışa kıvrılan ipek duman
        if self._body_prog is not None and self._body_vao is not None:
            bp = self._body_prog
            self.set_uniform_if_present(bp, "uMVP", mvp_bytes)
            self.set_uniform_if_present(bp, "uImageTex", 0)
            self.set_uniform_if_present(bp, "uDepthTex", 1)
            self.set_uniform_if_present(bp, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(bp, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(bp, "uTime", float(state.time))
            self.set_uniform_if_present(bp, "uIntro", float(state.intro))
            self.set_uniform_if_present(bp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(bp, "uEdgeGlow", float(self.params["edge_glow"]))
            self.set_uniform_if_present(bp, "uGlassOpacity", float(self.params["glass_opacity"]))
            self.set_uniform_if_present(bp, "uSmokeIntensity", float(self.params["smoke_intensity"]))
            self.set_uniform_if_present(bp, "uSmokeSpeed", float(self.params["smoke_speed"]))
            self.set_uniform_if_present(bp, "uCausticShimmer", float(self.params["caustic_shimmer"]))
            self.set_uniform_if_present(bp, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(bp, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(bp, "uMouseRadius", 0.32)
            self.set_uniform_if_present(bp, "uMouseForce", float(self.params["mouse_force"]))
            self.set_uniform_if_present(bp, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(bp, "uAudioMid", float(state.audio_mid))

            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
            self._body_vao.render(moderngl.TRIANGLES)

        # Katman 2: Süzülen 4 köşeli kristal kıvılcımlar
        if self._spark_prog is not None and self._spark_vao is not None and self._spark_count > 0:
            sp = self._spark_prog
            self.set_uniform_if_present(sp, "uMVP", mvp_bytes)
            self.set_uniform_if_present(sp, "uImageTex", 0)
            self.set_uniform_if_present(sp, "uDepthTex", 1)
            self.set_uniform_if_present(sp, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(
                sp, "uResolution", (float(state.resolution[0]), float(state.resolution[1]))
            )
            self.set_uniform_if_present(sp, "uTime", float(state.time))
            self.set_uniform_if_present(sp, "uIntro", float(state.intro))
            self.set_uniform_if_present(sp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(sp, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(sp, "uSmokeSpeed", float(self.params["smoke_speed"]))
            self.set_uniform_if_present(sp, "uSparkAmount", float(self.params["spark_amount"]))
            self.set_uniform_if_present(sp, "uAudioTreble", float(state.audio_treble))

            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
            self._spark_vao.render(moderngl.POINTS, vertices=self._spark_count)

    def release(self) -> None:
        for obj in (
            self._body_vao,
            self._body_vbo,
            self._body_ibo,
            self._body_prog,
            self._spark_vao,
            self._spark_vbo,
            self._spark_prog,
        ):
            if obj is not None:
                obj.release()
        self._body_vao = None
        self._body_vbo = None
        self._body_ibo = None
        self._body_prog = None
        self._spark_vao = None
        self._spark_vbo = None
        self._spark_prog = None
        self._initialized = False
