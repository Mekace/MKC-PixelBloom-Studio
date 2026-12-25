"""Faz 1 Efekt 1: 2.5D Parçacık, Açılış Toplanması (uIntro) ve Organik Rüzgar."""

from __future__ import annotations

import math
from typing import Optional

import moderngl

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState


class ParticleWindEffect(BaseEffect):
    """Görseli 2.5D parlayan parçacık bulutuna, açılış toplanmasına ve organik rüzgara dönüştürür."""

    effect_id = "particle_wind"
    display_name = "Parçacık & Rüzgar"
    description = "Açılışta dağılıp toplanan (uIntro) ve organik rüzgarla nefes alan 2.5D parçacık sanatı."

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._bound_vbo: Optional[moderngl.Buffer] = None

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="particle_size",
                label="Parçacık Boyutu",
                param_type="float",
                default=4.3,
                min_val=1.5,
                max_val=14.0,
                step=0.1,
                decimals=1,
                tooltip="Her bir ışıklı parçacığın temel piksel çapı.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.42,
                min_val=0.0,
                max_val=1.6,
                step=0.02,
                decimals=2,
                tooltip="Parlaklık haritasına bağlı 2.5D kabartma derinliği.",
            ),
            ParamSpec(
                key="wind_speed",
                label="Rüzgar Hızı",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=3.5,
                step=0.05,
                decimals=2,
                tooltip="Organik akış alanının ve nefes almanın animasyon hızı.",
            ),
            ParamSpec(
                key="wind_strength",
                label="Rüzgar Şiddeti",
                param_type="float",
                default=0.55,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Parçacıkların rüzgar dalgalarıyla salınım genliği.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.32,
                min_val=0.35,
                max_val=2.6,
                step=0.05,
                decimals=2,
                tooltip="Parçacıkların genel ışık enerjisi.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.95,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Gerçek zamanlı 2 aşamalı HDR Bloom parıltı şiddeti.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Intro Süresi",
                param_type="float",
                default=2.8,
                min_val=0.8,
                max_val=7.0,
                step=0.1,
                decimals=1,
                unit="sn",
                tooltip="Parçacıkların dağılmış halden görsele toplanma süresi.",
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
                tooltip="İmleç parçacıklara yaklaştığında uygulanan itme kuvveti.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.52)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        vert_src = self.load_shader_source("particle_wind.vert")
        frag_src = self.load_shader_source("particle_wind.frag")
        self._program = ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)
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
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        self._bound_vbo = point_vbo
        if point_vbo is not None and self._program is not None:
            self._vao = ctx.vertex_array(
                self._program,
                [(point_vbo, "3f 3f 4f", "aPosition", "aColor", "aRandom")],
            )
        self._geometry_dirty = False

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if state.point_vbo is None or state.point_count <= 0 or self._program is None:
            return

        if self._vao is None or self._bound_vbo is not state.point_vbo:
            if self._vao is not None:
                self._vao.release()
            self._bound_vbo = state.point_vbo
            self._vao = ctx.vertex_array(
                self._program,
                [(state.point_vbo, "3f 3f 4f", "aPosition", "aColor", "aRandom")],
            )

        # Parçacık yoğunluğuna ve boyutuna göre dengeli additive enerji ölçeği
        pt_size = float(self.params["particle_size"])
        count_factor = math.sqrt(60_000.0 / max(float(state.point_count), 10_000.0))
        size_factor = math.pow(4.3 / max(pt_size, 1.5), 0.78)
        density_energy = max(0.14, min(1.35, 0.37 * count_factor * size_factor))

        prog = self._program
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uIntro", float(state.intro))
        self.set_uniform_if_present(prog, "uIntroMode", int(state.intro_mode))
        self.set_uniform_if_present(prog, "uWorldHalfSize", state.world_half_size)
        self.set_uniform_if_present(
            prog, "uResolution", (float(state.resolution[0]), float(state.resolution[1]))
        )
        self.set_uniform_if_present(prog, "uImageAspect", float(state.image_aspect))

        self.set_uniform_if_present(prog, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(prog, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(prog, "uMouseRadius", 0.28)
        self.set_uniform_if_present(prog, "uMouseForce", float(self.params["mouse_force"]))

        self.set_uniform_if_present(prog, "uParticleSize", pt_size)
        self.set_uniform_if_present(prog, "uDepthScale", float(self.params["depth_scale"]))
        self.set_uniform_if_present(prog, "uWindSpeed", float(self.params["wind_speed"]))
        self.set_uniform_if_present(prog, "uWindStrength", float(self.params["wind_strength"]))
        self.set_uniform_if_present(prog, "uBrightness", float(self.params["brightness"]))
        self.set_uniform_if_present(prog, "uDensityEnergy", density_energy)

        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(prog, "uAudioTreble", float(state.audio_treble))

        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self._vao.render(moderngl.POINTS, vertices=state.point_count)

    def release(self) -> None:
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._program is not None:
            self._program.release()
            self._program = None
        self._bound_vbo = None
        self._initialized = False
