"""Faz 5 Efekt 11: Ateşli ASCII Ortaya Çıkış — Yanan ASCII Zarf/Perde, Kor Kıvılcımlar ve Kalp Çerçeveli Ortaya Çıkış."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

MONO_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/TTF/LiberationMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
)

BURN_ASCII_CHARS: str = " .'`^,:;~-_!/\\|()<>[]{}rcvjtuxzn=+*#@"


def _find_mono_font() -> Optional[str]:
    for c in MONO_FONT_CANDIDATES:
        if Path(c).is_file():
            return c
    return None


class AsciiBurnRevealEffect(BaseEffect):
    """Yanan ASCII zarf/perde, kor alev cephesi ve yükselen kıvılcımlarla yüklenen görseli ışıklı ASCII olarak ortaya çıkarır."""

    effect_id = "ascii_burn"
    display_name = "Ateşli ASCII Ortaya Çıkış"
    description = (
        "Mühürlü ASCII zarf/perde kor alevler ve uçuşan kıvılcımlarla yanarak yok olur, "
        "altından yüklediğiniz görsel parlak ASCII ve ışık huzmeleriyle ortaya çıkar."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._spark_prog: Optional[moderngl.Program] = None
        self._quad_vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._spark_vbo: Optional[moderngl.Buffer] = None
        self._spark_vao: Optional[moderngl.VertexArray] = None
        self._spark_count: int = 0
        self._atlas_tex: Optional[moderngl.Texture] = None
        self._glyph_count: int = 1
        self._glyph_aspect: float = 0.64

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="curtain_style",
                label="Yanan Perde / Zarf Stili",
                param_type="choice",
                default="parchment",
                choices=(
                    ("parchment", "Antik Parşömen Zarf"),
                    ("crimson", "Kızıl Kadife"),
                    ("midnight", "Gece Perdesi"),
                ),
                tooltip="Görseli gizleyen ve merkez mühürden tutuşup yanan ASCII perde tonu.",
            ),
            ParamSpec(
                key="mask_shape",
                label="Ortaya Çıkış Çerçevesi",
                param_type="choice",
                default="none",
                choices=(
                    ("none", "Orijinal Görsel"),
                    ("heart", "ASCII Kalp Çerçevesi"),
                    ("frame", "Neon Terminal Çerçevesi"),
                ),
                tooltip="Yanan perdenin altından çıkan görselin çerçeve/siluet şekli.",
            ),
            ParamSpec(
                key="auto_loop",
                label="Otomatik Döngü (Yanıp Açıl)",
                param_type="bool",
                default=False,
                tooltip="Açıkken animasyon sürekli tekrar yanıp açılır; kapalıyken Intro (R) ile oynatılır.",
            ),
            ParamSpec(
                key="cell_size",
                label="Karakter Boyutu",
                param_type="int",
                default=9,
                min_val=5,
                max_val=22,
                step=1,
                decimals=0,
                unit="px",
                tooltip="ASCII hücre yüksekliği.",
            ),
            ParamSpec(
                key="flame_width",
                label="Alev Cephesi Genişliği",
                param_type="float",
                default=0.16,
                min_val=0.05,
                max_val=0.35,
                step=0.01,
                decimals=2,
                tooltip="Yanan kor/alev şeridinin kalınlığı.",
            ),
            ParamSpec(
                key="spark_amount",
                label="Yükselen Kor Kıvılcımlar",
                param_type="float",
                default=1.15,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
                decimals=2,
                tooltip="Alev cephesinden havaya yükselen parlak kor kıvılcım yoğunluğu.",
            ),
            ParamSpec(
                key="ray_strength",
                label="Işık Huzmeleri",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=1.6,
                step=0.05,
                decimals=2,
                tooltip="Ortaya çıkan görselin arkasında parlayan anamorfik ışık huzmeleri.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.35,
                min_val=0.50,
                max_val=2.40,
                step=0.05,
                decimals=2,
                tooltip="Genel ASCII parlaklık çarpanı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.72,
                min_val=0.0,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="Kor ateş ve kıvılcımların sıcak parıltı halesi.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Yanma Süresi",
                param_type="float",
                default=5.2,
                min_val=2.0,
                max_val=12.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Zarfın tutuşup tamamen yanarak görseli ortaya çıkarma süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.42)

    def _build_atlas(self, ctx: moderngl.Context) -> None:
        gw, gh = 32, 48
        self._glyph_aspect = gw / float(gh)
        font_path = _find_mono_font()
        font = ImageFont.truetype(font_path, 38) if font_path else ImageFont.load_default()

        rendered: list[tuple[float, str, Image.Image]] = []
        seen: set[str] = set()
        for ch in BURN_ASCII_CHARS:
            if ch in seen:
                continue
            seen.add(ch)
            cell = Image.new("L", (gw, gh), 0)
            draw = ImageDraw.Draw(cell)
            if ch != " ":
                bbox = draw.textbbox((0, 0), ch, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                draw.text(((gw - tw) * 0.5 - bbox[0], (gh - th) * 0.5 - bbox[1]), ch, fill=255, font=font)
            ink = float(np.asarray(cell, dtype=np.float32).mean()) / 255.0
            rendered.append((ink, ch, cell))

        rendered.sort(key=lambda item: (0.0 if item[1] == " " else 1.0, item[0]))
        n = len(rendered)
        strip = Image.new("L", (gw * n, gh), 0)
        for idx, (_ink, _ch, cell) in enumerate(rendered):
            strip.paste(cell, (idx * gw, 0))

        raw = np.ascontiguousarray(np.asarray(strip, dtype=np.uint8))
        if self._atlas_tex is not None:
            self._atlas_tex.release()
        self._atlas_tex = ctx.texture((gw * n, gh), 1, raw.tobytes())
        self._atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._atlas_tex.repeat_x = False
        self._atlas_tex.repeat_y = False
        self._glyph_count = n

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._quad_vbo = ctx.buffer(quad.tobytes())
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("fullscreen.vert"),
            fragment_shader=self.load_shader_source("ascii_burn.frag"),
        )
        self._vao = ctx.vertex_array(self._program, [(self._quad_vbo, "2f", "aPos")])

        self._spark_prog = ctx.program(
            vertex_shader=self.load_shader_source("ascii_burn_sparks.vert"),
            fragment_shader=self.load_shader_source("ascii_burn_sparks.frag"),
        )
        rng = np.random.default_rng(7711)
        count = 640
        seeds = np.zeros((count, 4), dtype=np.float32)
        seeds[:, 0] = rng.uniform(0.0, 6.283185, size=count)
        seeds[:, 1] = rng.uniform(0.0, 1.0, size=count)
        seeds[:, 2] = rng.uniform(0.0, 1.0, size=count)
        seeds[:, 3] = rng.uniform(0.65, 1.85, size=count)
        self._spark_vbo = ctx.buffer(np.ascontiguousarray(seeds).tobytes())
        self._spark_vao = ctx.vertex_array(self._spark_prog, [(self._spark_vbo, "4f", "aSeed")])
        self._spark_count = count

        self._build_atlas(ctx)
        self._initialized = True

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        pass

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized or self._program is None or self._vao is None or self._atlas_tex is None:
            return
        if state.image_texture is None or state.depth_texture is None:
            return

        vw, vh = max(16, int(state.resolution[0])), max(16, int(state.resolution[1]))
        res_scale = max(0.55, min(2.6, min(vw, vh) / 900.0))
        cell_h_px = max(5.0, float(self.params["cell_size"]) * res_scale)
        cell_w_px = max(3.5, cell_h_px * self._glyph_aspect)
        cols = max(24, min(320, int(round(vw / cell_w_px))))
        rows = max(24, min(320, int(round(vh / cell_h_px))))

        view_aspect = vw / float(vh)
        img_aspect = max(0.15, float(state.image_aspect))
        if view_aspect > img_aspect:
            aspect_scale = (view_aspect / img_aspect * 1.12, 1.12)
        else:
            aspect_scale = (1.12, img_aspect / view_aspect * 1.12)

        # Yanma ilerlemesi (0 -> 1)
        if bool(self.params["auto_loop"]):
            dur = max(2.0, float(self.params["intro_duration"]))
            cycle = dur + 2.6  # Yanma + ortaya çıkışta bekleme
            phase = (state.time % cycle) / dur
            burn_prog = min(1.0, max(0.0, (phase - 0.10) / 0.90))
        else:
            # İlk %12'de mühürlü zarf görünür, sonra tutuşup yanarak görseli ortaya çıkarır
            burn_prog = min(1.0, max(0.0, (float(state.intro) - 0.10) / 0.90))

        curtain_map = {"parchment": 0, "crimson": 1, "midnight": 2}
        mask_map = {"none": 0, "heart": 1, "frame": 2}

        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        state.image_texture.use(location=0)
        state.depth_texture.use(location=1)
        self._atlas_tex.use(location=2)

        self.set_uniform_if_present(self._program, "uImageTex", 0)
        self.set_uniform_if_present(self._program, "uDepthTex", 1)
        self.set_uniform_if_present(self._program, "uAsciiAtlas", 2)
        self.set_uniform_if_present(self._program, "uCols", float(cols))
        self.set_uniform_if_present(self._program, "uRows", float(rows))
        self.set_uniform_if_present(self._program, "uGlyphCount", int(self._glyph_count))
        self.set_uniform_if_present(self._program, "uImageAspectScale", aspect_scale)
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uBurnProg", float(burn_prog))
        self.set_uniform_if_present(self._program, "uFlameWidth", float(self.params["flame_width"]))
        self.set_uniform_if_present(self._program, "uMaskShape", mask_map.get(str(self.params["mask_shape"]), 0))
        self.set_uniform_if_present(self._program, "uCurtainStyle", curtain_map.get(str(self.params["curtain_style"]), 0))
        self.set_uniform_if_present(self._program, "uRayStrength", float(self.params["ray_strength"]))
        self.set_uniform_if_present(self._program, "uBrightness", float(self.params["brightness"]))
        self.set_uniform_if_present(self._program, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(self._program, "uAudioMid", float(state.audio_mid))
        self._vao.render(moderngl.TRIANGLE_STRIP)

        # Yükselen kor kıvılcımlar (additive)
        spark_amt = float(self.params["spark_amount"])
        if spark_amt > 0.01 and 0.01 < burn_prog < 0.99 and self._spark_prog is not None and self._spark_vao is not None:
            ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.set_uniform_if_present(self._spark_prog, "uTime", float(state.time))
            self.set_uniform_if_present(self._spark_prog, "uBurnProg", float(burn_prog))
            self.set_uniform_if_present(self._spark_prog, "uSparkAmount", spark_amt)
            self.set_uniform_if_present(self._spark_prog, "uResolution", (float(vw), float(vh)))
            self.set_uniform_if_present(self._spark_prog, "uAudioBass", float(state.audio_bass))
            self._spark_vao.render(moderngl.POINTS, vertices=self._spark_count)
            ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        for obj in (
            self._vao,
            self._quad_vbo,
            self._spark_vao,
            self._spark_vbo,
            self._atlas_tex,
            self._program,
            self._spark_prog,
        ):
            if obj is not None:
                obj.release()
        self._initialized = False
