"""Faz 5 Efekt 10: Girdap ASCII Akışı — Van Gogh / Yıldızlı Gece Stili Yönlü Akış Alanı ASCII Tablosu."""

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

# 5 yön katmanı x 8 yoğunluk seviyesi: akış teğetine göre yönlü ASCII fırça darbeleri
DIRECTIONAL_ROWS: tuple[str, ...] = (
    ".-~~==≡#",   # 0: Yatay akış
    ".:/r/7%#",   # 1: Sağ-yukarı diyagonal (/)
    ".:!|lIH#",   # 2: Dikey akış (|)
    ".:\\vx\\X#", # 3: Sol-yukarı diyagonal (\)
    ".:+*oO#@",   # 4: Parlak girdap yıldızı / vurgu
)


def _find_mono_font() -> Optional[str]:
    for c in MONO_FONT_CANDIDATES:
        if Path(c).is_file():
            return c
    return None


class AsciiSwirlEffect(BaseEffect):
    """Yüklenen görseli (veya Yıldızlı Gece paletini) çok girdaplı akış alanı boyunca yönlü ASCII fırçalarıyla boyar."""

    effect_id = "ascii_swirl"
    display_name = "Girdap ASCII Akışı"
    description = (
        "Çok girdaplı akış alanı (curl/vortex flow) boyunca akış yönüne hizalanmış ASCII karakterleriyle "
        "Van Gogh / Yıldızlı Gece tarzı canlı ASCII tablo üretir."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._quad_vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._atlas_tex: Optional[moderngl.Texture] = None
        self._glyph_aspect: float = 0.64
        self._dens_levels: int = 8
        self._dir_bins: int = 5

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="color_mode",
                label="Tablo Paleti",
                param_type="choice",
                default="starry_night",
                choices=(
                    ("starry_night", "Yıldızlı Gece (Kobalt & Altın)"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Altın"),
                    ("aurora", "Kuzey Işıkları (Aurora)"),
                ),
                tooltip="Yıldızlı Gece kobalt-altın paleti veya yüklediğiniz fotoğrafın renkleriyle girdap akışı.",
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
                tooltip="ASCII fırça hücre yüksekliği (küçük = ince detaylı tablo).",
            ),
            ParamSpec(
                key="swirl_strength",
                label="Girdap Şiddeti",
                param_type="float",
                default=1.10,
                min_val=0.10,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Akış alanındaki anafor ve kıvrılma şiddeti.",
            ),
            ParamSpec(
                key="flow_speed",
                label="Akış Hızı",
                param_type="float",
                default=0.95,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="ASCII fırça darbelerinin akım çizgileri boyunca hareket hızı.",
            ),
            ParamSpec(
                key="image_fidelity",
                label="Görsel Netliği",
                param_type="float",
                default=0.58,
                min_val=0.0,
                max_val=1.0,
                step=0.02,
                decimals=2,
                tooltip="Yüklenen görselin siluetine sadakat (düşük = daha soyut girdaplar, yüksek = net görsel).",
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
                tooltip="ASCII fırça darbelerinin parlaklık çarpanı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.52,
                min_val=0.0,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="Parlak altın yıldızlar ve girdap doruklarındaki yumuşak ışık halesi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.48)

    def _build_directional_atlas(self, ctx: moderngl.Context) -> None:
        gw, gh = 32, 48
        self._glyph_aspect = gw / float(gh)
        font_path = _find_mono_font()
        font = ImageFont.truetype(font_path, 38) if font_path else ImageFont.load_default()

        rows = DIRECTIONAL_ROWS
        self._dir_bins = len(rows)
        self._dens_levels = len(rows[0])

        atlas = Image.new("L", (gw * self._dens_levels, gh * self._dir_bins), 0)
        draw = ImageDraw.Draw(atlas)

        for r_idx, chars in enumerate(rows):
            for c_idx, ch in enumerate(chars):
                # Font desteklemiyorsa güvenli ASCII yedeği
                glyph_ch = "=" if ch == "≡" else ch
                bbox = draw.textbbox((0, 0), glyph_ch, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                x = c_idx * gw + (gw - tw) * 0.5 - bbox[0]
                y = r_idx * gh + (gh - th) * 0.5 - bbox[1]
                draw.text((x, y), glyph_ch, fill=255, font=font)

        raw = np.ascontiguousarray(np.asarray(atlas, dtype=np.uint8))
        if self._atlas_tex is not None:
            self._atlas_tex.release()
        self._atlas_tex = ctx.texture((gw * self._dens_levels, gh * self._dir_bins), 1, raw.tobytes())
        self._atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._atlas_tex.repeat_x = False
        self._atlas_tex.repeat_y = False

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._quad_vbo = ctx.buffer(quad.tobytes())
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("fullscreen.vert"),
            fragment_shader=self.load_shader_source("ascii_swirl.frag"),
        )
        self._vao = ctx.vertex_array(self._program, [(self._quad_vbo, "2f", "aPos")])
        self._build_directional_atlas(ctx)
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

        # En-boy oranı korunmuş görsel sığdırma
        view_aspect = vw / float(vh)
        img_aspect = max(0.15, float(state.image_aspect))
        if view_aspect > img_aspect:
            aspect_scale = (view_aspect / img_aspect, 1.0)
        else:
            aspect_scale = (1.0, img_aspect / view_aspect)

        mode_map = {"image": 0, "starry_night": 1, "burnt_orange": 2, "aurora": 3}
        color_mode = mode_map.get(str(self.params["color_mode"]), 1)

        # Fare dünya konumunu yaklaşık UV'ye çevir
        hw, hh = max(state.world_half_size[0], 0.1), max(state.world_half_size[1], 0.1)
        mouse_uv = (
            float(np.clip(state.mouse_world[0] / (hw * 2.0) + 0.5, 0.0, 1.0)),
            float(np.clip(state.mouse_world[1] / (hh * 2.0) + 0.5, 0.0, 1.0)),
        )

        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        state.image_texture.use(location=0)
        state.depth_texture.use(location=1)
        self._atlas_tex.use(location=2)

        self.set_uniform_if_present(self._program, "uImageTex", 0)
        self.set_uniform_if_present(self._program, "uDepthTex", 1)
        self.set_uniform_if_present(self._program, "uDirAtlas", 2)
        self.set_uniform_if_present(self._program, "uCols", float(cols))
        self.set_uniform_if_present(self._program, "uRows", float(rows))
        self.set_uniform_if_present(self._program, "uDensLevels", int(self._dens_levels))
        self.set_uniform_if_present(self._program, "uDirBins", int(self._dir_bins))
        self.set_uniform_if_present(self._program, "uImageAspectScale", aspect_scale)
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uIntro", float(state.intro))
        self.set_uniform_if_present(self._program, "uIntroMode", int(state.intro_mode))
        self.set_uniform_if_present(self._program, "uFlowSpeed", float(self.params["flow_speed"]))
        self.set_uniform_if_present(self._program, "uSwirlStrength", float(self.params["swirl_strength"]))
        self.set_uniform_if_present(self._program, "uImageFidelity", float(self.params["image_fidelity"]))
        self.set_uniform_if_present(self._program, "uColorMode", int(color_mode))
        self.set_uniform_if_present(self._program, "uBrightness", float(self.params["brightness"]))
        self.set_uniform_if_present(self._program, "uMouseUV", mouse_uv)
        self.set_uniform_if_present(self._program, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(self._program, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(self._program, "uAudioMid", float(state.audio_mid))

        self._vao.render(moderngl.TRIANGLE_STRIP)

    def release(self) -> None:
        for obj in (self._vao, self._quad_vbo, self._atlas_tex, self._program):
            if obj is not None:
                obj.release()
        self._initialized = False
