"""Paylaşımlı diamondart.dev / hamko.dev 3B -> Mikro-Kod Mozaiği, God-Ray ve Uçuşan Yaprak Post-Pass Motoru."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from effects.base_effect import SHADERS_DIR

MONO_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/TTF/LiberationMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
)

# Mikro mozaik kutucuklarının içine kazınan botanik kod metni (06_bouquet & 07_tulip ruhu!)
MOSAIC_CODE_STREAM: str = "bloom}lily{rose:tulip;petal*silk(dew)stem#glow+"


def _find_mono_font() -> Optional[str]:
    for c in MONO_FONT_CANDIDATES:
        if Path(c).is_file():
            return c
    return None


class DiamondMosaicPass:
    """Katı 3B FBO çıktısını diamondart Kod Mozaiği, hamko Kadife Parıltı veya İpek 3B olarak işler."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self._size: tuple[int, int] = (0, 0)
        self._solid_tex: Optional[moderngl.Texture] = None
        self._solid_depth: Optional[moderngl.Renderbuffer] = None
        self._solid_fbo: Optional[moderngl.Framebuffer] = None

        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._quad_vbo = ctx.buffer(quad.tobytes())
        fs_vert = (SHADERS_DIR / "fullscreen.vert").read_text(encoding="utf-8")
        post_frag = (SHADERS_DIR / "diamond_mosaic_post.frag").read_text(encoding="utf-8")
        self._prog = ctx.program(vertex_shader=fs_vert, fragment_shader=post_frag)
        self._vao = ctx.vertex_array(self._prog, [(self._quad_vbo, "2f", "aPos")])

        self._word_tex: Optional[moderngl.Texture] = None
        self._glyph_count: int = len(MOSAIC_CODE_STREAM)
        self._build_word_atlas()

    def _build_word_atlas(self) -> None:
        gw, gh = 28, 36
        font_path = _find_mono_font()
        font = ImageFont.truetype(font_path, 26) if font_path else ImageFont.load_default()

        n = len(MOSAIC_CODE_STREAM)
        strip = Image.new("L", (gw * n, gh), 0)
        draw = ImageDraw.Draw(strip)
        for idx, ch in enumerate(MOSAIC_CODE_STREAM):
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            x = idx * gw + (gw - tw) * 0.5 - bbox[0]
            y = (gh - th) * 0.5 - bbox[1]
            draw.text((x, y), ch, fill=255, font=font)

        raw = np.ascontiguousarray(np.asarray(strip, dtype=np.uint8))
        if self._word_tex is not None:
            self._word_tex.release()
        self._word_tex = self.ctx.texture((gw * n, gh), 1, raw.tobytes())
        self._word_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._word_tex.repeat_x = False
        self._word_tex.repeat_y = False
        self._glyph_count = n

    def begin_solid_pass(self, width: int, height: int) -> tuple[moderngl.Framebuffer, tuple[int, int, int, int]]:
        """Dahili 3B Z-tamponlu FBO'yu hazırlar, bağlar ve eski (target_fbo, target_vp) bilgisini döndürür."""
        prev_fbo = self.ctx.fbo
        prev_vp = self.ctx.viewport

        w, h = max(16, int(width)), max(16, int(height))
        if self._size != (w, h) or self._solid_fbo is None:
            self._release_fbo()
            self._solid_tex = self.ctx.texture((w, h), 4, dtype="f2")
            self._solid_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._solid_tex.repeat_x = False
            self._solid_tex.repeat_y = False
            self._solid_depth = self.ctx.depth_renderbuffer((w, h))
            self._solid_fbo = self.ctx.framebuffer(
                color_attachments=[self._solid_tex],
                depth_attachment=self._solid_depth,
            )
            self._size = (w, h)

        assert self._solid_fbo is not None
        self._solid_fbo.use()
        self.ctx.viewport = (0, 0, w, h)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        return prev_fbo, prev_vp

    def composite_to_target(
        self,
        target_fbo: moderngl.Framebuffer,
        target_vp: tuple[int, int, int, int],
        render_style: int,
        tile_size: float,
        god_ray: float,
        petal_tint: tuple[float, float, float],
        floating_petals: float,
        time_sec: float,
        intro: float,
        brightness: float,
        audio_mid: float = 0.0,
    ) -> None:
        """Katı 3B sahneyi seçili stil, God-Ray ve uçuşan piksel yapraklarla hedef HDR FBO'ya yazar."""
        assert self._solid_tex is not None and self._word_tex is not None
        target_fbo.use()
        self.ctx.viewport = target_vp
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)

        self._solid_tex.use(location=0)
        self._word_tex.use(location=1)

        p = self._prog
        p["uSolidTex"].value = 0
        p["uWordAtlas"].value = 1
        p["uResolution"].value = (float(self._size[0]), float(self._size[1]))
        p["uGlyphCount"].value = int(self._glyph_count)
        p["uRenderStyle"].value = int(render_style)
        p["uTileSize"].value = float(tile_size)
        p["uGodRay"].value = float(god_ray)
        p["uPetalTint"].value = petal_tint
        p["uFloatingPetals"].value = float(floating_petals)
        p["uTime"].value = float(time_sec)
        p["uIntro"].value = float(intro)
        p["uBrightness"].value = float(brightness)
        p["uAudioMid"].value = float(audio_mid)

        self._vao.render(moderngl.TRIANGLE_STRIP)

    def _release_fbo(self) -> None:
        for obj in (self._solid_fbo, self._solid_tex, self._solid_depth):
            if obj is not None:
                obj.release()
        self._solid_fbo = None
        self._solid_tex = None
        self._solid_depth = None
        self._size = (0, 0)

    def release(self) -> None:
        self._release_fbo()
        for obj in (self._vao, self._quad_vbo, self._word_tex, self._prog):
            if obj is not None:
                obj.release()
