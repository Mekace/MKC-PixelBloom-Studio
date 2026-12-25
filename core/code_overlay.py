"""Viral Kod / Terminal Çerçevesi (kokina.js & diamondart.dev stili) — GPU RGBA katman üreticisi."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from effects.base_effect import SHADERS_DIR

MONO_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/LiberationMono-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
)

MONO_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/TTF/LiberationMono-Bold.ttf",
)

# Efekt ID -> (temiz CLI adı, gösterilecek shader dosyası, bölüm başlıkları)
EFFECT_SHADER_FILES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "particle_wind": ("particle_wind", "particle_wind.vert", ("windField()", "introGather()", "mouseRepel()", "pointSize()", "hdrBloom()")),
    "diamond_glow": ("diamond_glow", "diamond_glow.frag", ("fbmSmoke()", "diamondGrid()", "starRays()", "sparkleGlint()", "hdrBloom()")),
    "brush_strokes": ("brush_strokes", "brush_strokes.vert", ("sobelTangent()", "gustSway()", "bristleQuad()", "painterShade()", "cameraTurn()")),
    "bouquet_kokina": ("bouquet", "bouquet_flower.frag", ("wrapPaper()", "greenery()", "flowerDome()", "tieBow()", "cameraTurn()")),
    "particle_bouquet": ("3d_bouquet", "particle_bouquet.vert", ("wrapCone()", "buildLily()", "buildRose()", "butterfly3D()", "turntable()")),
    "tulip_bloom": ("tulip_3d", "tulip_bloom.vert", ("tulipCup()", "dewDrops()", "morphOpen()", "stamenCore()", "turntable()")),
    "luminous_threads": ("light_silk", "luminous_threads.vert", ("rufflePetal()", "silkStrand()", "threadSwing()", "pulseGlow()", "hdrBloom()")),
    "glass_smoke": ("glass_smoke", "glass_body.frag", ("silkSmoke()", "sobelCrystal()", "causticLight()", "glassSparks()", "hdrBloom()")),
    "ascii_bloom": ("ascii_3d", "ascii_post.frag", ("stemGrow()", "petalBloom()", "asciiAtlas()", "phosphorTrail()", "cameraTour()")),
    "ascii_swirl": ("ascii_swirl", "ascii_swirl.frag", ("swirlField()", "curlNoise()", "advectUV()", "dirGlyph()", "hdrBloom()")),
    "ascii_burn": ("ascii_burn", "ascii_burn.frag", ("parchment()", "fireFront()", "emberSparks()", "heartFrame()", "revealArt()")),
    "text_cloud": ("text_cloud", "text_cloud.frag", ("fontAtlas()", "tightPack()", "pixelSample()", "depthWave()", "hdrBloom()")),
    "pixel_streaks": ("pixel_streaks", "pixel_streaks_base.frag", ("pixelSort()", "scanlineMod()", "anamorphicRay()", "depthRelief()", "hdrBloom()")),
    "multi_morph": ("multi_morph", "multi_morph.vert", ("snoise3D()", "curlNoise()", "spatialSort()", "morphTimeline()", "audioFFT()")),
}

# Space Black / Burnt Orange / Mellow White sözdizimi renklendirme paleti
COL_BG_BAR = (11, 12, 16, 232)
COL_BORDER = (46, 52, 68, 255)
COL_PROMPT = (232, 102, 26, 255)    # Burnt Orange
COL_ACCENT = (242, 122, 46, 255)    # Bright Burnt Orange
COL_TEXT = (242, 237, 228, 255)     # Mellow White
COL_MUTED = (146, 140, 130, 255)    # Warm Muted
COL_LINENO = (94, 92, 88, 255)
COL_KEYWORD = (242, 114, 42, 255)   # Burnt Orange keywords
COL_TYPE = (240, 184, 122, 255)     # Warm Amber GLSL types
COL_NUMBER = (246, 148, 124, 255)   # Soft Coral literals
COL_COMMENT = (114, 112, 106, 255)  # Subtle comments

_TOKEN_RE = re.compile(
    r"(//.*$)|"
    r"\b(void|uniform|in|out|layout|const|if|else|for|return|bool|int|float|vec2|vec3|vec4|mat2|mat3|mat4|sampler2D)\b|"
    r"\b(\d+(?:\.\d+)?)\b"
)

_GLSL_TYPES = frozenset({"bool", "int", "float", "vec2", "vec3", "vec4", "mat2", "mat3", "mat4", "sampler2D"})


def _find_font(candidates: tuple[str, ...]) -> Optional[str]:
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


class CodeReelOverlay:
    """Üst terminal satırı + alt canlı yazılan GLSL kod editörünü GPU dokusuna çizer."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self._reg_font_path = _find_font(MONO_FONT_CANDIDATES)
        self._bold_font_path = _find_font(MONO_BOLD_CANDIDATES) or self._reg_font_path
        self._font_cache: dict[tuple[bool, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._code_cache: dict[str, list[str]] = {}

        self._tex: Optional[moderngl.Texture] = None
        self._tex_size: tuple[int, int] = (0, 0)
        self._last_key: tuple = ()

    def _get_font(self, size: int, bold: bool = False):
        size = max(9, int(size))
        key = (bold, size)
        if key not in self._font_cache:
            path = self._bold_font_path if bold else self._reg_font_path
            self._font_cache[key] = (
                ImageFont.truetype(path, size) if path else ImageFont.load_default()
            )
        return self._font_cache[key]

    def _get_code_lines(self, effect_id: str) -> tuple[str, str, tuple[str, ...], list[str]]:
        cli_name, filename, stages = EFFECT_SHADER_FILES.get(
            effect_id, (effect_id, "particle_wind.vert", ("render()", "shader()", "bloom()", "camera()", "output()"))
        )
        if filename not in self._code_cache:
            path = SHADERS_DIR / filename
            if path.is_file():
                raw_lines = path.read_text(encoding="utf-8").splitlines()
                # Doğrudan ilgi çekici fonksiyon gövdelerinden (void/vec/float func) başlat
                cleaned = [ln.rstrip() for ln in raw_lines if ln.strip()]
                start_at = 0
                for idx, ln in enumerate(cleaned):
                    s = ln.lstrip()
                    if any(s.startswith(p) for p in ("void ", "vec3 ", "vec4 ", "float ")) and "(" in s:
                        start_at = idx
                        break
                self._code_cache[filename] = cleaned[start_at:] if start_at < len(cleaned) else cleaned
            else:
                self._code_cache[filename] = ["// MKC's PixelBloom Studio — GLSL 330 Core"]
        return cli_name, filename, stages, self._code_cache[filename]

    def _draw_highlighted_line(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        text: str,
        font,
        max_x: int,
    ) -> int:
        """Basit ve hızlı GLSL sözdizimi renklendirmesi yapar, son x konumunu döndürür."""
        cur_x = x
        pos = 0
        for m in _TOKEN_RE.finditer(text):
            if m.start() > pos:
                chunk = text[pos : m.start()]
                if cur_x < max_x:
                    draw.text((cur_x, y), chunk, fill=COL_TEXT, font=font)
                    cur_x += int(draw.textlength(chunk, font=font))
            tok = m.group(0)
            if m.group(1):
                color = COL_COMMENT
            elif m.group(2):
                color = COL_TYPE if m.group(2) in _GLSL_TYPES else COL_KEYWORD
            else:
                color = COL_NUMBER
            if cur_x < max_x:
                draw.text((cur_x, y), tok, fill=color, font=font)
                cur_x += int(draw.textlength(tok, font=font))
            pos = m.end()

        if pos < len(text) and cur_x < max_x:
            tail = text[pos:]
            draw.text((cur_x, y), tail, fill=COL_TEXT, font=font)
            cur_x += int(draw.textlength(tail, font=font))
        return cur_x

    def get_texture(
        self,
        viewport_w: int,
        viewport_h: int,
        effect_id: str,
        time_sec: float,
        element_count: int = 65_000,
        sway_on: bool = False,
        audio_active: bool = False,
    ) -> moderngl.Texture:
        """Mevcut zaman ve efekt için güncel RGBA overlay GPU dokusunu döndürür."""
        # Canlı 60 FPS akıcılığı için overlay'i en fazla 1080px genişlikte üret (ekrana doğrusal ölçeklenir)
        scale = min(1.0, 1080.0 / float(max(viewport_w, 1)))
        tw = max(240, int(round(viewport_w * scale)))
        th = max(240, int(round(viewport_h * scale)))

        # 16 Hz adım (0.0625 sn): canlı yazım & sayaç akıcı, CPU yükü neredeyse sıfır!
        tick = int(time_sec * 16.0)
        key = (tw, th, effect_id, tick, element_count, sway_on, audio_active)
        if self._tex is not None and key == self._last_key and self._tex_size == (tw, th):
            return self._tex

        img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        base_unit = max(10.0, min(tw, th) / 42.0)
        f_title = self._get_font(int(round(base_unit * 1.05)), bold=True)
        f_meta = self._get_font(int(round(base_unit * 0.80)), bold=False)
        f_code = self._get_font(int(round(base_unit * 0.78)), bold=False)
        pad_x = max(12, int(round(tw * 0.032)))

        # --- ÜST TERMİNAL BAŞLIĞI (~%9.5 yükseklik) ---
        top_h = max(48, int(round(th * 0.092)))
        draw.rectangle([0, 0, tw, top_h], fill=COL_BG_BAR)
        draw.line([(0, top_h - 1), (tw, top_h - 1)], fill=COL_BORDER, width=1)

        cli_name, shader_name, stages, code_lines = self._get_code_lines(effect_id)

        prompt = "~/mkc-art $ "
        full_cmd = f"pixelbloom --fx {cli_name}" + (" --sway" if sway_on else "")
        # İlk 1.4 saniyede komut satırı yazılma animasyonu
        typed_chars = len(full_cmd) if time_sec >= 1.4 else max(1, int((time_sec / 1.4) * len(full_cmd)))
        cmd_vis = full_cmd[:typed_chars]

        y1 = max(6, int(round(top_h * 0.16)))
        draw.text((pad_x, y1), prompt, fill=COL_PROMPT, font=f_title)
        px = pad_x + int(draw.textlength(prompt, font=f_title))
        draw.text((px, y1), cmd_vis, fill=COL_TEXT, font=f_title)

        # Sağ üstte canlı deterministik zaman sayacı
        time_str = f"t {time_sec:05.2f}s"
        tw_time = int(draw.textlength(time_str, font=f_meta))
        draw.text((tw - pad_x - tw_time, y1 + 2), time_str, fill=COL_MUTED, font=f_meta)

        # İkinci satır: canlı telemetri
        y2 = max(y1 + int(base_unit * 1.35), int(round(top_h * 0.56)))
        pts_fmt = f"{element_count:06d}"
        meta_line = f"MKC's PixelBloom   elements {pts_fmt}   sway {'ON' if sway_on else 'OFF'}"
        if audio_active:
            meta_line += "   fft LIVE"
        draw.text((pad_x, y2), meta_line, fill=COL_MUTED, font=f_meta)

        # --- ALT CANLI KOD EDİTÖRÜ (~%21.5 yükseklik) ---
        bot_h = max(108, int(round(th * 0.215)))
        bot_y = th - bot_h
        draw.rectangle([0, bot_y, tw, th], fill=COL_BG_BAR)
        draw.line([(0, bot_y), (tw, bot_y)], fill=COL_BORDER, width=1)

        header_h = max(26, int(round(bot_h * 0.22)))
        tab_y = bot_y + max(5, int(round(header_h * 0.22)))

        # Sol sekme adı + Burnt Orange alt çizgi
        draw.text((pad_x, tab_y), shader_name, fill=COL_TEXT, font=f_meta)
        tab_w = int(draw.textlength(shader_name, font=f_meta))
        draw.line([(pad_x, bot_y + header_h - 2), (pad_x + tab_w, bot_y + header_h - 2)], fill=COL_ACCENT, width=2)
        draw.line([(0, bot_y + header_h), (tw, bot_y + header_h)], fill=(32, 36, 48, 255), width=1)

        # Sağda aktif fonksiyon aşaması + 5 ilerleme noktası (kokina.js stili!)
        stage_idx = int(time_sec / 3.2) % len(stages)
        stage_label = stages[stage_idx]
        dot_r = max(3, int(round(base_unit * 0.26)))
        dot_gap = dot_r * 3 + 2
        dots_total_w = len(stages) * dot_gap
        dots_x0 = tw - pad_x - dots_total_w
        dot_cy = bot_y + header_h // 2

        st_w = int(draw.textlength(stage_label, font=f_meta))
        draw.text((dots_x0 - st_w - 12, tab_y), stage_label, fill=COL_MUTED, font=f_meta)
        for i in range(len(stages)):
            cx = dots_x0 + i * dot_gap + dot_r
            fill_c = COL_ACCENT if i <= stage_idx else (52, 56, 70, 255)
            draw.ellipse([cx - dot_r, dot_cy - dot_r, cx + dot_r, dot_cy + dot_r], fill=fill_c)

        # Kod satırları: zamanla pürüzsüz yazma + kaydırma
        code_top = bot_y + header_h + 7
        line_h = max(13, int(round(base_unit * 1.18)))
        visible_rows = max(3, (th - code_top - 8) // line_h)

        # Her 0.42 saniyede yeni bir kod satırı yazılır (kısa sahnelerde bile canlı akış!)
        total_lines = max(1, len(code_lines))
        progress_lines = time_sec * 2.35
        active_line_idx = int(progress_lines) % total_lines
        char_frac = progress_lines - int(progress_lines)

        start_idx = max(0, active_line_idx - visible_rows + 1)
        gutter_w = max(28, int(draw.textlength("999 ", font=f_code)))
        max_x = tw - pad_x

        for row in range(visible_rows):
            src_i = start_idx + row
            if src_i > active_line_idx or src_i >= total_lines:
                break
            y_row = code_top + row * line_h
            line_txt = code_lines[src_i]
            if src_i == active_line_idx:
                n_ch = max(1, int(round(char_frac * len(line_txt))))
                line_txt = line_txt[:n_ch]

            draw.text((pad_x, y_row), f"{src_i + 1:3d}", fill=COL_LINENO, font=f_code)
            end_x = self._draw_highlighted_line(draw, pad_x + gutter_w, y_row, line_txt, f_code, max_x)

            # Aktif yazılan satır sonunda yanıp sönen Burnt Orange imleç
            if src_i == active_line_idx and (int(time_sec * 3.0) % 2 == 0 or char_frac < 0.92):
                cw = max(5, int(round(base_unit * 0.42)))
                ch = max(10, int(round(line_h * 0.78)))
                draw.rectangle([end_x + 2, y_row + 1, end_x + 2 + cw, y_row + 1 + ch], fill=COL_ACCENT)

        arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8)[::-1, :, :])
        if self._tex is None or self._tex_size != (tw, th):
            if self._tex is not None:
                self._tex.release()
            self._tex = self.ctx.texture((tw, th), 4, arr.tobytes())
            self._tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tex.repeat_x = False
            self._tex.repeat_y = False
            self._tex_size = (tw, th)
        else:
            self._tex.write(arr.tobytes())

        self._last_key = key
        return self._tex

    def release(self) -> None:
        if self._tex is not None:
            self._tex.release()
            self._tex = None
        self._tex_size = (0, 0)
        self._last_key = ()
