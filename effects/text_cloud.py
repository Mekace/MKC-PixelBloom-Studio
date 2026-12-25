"""Faz 2 Efekt 3: 2.5D Tipografi / Kelime Bulutu (Orantılı Sıkı Paketleme + Piksel Bazlı Renk Eşleme)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

MULTILINGUAL_LOVE_WORDS: tuple[str, ...] = (
    "Seni Seviyorum", "I Love You", "Je t'aime", "Te amo", "Ti amo", "Ich liebe dich",
    "Eu te amo", "Ik hou van jou", "Jag älskar dig", "Jeg elsker dig", "Jeg elsker deg",
    "Rakastan sinua", "Ég elska þig", "Kocham cię", "Miluji tě", "Ľúbim ťa",
    "Szeretlek", "Te iubesc", "S'agapo", "Volim te", "Ljubim te", "Obicham te",
    "Ya tebya lyublyu", "Ya tebe kokhayu", "Ma armastan sind", "Es tevi mīlu",
    "Aš tave myliu", "Të dua", "Mən səni sevirəm", "Men seni sevaman", "Men seni süyemin",
    "Men seni jaqsı köremin", "Mən seni söýýärin", "Ez te hez dikim", "Aloha au ia oe",
    "Aroha ahau ki a koe", "Nakupenda", "Mahal kita", "Aku cinta kamu", "Saya cinta padamu",
    "Anh yêu em", "Em yêu anh", "Chan rak khun", "Aishiteru", "Saranghae", "Wo ai ni",
    "Ana behibak", "Doostet daram", "Ani ohev otach", "Main tumse pyar karta hoon",
    "Ami tomake bhalobashi", "Naan unnai kadhalikkiren", "Nenu ninnu premistunnanu",
    "Njan ninne premikkunnu", "Mi tula prem karto", "Hu tane prem karu chu",
    "T'estimo", "Maite zaitut", "Quérote", "Tá grá agam duit", "Rwy'n dy garu di",
    "Tha gaol agam ort", "Inħobbok", "Mi amas vin", "Amo te", "Te quiero",
    "Ngiyakuthanda", "Ndiyakuthanda", "Ke a go rata", "Ek het jou lief", "Ndinokuda",
    "Mo nifẹ rẹ", "Ina son ki", "Waad ku jeclahay", "Ewedishalehu", "Tiako ianao",
    "Kuv hlub koj", "Knhom sralanh anak", "Khoi hak chao", "Chit pa de",
    "Bi chamd hairtai", "Nga khyed la dga", "Ma timilai maya garchu", "Mama oyata adarei",
    "Mwen renmen ou", "Mi lobi yu", "Mi stima bo", "T'aimi", "Ti tengu caru",
    "T'amu", "Ech hunn dech gär", "Ik hâld fan dy", "A'm love ye", "Gihigugma tika",
    "Palangga ta ikaw", "Ay-ayaten ka", "Kaluguran daka", "Ou te alofa ia te oe",
    "Ofa atu", "Au domoni iko", "Tangikeu", "Kuyayki", "Rohayhu", "Nimitznequi",
)

FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/LiberationSans-Bold.ttf",
    "/usr/share/fonts/gnu-free/FreeSansBold.ttf",
)


def _find_font_path() -> Optional[str]:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


class TextCloudEffect(BaseEffect):
    """Görselin siluetini ve her pikselin rengini sıkı paketlenmiş 2.5D kelimelerle doldurur."""

    effect_id = "text_cloud"
    display_name = "Tipografi & Kelime Bulutu"
    description = "Görselin şeklini ve renklerini boşluksuz, piksel-hizalı 2.5D kelimelerle (100+ dil veya özel metin) doldurur."

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._atlas_tex: Optional[moderngl.Texture] = None
        self._vertex_count: int = 0
        self._atlas_key: tuple[str, str] = ("", "")
        # Her kelime için: (u0, v0, u1, v1, aspect_ratio)
        self._atlas_slots: list[tuple[float, float, float, float, float]] = []
        self._last_aspect: float = 1.0
        self._last_density: int = -1

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="word_mode",
                label="Kelime Kaynağı",
                param_type="choice",
                default="multilingual",
                choices=(
                    ("multilingual", "100+ Dilde 'Seni Seviyorum'"),
                    ("custom", "Özel Kelime Listesi"),
                ),
                rebuilds_geometry=True,
                tooltip="Dahili çok dilli kelime listesi veya kendi özel kelimeleriniz.",
            ),
            ParamSpec(
                key="custom_text",
                label="Özel Metin (virgülle ayır)",
                param_type="text",
                default="PixelBloom, Sanat, Işık, Bloom, Sevgi",
                rebuilds_geometry=True,
                tooltip="Özel Kelime Listesi modunda kullanılacak kelimeler (virgülle ayırın).",
            ),
            ParamSpec(
                key="density",
                label="Satır Yoğunluğu",
                param_type="int",
                default=64,
                min_val=24,
                max_val=116,
                step=2,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Dikey eksendeki kelime satır sayısı (arttıkça görsel detayı yükselir).",
            ),
            ParamSpec(
                key="font_scale",
                label="Yazı Dolgunluğu",
                param_type="float",
                default=0.98,
                min_val=0.65,
                max_val=1.40,
                step=0.02,
                decimals=2,
                tooltip="Kelimelerin hücre içindeki dolgunluk ölçeği (1.0 = sıfır örtüşme).",
            ),
            ParamSpec(
                key="underlay",
                label="Siluet Desteği",
                param_type="float",
                default=0.30,
                min_val=0.0,
                max_val=1.0,
                step=0.02,
                decimals=2,
                tooltip="Harf aralarında görselin yumuşak siluetini belirginleştirir.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.38,
                min_val=0.0,
                max_val=1.4,
                step=0.02,
                decimals=2,
                tooltip="Parlaklık derinliğine göre 2.5D tipografi kabartması.",
            ),
            ParamSpec(
                key="wave_speed",
                label="Dalgalanma Hızı",
                param_type="float",
                default=0.80,
                min_val=0.0,
                max_val=3.0,
                step=0.05,
                decimals=2,
                tooltip="Kelimelerin hafif nefes alma hızı.",
            ),
            ParamSpec(
                key="wave_amount",
                label="Dalgalanma Şiddeti",
                param_type="float",
                default=0.45,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
                decimals=2,
                tooltip="Kelimelerin organik salınım genliği.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.25,
                min_val=0.4,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Tipografi genel parlaklık enerjisi.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.55,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
                decimals=2,
                tooltip="Harfler etrafındaki HDR Bloom parıltısı.",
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
                tooltip="İmleç yaklaştığında kelimelerin tepki gücü.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.62)

    def _active_words(self) -> list[str]:
        mode = str(self.params.get("word_mode", "multilingual"))
        if mode == "custom":
            raw = str(self.params.get("custom_text", "")).strip()
            parts = [w.strip() for w in raw.replace("\n", ",").split(",") if w.strip()]
            if parts:
                return parts[:80]
            return ["PixelBloom"]
        return list(MULTILINGUAL_LOVE_WORDS)

    def _build_font_atlas(self, ctx: moderngl.Context) -> None:
        """Her kelimeyi KENDİ gerçek orantılı genişliğinde sıkı paketleyerek keskin font atlası üretir."""
        words = self._active_words()
        font_path = _find_font_path()
        font_size = 38
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()

        dummy = Image.new("L", (16, 16), 0)
        d_draw = ImageDraw.Draw(dummy)

        row_h = 52
        pad_x = 10
        atlas_w = 2048

        # Önce her kelimenin tam piksel boyutunu ölç ve satırlara yerleştir
        placed: list[tuple[str, int, int, int, int, tuple[int, int, int, int]]] = []
        cur_x = 4
        cur_y = 4
        for word in words:
            bbox = d_draw.textbbox((0, 0), word, font=font)
            tw = max(8, bbox[2] - bbox[0])
            th = max(8, bbox[3] - bbox[1])
            box_w = tw + pad_x * 2
            if cur_x + box_w + 4 > atlas_w:
                cur_x = 4
                cur_y += row_h + 4
            placed.append((word, cur_x, cur_y, box_w, row_h, bbox))
            cur_x += box_w + 4

        atlas_h = max(64, cur_y + row_h + 8)
        atlas_img = Image.new("L", (atlas_w, atlas_h), 0)
        draw = ImageDraw.Draw(atlas_img)

        slots: list[tuple[float, float, float, float, float]] = []
        for word, x0, y0, box_w, box_h, bbox in placed:
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = x0 + (box_w - tw) * 0.5 - bbox[0]
            ty = y0 + (box_h - th) * 0.5 - bbox[1]
            draw.text((tx, ty), word, fill=255, font=font)

            # Dikey çevirme (OpenGL bottom-left UV)
            u0 = x0 / float(atlas_w)
            u1 = (x0 + box_w) / float(atlas_w)
            v_top = 1.0 - (y0 / float(atlas_h))
            v_bot = 1.0 - ((y0 + box_h) / float(atlas_h))
            word_aspect = float(box_w) / float(box_h)
            slots.append((u0, v_bot, u1, v_top, word_aspect))

        arr = np.ascontiguousarray(np.asarray(atlas_img, dtype=np.uint8)[::-1, :])
        if self._atlas_tex is not None:
            self._atlas_tex.release()
        self._atlas_tex = ctx.texture((atlas_w, atlas_h), 1, arr.tobytes())
        self._atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._atlas_tex.repeat_x = False
        self._atlas_tex.repeat_y = False
        self._atlas_slots = slots
        self._atlas_key = (str(self.params["word_mode"]), str(self.params["custom_text"]))

    def _rebuild_mesh(self, ctx: moderngl.Context, aspect: float) -> None:
        """Görselin tamamını boşluksuz, orantılı, satır-satır sıkı dizilmiş kelime dörtgenleriyle kaplar."""
        key = (str(self.params["word_mode"]), str(self.params["custom_text"]))
        if self._atlas_tex is None or key != self._atlas_key:
            self._build_font_atlas(ctx)

        rows = int(self.params["density"])
        aspect = max(0.2, min(5.0, float(aspect)))
        # Görsel UV uzayında (0..1 x 0..1) satır yüksekliği ve kelime en-boy oranı dönüşümü
        row_v = 1.0 / float(rows)
        # Dünya uzayında: delta_x = delta_u * (2 * half_w), delta_y = delta_v * (2 * half_h)
        # => delta_u / delta_v = (world_w / world_h) / aspect = word_aspect / aspect
        gap_u = (row_v * 0.08) / aspect

        rng = np.random.default_rng(2026)
        n_slots = len(self._atlas_slots)

        quad_list: list[tuple[float, float, float, float, float, float, int]] = []
        # Satır satır kelimeleri boşluksuz ve örtüşmesiz diz
        for r in range(rows):
            v0 = r * row_v
            v1 = (r + 1) * row_v
            vc = 0.5 * (v0 + v1)

            # Her satıra rastgele kaydırılmış başlangıç ofseti vererek organik akış sağla
            u_cursor = -float(rng.uniform(0.0, 0.06))
            word_idx = int(rng.integers(0, n_slots))

            while u_cursor < 1.0:
                slot_idx = word_idx % n_slots
                word_idx += int(rng.integers(1, max(2, min(5, n_slots))))
                _, _, _, _, w_aspect = self._atlas_slots[slot_idx]

                w_u = (row_v * w_aspect) / aspect
                u0 = u_cursor
                u1 = u_cursor + w_u
                uc = 0.5 * (u0 + u1)

                # Görsel dışına taşanları kırp
                if u1 > 0.0 and u0 < 1.0:
                    quad_list.append((uc, vc, u0, v0, u1, v1, slot_idx))
                u_cursor = u1 + gap_u

        n_quads = len(quad_list)
        if n_quads == 0:
            self._vertex_count = 0
            self._geometry_dirty = False
            return

        verts = np.empty((n_quads, 6, 10), dtype=np.float32)
        rand4 = rng.random((n_quads, 4), dtype=np.float32)

        q_arr = np.asarray(quad_list, dtype=np.float64)
        uc = q_arr[:, 0].astype(np.float32)
        vc = q_arr[:, 1].astype(np.float32)
        pu0 = q_arr[:, 2].astype(np.float32)
        pv0 = q_arr[:, 3].astype(np.float32)
        pu1 = q_arr[:, 4].astype(np.float32)
        pv1 = q_arr[:, 5].astype(np.float32)
        s_idx = q_arr[:, 6].astype(np.int32)

        slots_np = np.asarray(self._atlas_slots, dtype=np.float32)[s_idx]
        au0, av0, au1, av1 = slots_np[:, 0], slots_np[:, 1], slots_np[:, 2], slots_np[:, 3]

        # Merkez UV (6 vertex için ortak)
        verts[:, :, 0] = uc[:, None]
        verts[:, :, 1] = vc[:, None]

        # Köşe görsel UV'leri (2 üçgen: BL, BR, TR, BL, TR, TL)
        verts[:, 0, 2:4] = np.column_stack([pu0, pv0])
        verts[:, 1, 2:4] = np.column_stack([pu1, pv0])
        verts[:, 2, 2:4] = np.column_stack([pu1, pv1])
        verts[:, 3, 2:4] = np.column_stack([pu0, pv0])
        verts[:, 4, 2:4] = np.column_stack([pu1, pv1])
        verts[:, 5, 2:4] = np.column_stack([pu0, pv1])

        # Köşe Atlas UV'leri
        verts[:, 0, 4:6] = np.column_stack([au0, av0])
        verts[:, 1, 4:6] = np.column_stack([au1, av0])
        verts[:, 2, 4:6] = np.column_stack([au1, av1])
        verts[:, 3, 4:6] = np.column_stack([au0, av0])
        verts[:, 4, 4:6] = np.column_stack([au1, av1])
        verts[:, 5, 4:6] = np.column_stack([au0, av1])

        verts[:, :, 6:10] = rand4[:, None, :]

        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None

        self._vbo = ctx.buffer(np.ascontiguousarray(verts.reshape(-1, 10)).tobytes())
        self._vao = ctx.vertex_array(
            self._program,
            [(self._vbo, "2f 2f 2f 4f", "aWordCenterUv", "aPixelUv", "aAtlasUv", "aRandom")],
        )
        self._vertex_count = n_quads * 6
        self._last_aspect = aspect
        self._last_density = rows
        self._geometry_dirty = False

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("text_cloud.vert"),
            fragment_shader=self.load_shader_source("text_cloud.frag"),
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
        self._rebuild_mesh(ctx, image.aspect_ratio)

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if state.image_texture is None or state.depth_texture is None or self._program is None:
            return

        rows = int(self.params["density"])
        atlas_key = (str(self.params["word_mode"]), str(self.params["custom_text"]))
        if (
            self._geometry_dirty
            or self._vao is None
            or rows != self._last_density
            or atlas_key != self._atlas_key
            or abs(state.image_aspect - self._last_aspect) > 1e-4
        ):
            self._rebuild_mesh(ctx, state.image_aspect)

        if self._atlas_tex is None or self._vao is None or self._vertex_count <= 0:
            return

        state.image_texture.use(location=0)
        state.depth_texture.use(location=1)
        self._atlas_tex.use(location=2)

        prog = self._program
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uImageTex", 0)
        self.set_uniform_if_present(prog, "uDepthTex", 1)
        self.set_uniform_if_present(prog, "uFontAtlas", 2)
        self.set_uniform_if_present(prog, "uWorldHalfSize", state.world_half_size)
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uIntro", float(state.intro))
        self.set_uniform_if_present(prog, "uIntroMode", int(state.intro_mode))
        self.set_uniform_if_present(prog, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(prog, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(prog, "uMouseRadius", 0.26)
        self.set_uniform_if_present(prog, "uMouseForce", float(self.params["mouse_force"]))

        self.set_uniform_if_present(prog, "uFontScale", float(self.params["font_scale"]))
        self.set_uniform_if_present(prog, "uUnderlay", float(self.params["underlay"]))
        self.set_uniform_if_present(prog, "uDepthScale", float(self.params["depth_scale"]))
        self.set_uniform_if_present(prog, "uWaveSpeed", float(self.params["wave_speed"]))
        self.set_uniform_if_present(prog, "uWaveAmount", float(self.params["wave_amount"]))
        self.set_uniform_if_present(prog, "uBrightness", float(self.params["brightness"]))
        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioMid", float(state.audio_mid))

        ctx.enable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        # Sıkı paketlenmiş tipografide normal alfa harmanlama netliği korur, HDR değerler Bloom'u besler
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self._vao.render(moderngl.TRIANGLES, vertices=self._vertex_count)

    def release(self) -> None:
        for obj in (self._vao, self._vbo, self._atlas_tex, self._program):
            if obj is not None:
                obj.release()
        self._vao = None
        self._vbo = None
        self._atlas_tex = None
        self._program = None
        self._initialized = False
