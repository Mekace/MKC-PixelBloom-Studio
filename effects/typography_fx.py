"""Typography FX: 5 Alt Modlu GPU Hızlandırmalı Tipografi Efekt Modülü (Morph, Image-to-Text, Streaks, Liquid/Smoke, Scramble)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from core.text_processor import (
    DEFAULT_TYPOGRAPHY_TEXT,
    ScrambleAtlasBundle,
    TextProcessor,
    TextSceneData,
    get_default_font_path,
)
from effects.base_effect import BaseEffect, ParamSpec, RenderState

SUB_MODES: tuple[tuple[str, str], ...] = (
    ("text_morph", "1. Parçacık Metin & Cümle Geçişi (Text Morph)"),
    ("image_to_text", "2. Fotoğraftan Yazıya Geçiş (Image-to-Text)"),
    ("kinetic_streaks", "3. Yatay Işık Çizgileri & Glitch (Kinetic Streaks)"),
    ("liquid_smoke", "4. Sıvı / Duman Tipografi (Liquid & Smoke)"),
    ("scramble_decode", "5. Terminal / Karakter Çözülmesi (Scramble Decode)"),
    ("plasma_aura", "6. Plazma Neon Kontur (10 ZONE)"),
    ("glass_chrome", "7. Buz Cam & Sıvı Krom (Stay)"),
    ("holo_foil", "8. Holografik İridyum Folyo (Shine)"),
    ("haze_rays", "9. Volumetrik Işık Hüzmesi (Haze)"),
    ("halftone_inky", "10. Halftone Çift Ton Akış (Inky)"),
    ("silver_chrome", "11. Mavi Gümüş 3B Krom (Chrome)"),
    ("acid_melt", "12. Asit Sıvı Erime (Acid Melt)"),
)

FLOW_DIR_MAP: dict[str, int] = {
    "up": 0,
    "horizontal": 1,
    "swirl": 2,
}

DECODE_DIR_MAP: dict[str, int] = {
    "left_to_right": 0,
    "random": 1,
    "center_out": 2,
}


@dataclass
class _SceneGPU:
    text: str
    mask_tex: moderngl.Texture
    sdf_tex: moderngl.Texture
    color_tex: moderngl.Texture
    pos_col_vbo: moderngl.Buffer  # (N, 6) float32: [x, y, z, r, g, b]
    world_half_size: tuple[float, float]
    coverage_ratio: float = 0.08
    y_bounds_uv: tuple[float, float] = (0.40, 0.60)


class TypographyFXEffect(BaseEffect):
    """Harf, kelime ve cümlelere 5 farklı GPU hızlandırmalı tipografi efekti uygular."""

    effect_id = "typography_fx"
    display_name = "Typography FX (Metin)"
    description = (
        "UTF-8 Türkçe tipografi için 12 GPU alt modu: Parçacık Morph, Image-to-Text, Kinetik Işık, "
        "Sıvı/Duman, Scramble, Plazma Aura, 3B Cam/Folyo/Gümüş Krom, Işık Hüzmesi, Halftone ve Asit Erime."
    )

    def __init__(self) -> None:
        super().__init__()
        self._morph_prog: Optional[moderngl.Program] = None
        self._streaks_prog: Optional[moderngl.Program] = None
        self._liquid_prog: Optional[moderngl.Program] = None
        self._scramble_prog: Optional[moderngl.Program] = None
        self._plasma_prog: Optional[moderngl.Program] = None
        self._chrome_prog: Optional[moderngl.Program] = None
        self._haze_prog: Optional[moderngl.Program] = None
        self._inky_prog: Optional[moderngl.Program] = None
        self._acid_prog: Optional[moderngl.Program] = None

        self._quad_vbo: Optional[moderngl.Buffer] = None
        self._streaks_vao: Optional[moderngl.VertexArray] = None
        self._liquid_vao: Optional[moderngl.VertexArray] = None
        self._plasma_vao: Optional[moderngl.VertexArray] = None
        self._chrome_vao: Optional[moderngl.VertexArray] = None
        self._haze_vao: Optional[moderngl.VertexArray] = None
        self._inky_vao: Optional[moderngl.VertexArray] = None
        self._acid_vao: Optional[moderngl.VertexArray] = None

        self._scenes_gpu: list[_SceneGPU] = []
        self._image_stage_vbo: Optional[moderngl.Buffer] = None
        self._random_vbo: Optional[moderngl.Buffer] = None
        self._morph_pair_vaos: dict[tuple[int, int], moderngl.VertexArray] = {}
        self._built_point_count: int = 0

        # Scramble Decode GPU kaynakları
        self._scramble_atlas_tex: Optional[moderngl.Texture] = None
        self._scramble_vbos: list[moderngl.Buffer] = []
        self._scramble_vaos: list[moderngl.VertexArray] = []
        self._scramble_vert_counts: list[int] = []
        self._scramble_meta: tuple[int, int, int] = (1, 0, 1)  # (glyph_count, scramble_start, scramble_count)

        self._source_image: Optional[ProcessedImage] = None
        self._last_build_key: tuple = ()
        self._last_image_id: int = 0
        self._force_transparent_override: bool = False
        self._overlay_brightness_mul: float = 1.0
        self._overlay_additive: bool = False

    def requires_image(self) -> bool:
        """Typography FX fotoğraf yüklenmeden de doğrudan çalışabilir (Image-to-Text yüklü görseli kullanır)."""
        return False

    def wants_transparent_background(self) -> bool:
        return self._force_transparent_override or str(self.params.get("bg_mode", "black")) == "transparent"

    def set_overlay_mode(
        self, enabled: bool, opacity: float = 1.0, additive: bool = False
    ) -> None:
        """Katman Kompozitöründe üst katman olarak çalışırken şeffaf zemin, opaklık ve harmanlama uygular."""
        self._force_transparent_override = bool(enabled)
        self._overlay_brightness_mul = max(0.05, min(1.5, float(opacity)))
        self._overlay_additive = bool(enabled and additive)

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="sub_mode",
                label="Efekt Alt Modu",
                param_type="choice",
                default="text_morph",
                choices=SUB_MODES,
                tooltip="12 dahili GPU tipografi/logo efektinden birini seçin.",
            ),
            ParamSpec(
                key="source_mode",
                label="Kaynak Modu (Metin / SVG Logo)",
                param_type="choice",
                default="text",
                choices=(
                    ("text", "Sadece Metin"),
                    ("logo", "Sadece SVG / PNG Logo"),
                    ("logo_and_text", "Logo ↔ Metin Geçişi"),
                ),
                rebuilds_geometry=True,
                tooltip="Metin, yüklenen SVG/PNG logo veya ikisi arasında akıcı geçiş seçin.",
            ),
            ParamSpec(
                key="logo_path",
                label="SVG / PNG Logo Dosyası",
                param_type="text",
                default="",
                rebuilds_geometry=True,
                tooltip="Vektör .svg veya şeffaf .png/.webp logo yükleyip tüm 12 GPU stilini uygulayın.",
            ),
            ParamSpec(
                key="text_content",
                label="Metin",
                param_type="text",
                default=DEFAULT_TYPOGRAPHY_TEXT,
                rebuilds_geometry=True,
                tooltip="Her satır (veya --- ile ayrılan blok) ayrı bir sahne/cümle olarak işlenir.",
            ),
            ParamSpec(
                key="font_path",
                label="Font Dosyası",
                param_type="text",
                default=get_default_font_path(),
                rebuilds_geometry=True,
                tooltip="Seçili sistem fontu veya dışarıdan yüklenen .ttf/.otf yolu.",
            ),
            ParamSpec(
                key="font_size",
                label="Font Boyutu",
                param_type="int",
                default=280,
                min_val=48,
                max_val=880,
                step=8,
                decimals=0,
                unit="px",
                rebuilds_geometry=True,
                tooltip="Tuval üzerindeki yazı boyutu (tek harfte tam sahneyi kaplayabilir; uzun cümleler taşmadan otomatik sığar).",
            ),
            ParamSpec(
                key="tracking",
                label="Harf Aralığı (Tracking)",
                param_type="float",
                default=5.0,
                min_val=-4.0,
                max_val=36.0,
                step=0.5,
                decimals=1,
                unit="px",
                rebuilds_geometry=True,
                tooltip="Harfler arasındaki yatay boşluk.",
            ),
            ParamSpec(
                key="line_spacing",
                label="Satır Aralığı",
                param_type="float",
                default=1.25,
                min_val=0.90,
                max_val=2.20,
                step=0.05,
                decimals=2,
                rebuilds_geometry=True,
                tooltip="Çok satırlı bloklarda satırlar arası dikey oran.",
            ),
            ParamSpec(
                key="text_align",
                label="Hizalama",
                param_type="choice",
                default="center",
                choices=(
                    ("left", "Sol"),
                    ("center", "Orta"),
                    ("right", "Sağ"),
                ),
                rebuilds_geometry=True,
                tooltip="Metin satırlarının yatay hizalaması.",
            ),
            ParamSpec(
                key="color_mode",
                label="Renk Modu",
                param_type="choice",
                default="gradient_2",
                choices=(
                    ("gradient_2", "2 Renkli Gradyan"),
                    ("solid", "Tek Renk"),
                    ("gradient_3", "3 Renkli Parlak Gradyan"),
                    ("image", "Kaynak Fotoğrafın Renkleri"),
                ),
                rebuilds_geometry=True,
                tooltip="Yazı rengi: tek renk, 2-3 renkli gradyan veya yüklü fotoğrafın renkleri.",
            ),
            ParamSpec(
                key="color_primary",
                label="Ana Renk",
                param_type="text",
                default="#F2EDE4",
                rebuilds_geometry=True,
                tooltip="Birincil yazı rengi (HEX).",
            ),
            ParamSpec(
                key="color_secondary",
                label="İkincil Renk (Gradyan)",
                param_type="text",
                default="#E86A17",
                rebuilds_geometry=True,
                tooltip="Gradyan bitiş / vurgu rengi (HEX).",
            ),
            ParamSpec(
                key="bg_mode",
                label="Arka Plan Modu",
                param_type="choice",
                default="black",
                choices=(
                    ("black", "Siyah (#000000)"),
                    ("transparent", "Şeffaf Alpha (PNG Overlay)"),
                ),
                tooltip="Şeffaf Alpha seçildiğinde PNG çıktısı video editörleri için alfa kanalıyla kaydedilir.",
            ),
            ParamSpec(
                key="hold_duration",
                label="Cümle Bekleme Süresi",
                param_type="float",
                default=2.0,
                min_val=0.4,
                max_val=8.0,
                step=0.1,
                decimals=1,
                unit="sn",
                tooltip="Her cümlenin net ve okunur olarak ekranda kalma süresi.",
            ),
            ParamSpec(
                key="transition_duration",
                label="Geçiş Süresi",
                param_type="float",
                default=1.8,
                min_val=0.6,
                max_val=6.0,
                step=0.1,
                decimals=1,
                unit="sn",
                tooltip="Cümleler arası morph, glitch, sıvı veya scramble geçiş süresi.",
            ),
            ParamSpec(
                key="particle_count",
                label="Parçacık Yoğunluğu",
                param_type="int",
                default=60_000,
                min_val=40_000,
                max_val=100_000,
                step=5_000,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Morphing modlarında her sahneden örneklenen sabit parçacık sayısı (40.000 - 100.000).",
            ),
            ParamSpec(
                key="particle_size",
                label="Parçacık Boyutu",
                param_type="float",
                default=3.0,
                min_val=1.2,
                max_val=10.0,
                step=0.1,
                decimals=1,
                tooltip="Parçacık metin ve Image-to-Text modlarında nokta çapı.",
            ),
            ParamSpec(
                key="turbulence",
                label="Türbülans / Rüzgar Şiddeti",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.2,
                step=0.05,
                decimals=2,
                tooltip="Curl noise rüzgarı ve sıvı/duman akış türbülans şiddeti.",
            ),
            ParamSpec(
                key="streak_length",
                label="Glitch / Streak Uzunluğu",
                param_type="float",
                default=1.00,
                min_val=0.10,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="Kinetic Streaks modunda harflerden uzayan ışık çizgisi uzunluğu.",
            ),
            ParamSpec(
                key="streak_angle",
                label="Streak Açısı",
                param_type="float",
                default=0.0,
                min_val=-90.0,
                max_val=90.0,
                step=5.0,
                decimals=0,
                unit="°",
                tooltip="Işık çizgilerinin yön açısı (0° = yatay).",
            ),
            ParamSpec(
                key="glitch_strength",
                label="Glitch & RGB Ayrışma",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Kinetic Streaks modunda RGB chromatic aberration ve mikro glitch titreşimi.",
            ),
            ParamSpec(
                key="flow_dir",
                label="Sıvı / Duman Akış Yönü",
                param_type="choice",
                default="up",
                choices=(
                    ("up", "Yukarı (Yükselen Duman)"),
                    ("horizontal", "Yatay (Rüzgar Akışı)"),
                    ("swirl", "Dairesel (Sıvı Girdap)"),
                ),
                tooltip="Liquid & Smoke Reveal modundaki akış yönü.",
            ),
            ParamSpec(
                key="dissolve_thresh",
                label="Dağılma Eşiği Yumuşaklığı",
                param_type="float",
                default=0.45,
                min_val=0.10,
                max_val=1.00,
                step=0.05,
                decimals=2,
                tooltip="Liquid & Smoke modunda harflerin dumandan yoğunlaşma yumuşaklığı.",
            ),
            ParamSpec(
                key="decode_dir",
                label="Çözülme Yönü (Scramble)",
                param_type="choice",
                default="left_to_right",
                choices=(
                    ("left_to_right", "Soldan Sağa"),
                    ("random", "Rastgele"),
                    ("center_out", "Merkezden Dışa"),
                ),
                tooltip="Scramble Decode modunda harflerin kilitlenme sırası.",
            ),
            ParamSpec(
                key="crt_scanlines",
                label="Minimal CRT Scanline",
                param_type="bool",
                default=True,
                tooltip="Scramble Decode modunda hafif terminal tarama çizgisi dokusu.",
            ),
            ParamSpec(
                key="image_morph_pattern",
                label="Fotoğraf → Metin Akışı",
                param_type="choice",
                default="photo_to_text_loop",
                choices=(
                    ("photo_to_text_loop", "Fotoğraf ↔ Metin (Çift Yönlü)"),
                    ("text_to_photo", "Metin → Fotoğraf → Metin"),
                ),
                tooltip="Image-to-Text alt modunda fotoğraf ve metin sıralaması.",
            ),
            ParamSpec(
                key="bevel_depth",
                label="3B Kabartma Derinliği",
                param_type="float",
                default=1.15,
                min_val=0.40,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="Buz Cam, Holografik Folyo ve Mavi Gümüş 3B Krom yüzey kabartma şişkinliği.",
            ),
            ParamSpec(
                key="ray_length",
                label="Işık / Akış Uzunluğu",
                param_type="float",
                default=1.10,
                min_val=0.20,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="Volumetrik ışık hüzmesi ve Halftone çift ton diyagonal iz uzunluğu.",
            ),
            ParamSpec(
                key="ray_angle",
                label="Hüzme Açısı",
                param_type="float",
                default=-58.0,
                min_val=-180.0,
                max_val=180.0,
                step=4.0,
                decimals=0,
                unit="°",
                tooltip="Volumetrik ışık hüzmesinin yayılma yönü (varsayılan -58° sağ-aşağı).",
            ),
            ParamSpec(
                key="halftone_density",
                label="Halftone Nokta Yoğunluğu",
                param_type="float",
                default=88.0,
                min_val=40.0,
                max_val=160.0,
                step=4.0,
                decimals=0,
                tooltip="Halftone Çift Ton Akış modundaki 45° baskı nokta ızgarası sıklığı.",
            ),
            ParamSpec(
                key="melt_amount",
                label="Sıvı Erime Şiddeti",
                param_type="float",
                default=1.05,
                min_val=0.20,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="Asit Sıvı Erime modunda harflerin aşağı doğru erime ve dalgalanma genliği.",
            ),
            ParamSpec(
                key="light_speed",
                label="Yansıma / Akış Hızı",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Krom yansımaları, plazma aurası, ışık şeritleri ve asit dalgalarının canlı animasyon hızı.",
            ),
            ParamSpec(
                key="grain_dust",
                label="Yıldız Tozu / Film Greni",
                param_type="float",
                default=0.65,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Uzay tozu parçacıkları ve analog film greni yoğunluğu (Şeffaf PNG'de otomatik temizlenir).",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Şiddeti",
                param_type="float",
                default=0.72,
                min_val=0.0,
                max_val=2.2,
                step=0.05,
                decimals=2,
                tooltip="HDR Bloom parıltı şiddeti.",
            ),
            ParamSpec(
                key="loop_text",
                label="Sonsuz Döngü (Loop)",
                param_type="bool",
                default=True,
                tooltip="Son cümleden ilk cümleye kesintisiz geri dön.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.62)

    def get_intro_duration(self) -> float:
        return float(self.params["transition_duration"])

    def scene_count(self) -> int:
        from core.text_processor import parse_text_scenes

        src_mode = str(self.params.get("source_mode", "text"))
        logo_p = str(self.params.get("logo_path", "") or "").strip()
        has_logo = bool(logo_p and Path(logo_p).is_file())
        if has_logo and src_mode == "logo":
            n_base = 1
        else:
            scenes = parse_text_scenes(str(self.params.get("text_content", DEFAULT_TYPOGRAPHY_TEXT)))
            n_base = len(scenes) + (1 if (has_logo and src_mode == "logo_and_text") else 0)
        if str(self.params.get("sub_mode", "text_morph")) == "image_to_text" and self._source_image is not None:
            return n_base + 1
        return max(1, n_base)

    def total_cycle_duration(self) -> float:
        """Otomatik video süresi: cümle/sahne sayısı × (bekleme süresi + geçiş süresi)."""
        hold = max(0.1, float(self.params["hold_duration"]))
        trans = max(0.1, float(self.params["transition_duration"]))
        return float(self.scene_count()) * (hold + trans)

    def _current_build_key(self) -> tuple:
        return (
            str(self.params.get("source_mode", "text")),
            str(self.params.get("logo_path", "")),
            str(self.params["text_content"]),
            str(self.params["font_path"]),
            int(self.params["font_size"]),
            round(float(self.params["tracking"]), 2),
            round(float(self.params["line_spacing"]), 2),
            str(self.params["text_align"]),
            str(self.params["color_mode"]),
            str(self.params["color_primary"]),
            str(self.params["color_secondary"]),
            int(self.params["particle_count"]),
            self._last_image_id,
        )

    def _release_scene_resources(self) -> None:
        for vao in self._morph_pair_vaos.values():
            vao.release()
        self._morph_pair_vaos.clear()

        for sc in self._scenes_gpu:
            sc.mask_tex.release()
            sc.sdf_tex.release()
            sc.color_tex.release()
            sc.pos_col_vbo.release()
        self._scenes_gpu.clear()

        for obj in (self._image_stage_vbo, self._random_vbo, self._scramble_atlas_tex):
            if obj is not None:
                obj.release()
        self._image_stage_vbo = None
        self._random_vbo = None
        self._scramble_atlas_tex = None

        for vao in self._scramble_vaos:
            vao.release()
        self._scramble_vaos.clear()
        for vbo in self._scramble_vbos:
            vbo.release()
        self._scramble_vbos.clear()
        self._scramble_vert_counts.clear()
        self._built_point_count = 0

    def _rebuild_gpu_assets(self, ctx: moderngl.Context) -> None:
        from core.text_processor import parse_text_scenes

        self._release_scene_resources()
        assert self._scramble_prog is not None

        raw_text = str(self.params["text_content"])
        scenes_text = parse_text_scenes(raw_text)
        src_mode = str(self.params.get("source_mode", "text"))
        logo_path = str(self.params.get("logo_path", "") or "").strip()
        has_logo = bool(logo_path and Path(logo_path).is_file())

        font_path = str(self.params["font_path"])
        font_size = int(self.params["font_size"])
        tracking = float(self.params["tracking"])
        line_spacing = float(self.params["line_spacing"])
        align = str(self.params["text_align"])
        color_mode = str(self.params["color_mode"])
        c1_hex = str(self.params["color_primary"])
        c2_hex = str(self.params["color_secondary"])
        pt_count = int(self.params["particle_count"])

        scene_datas: list[TextSceneData] = []
        if has_logo and src_mode in ("logo", "logo_and_text"):
            # Font Boyutu slider'ı logo ölçeğini de akıcı olarak kontrol etsin [0.34 .. 0.88]
            logo_scale = 0.34 + 0.54 * min(1.0, max(0.0, (float(font_size) - 48.0) / 560.0))
            try:
                logo_sd = TextProcessor.render_logo_scene(
                    logo_path=logo_path,
                    scale_pct=logo_scale,
                    particle_count=pt_count,
                    color_mode=color_mode,
                    color1_hex=c1_hex,
                    color2_hex=c2_hex,
                    source_image=self._source_image,
                    seed=0,
                )
                scene_datas.append(logo_sd)
            except Exception:  # noqa: BLE001
                has_logo = False

        if (not has_logo) or src_mode in ("text", "logo_and_text"):
            for idx, s_txt in enumerate(scenes_text):
                sd = TextProcessor.render_scene(
                    text=s_txt,
                    font_path=font_path,
                    font_size=font_size,
                    tracking=tracking,
                    line_spacing=line_spacing,
                    align=align,
                    particle_count=pt_count,
                    color_mode=color_mode,
                    color1_hex=c1_hex,
                    color2_hex=c2_hex,
                    source_image=self._source_image,
                    seed=idx + (1 if has_logo else 0),
                )
                scene_datas.append(sd)

        for sd in scene_datas:
            h, w = sd.mask_u8.shape
            m_tex = ctx.texture((w, h), 1, np.ascontiguousarray(sd.mask_u8[::-1, :]).tobytes())
            m_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            m_tex.repeat_x = False
            m_tex.repeat_y = False

            s_tex = ctx.texture(
                (w, h),
                2,
                np.ascontiguousarray(sd.sdf_rg_f16[::-1, :, :]).tobytes(),
                dtype="f2",
            )
            s_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            s_tex.repeat_x = False
            s_tex.repeat_y = False

            c_tex = ctx.texture((w, h), 3, np.ascontiguousarray(sd.color_rgb_u8[::-1, :, :]).tobytes())
            c_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            c_tex.repeat_x = False
            c_tex.repeat_y = False

            pos_col = np.ascontiguousarray(sd.vertex_data[:, :6], dtype=np.float32)
            vbo = ctx.buffer(pos_col.tobytes())
            self._scenes_gpu.append(
                _SceneGPU(
                    text=sd.text,
                    mask_tex=m_tex,
                    sdf_tex=s_tex,
                    color_tex=c_tex,
                    pos_col_vbo=vbo,
                    world_half_size=sd.world_half_size,
                    coverage_ratio=sd.coverage_ratio,
                    y_bounds_uv=sd.y_bounds_uv,
                )
            )

        # Paylaşımlı aRandom VBO (tüm morph aşamaları sabit parçacık sayısıyla)
        self._built_point_count = int(scene_datas[0].vertex_data.shape[0])
        rand_arr = np.ascontiguousarray(scene_datas[0].vertex_data[:, 6:10], dtype=np.float32)
        self._random_vbo = ctx.buffer(rand_arr.tobytes())

        # Image-to-Text için yüklü görselden eşit sayıda sabit parçacık VBO'su (yoksa ışıltılı tohum)
        if self._source_image is not None and self._source_image.point_count > 0:
            img_pts = TextProcessor.sample_image_to_fixed_particles(
                self._source_image, self._built_point_count
            )
            img_pos_col = np.ascontiguousarray(img_pts[:, :6], dtype=np.float32)
        else:
            img_pos_col = self._build_fallback_starburst(self._built_point_count)
        self._image_stage_vbo = ctx.buffer(img_pos_col.tobytes())

        # Scramble Decode UTF-8 Glif Atlası ve sahne VBO/VAO'ları
        bundle: ScrambleAtlasBundle = TextProcessor.build_scramble_bundle(
            scenes=scenes_text,
            font_path=font_path,
            font_size=font_size,
            tracking=tracking,
            line_spacing=line_spacing,
            align=align,
            color_mode=color_mode,
            color1_hex=c1_hex,
            color2_hex=c2_hex,
            source_image=self._source_image,
        )
        ah, aw = bundle.atlas_u8.shape
        self._scramble_atlas_tex = ctx.texture(
            (aw, ah), 1, np.ascontiguousarray(bundle.atlas_u8[::-1, :]).tobytes()
        )
        self._scramble_atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._scramble_atlas_tex.repeat_x = False
        self._scramble_atlas_tex.repeat_y = False
        self._scramble_meta = (bundle.glyph_count, bundle.scramble_start_idx, bundle.scramble_count)

        for layout in bundle.scenes:
            if layout.vertex_count > 0:
                vbo = ctx.buffer(layout.quad_vertices.tobytes())
                vao = ctx.vertex_array(
                    self._scramble_prog,
                    [(vbo, "2f 2f 3f 4f 1f", "aPos", "aLocalUv", "aColor", "aMeta", "aIsCursor")],
                )
            else:
                vbo = ctx.buffer(np.zeros((6, 12), dtype=np.float32).tobytes())
                vao = ctx.vertex_array(
                    self._scramble_prog,
                    [(vbo, "2f 2f 3f 4f 1f", "aPos", "aLocalUv", "aColor", "aMeta", "aIsCursor")],
                )
            self._scramble_vbos.append(vbo)
            self._scramble_vaos.append(vao)
            self._scramble_vert_counts.append(layout.vertex_count)

        self._last_build_key = self._current_build_key()
        self._geometry_dirty = False

    @staticmethod
    def _build_fallback_starburst(count: int) -> np.ndarray:
        """Görsel yüklenmemişken Image-to-Text seçilirse 3B spiral çiçek bulutu üretir."""
        rng = np.random.default_rng(2026)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32)
        petal = 0.25 + 0.55 * np.abs(np.cos(theta * 3.0))
        rad = np.sqrt(rng.random(count, dtype=np.float32)) * petal
        out = np.zeros((count, 6), dtype=np.float32)
        out[:, 0] = rad * np.cos(theta)
        out[:, 1] = rad * np.sin(theta)
        out[:, 2] = (0.5 - rad) * 0.65
        out[:, 3] = np.clip(0.95 - 0.35 * rad, 0.2, 1.0)
        out[:, 4] = np.clip(0.45 + 0.45 * (1.0 - rad), 0.15, 1.0)
        out[:, 5] = np.clip(0.18 + 0.65 * rad, 0.1, 1.0)
        return np.ascontiguousarray(out, dtype=np.float32)

    def _get_morph_vao(
        self, ctx: moderngl.Context, stage_vbos: list[moderngl.Buffer], idx_a: int, idx_b: int
    ) -> Optional[moderngl.VertexArray]:
        if self._morph_prog is None or self._random_vbo is None or not stage_vbos:
            return None
        va = stage_vbos[idx_a]
        vb = stage_vbos[idx_b]
        key = (id(va), id(vb))
        if key not in self._morph_pair_vaos:
            self._morph_pair_vaos[key] = ctx.vertex_array(
                self._morph_prog,
                [
                    (va, "3f 3f", "aPosA", "aColorA"),
                    (vb, "3f 3f", "aPosB", "aColorB"),
                    (self._random_vbo, "4f", "aRandom"),
                ],
            )
        return self._morph_pair_vaos[key]

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        quad_vert = self.load_shader_source("text_streaks.vert")
        self._morph_prog = ctx.program(
            vertex_shader=self.load_shader_source("text_morph.vert"),
            fragment_shader=self.load_shader_source("text_morph.frag"),
        )
        self._streaks_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_streaks.frag"),
        )
        self._liquid_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_liquid.frag"),
        )
        self._scramble_prog = ctx.program(
            vertex_shader=self.load_shader_source("text_scramble.vert"),
            fragment_shader=self.load_shader_source("text_scramble.frag"),
        )
        self._plasma_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_plasma_aura.frag"),
        )
        self._chrome_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_chrome_3d.frag"),
        )
        self._haze_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_haze_rays.frag"),
        )
        self._inky_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_halftone_inky.frag"),
        )
        self._acid_prog = ctx.program(
            vertex_shader=quad_vert,
            fragment_shader=self.load_shader_source("text_acid_melt.frag"),
        )

        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._quad_vbo = ctx.buffer(quad.tobytes())
        self._streaks_vao = ctx.vertex_array(self._streaks_prog, [(self._quad_vbo, "2f", "aPos")])
        self._liquid_vao = ctx.vertex_array(self._liquid_prog, [(self._quad_vbo, "2f", "aPos")])
        self._plasma_vao = ctx.vertex_array(self._plasma_prog, [(self._quad_vbo, "2f", "aPos")])
        self._chrome_vao = ctx.vertex_array(self._chrome_prog, [(self._quad_vbo, "2f", "aPos")])
        self._haze_vao = ctx.vertex_array(self._haze_prog, [(self._quad_vbo, "2f", "aPos")])
        self._inky_vao = ctx.vertex_array(self._inky_prog, [(self._quad_vbo, "2f", "aPos")])
        self._acid_vao = ctx.vertex_array(self._acid_prog, [(self._quad_vbo, "2f", "aPos")])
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
        self._source_image = image
        self._last_image_id = id(image)
        self._geometry_dirty = True

    def _compute_morph_timeline(
        self, time_sec: float, stage_count: int
    ) -> tuple[int, int, float]:
        """(idx_a, idx_b, morph_t ∈ [0..1]) döndürür."""
        if stage_count <= 1:
            return (0, 0, 0.0)
        hold = max(0.1, float(self.params["hold_duration"]))
        trans = max(0.1, float(self.params["transition_duration"]))
        seg = hold + trans
        loop = bool(self.params["loop_text"])
        total = float(stage_count) * seg

        if loop:
            t_cur = float(time_sec) % total
            seg_idx = int(t_cur // seg) % stage_count
            local_t = t_cur - math.floor(t_cur / seg) * seg
            idx_a = seg_idx
            idx_b = (seg_idx + 1) % stage_count
        else:
            max_t = float(stage_count - 1) * seg + hold
            t_cur = max(0.0, min(max_t, float(time_sec)))
            if t_cur >= float(stage_count - 1) * seg:
                return (stage_count - 1, stage_count - 1, 0.0)
            seg_idx = int(t_cur // seg)
            local_t = t_cur - seg_idx * seg
            idx_a = seg_idx
            idx_b = min(stage_count - 1, seg_idx + 1)

        if local_t <= hold:
            return (idx_a, idx_b, 0.0)
        return (idx_a, idx_b, max(0.0, min(1.0, (local_t - hold) / trans)))

    def _compute_scene_envelope(
        self, time_sec: float, count: int
    ) -> tuple[int, float, float]:
        """Streaks, Liquid ve Scramble için (scene_idx, entry_t [0..1], exit_t [0..1]) hesaplar."""
        count = max(1, count)
        hold = max(0.1, float(self.params["hold_duration"]))
        trans = max(0.1, float(self.params["transition_duration"]))
        seg = hold + trans
        loop = bool(self.params["loop_text"])
        total = float(count) * seg

        if loop:
            t_cur = float(time_sec) % total
        else:
            t_cur = max(0.0, min(total - 1e-4, float(time_sec)))

        idx = int(t_cur // seg) % count
        local_t = t_cur - math.floor(t_cur / seg) * seg

        in_dur = max(0.12, trans * 0.55)
        out_dur = max(0.12, trans * 0.45)

        # Tek sahnelik metinlerde kesintisiz canlı görünüm (girişten sonra siyaha sönmeden akar)
        if count == 1:
            entry_t = max(0.0, min(1.0, float(time_sec) / in_dur))
            return (0, entry_t, 0.0)

        entry_t = max(0.0, min(1.0, local_t / in_dur))
        # Döngü kapalıyken son cümle kaybolmadan ekranda net kalsın
        if not loop and idx == count - 1:
            exit_t = 0.0
        elif local_t >= seg - out_dur:
            exit_t = max(0.0, min(1.0, (local_t - (seg - out_dur)) / out_dur))
        else:
            exit_t = 0.0

        return (idx, entry_t, exit_t)

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if self._geometry_dirty or self._last_build_key != self._current_build_key() or not self._scenes_gpu:
            self._rebuild_gpu_assets(ctx)

        sub_mode = str(self.params.get("sub_mode", "text_morph"))
        if sub_mode in ("text_morph", "image_to_text"):
            self._render_morph(ctx, state, include_image=(sub_mode == "image_to_text"))
        elif sub_mode == "kinetic_streaks":
            self._render_streaks(ctx, state)
        elif sub_mode == "liquid_smoke":
            self._render_liquid(ctx, state)
        elif sub_mode == "scramble_decode":
            self._render_scramble(ctx, state)
        elif sub_mode == "plasma_aura":
            self._render_styled_quad(ctx, state, self._plasma_prog, self._plasma_vao, style_kind="plasma")
        elif sub_mode == "glass_chrome":
            self._render_styled_quad(ctx, state, self._chrome_prog, self._chrome_vao, style_kind="chrome", chrome_id=0)
        elif sub_mode == "holo_foil":
            self._render_styled_quad(ctx, state, self._chrome_prog, self._chrome_vao, style_kind="chrome", chrome_id=1)
        elif sub_mode == "silver_chrome":
            self._render_styled_quad(ctx, state, self._chrome_prog, self._chrome_vao, style_kind="chrome", chrome_id=2)
        elif sub_mode == "haze_rays":
            self._render_styled_quad(ctx, state, self._haze_prog, self._haze_vao, style_kind="haze")
        elif sub_mode == "halftone_inky":
            self._render_styled_quad(ctx, state, self._inky_prog, self._inky_vao, style_kind="inky")
        elif sub_mode == "acid_melt":
            self._render_styled_quad(ctx, state, self._acid_prog, self._acid_vao, style_kind="acid")
        else:
            self._render_morph(ctx, state, include_image=False)

    def _render_morph(
        self, ctx: moderngl.Context, state: RenderState, include_image: bool
    ) -> None:
        if self._morph_prog is None or self._built_point_count <= 0:
            return

        if include_image and self._image_stage_vbo is not None:
            pattern = str(self.params.get("image_morph_pattern", "photo_to_text_loop"))
            text_vbos = [sc.pos_col_vbo for sc in self._scenes_gpu]
            text_covs = [sc.coverage_ratio for sc in self._scenes_gpu]
            img_cov = 0.22
            if self._source_image is not None:
                alpha_m = self._source_image.rgba_image[:, :, 3]
                img_cov = max(0.03, float((alpha_m > 32).mean()))
            if pattern == "text_to_photo":
                stage_vbos = text_vbos + [self._image_stage_vbo]
                stage_covs = text_covs + [img_cov]
            else:
                stage_vbos = [self._image_stage_vbo] + text_vbos
                stage_covs = [img_cov] + text_covs
        else:
            stage_vbos = [sc.pos_col_vbo for sc in self._scenes_gpu]
            stage_covs = [sc.coverage_ratio for sc in self._scenes_gpu]

        idx_a, idx_b, morph_t = self._compute_morph_timeline(state.time, len(stage_vbos))
        vao = self._get_morph_vao(ctx, stage_vbos, idx_a, idx_b)
        if vao is None:
            return

        # Alan-duyarlı enerji ve boyut dengelemesi: hem canlı/parlak hem jilet gibi okunaklı (beyaz topa patlamaz)
        eff_cov = stage_covs[idx_a] * (1.0 - morph_t) + stage_covs[idx_b] * morph_t
        cov_ratio = max(0.005, eff_cov) / 0.14
        user_pt = float(self.params["particle_size"])
        eff_pt = max(1.4, user_pt * min(1.05, math.pow(cov_ratio, 0.16)))
        count_factor = 60_000.0 / max(float(self._built_point_count), 10_000.0)
        area_factor = (3.0 / max(eff_pt, 1.2)) ** 1.35
        density_energy = max(0.075, min(1.25, 0.56 * math.pow(cov_ratio, 0.72) * count_factor * area_factor))

        prog = self._morph_prog
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(
            prog, "uResolution", (float(state.resolution[0]), float(state.resolution[1]))
        )
        self.set_uniform_if_present(prog, "uMorphT", float(morph_t))
        self.set_uniform_if_present(prog, "uTurbulence", float(self.params["turbulence"]))
        self.set_uniform_if_present(prog, "uParticleSize", eff_pt)
        self.set_uniform_if_present(prog, "uDepthScale", 0.28)
        self.set_uniform_if_present(prog, "uBrightness", 1.48 * self._overlay_brightness_mul)
        self.set_uniform_if_present(prog, "uDensityEnergy", density_energy)
        self.set_uniform_if_present(prog, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(prog, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(prog, "uMouseRadius", 0.34)
        self.set_uniform_if_present(prog, "uMouseForce", 0.90)
        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(prog, "uAudioTreble", float(state.audio_treble))

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        # RGB eklemeli parıltı + alfa şeffaf PNG uyumlu temiz kapsama birikimi
        ctx.blend_func = (
            moderngl.ONE,
            moderngl.ONE,
            moderngl.ONE,
            moderngl.ONE_MINUS_SRC_ALPHA,
        )
        vao.render(moderngl.POINTS, vertices=self._built_point_count)
        ctx.disable(moderngl.BLEND)

    def _render_streaks(self, ctx: moderngl.Context, state: RenderState) -> None:
        if self._streaks_prog is None or self._streaks_vao is None or not self._scenes_gpu:
            return
        idx, entry_t, exit_t = self._compute_scene_envelope(state.time, len(self._scenes_gpu))
        sc = self._scenes_gpu[idx]

        sc.mask_tex.use(location=0)
        sc.sdf_tex.use(location=1)
        sc.color_tex.use(location=2)

        prog = self._streaks_prog
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uWorldHalfSize", sc.world_half_size)
        self.set_uniform_if_present(prog, "uMaskTex", 0)
        self.set_uniform_if_present(prog, "uSdfTex", 1)
        self.set_uniform_if_present(prog, "uColorTex", 2)
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uEntryT", float(entry_t))
        self.set_uniform_if_present(prog, "uExitT", float(exit_t))
        self.set_uniform_if_present(prog, "uStreakLength", float(self.params["streak_length"]))
        self.set_uniform_if_present(prog, "uStreakAngle", math.radians(float(self.params["streak_angle"])))
        self.set_uniform_if_present(prog, "uGlitchStrength", float(self.params["glitch_strength"]))
        self.set_uniform_if_present(prog, "uBrightness", 1.18 * self._overlay_brightness_mul)
        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioTreble", float(state.audio_treble))

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (
            (moderngl.ONE, moderngl.ONE)
            if self._overlay_additive
            else (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        )
        self._streaks_vao.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND)

    def _render_liquid(self, ctx: moderngl.Context, state: RenderState) -> None:
        if self._liquid_prog is None or self._liquid_vao is None or not self._scenes_gpu:
            return
        idx, entry_t, exit_t = self._compute_scene_envelope(state.time, len(self._scenes_gpu))
        sc = self._scenes_gpu[idx]

        sc.mask_tex.use(location=0)
        sc.sdf_tex.use(location=1)
        sc.color_tex.use(location=2)

        prog = self._liquid_prog
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uWorldHalfSize", sc.world_half_size)
        self.set_uniform_if_present(prog, "uMaskTex", 0)
        self.set_uniform_if_present(prog, "uSdfTex", 1)
        self.set_uniform_if_present(prog, "uColorTex", 2)
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uRevealT", float(entry_t))
        self.set_uniform_if_present(prog, "uDissolveT", float(exit_t))
        self.set_uniform_if_present(prog, "uTurbulence", float(self.params["turbulence"]))
        self.set_uniform_if_present(
            prog, "uFlowDir", FLOW_DIR_MAP.get(str(self.params["flow_dir"]), 0)
        )
        self.set_uniform_if_present(prog, "uDissolveThresh", float(self.params["dissolve_thresh"]))
        self.set_uniform_if_present(prog, "uBrightness", 1.15 * self._overlay_brightness_mul)
        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (
            (moderngl.ONE, moderngl.ONE)
            if self._overlay_additive
            else (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        )
        self._liquid_vao.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND)

    def _render_scramble(self, ctx: moderngl.Context, state: RenderState) -> None:
        if (
            self._scramble_prog is None
            or self._scramble_atlas_tex is None
            or not self._scramble_vaos
        ):
            return
        idx, entry_t, exit_t = self._compute_scene_envelope(state.time, len(self._scramble_vaos))
        vert_count = self._scramble_vert_counts[idx]
        if vert_count <= 0:
            return

        self._scramble_atlas_tex.use(location=0)
        g_count, sc_start, sc_count = self._scramble_meta

        prog = self._scramble_prog
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uAtlasTex", 0)
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uDecodeProgress", float(entry_t))
        self.set_uniform_if_present(prog, "uFadeOut", float(exit_t))
        self.set_uniform_if_present(
            prog, "uDecodeDir", DECODE_DIR_MAP.get(str(self.params["decode_dir"]), 0)
        )
        self.set_uniform_if_present(prog, "uGlyphCount", float(g_count))
        self.set_uniform_if_present(prog, "uScrambleStart", float(sc_start))
        self.set_uniform_if_present(prog, "uScrambleCount", float(sc_count))
        self.set_uniform_if_present(prog, "uBrightness", 1.16 * self._overlay_brightness_mul)
        self.set_uniform_if_present(
            prog, "uScanlines", 1.0 if bool(self.params["crt_scanlines"]) else 0.0
        )
        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (
            (moderngl.ONE, moderngl.ONE)
            if self._overlay_additive
            else (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        )
        self._scramble_vaos[idx].render(moderngl.TRIANGLES, vertices=vert_count)
        ctx.disable(moderngl.BLEND)

    def _render_styled_quad(
        self,
        ctx: moderngl.Context,
        state: RenderState,
        prog: Optional[moderngl.Program],
        vao: Optional[moderngl.VertexArray],
        style_kind: str,
        chrome_id: int = 0,
    ) -> None:
        if prog is None or vao is None or not self._scenes_gpu:
            return
        idx, entry_t, exit_t = self._compute_scene_envelope(state.time, len(self._scenes_gpu))
        sc = self._scenes_gpu[idx]

        sc.mask_tex.use(location=0)
        sc.sdf_tex.use(location=1)
        sc.color_tex.use(location=2)

        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uWorldHalfSize", sc.world_half_size)
        self.set_uniform_if_present(prog, "uMaskTex", 0)
        self.set_uniform_if_present(prog, "uSdfTex", 1)
        self.set_uniform_if_present(prog, "uColorTex", 2)
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uEntryT", float(entry_t))
        self.set_uniform_if_present(prog, "uExitT", float(exit_t))
        self.set_uniform_if_present(prog, "uTurbulence", float(self.params["turbulence"]))
        self.set_uniform_if_present(prog, "uBevelDepth", float(self.params["bevel_depth"]))
        self.set_uniform_if_present(prog, "uRayLength", float(self.params["ray_length"]))
        self.set_uniform_if_present(prog, "uRayAngle", math.radians(float(self.params["ray_angle"])))
        self.set_uniform_if_present(prog, "uHalftoneDensity", float(self.params["halftone_density"]))
        self.set_uniform_if_present(prog, "uMeltAmount", float(self.params["melt_amount"]))
        self.set_uniform_if_present(prog, "uTextYBounds", sc.y_bounds_uv)
        self.set_uniform_if_present(prog, "uLightSpeed", float(self.params["light_speed"]))
        self.set_uniform_if_present(prog, "uGrainDust", float(self.params["grain_dust"]))
        self.set_uniform_if_present(prog, "uBrightness", 1.12 * self._overlay_brightness_mul)
        self.set_uniform_if_present(
            prog, "uAudioBass", float(state.audio_bass) + 0.35 * float(state.audio_mid)
        )
        self.set_uniform_if_present(
            prog, "uTransparentBg", 1.0 if self.wants_transparent_background() else 0.0
        )
        if style_kind == "chrome":
            self.set_uniform_if_present(prog, "uChromeStyle", int(chrome_id))

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (
            (moderngl.ONE, moderngl.ONE)
            if self._overlay_additive
            else (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        )
        vao.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        self._release_scene_resources()
        for obj in (
            self._streaks_vao,
            self._liquid_vao,
            self._plasma_vao,
            self._chrome_vao,
            self._haze_vao,
            self._inky_vao,
            self._acid_vao,
            self._quad_vbo,
            self._morph_prog,
            self._streaks_prog,
            self._liquid_prog,
            self._scramble_prog,
            self._plasma_prog,
            self._chrome_prog,
            self._haze_prog,
            self._inky_prog,
            self._acid_prog,
        ):
            if obj is not None:
                obj.release()
        self._streaks_vao = None
        self._liquid_vao = None
        self._plasma_vao = None
        self._chrome_vao = None
        self._haze_vao = None
        self._inky_vao = None
        self._acid_vao = None
        self._quad_vbo = None
        self._morph_prog = None
        self._streaks_prog = None
        self._liquid_prog = None
        self._scramble_prog = None
        self._plasma_prog = None
        self._chrome_prog = None
        self._haze_prog = None
        self._inky_prog = None
        self._acid_prog = None
        self._initialized = False
