"""UTF-8 / Türkçe destekli yüksek çözünürlüklü metin, font, SDF ve sabit sayılı 2.5D parçacık motoru."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.image_processor import ProcessedImage

DEFAULT_TYPOGRAPHY_TEXT: str = "GECENİN IŞIĞI\nDİJİTAL ÇİÇEKLER\nŞİİR VE PARÇACIK"
SCRAMBLE_POOL_CHARS: str = "01#$%&*+<>/?=@!~^:;|[]{}"
TURKISH_PROBE_CHARS: str = "ÇĞİÖŞÜçğıöşü"
SUPPORTED_LOGO_EXTENSIONS: set[str] = {".svg", ".png", ".webp", ".jpg", ".jpeg"}


def is_supported_logo_file(path: str | Path) -> bool:
    """Dosya uzantısının SVG veya bitmap logo olarak desteklenip desteklenmediğini kontrol eder."""
    try:
        return Path(path).suffix.lower() in SUPPORTED_LOGO_EXTENSIONS
    except Exception:  # noqa: BLE001
        return False

FONT_SEARCH_DIRS: tuple[Path, ...] = (
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local" / "share" / "fonts",
    Path.home() / ".fonts",
)

# Latin/Türkçe tipografide tercih edilmeyecek sembol / farklı alfabe font isimleri
_EXCLUDED_FONT_KEYWORDS: tuple[str, ...] = (
    "emoji",
    "symbol",
    "math",
    "dingbat",
    "fontawesome",
    "khmer",
    "myanmar",
    "gujarati",
    "gurmukhi",
    "devanagari",
    "bengali",
    "tamil",
    "telugu",
    "kannada",
    "malayalam",
    "sinhala",
    "arabic",
    "hebrew",
    "armenian",
    "georgian",
    "ethiopic",
    "thai",
    "lao",
    "tibetan",
    "cjk",
    "hangul",
    "kanji",
    "hiragana",
    "katakana",
    "yezidi",
    "nabataean",
    "brahmi",
    "adlam",
    "canadian",
    "cherokee",
    "coptic",
    "glagolitic",
    "gothic",
    "osage",
    "syriac",
    "thaana",
    "vai",
    "tifinagh",
    "music",
    "braille",
)

_PREFERRED_FONT_HINTS: tuple[str, ...] = (
    "notosans-bold",
    "dejavusans-bold",
    "adwaitasans-regular",
    "liberationsans-bold",
    "inter-bold",
    "montserrat-bold",
    "roboto-bold",
    "notoserif-bold",
    "dejavuserif-bold",
    "jetbrainsmono-bold",
    "adwaitamono-bold",
    "dejavusansmono-bold",
    "notosans-regular",
    "dejavusans.ttf",
)


@dataclass(frozen=True)
class FontEntry:
    """Kullanıcı arayüzü dropdown'ında listelenen font kaydı."""

    name: str
    path: str


@dataclass
class TextSceneData:
    """Tek bir metin cümlesinin/bloğunun yüksek çözünürlüklü maske, çift kanallı SDF ve parçacık paketi."""

    text: str
    mask_u8: np.ndarray        # (H, W) uint8 anti-aliased metin maskesi (top-to-bottom)
    sdf_u8: np.ndarray         # (H, W) uint8 uyumluluk SDF (128 = harf kenarı)
    sdf_rg_f16: np.ndarray     # (H, W, 2) float16 RG16F: R=keskin SDF, G=pürüzsüz 3B bevel SDF
    color_rgb_u8: np.ndarray   # (H, W, 3) uint8 metin renk/gradyan dokusu (top-to-bottom)
    aspect_ratio: float        # W / H
    world_half_size: tuple[float, float]
    vertex_data: np.ndarray    # (N, 10) float32: [x, y, z, r, g, b, rand0, rand1, rand2, progX]
    coverage_ratio: float = 0.08  # Aktif harf pikseli / toplam tuval alanı (parlaklık dengesi için)
    y_bounds_uv: tuple[float, float] = (0.40, 0.60)  # OpenGL UV uzayında (y_bottom, y_top)


@dataclass
class ScrambleSceneLayout:
    """Scramble Decode alt modu için tek bir sahnenin GPU karakter dörtgen verisi."""

    text: str
    # (M * 6, 12) float32:
    # [x, y, localU, localV, r, g, b, targetGlyphIdx, orderLR, orderCenter, randSeed, isCursor]
    quad_vertices: np.ndarray
    vertex_count: int


@dataclass
class ScrambleAtlasBundle:
    """Tüm sahneler + scramble sembollerini içeren tek şeritli UTF-8 glif atlası."""

    atlas_u8: np.ndarray                 # (H, W) uint8 tek şeritli glif atlası (top-to-bottom)
    glyph_count: int
    scramble_start_idx: int
    scramble_count: int
    scenes: list[ScrambleSceneLayout]


_FONT_CACHE: Optional[list[FontEntry]] = None


def hex_to_rgb01(hex_str: str, fallback: tuple[float, float, float] = (0.95, 0.93, 0.89)) -> tuple[float, float, float]:
    """'#RRGGBB' metnini (r, g, b) ∈ [0, 1] üçlüsüne çevirir."""
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (float(r), float(g), float(b))
    except ValueError:
        return fallback


def _font_supports_turkish(font_path: str) -> bool:
    """Fontun Türkçe UTF-8 gliflerini (ÇĞİÖŞÜçğıöşü) boş kutu olmadan çizip çizemediğini hızlıca doğrular."""
    try:
        font = ImageFont.truetype(font_path, 22)
        # Temel Türkçe karakterlerin maske piksel toplamını kontrol et
        for ch in ("Ğ", "Ş", "İ", "ğ", "ş", "ı"):
            mask = font.getmask(ch)
            if mask.size[0] <= 1 or mask.size[1] <= 1:
                return False
        # 'Ğ' ile 'G' farklıysa (tofu değilse) veya en azından dolu glif çiziyorsa geçerli
        m_g = bytes(font.getmask("Ğ"))
        m_s = bytes(font.getmask("Ş"))
        if m_g == m_s:
            return False
        return True
    except Exception:
        return False


def discover_system_fonts(max_fonts: int = 64) -> list[FontEntry]:
    """Linux sistem font dizinlerini tarar ve Türkçe UTF-8 destekli fontları sıralı döndürür."""
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return list(_FONT_CACHE)

    candidates: list[Path] = []
    seen_real: set[str] = set()
    for base in FONT_SEARCH_DIRS:
        if not base.is_dir():
            continue
        for ext in ("*.ttf", "*.otf", "*.TTF", "*.OTF"):
            for p in base.rglob(ext):
                low = p.name.lower()
                if any(bad in low for bad in _EXCLUDED_FONT_KEYWORDS):
                    continue
                if any(bad in str(p.parent).lower() for bad in ("emoji", "misc", "math")):
                    continue
                try:
                    real = str(p.resolve())
                except OSError:
                    continue
                if real in seen_real:
                    continue
                seen_real.add(real)
                candidates.append(Path(real))

    def _priority_key(p: Path) -> tuple[int, str]:
        low = p.name.lower()
        for rank, hint in enumerate(_PREFERRED_FONT_HINTS):
            if hint in low:
                return (rank, low)
        if "bold" in low:
            return (100, low)
        if "regular" in low or "medium" in low:
            return (120, low)
        return (150, low)

    candidates.sort(key=_priority_key)

    entries: list[FontEntry] = []
    seen_names: set[str] = set()
    for p in candidates:
        if len(entries) >= max_fonts:
            break
        if not _font_supports_turkish(str(p)):
            continue
        try:
            fnt = ImageFont.truetype(str(p), 24)
            fam, style = fnt.getname()
            display = f"{fam} {style}".strip() if style and style.lower() not in fam.lower() else (fam or p.stem)
        except Exception:
            display = p.stem
        if display in seen_names:
            continue
        seen_names.add(display)
        entries.append(FontEntry(name=display, path=str(p)))

    if not entries:
        # Son çare: en azından herhangi bir geçerli ttf/otf bul
        for p in candidates[:8]:
            entries.append(FontEntry(name=p.stem, path=str(p)))

    _FONT_CACHE = entries
    return list(entries)


def get_default_font_path() -> str:
    """Türkçe UTF-8 destekli varsayılan yüksek estetikli font yolunu döndürür."""
    fonts = discover_system_fonts()
    if fonts:
        return fonts[0].path
    return ""


def parse_text_scenes(raw_text: str) -> list[str]:
    """Çok satırlı metni sahnelere böler: '---' ayırıcı varsa blok bazlı, yoksa satır bazlı."""
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        text = DEFAULT_TYPOGRAPHY_TEXT

    lines = text.split("\n")
    has_block_sep = any(line.strip() == "---" for line in lines)
    if has_block_sep:
        blocks: list[str] = []
        cur: list[str] = []
        for line in lines:
            if line.strip() == "---":
                joined = "\n".join(cur).strip()
                if joined:
                    blocks.append(joined)
                cur = []
            else:
                cur.append(line.rstrip())
        joined = "\n".join(cur).strip()
        if joined:
            blocks.append(joined)
        if blocks:
            return blocks

    scenes = [ln.strip() for ln in lines if ln.strip()]
    return scenes if scenes else ["PIXELBLOOM"]


def _load_pil_font(font_path: str, px_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(12, int(round(px_size)))
    if font_path and Path(font_path).is_file():
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass
    default_path = get_default_font_path()
    if default_path and Path(default_path).is_file():
        try:
            return ImageFont.truetype(default_path, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _measure_line_with_tracking(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont, line: str, tracking_px: float
) -> tuple[float, list[tuple[str, float]]]:
    """Harf aralığı (tracking) uygulanmış satır genişliğini ve her harfin X başlangıç konumunu hesaplar."""
    if not line:
        return (0.0, [])
    positions: list[tuple[str, float]] = []
    x = 0.0
    for idx, ch in enumerate(line):
        positions.append((ch, x))
        try:
            adv = float(font.getlength(ch))
        except Exception:
            bbox = font.getbbox(ch)
            adv = float(max(4, bbox[2] - bbox[0])) if bbox else 12.0
        x += adv
        if idx < len(line) - 1:
            x += tracking_px
    return (max(1.0, x), positions)


def _sort_points_boustrophedon(vertex_data: np.ndarray, bands: int = 28) -> np.ndarray:
    """Parçacıkları yılan (boustrophedon) taramayla sıralayarak akıcı 1-1 morph eşleşmesi sağlar."""
    n = vertex_data.shape[0]
    if n <= 1:
        return np.ascontiguousarray(vertex_data, dtype=np.float32)
    x = vertex_data[:, 0]
    y = vertex_data[:, 1]
    y_min, y_max = float(y.min()), float(y.max())
    y_norm = (y - y_min) / max(y_max - y_min, 1e-5)
    row = np.clip((y_norm * bands).astype(np.int32), 0, bands - 1)
    x_key = np.where((row & 1) == 0, x, -x)
    order = np.lexsort((x_key, row))
    return np.ascontiguousarray(vertex_data[order], dtype=np.float32)


def _build_color_canvas(
    width: int,
    height: int,
    color_mode: str,
    color1: tuple[float, float, float],
    color2: tuple[float, float, float],
    source_image: Optional[ProcessedImage] = None,
) -> np.ndarray:
    """Seçilen renk moduna göre (H, W, 3) float32 [0..1] renk haritası üretir."""
    if color_mode == "image" and source_image is not None:
        rgb = cv2.resize(source_image.rgba_image[:, :, :3], (width, height), interpolation=cv2.INTER_LINEAR)
        arr = (rgb.astype(np.float32) / 255.0)
        # Karanlık görsel bölgelerinde bile yazının okunur kalması için hafif parlaklık tabanı
        lum = arr[:, :, 0:1] * 0.2126 + arr[:, :, 1:2] * 0.7152 + arr[:, :, 2:3] * 0.0722
        boost = np.where(lum < 0.24, 0.24 / np.maximum(lum, 0.05), 1.0)
        return np.clip(arr * np.minimum(boost, 2.4), 0.08, 1.0).astype(np.float32)

    c1 = np.array(color1, dtype=np.float32)
    c2 = np.array(color2, dtype=np.float32)

    if color_mode == "solid":
        out = np.empty((height, width, 3), dtype=np.float32)
        out[:, :] = c1
        return out

    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

    if color_mode == "gradient_3":
        # 3 renkli sinematik gradyan: c1 -> parlak sıcak/soğuk ara ton -> c2
        c_mid = np.clip(0.5 * (c1 + c2) + np.array([0.22, 0.16, 0.24], dtype=np.float32), 0.0, 1.0)
        t = np.clip(xs * 0.78 + ys * 0.22, 0.0, 1.0)
        low_t = np.clip(t * 2.0, 0.0, 1.0)[..., None]
        hi_t = np.clip((t - 0.5) * 2.0, 0.0, 1.0)[..., None]
        out = np.where(
            t[..., None] < 0.5,
            c1 * (1.0 - low_t) + c_mid * low_t,
            c_mid * (1.0 - hi_t) + c2 * hi_t,
        )
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

    # Varsayılan: 2 renkli diyagonal gradyan
    t = np.clip(xs * 0.75 + ys * 0.25, 0.0, 1.0)[..., None]
    out = c1 * (1.0 - t) + c2 * t
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


class TextProcessor:
    """Metin sahnelerini yüksek çözünürlüklü maske, SDF, parçacık ve scramble atlasına dönüştürür."""

    CANVAS_W: int = 1024
    CANVAS_H: int = 1024

    @classmethod
    def render_scene(
        cls,
        text: str,
        font_path: str,
        font_size: int = 220,
        tracking: float = 5.0,
        line_spacing: float = 1.25,
        align: str = "center",
        particle_count: int = 60_000,
        color_mode: str = "gradient_2",
        color1_hex: str = "#F2EDE4",
        color2_hex: str = "#E86A17",
        source_image: Optional[ProcessedImage] = None,
        seed: int = 0,
    ) -> TextSceneData:
        """Tek bir metin sahnesini gizli yüksek çözünürlüklü tuvalde işler."""
        w, h = cls.CANVAS_W, cls.CANVAS_H
        lines = [ln for ln in text.split("\n") if ln.strip()] or ["PIXELBLOOM"]

        # Tek harf veya çok kısa metinlerde font boyutunu tam sahneyi dolduracak kadar büyüt (48..880 px)
        req_px = max(24, min(880, int(round(font_size))))
        max_chars = max(len(ln) for ln in lines)
        if len(lines) == 1 and max_chars <= 2:
            req_px = min(880, int(round(req_px * 1.85)))
        elif len(lines) == 1 and max_chars <= 5:
            req_px = min(880, int(round(req_px * 1.32)))

        font = _load_pil_font(font_path, req_px)
        max_allowed_w = w * 0.88
        max_allowed_h = h * 0.88

        def _measure_block(fnt, trk: float):
            measured = [_measure_line_with_tracking(fnt, ln, trk) for ln in lines]
            max_w = max(m[0] for m in measured)
            try:
                ascent, descent = fnt.getmetrics()
                line_h = float(max(12, ascent + descent))
            except Exception:
                line_h = float(req_px * 1.15)
            step_y = line_h * max(0.85, float(line_spacing))
            total_h = line_h + step_y * max(0, len(lines) - 1)
            return measured, max_w, line_h, step_y, total_h

        measured, block_w, line_h, step_y, block_h = _measure_block(font, float(tracking))
        fit_scale = min(1.0, max_allowed_w / max(block_w, 1.0), max_allowed_h / max(block_h, 1.0))
        eff_tracking = float(tracking) * fit_scale
        if fit_scale < 0.98:
            eff_px = max(18, int(round(req_px * fit_scale)))
            font = _load_pil_font(font_path, eff_px)
            measured, block_w, line_h, step_y, block_h = _measure_block(font, eff_tracking)

        canvas = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(canvas)

        start_y = (h - block_h) * 0.5
        margin_x = w * 0.07
        for idx, (ln_w, char_positions) in enumerate(measured):
            if align == "left":
                start_x = margin_x
            elif align == "right":
                start_x = (w - margin_x) - ln_w
            else:
                start_x = (w - ln_w) * 0.5
            y_pos = start_y + idx * step_y
            for ch, cx in char_positions:
                draw.text((start_x + cx, y_pos), ch, fill=255, font=font)

        # Optik dikey (ve orta hizada yatay) ortalama: büyük harf ascender/descender kaymasını düzelt
        ink_bbox = canvas.getbbox()
        if ink_bbox is not None:
            bx0, by0, bx1, by1 = ink_bbox
            cur_cy = 0.5 * (by0 + by1)
            shift_y = int(round((h * 0.5) - cur_cy))
            shift_x = int(round((w * 0.5) - 0.5 * (bx0 + bx1))) if align == "center" else 0
            if abs(shift_x) > 1 or abs(shift_y) > 1:
                shifted = Image.new("L", (w, h), 0)
                shifted.paste(canvas, (shift_x, shift_y))
                canvas = shifted

        mask_u8 = np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))

        # Signed Distance Field (cv2.distanceTransform): 128 = tam harf sınırı, >128 iç, <128 dış
        binary_in = (mask_u8 >= 120).astype(np.uint8)
        active_px = int(binary_in.sum())
        if active_px == 0:
            cv2.circle(mask_u8, (w // 2, h // 2), 60, 255, -1)
            binary_in = (mask_u8 >= 120).astype(np.uint8)
            active_px = int(binary_in.sum())

        coverage_ratio = float(active_px) / float(w * h)

        dist_in = cv2.distanceTransform(binary_in, cv2.DIST_L2, 5)
        dist_out = cv2.distanceTransform(1 - binary_in, cv2.DIST_L2, 5)
        sdf_px = (dist_in - dist_out).astype(np.float32)  # iç pozitif, dış negatif
        # R kanalı: keskin 16-bit SDF (±64 px); G kanalı: ayna-krom/cam 3B bevel için Gaussian yumuşatılmış SDF
        sdf_crisp = np.clip(0.5 + sdf_px / 64.0, 0.0, 1.0)
        sdf_smooth_px = cv2.GaussianBlur(sdf_px, (15, 15), sigmaX=4.2, sigmaY=4.2)
        sdf_smooth = np.clip(0.5 + sdf_smooth_px / 64.0, 0.0, 1.0)

        sdf_rg_f16 = np.empty((h, w, 2), dtype=np.float16)
        sdf_rg_f16[:, :, 0] = sdf_crisp.astype(np.float16)
        sdf_rg_f16[:, :, 1] = sdf_smooth.astype(np.float16)
        sdf_rg_f16 = np.ascontiguousarray(sdf_rg_f16)
        sdf_u8 = np.ascontiguousarray((sdf_crisp * 255.0).astype(np.uint8))

        # Renk dokusu (tek renk / 2-3 renk gradyan / kaynak fotoğraf)
        c1 = hex_to_rgb01(color1_hex, (0.95, 0.93, 0.89))
        c2 = hex_to_rgb01(color2_hex, (0.91, 0.42, 0.09))
        color_f32 = _build_color_canvas(w, h, color_mode, c1, c2, source_image=source_image)
        color_rgb_u8 = np.ascontiguousarray(np.clip(color_f32 * 255.0, 0.0, 255.0).astype(np.uint8))

        # En-boy oranı korunmuş [-1, 1] dünya koordinatları (kare 1024x1024 -> 9:16 ve 16:9'da dengeli)
        aspect = float(w) / float(h)
        if aspect >= 1.0:
            half_w, half_h = 1.0, 1.0 / aspect
        else:
            half_w, half_h = aspect, 1.0

        # Sabit sayıda (40.000 - 100.000) 2.5D parçacık örnekleme
        vertex_data = cls._sample_text_particles(
            mask_u8=mask_u8,
            dist_in=dist_in,
            color_f32=color_f32,
            half_w=half_w,
            half_h=half_h,
            target_count=int(np.clip(particle_count, 20_000, 120_000)),
            seed=seed,
        )

        # OpenGL UV uzayında (y=0 alt, y=1 üst) metnin dikey sınırlarını hesapla
        active_rows = np.flatnonzero(mask_u8.max(axis=1) > 32)
        if active_rows.size > 0:
            y_bot_uv = float(1.0 - float(active_rows[-1]) / max(float(h - 1), 1.0))
            y_top_uv = float(1.0 - float(active_rows[0]) / max(float(h - 1), 1.0))
        else:
            y_bot_uv, y_top_uv = 0.40, 0.60

        return TextSceneData(
            text=text,
            mask_u8=mask_u8,
            sdf_u8=sdf_u8,
            sdf_rg_f16=sdf_rg_f16,
            color_rgb_u8=color_rgb_u8,
            aspect_ratio=aspect,
            world_half_size=(half_w, half_h),
            vertex_data=vertex_data,
            coverage_ratio=coverage_ratio,
            y_bounds_uv=(y_bot_uv, y_top_uv),
        )

    @classmethod
    def _rasterize_logo_rgba(cls, logo_path: str, target_box: int) -> np.ndarray:
        """SVG (QtSvg) veya PNG/WebP/JPG logoyu yüksek çözünürlüklü (H, W, 4) RGBA diziye çevirir."""
        p = Path(logo_path)
        if not p.is_file():
            raise FileNotFoundError(f"Logo dosyası bulunamadı: {logo_path}")

        if p.suffix.lower() == ".svg":
            from PySide6.QtCore import QRectF, Qt
            from PySide6.QtGui import QImage, QPainter
            from PySide6.QtSvg import QSvgRenderer

            svg = QSvgRenderer(str(p))
            if not svg.isValid():
                raise ValueError(f"Geçersiz SVG dosyası: {p.name}")
            vb = svg.viewBoxF()
            dw = float(vb.width()) if vb.width() > 1e-3 else float(svg.defaultSize().width() or 512)
            dh = float(vb.height()) if vb.height() > 1e-3 else float(svg.defaultSize().height() or 512)
            aspect = max(0.08, min(12.0, dw / max(dh, 1e-3)))
            if aspect >= 1.0:
                rw = max(64, int(round(target_box)))
                rh = max(64, int(round(target_box / aspect)))
            else:
                rh = max(64, int(round(target_box)))
                rw = max(64, int(round(target_box * aspect)))

            qimg = QImage(rw, rh, QImage.Format.Format_RGBA8888)
            qimg.fill(Qt.GlobalColor.transparent)
            painter = QPainter(qimg)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            svg.render(painter, QRectF(0.0, 0.0, float(rw), float(rh)))
            painter.end()

            bpl = qimg.bytesPerLine()
            raw = bytes(qimg.constBits())
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((rh, bpl))[:, : rw * 4].reshape((rh, rw, 4))
            return np.ascontiguousarray(arr.copy())

        # Bitmap logo (.png / .webp / .jpg)
        with Image.open(p) as im:
            im = im.convert("RGBA")
            arr = np.asarray(im, dtype=np.uint8)
        return np.ascontiguousarray(arr)

    @classmethod
    def render_logo_scene(
        cls,
        logo_path: str,
        scale_pct: float = 0.72,
        particle_count: int = 60_000,
        color_mode: str = "gradient_2",
        color1_hex: str = "#F2EDE4",
        color2_hex: str = "#E86A17",
        source_image: Optional[ProcessedImage] = None,
        seed: int = 0,
    ) -> TextSceneData:
        """SVG veya şeffaf/düz zeminli PNG/WebP logoyu 1024×1024 maske, RG16F SDF ve parçacık paketine çevirir."""
        w, h = cls.CANVAS_W, cls.CANVAS_H
        scale_pct = float(np.clip(scale_pct, 0.25, 0.90))
        target_box = int(round(min(w, h) * scale_pct))

        rgba = cls._rasterize_logo_rgba(logo_path, target_box=max(512, target_box))
        alpha_raw = rgba[:, :, 3]
        rgb_raw = rgba[:, :, :3]

        # Şeffaf kanalı olan logolarda alfayı doğrudan kullan; opak fonlu logolarda köşe renginden temiz çıkar
        has_transparency = float((alpha_raw < 240).mean()) > 0.03
        if has_transparency:
            fg_mask = alpha_raw.astype(np.float32) / 255.0
        else:
            # 4 köşenin medyan arka plan rengini ölç ve uzaklıktan yumuşak logo maskesi çıkar
            corners = np.concatenate(
                [
                    rgb_raw[:8, :8].reshape(-1, 3),
                    rgb_raw[:8, -8:].reshape(-1, 3),
                    rgb_raw[-8:, :8].reshape(-1, 3),
                    rgb_raw[-8:, -8:].reshape(-1, 3),
                ],
                axis=0,
            ).astype(np.float32)
            bg_col = np.median(corners, axis=0)
            dist_col = np.linalg.norm(rgb_raw.astype(np.float32) - bg_col[None, None, :], axis=2)
            fg_mask = np.clip((dist_col - 26.0) / 48.0, 0.0, 1.0)

        # Sıkı sınırlayıcı kutuya kırp ve optik olarak 1024×1024 tuvale yerleştir
        ys, xs = np.nonzero(fg_mask > 0.12)
        if xs.size > 0 and ys.size > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            crop_m = fg_mask[y0:y1, x0:x1]
            crop_rgb = rgb_raw[y0:y1, x0:x1]
        else:
            crop_m = fg_mask
            crop_rgb = rgb_raw

        ch, cw = crop_m.shape
        fit = min(float(target_box) / max(float(cw), 1.0), float(target_box) / max(float(ch), 1.0))
        nw = max(16, min(w - 32, int(round(cw * fit))))
        nh = max(16, min(h - 32, int(round(ch * fit))))
        interp = cv2.INTER_AREA if fit < 1.0 else cv2.INTER_CUBIC
        resized_m = np.clip(cv2.resize(crop_m, (nw, nh), interpolation=interp), 0.0, 1.0)
        resized_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)

        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        logo_rgb_canvas = np.zeros((h, w, 3), dtype=np.uint8)
        ox = (w - nw) // 2
        oy = (h - nh) // 2
        mask_u8[oy : oy + nh, ox : ox + nw] = np.clip(resized_m * 255.0, 0.0, 255.0).astype(np.uint8)
        logo_rgb_canvas[oy : oy + nh, ox : ox + nw] = resized_rgb

        coverage_ratio = max(0.006, float((mask_u8 > 32).mean()))

        # Çift kanallı 16-bit RG16F SDF (tüm 12 tipografi ve 3B krom shader'ıyla %100 uyumlu!)
        binary = (mask_u8 >= 120).astype(np.uint8)
        dist_in = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        dist_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
        signed = dist_in - dist_out
        sdf_range = 64.0
        sdf_crisp = np.clip(0.5 + (signed / sdf_range) * 0.5, 0.0, 1.0).astype(np.float32)
        signed_smooth = cv2.GaussianBlur(signed, (0, 0), sigmaX=4.2, sigmaY=4.2)
        sdf_smooth = np.clip(0.5 + (signed_smooth / sdf_range) * 0.5, 0.0, 1.0).astype(np.float32)
        sdf_rg_f16 = np.ascontiguousarray(np.stack([sdf_crisp, sdf_smooth], axis=-1).astype(np.float16))
        sdf_u8 = np.ascontiguousarray((sdf_crisp * 255.0).astype(np.uint8))

        # Renk dokusu ("image" modunda logonun kendi orijinal renkleri korunur!)
        c1 = hex_to_rgb01(color1_hex, (0.95, 0.93, 0.89))
        c2 = hex_to_rgb01(color2_hex, (0.91, 0.42, 0.09))
        if color_mode == "image":
            color_f32 = logo_rgb_canvas.astype(np.float32) / 255.0
            lum = color_f32[:, :, 0:1] * 0.2126 + color_f32[:, :, 1:2] * 0.7152 + color_f32[:, :, 2:3] * 0.0722
            boost = np.where(lum < 0.24, 0.24 / np.maximum(lum, 0.05), 1.0)
            color_f32 = np.ascontiguousarray(np.clip(color_f32 * np.minimum(boost, 2.4), 0.08, 1.0), dtype=np.float32)
        else:
            color_f32 = _build_color_canvas(w, h, color_mode, c1, c2, source_image=source_image)
        color_rgb_u8 = np.ascontiguousarray(np.clip(color_f32 * 255.0, 0.0, 255.0).astype(np.uint8))

        aspect = float(w) / float(h)
        half_w, half_h = (1.0, 1.0 / aspect) if aspect >= 1.0 else (aspect, 1.0)

        vertex_data = cls._sample_text_particles(
            mask_u8=mask_u8,
            dist_in=dist_in,
            color_f32=color_f32,
            half_w=half_w,
            half_h=half_h,
            target_count=int(np.clip(particle_count, 20_000, 120_000)),
            seed=seed + 77,
        )

        active_rows = np.flatnonzero(mask_u8.max(axis=1) > 32)
        if active_rows.size > 0:
            y_bot_uv = float(1.0 - float(active_rows[-1]) / max(float(h - 1), 1.0))
            y_top_uv = float(1.0 - float(active_rows[0]) / max(float(h - 1), 1.0))
        else:
            y_bot_uv, y_top_uv = 0.20, 0.80

        return TextSceneData(
            text=Path(logo_path).stem,
            mask_u8=mask_u8,
            sdf_u8=sdf_u8,
            sdf_rg_f16=sdf_rg_f16,
            color_rgb_u8=color_rgb_u8,
            aspect_ratio=aspect,
            world_half_size=(half_w, half_h),
            vertex_data=vertex_data,
            coverage_ratio=coverage_ratio,
            y_bounds_uv=(y_bot_uv, y_top_uv),
        )

    @staticmethod
    def _sample_text_particles(
        mask_u8: np.ndarray,
        dist_in: np.ndarray,
        color_f32: np.ndarray,
        half_w: float,
        half_h: float,
        target_count: int,
        seed: int = 0,
    ) -> np.ndarray:
        """Metin maskesinden kenar ağırlıklı + iç hacim derinlikli sabit sayıda (N, 10) parçacık üretir."""
        h, w = mask_u8.shape
        rng = np.random.default_rng(5151 + seed * 131)

        mask_f = mask_u8.astype(np.float32) / 255.0
        max_in = max(float(dist_in.max()), 1.0)
        depth_in = np.clip(dist_in / max_in, 0.0, 1.0)

        # Harf kenarlarına hafif yüksek yoğunluk ver ki harfler çok keskin okunsun
        edge_boost = np.where((mask_f > 0.15) & (dist_in <= 3.5), 1.65, 1.0).astype(np.float32)
        weights = (mask_f * edge_boost).ravel()
        active_idx = np.flatnonzero(weights > 0.12)
        if active_idx.size == 0:
            active_idx = np.array([(h // 2) * w + (w // 2)], dtype=np.int64)

        w_act = weights[active_idx].astype(np.float64)
        w_sum = float(w_act.sum())
        probs = w_act / w_sum if w_sum > 0 else None

        replace = active_idx.size < target_count
        chosen = rng.choice(active_idx.size, size=target_count, replace=replace, p=probs)
        flat_i = active_idx[chosen]

        py = (flat_i // w).astype(np.float32) + rng.uniform(-0.42, 0.42, size=target_count).astype(np.float32)
        px = (flat_i % w).astype(np.float32) + rng.uniform(-0.42, 0.42, size=target_count).astype(np.float32)
        px = np.clip(px, 0.0, float(w - 1))
        py = np.clip(py, 0.0, float(h - 1))

        ix = np.clip(np.round(px).astype(np.int32), 0, w - 1)
        iy = np.clip(np.round(py).astype(np.int32), 0, h - 1)

        wx = ((px / max(w - 1.0, 1.0)) * 2.0 - 1.0) * half_w
        wy = (1.0 - (py / max(h - 1.0, 1.0)) * 2.0) * half_h
        # 2.5D kabartma derinliği: harfin gövde ortası öne çıkar, kenarlar hafif pahlanır
        wz = (depth_in[iy, ix] * 0.72 + mask_f[iy, ix] * 0.28 - 0.42).astype(np.float32)

        cols = color_f32[iy, ix].copy()
        # Harf merkezinde ince parlaklık vurgusu
        cols = np.clip(cols * (0.92 + 0.22 * depth_in[iy, ix][:, None]), 0.0, 1.0)

        rands = rng.random((target_count, 4), dtype=np.float32)
        # rands[:, 3] = soldan sağa dalga ilerleyişi (0..1)
        x_min, x_max = float(wx.min()), float(wx.max())
        rands[:, 3] = np.clip((wx - x_min) / max(x_max - x_min, 1e-4), 0.0, 1.0)

        vdata = np.empty((target_count, 10), dtype=np.float32)
        vdata[:, 0] = wx
        vdata[:, 1] = wy
        vdata[:, 2] = wz
        vdata[:, 3:6] = cols
        vdata[:, 6:10] = rands
        return _sort_points_boustrophedon(vdata)

    @staticmethod
    def sample_image_to_fixed_particles(
        image: ProcessedImage, target_count: int
    ) -> np.ndarray:
        """Yüklü fotoğrafın nokta bulutunu metinle 1-1 morph için sabit parçacık sayısına hizalar."""
        src = image.vertex_data
        n_src = src.shape[0]
        if n_src <= 0:
            return np.zeros((target_count, 10), dtype=np.float32)

        sorted_src = _sort_points_boustrophedon(src)
        if n_src == target_count:
            return np.ascontiguousarray(sorted_src, dtype=np.float32)
        idx = np.linspace(0, n_src - 1, target_count, dtype=np.int32)
        out = np.ascontiguousarray(sorted_src[idx], dtype=np.float32)
        # Normalize horizontal progress in slot 9 for uniform wave transitions
        x = out[:, 0]
        x_min, x_max = float(x.min()), float(x.max())
        out[:, 9] = np.clip((x - x_min) / max(x_max - x_min, 1e-4), 0.0, 1.0)
        return out

    @classmethod
    def build_scramble_bundle(
        cls,
        scenes: list[str],
        font_path: str,
        font_size: int = 128,
        tracking: float = 4.0,
        line_spacing: float = 1.25,
        align: str = "center",
        color_mode: str = "gradient_2",
        color1_hex: str = "#F2EDE4",
        color2_hex: str = "#E86A17",
        source_image: Optional[ProcessedImage] = None,
    ) -> ScrambleAtlasBundle:
        """Terminal / Karakter Çözülmesi (Scramble Decode) modu için tek şeritli UTF-8 glif atlası üretir."""
        unique_chars: list[str] = [" "]
        seen: set[str] = {" "}
        for scene in scenes:
            for ch in scene:
                if ch != "\n" and ch not in seen:
                    seen.add(ch)
                    unique_chars.append(ch)

        scramble_start = len(unique_chars)
        for ch in SCRAMBLE_POOL_CHARS:
            unique_chars.append(ch)
        scramble_count = len(SCRAMBLE_POOL_CHARS)

        # Atlas hücresi: tek harfte bile jilet gibi keskin 160x192 px per glif
        cell_w, cell_h = 160, 192
        glyph_count = len(unique_chars)
        atlas_w = cell_w * glyph_count
        atlas_img = Image.new("L", (atlas_w, cell_h), 0)
        atlas_draw = ImageDraw.Draw(atlas_img)
        atlas_font = _load_pil_font(font_path, 134)

        char_to_idx: dict[str, int] = {}
        for i, ch in enumerate(unique_chars):
            if i < scramble_start and ch not in char_to_idx:
                char_to_idx[ch] = i
            if ch == " ":
                continue
            bbox = atlas_font.getbbox(ch)
            if bbox:
                bw = max(1, bbox[2] - bbox[0])
                bh = max(1, bbox[3] - bbox[1])
                ox = i * cell_w + (cell_w - bw) * 0.5 - bbox[0]
                oy = (cell_h - bh) * 0.5 - bbox[1]
            else:
                ox = i * cell_w + cell_w * 0.2
                oy = cell_h * 0.15
            atlas_draw.text((ox, oy), ch, fill=255, font=atlas_font)

        atlas_u8 = np.ascontiguousarray(np.asarray(atlas_img, dtype=np.uint8))

        # Her sahnenin karakter dörtgenlerini [-1, 1] dünya uzayında oluştur
        w, h = cls.CANVAS_W, cls.CANVAS_H
        aspect = float(w) / float(h)
        half_w, half_h = (1.0, 1.0 / aspect) if aspect >= 1.0 else (aspect, 1.0)

        c1 = hex_to_rgb01(color1_hex, (0.95, 0.93, 0.89))
        c2 = hex_to_rgb01(color2_hex, (0.91, 0.42, 0.09))
        color_f32 = _build_color_canvas(w, h, color_mode, c1, c2, source_image=source_image)

        layouts: list[ScrambleSceneLayout] = []
        rng = np.random.default_rng(8808)

        for s_idx, scene_text in enumerate(scenes):
            lines = [ln for ln in scene_text.split("\n") if ln.strip()] or ["PIXELBLOOM"]
            max_cols = max(len(ln) for ln in lines)
            n_lines = len(lines)

            # Font boyutuna bağlı hücre ölçeği (tek harfte tam sahneyi doldurabilecek kadar büyük)
            size_norm = float(np.clip(font_size / 130.0, 0.35, 6.4))
            if n_lines == 1 and max_cols <= 2:
                size_norm = min(6.4, size_norm * 2.0)
            elif n_lines == 1 and max_cols <= 5:
                size_norm = min(6.4, size_norm * 1.35)
            base_ch_h = 0.30 * size_norm
            base_ch_w = base_ch_h * (cell_w / float(cell_h)) * 0.84
            trk_world = float(tracking) * 0.0028

            step_x = base_ch_w + trk_world
            step_y = base_ch_h * max(0.88, float(line_spacing))

            total_w = max_cols * step_x + base_ch_w * 0.45
            total_h = n_lines * step_y
            fit = min(1.0, (half_w * 1.78) / max(total_w, 1e-4), (half_h * 1.78) / max(total_h, 1e-4))
            ch_w = base_ch_w * fit
            ch_h = base_ch_h * fit
            step_x *= fit
            step_y *= fit

            quads: list[np.ndarray] = []
            # Tüm görünür karakterlerin toplam sayısı (sıralı çözülme ilerlemesi için)
            total_chars = max(1, sum(len(ln) for ln in lines))
            char_counter = 0

            top_y = (n_lines - 1) * step_y * 0.5
            last_cursor_xy = (0.0, 0.0)

            for row_i, ln in enumerate(lines):
                ln_len = len(ln)
                ln_w = ln_len * step_x
                if align == "left":
                    x0 = -half_w * 0.82
                elif align == "right":
                    x0 = half_w * 0.82 - ln_w
                else:
                    x0 = -ln_w * 0.5
                cy = top_y - row_i * step_y

                for col_i, ch in enumerate(ln):
                    cx = x0 + (col_i + 0.5) * step_x
                    last_cursor_xy = (cx + step_x * 0.85, cy)
                    order_lr = float(char_counter) / float(max(1, total_chars - 1)) if total_chars > 1 else 0.0
                    char_counter += 1
                    if ch == " ":
                        continue

                    g_idx = float(char_to_idx.get(ch, 0))
                    # Merkezden dışa mesafe [0..1]
                    order_center = float(
                        np.clip(math.hypot(cx / max(half_w, 1e-4), cy / max(half_h, 1e-4)), 0.0, 1.0)
                    )
                    seed_val = float(rng.random())

                    # Renk dokusundan bu harfin pozisyon rengini oku
                    u_c = int(np.clip(((cx / max(half_w, 1e-4)) * 0.5 + 0.5) * (w - 1), 0, w - 1))
                    v_c = int(np.clip((0.5 - (cy / max(half_h, 1e-4)) * 0.5) * (h - 1), 0, h - 1))
                    rgb = color_f32[v_c, u_c]

                    quads.append(
                        cls._make_glyph_quad(
                            cx, cy, ch_w * 0.54, ch_h * 0.54,
                            rgb, g_idx, order_lr, order_center, seed_val, is_cursor=0.0,
                        )
                    )

            # Yanıp sönen terminal imleç bloğu (satır sonunda)
            cur_x, cur_y = last_cursor_xy
            c_rgb = np.array(c2 if color_mode != "solid" else c1, dtype=np.float32)
            quads.append(
                cls._make_glyph_quad(
                    cur_x, cur_y, ch_w * 0.24, ch_h * 0.44,
                    c_rgb, 0.0, 1.0, 1.0, 0.5, is_cursor=1.0,
                )
            )

            arr = np.ascontiguousarray(np.vstack(quads), dtype=np.float32) if quads else np.zeros((0, 12), dtype=np.float32)
            layouts.append(ScrambleSceneLayout(text=scene_text, quad_vertices=arr, vertex_count=int(arr.shape[0])))

        return ScrambleAtlasBundle(
            atlas_u8=atlas_u8,
            glyph_count=glyph_count,
            scramble_start_idx=scramble_start,
            scramble_count=scramble_count,
            scenes=layouts,
        )

    @staticmethod
    def _make_glyph_quad(
        cx: float,
        cy: float,
        hw: float,
        hh: float,
        rgb: np.ndarray,
        glyph_idx: float,
        order_lr: float,
        order_center: float,
        seed_val: float,
        is_cursor: float,
    ) -> np.ndarray:
        """Tek bir karakter için 6 köşeli 2-üçgen dörtgeni (6, 12) float32 üretir."""
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        meta = (r, g, b, glyph_idx, order_lr, order_center, seed_val, is_cursor)
        return np.array(
            [
                [cx - hw, cy - hh, 0.0, 0.0, *meta],
                [cx + hw, cy - hh, 1.0, 0.0, *meta],
                [cx + hw, cy + hh, 1.0, 1.0, *meta],
                [cx - hw, cy - hh, 0.0, 0.0, *meta],
                [cx + hw, cy + hh, 1.0, 1.0, *meta],
                [cx - hw, cy + hh, 0.0, 1.0, *meta],
            ],
            dtype=np.float32,
        )
