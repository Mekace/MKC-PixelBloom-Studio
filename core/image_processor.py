"""Görsel yükleme, arka plan temizleme (AI rembg / Parlaklık Eşiği) ve nokta örnekleme motoru."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QThread, Signal

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_PROCESSING_DIM: int = 1280
MIN_POINT_COUNT: int = 20_000
MAX_POINT_COUNT: int = 120_000
DEFAULT_POINT_COUNT: int = 65_000


class BackgroundMode(str, Enum):
    """Arka plan temizleme yöntemleri."""

    SMART_SUBJECT = "smart"
    BRIGHTNESS = "brightness"
    AI_REMBG = "rembg"


@dataclass
class ProcessedImage:
    """GPU'ya yüklenmeye hazır işlenmiş görsel ve nokta bulutu verisi."""

    source_path: str
    original_size: tuple[int, int]  # (W, H)
    processed_size: tuple[int, int]  # (W, H)
    aspect_ratio: float  # W / H
    world_half_size: tuple[float, float]  # (half_w, half_h) normalized to max=1.0
    point_count: int
    vertex_data: np.ndarray  # (N, 10) float32: [x, y, z, r, g, b, rand0..3]
    rgba_image: np.ndarray  # (H, W, 4) uint8 (top-to-bottom, RGB + foreground mask)
    depth_map: np.ndarray  # (H, W) uint8 (top-to-bottom, smoothed depth 0..255)
    bg_mode: BackgroundMode
    brightness_threshold: float


class ImageProcessor:
    """Görselleri işleyen, önbellekleyen ve 2.5D nokta bulutuna dönüştüren sınıf."""

    def __init__(self) -> None:
        self._source_cache: dict[tuple[str, float], tuple[np.ndarray, Optional[np.ndarray], tuple[int, int]]] = {}
        self._rembg_cache: dict[tuple[str, float], np.ndarray] = {}
        self._rembg_session = None

    @staticmethod
    def is_supported_file(path: str | Path) -> bool:
        p = Path(path)
        return p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS

    def _cache_key(self, path: str) -> tuple[str, float]:
        resolved = str(Path(path).resolve())
        mtime = Path(resolved).stat().st_mtime
        return (resolved, mtime)

    def has_cached_rembg(self, path: str) -> bool:
        try:
            return self._cache_key(path) in self._rembg_cache
        except OSError:
            return False

    def load_source(self, path: str) -> tuple[np.ndarray, Optional[np.ndarray], tuple[int, int]]:
        """Görseli EXIF yönü düzeltilmiş şekilde yükler ve boyut sınırlar."""
        key = self._cache_key(path)
        if key in self._source_cache:
            return self._source_cache[key]

        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            orig_w, orig_h = img.size

            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            rgba = img.convert("RGBA") if has_alpha else img.convert("RGB")

            if max(orig_w, orig_h) > MAX_PROCESSING_DIM:
                scale = MAX_PROCESSING_DIM / float(max(orig_w, orig_h))
                new_w = max(1, int(round(orig_w * scale)))
                new_h = max(1, int(round(orig_h * scale)))
                rgba = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)

            arr = np.asarray(rgba)
            if arr.ndim == 3 and arr.shape[2] == 4:
                rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
                alpha_f = arr[:, :, 3].astype(np.float32) / 255.0
                orig_alpha = alpha_f if float(alpha_f.min()) < 0.99 else None
            else:
                rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
                orig_alpha = None

            # Üst/alt sabit ekran görüntüsü şeritlerini (beyaz/siyah bar) otomatik kırp
            rgb, orig_alpha = self._trim_screenshot_bars(rgb, orig_alpha)

        result = (rgb, orig_alpha, (orig_w, orig_h))
        # Bellek şişmesini önlemek için önbelleği son 12 görselle sınırla (10 fotoğraflı tünel desteği)
        if len(self._source_cache) >= 12:
            self._source_cache.pop(next(iter(self._source_cache)))
        self._source_cache[key] = result
        return result

    @staticmethod
    def _trim_screenshot_bars(
        rgb: np.ndarray, orig_alpha: Optional[np.ndarray]
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Ekran görüntülerinin üst/altındaki düz beyaz/siyah şeritleri otomatik temizler."""
        h, w = rgb.shape[:2]
        if h < 120 or w < 80:
            return rgb, orig_alpha
        max_trim = int(h * 0.10)
        row_std = rgb.astype(np.float32).std(axis=(1, 2))
        row_mean = rgb.astype(np.float32).mean(axis=(1, 2))
        top = 0
        while top < max_trim and row_std[top] < 6.5 and (row_mean[top] > 210.0 or row_mean[top] < 14.0):
            top += 1
        bot = h
        while (h - bot) < max_trim and row_std[bot - 1] < 6.5 and (row_mean[bot - 1] > 210.0 or row_mean[bot - 1] < 14.0):
            bot -= 1
        # Sadece anlamlı bir ince şerit (veya çift şerit) varsa kırp
        if top > 3 or bot < h - 3:
            if bot - top >= int(h * 0.65):
                rgb = np.ascontiguousarray(rgb[top:bot, :, :])
                if orig_alpha is not None:
                    orig_alpha = np.ascontiguousarray(orig_alpha[top:bot, :])
        return rgb, orig_alpha

    def _compute_smart_subject_mask(
        self,
        rgb: np.ndarray,
        orig_alpha: Optional[np.ndarray],
    ) -> np.ndarray:
        """Hızlı (~60 ms) akıllı kenar-renk + doygunluk + GrabCut özne/çiçek ayırma maskesi."""
        if orig_alpha is not None and float(np.mean(orig_alpha < 0.15)) > 0.08:
            # Görsel zaten şeffaf PNG/WebP ise mevcut alfa maskesini koru
            return np.ascontiguousarray(orig_alpha, dtype=np.float32)

        h, w = rgb.shape[:2]
        rgb_f = rgb.astype(np.float32) / 255.0
        lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

        # Kenarlardan arka plan rengi/parlaklığı örnekle
        bw = max(4, int(min(h, w) * 0.035))
        border_pixels = np.concatenate(
            [
                rgb_f[:bw, :, :].reshape(-1, 3),
                rgb_f[-bw:, :, :].reshape(-1, 3),
                rgb_f[:, :bw, :].reshape(-1, 3),
                rgb_f[:, -bw:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        border_lum = 0.299 * border_pixels[:, 0] + 0.587 * border_pixels[:, 1] + 0.114 * border_pixels[:, 2]
        dark_border_frac = float(np.mean(border_lum < 0.12))

        # Durum 1: Siyah / çok koyu stüdyo arka planlı görsel (ör. daylily3.jpeg)
        if dark_border_frac > 0.45:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            sat = hsv[:, :, 1] / 255.0
            val = hsv[:, :, 2] / 255.0
            # Parlak öznenin 90. yüzdelik parlaklığına göre uyarlanabilir eşik (sönük fon kağıtlarını/yazıları siler)
            active_v = val[val > 0.14]
            v_hi = float(np.percentile(active_v, 88)) if active_v.size > 100 else 0.75
            # Koyu, düşük kontrastlı fon yamalarını (scrapbook kağıdı vb.) eler, parlak taç yaprak ve sapları korur
            v_cut = max(0.24, min(0.46, v_hi * 0.48))
            fg_raw = np.clip((val - v_cut * 0.78) / max(v_hi * 0.45, 0.18), 0.0, 1.0)
            # Doygun ama karanlık fon yamalarına karşı ek parlaklık koruması
            fg_raw *= np.clip((val - 0.22) / 0.16, 0.0, 1.0)
            bin_m = (fg_raw > 0.32).astype(np.uint8)
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, k_open)
            bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k_close)
            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
            min_area = int(h * w * 0.008)
            keep = np.zeros_like(bin_m)
            for idx in range(1, num_l):
                if stats[idx, cv2.CC_STAT_AREA] >= min_area:
                    comp_mask = labels == idx
                    comp_v = val[comp_mask]
                    # Gerçek çiçek/yaprak yüksek iç parlaklık vurgusuna sahiptir; düz soluk fon kutusu değildir
                    if float(np.percentile(comp_v, 90)) > max(0.50, v_hi * 0.65):
                        keep[comp_mask] = 1
            if int(keep.sum()) < int(h * w * 0.03):
                keep = bin_m
            mask = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), sigmaX=1.8) * np.clip(fg_raw * 1.65, 0.0, 1.0)
            mask = np.clip(mask * 1.25, 0.0, 1.0)
            return np.ascontiguousarray(mask, dtype=np.float32)

        # Durum 2: Aydınlık, duvarlı veya karmaşık doğal arka plan (ör. daylily2.jpeg, portreler) -> Hızlı GrabCut!
        scale = min(1.0, 260.0 / float(max(h, w)))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        small_bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)

        gc_mask = np.full((sh, sw), cv2.GC_PR_FGD, dtype=np.uint8)
        m_y = max(4, int(sh * 0.06))
        m_x = max(4, int(sw * 0.06))
        gc_mask[:m_y, :] = cv2.GC_PR_BGD
        gc_mask[-m_y:, :] = cv2.GC_PR_BGD
        gc_mask[:, :m_x] = cv2.GC_PR_BGD
        gc_mask[:, -m_x:] = cv2.GC_PR_BGD
        gc_mask[: max(2, m_y // 2), : max(2, m_x // 2)] = cv2.GC_BGD
        gc_mask[: max(2, m_y // 2), -max(2, m_x // 2) :] = cv2.GC_BGD

        # Düşük doygunluklu duvar/gökyüzü ve koyu arka plan gölgelerini arka plan adayı yap
        small_hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
        small_f = small.astype(np.float32) / 255.0
        border_med = np.median(border_pixels, axis=0)
        dist_bg = np.linalg.norm(small_f - border_med[None, None, :], axis=2)
        low_sat = small_hsv[:, :, 1] < 72.0
        dark_bg = small_hsv[:, :, 2] < 48.0
        gc_mask[(dist_bg < 0.22) & low_sat] = cv2.GC_BGD
        gc_mask[low_sat & (small_hsv[:, :, 2] < 155.0)] = cv2.GC_PR_BGD
        gc_mask[dark_bg] = cv2.GC_PR_BGD

        # Canlı/doygun çiçek/özne piksellerini ön plan adayı yap
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        r_center = np.hypot((xx / sw - 0.5) * 1.65, (yy / sh - 0.5) * 1.65)
        vivid_center = (small_hsv[:, :, 1] > 95.0) & (small_hsv[:, :, 2] > 95.0) & (r_center < 0.78)
        gc_mask[vivid_center] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        except cv2.error:
            fg_small = (dist_bg > 0.18).astype(np.float32)

        # Eğer GrabCut neredeyse tüm görseli sildiyse güvenli yedek (doygunluk + merkez ağırlığı)
        if float(fg_small.mean()) < 0.06:
            fg_small = np.clip((1.0 - r_center * 0.85) * 1.25, 0.0, 1.0).astype(np.float32)

        # Küçük gürültü adacıklarını temizle, yumuşak kenarla orijinal boyuta büyüt
        fg_u8 = (fg_small > 0.5).astype(np.uint8)
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        mask = cv2.resize(fg_u8.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.5, min(h, w) * 0.004))
        mask = np.clip((mask - 0.08) / 0.86, 0.0, 1.0)
        return np.ascontiguousarray(mask, dtype=np.float32)

    @staticmethod
    def extract_single_flower_crops(
        image: ProcessedImage, max_crops: int = 4
    ) -> list[tuple[float, float, float, float, float, float]]:
        """Çoklu çiçek fotoğrafından TEKİL çiçek başlarını ayrıştırır (bukette 3 çiçek -> 20 çiçek hatasını önler).

        Dönen her öğe: (u0, v_bot, u1, v_top, crop_aspect, radial_soft) OpenGL UV cinsinden.
        """
        rgba = image.rgba_image
        h, w = rgba.shape[:2]
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue = hsv[:, :, 0]  # OpenCV [0..179]
        sat = hsv[:, :, 1] / 255.0
        val = hsv[:, :, 2] / 255.0

        # Yeşil sap/yaprak bandını (H: 34..88) ayırıp renkli taç yaprak başlarına odaklan
        is_green = (hue >= 34.0) & (hue <= 88.0) & (sat > 0.18)
        petal_prob = (alpha > 0.22) & (val > 0.24) & (~is_green)
        # Eğer görsel tamamen yeşil veya tek renkiyse normal ön plan maskesine dön
        if float(np.mean(petal_prob)) < 0.04:
            petal_prob = (alpha > 0.22) & (val > 0.20)

        petal_u8 = petal_prob.astype(np.uint8)
        k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(min(h, w) * 0.014)) | 1,) * 2)
        petal_u8 = cv2.morphologyEx(petal_u8, cv2.MORPH_OPEN, k_small)
        petal_u8 = cv2.morphologyEx(petal_u8, cv2.MORPH_CLOSE, k_small)

        num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(petal_u8, connectivity=8)
        min_comp_area = int(h * w * 0.025)
        comps: list[tuple[float, int, int, int, int, float]] = []
        for idx in range(1, num_l):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_comp_area:
                continue
            x0 = int(stats[idx, cv2.CC_STAT_LEFT])
            y0 = int(stats[idx, cv2.CC_STAT_TOP])
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            # Çiçek başı makul en-boy oranında olmalı (ince uzun sap/çerçeve değil)
            ar = cw / max(ch, 1.0)
            if 0.42 <= ar <= 2.35:
                # Parlaklık + alan skoru
                comp_v = float(np.mean(val[labels == idx]))
                score = float(area) * (0.4 + comp_v)
                comps.append((score, x0, y0, x0 + cw, y0 + ch, 0.22))

        crops: list[tuple[float, float, float, float, float, float]] = []

        # Durum A: 2-4 ayrı kopuk çiçek başı bulundu (ör. daylily3.jpeg -> tam 3 ayrı zambak!)
        if len(comps) >= 2:
            comps.sort(key=lambda c: c[0], reverse=True)
            for _sc, x0, y0, x1, y1, soft in comps[:max_crops]:
                # Kenarlara %6 güvenli nefes payı
                pad_x = int((x1 - x0) * 0.06)
                pad_y = int((y1 - y0) * 0.06)
                ax0, ay0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                ax1, ay1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
                # Çok büyük birleşik bölge değilse tek çiçek olarak ekle
                if (ax1 - ax0) * (ay1 - ay0) < h * w * 0.58:
                    u0, u1 = ax0 / float(w), ax1 / float(w)
                    v_top, v_bot = 1.0 - (ay0 / float(h)), 1.0 - (ay1 / float(h))
                    ca = max(0.55, min(1.85, (ax1 - ax0) / max(ay1 - ay0, 1.0)))
                    crops.append((u0, v_bot, u1, v_top, ca, 0.35))

        if crops:
            return crops

        # Durum B: Üst üste binmiş çoklu çiçekler (ör. daylily1.jpeg / daylily2.jpeg) veya tek büyük çiçek!
        # Eğer ön plan görselin %52'sinden fazlasını kaplıyorsa, mesafe dönüşümüyle EN TEMİZ TEK ANA ÇİÇEĞİ kes!
        fg_frac = float(np.mean(petal_u8 > 0))
        if fg_frac > 0.46 or (len(comps) == 1 and (comps[0][3] - comps[0][1]) * (comps[0][4] - comps[0][2]) > h * w * 0.52):
            # Merkez ağırlıklı parlaklık+doygunluk haritasıyla ana tekil çiçek merkezini bul
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            center_w = np.exp(-(((xx / w - 0.50) ** 2) / 0.14 + ((yy / h - 0.46) ** 2) / 0.16))
            bloom_map = cv2.GaussianBlur(
                (petal_u8.astype(np.float32) * (0.45 + 0.55 * val) * (0.35 + 0.65 * sat) * center_w),
                (0, 0),
                sigmaX=max(12.0, min(w, h) * 0.08),
            )
            cy_i, cx_i = np.unravel_index(int(np.argmax(bloom_map)), bloom_map.shape)
            # Tekil bir çiçek başının doğal çapı (~kısa kenarın %62'si)
            side = min(w, h) * 0.64
            x0 = max(0.0, cx_i - side * 0.5)
            x1 = min(float(w), cx_i + side * 0.5)
            y0 = max(0.0, cy_i - side * 0.5)
            y1 = min(float(h), cy_i + side * 0.5)
            u0, u1 = x0 / float(w), x1 / float(w)
            v_top, v_bot = 1.0 - (y0 / float(h)), 1.0 - (y1 / float(h))
            ca = max(0.65, min(1.55, (x1 - x0) / max(y1 - y0, 1.0)))
            # Yüksek radial_soft (1.0) ile çevredeki komşu çiçekler yumuşakça silinir -> sadece 1 tekil çiçek kalır!
            return [(u0, v_bot, u1, v_top, ca, 1.0)]

        # Durum C: Fotoğraf zaten tek ve izole bir çiçek!
        if len(comps) == 1:
            _sc, x0, y0, x1, y1, _ = comps[0]
        else:
            ys, xs = np.nonzero(alpha > 0.18)
            if xs.size < 25:
                return [(0.0, 0.0, 1.0, 1.0, 1.0, 0.85)]
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1

        u0, u1 = x0 / float(w), x1 / float(w)
        v_top, v_bot = 1.0 - (y0 / float(h)), 1.0 - (y1 / float(h))
        ca = max(0.50, min(2.0, (x1 - x0) / max(y1 - y0, 1.0)))
        touches = x0 <= 2 or x1 >= w - 2 or y0 <= 2 or y1 >= h - 2
        return [(u0, v_bot, u1, v_top, ca, 0.45 if touches else 0.08)]

    def _compute_brightness_mask(
        self,
        rgb: np.ndarray,
        threshold: float,
        orig_alpha: Optional[np.ndarray],
    ) -> np.ndarray:
        """Parlaklık eşiğine göre yumuşak geçişli ön plan maskesi üretir."""
        rgb_f = rgb.astype(np.float32) / 255.0
        lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

        if threshold <= 0.002:
            mask = np.ones_like(lum, dtype=np.float32)
        else:
            feather = 0.065
            low = max(0.0, threshold - feather * 0.45)
            high = min(1.0, threshold + feather * 0.55)
            mask = np.clip((lum - low) / max(high - low, 1e-4), 0.0, 1.0)
            # Yumuşak smoothstep kenar geçişi
            mask = mask * mask * (3.0 - 2.0 * mask)

        if orig_alpha is not None:
            mask = mask * orig_alpha
        return np.ascontiguousarray(mask, dtype=np.float32)

    def _compute_rembg_mask(
        self,
        path: str,
        rgb: np.ndarray,
        orig_alpha: Optional[np.ndarray],
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
        """rembg (ONNX) ile otomatik arka plan silme maskesi üretir ve önbellekler."""
        key = self._cache_key(path)
        if key in self._rembg_cache:
            mask = self._rembg_cache[key]
        else:
            if status_callback:
                status_callback("AI modeli hazırlanıyor (rembg)...")
            from rembg import new_session, remove

            if self._rembg_session is None:
                self._rembg_session = new_session("u2net")

            if status_callback:
                status_callback("AI ile arka plan temizleniyor...")

            pil_img = Image.fromarray(rgb, mode="RGB")
            mask_img = remove(pil_img, session=self._rembg_session, only_mask=True)
            mask_arr = np.asarray(mask_img.convert("L"), dtype=np.float32) / 255.0

            # Gürültülü zayıf kalıntıları temizle, kenarları koru
            mask = np.clip((mask_arr - 0.06) / 0.90, 0.0, 1.0)
            mask = cv2.GaussianBlur(mask, (3, 3), 0.6)
            mask = np.ascontiguousarray(mask, dtype=np.float32)

            if len(self._rembg_cache) >= 8:
                self._rembg_cache.pop(next(iter(self._rembg_cache)))
            self._rembg_cache[key] = mask

        if orig_alpha is not None:
            return np.ascontiguousarray(mask * orig_alpha, dtype=np.float32)
        return mask

    @staticmethod
    def _compute_depth_map(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Parlaklık tabanlı, 2.5D kabartma için yumuşatılmış derinlik haritası [0..1]."""
        rgb_f = rgb.astype(np.float32) / 255.0
        lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

        h, w = lum.shape
        sigma = max(1.5, max(h, w) * 0.011)
        smooth_lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma, sigmaY=sigma)
        depth = 0.68 * smooth_lum + 0.32 * lum

        active = mask > 0.10
        if np.any(active):
            lo = float(np.percentile(depth[active], 4))
            hi = float(np.percentile(depth[active], 98))
            span = max(hi - lo, 0.08)
            depth = np.clip((depth - lo) / span, 0.0, 1.0)
        else:
            depth = np.clip(depth, 0.0, 1.0)

        return np.ascontiguousarray(depth * np.clip(mask * 1.25, 0.0, 1.0), dtype=np.float32)

    @staticmethod
    def _sample_points(
        rgb: np.ndarray,
        mask: np.ndarray,
        depth: np.ndarray,
        target_count: int,
        seed: int = 42,
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Ön plan maskesinden katmanlı (stratified) alt-piksel nokta bulutu örnekler."""
        h, w = mask.shape
        max_dim = float(max(w, h))
        half_w = w / max_dim
        half_h = h / max_dim

        target_count = int(np.clip(target_count, MIN_POINT_COUNT, MAX_POINT_COUNT))
        rng = np.random.default_rng(seed)

        active_mask = mask > 0.08
        active_indices = np.flatnonzero(active_mask)

        if active_indices.size == 0:
            # Kullanıcı eşiği çok yükselttiyse en parlak %2 pikseli yedek olarak kullan
            rgb_f = rgb.astype(np.float32) / 255.0
            lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
            cutoff = float(np.percentile(lum, 98.0))
            active_mask = lum >= cutoff
            active_indices = np.flatnonzero(active_mask)
            if active_indices.size == 0:
                return np.zeros((0, 10), dtype=np.float32), (half_w, half_h)

        # Katmanlı ızgara adımı: ön plan alanı üzerinden dengeli dağılım
        fg_pixels = float(active_indices.size)
        step = max(0.35, float(np.sqrt(fg_pixels / float(target_count))))

        xs = np.arange(0.5 * step, w, step, dtype=np.float32)
        ys = np.arange(0.5 * step, h, step, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        gx = gx.ravel()
        gy = gy.ravel()

        # Alt-piksel organik titreşim (ızgara çizgisi artefaktlarını yok eder)
        jitter_amp = 0.46 * step
        px = np.clip(gx + rng.uniform(-jitter_amp, jitter_amp, size=gx.size).astype(np.float32), 0.0, w - 1.001)
        py = np.clip(gy + rng.uniform(-jitter_amp, jitter_amp, size=gy.size).astype(np.float32), 0.0, h - 1.001)

        ix = px.astype(np.int32)
        iy = py.astype(np.int32)
        valid = active_mask[iy, ix]
        px = px[valid]
        py = py[valid]

        # Hedef sayıya tam uyum (fazlaysa deterministik kırp, eksikse ağırlıklı tamamla)
        current = px.size
        if current > target_count:
            keep = rng.choice(current, size=target_count, replace=False)
            px = px[keep]
            py = py[keep]
        elif current < target_count:
            missing = target_count - current
            ay = (active_indices // w).astype(np.float32)
            ax = (active_indices % w).astype(np.float32)
            weights = mask.ravel()[active_indices].astype(np.float64)
            w_sum = weights.sum()
            probs = weights / w_sum if w_sum > 0 else None
            pick = rng.choice(active_indices.size, size=missing, replace=True, p=probs)
            ex = np.clip(ax[pick] + rng.uniform(-0.48, 0.48, size=missing).astype(np.float32), 0.0, w - 1.001)
            ey = np.clip(ay[pick] + rng.uniform(-0.48, 0.48, size=missing).astype(np.float32), 0.0, h - 1.001)
            px = np.concatenate([px, ex])
            py = np.concatenate([py, ey])

        # Çift-doğrusal (bilinear) renk ve derinlik örneklemesi (keskin ve pürüzsüz detay)
        x0 = np.floor(px).astype(np.int32)
        y0 = np.floor(py).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        fx = (px - x0)[:, None]
        fy = (py - y0)[:, None]

        c00 = rgb[y0, x0].astype(np.float32)
        c10 = rgb[y0, x1].astype(np.float32)
        c01 = rgb[y1, x0].astype(np.float32)
        c11 = rgb[y1, x1].astype(np.float32)
        colors = (
            c00 * (1.0 - fx) * (1.0 - fy)
            + c10 * fx * (1.0 - fy)
            + c01 * (1.0 - fx) * fy
            + c11 * fx * fy
        ) / 255.0

        # Maske kenarlarında yumuşak renk karartması
        m_val = mask[y0, x0]
        colors *= np.clip(m_val[:, None] * 1.15, 0.15, 1.0)

        fx1 = fx[:, 0]
        fy1 = fy[:, 0]
        z_val = (
            depth[y0, x0] * (1.0 - fx1) * (1.0 - fy1)
            + depth[y0, x1] * fx1 * (1.0 - fy1)
            + depth[y1, x0] * (1.0 - fx1) * fy1
            + depth[y1, x1] * fx1 * fy1
        )

        # OpenGL dünya koordinatları: merkez (0, 0), Y yukarı, en-boy oranı korunmuş
        wx = ((px / max(w - 1.0, 1.0)) * 2.0 - 1.0) * half_w
        wy = (1.0 - (py / max(h - 1.0, 1.0)) * 2.0) * half_h
        wz = z_val - 0.5

        n = px.size
        randoms = rng.random((n, 4), dtype=np.float32)

        vertex_data = np.empty((n, 10), dtype=np.float32)
        vertex_data[:, 0] = wx
        vertex_data[:, 1] = wy
        vertex_data[:, 2] = wz
        vertex_data[:, 3:6] = np.clip(colors, 0.0, 1.0)
        vertex_data[:, 6:10] = randoms

        return np.ascontiguousarray(vertex_data, dtype=np.float32), (half_w, half_h)

    def process(
        self,
        path: str,
        bg_mode: BackgroundMode = BackgroundMode.SMART_SUBJECT,
        brightness_threshold: float = 0.12,
        point_count: int = DEFAULT_POINT_COUNT,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> ProcessedImage:
        """Görseli tam işleme hattından geçirir ve GPU verisi döndürür."""
        if status_callback:
            status_callback("Görsel yükleniyor...")

        rgb, orig_alpha, orig_size = self.load_source(path)
        h, w = rgb.shape[:2]

        if bg_mode == BackgroundMode.AI_REMBG:
            mask = self._compute_rembg_mask(path, rgb, orig_alpha, status_callback=status_callback)
        elif bg_mode == BackgroundMode.SMART_SUBJECT:
            if status_callback:
                status_callback("Akıllı özne & çiçek ayrıştırması yapılıyor...")
            mask = self._compute_smart_subject_mask(rgb, orig_alpha)
        else:
            mask = self._compute_brightness_mask(rgb, brightness_threshold, orig_alpha)

        if status_callback:
            status_callback("Derinlik haritası ve parçacıklar oluşturuluyor...")

        depth = self._compute_depth_map(rgb, mask)
        vertex_data, world_half = self._sample_points(rgb, mask, depth, target_count=point_count)

        alpha_u8 = np.clip(mask * 255.0, 0.0, 255.0).astype(np.uint8)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = alpha_u8

        depth_u8 = np.clip(depth * 255.0, 0.0, 255.0).astype(np.uint8)

        return ProcessedImage(
            source_path=str(Path(path).resolve()),
            original_size=orig_size,
            processed_size=(w, h),
            aspect_ratio=float(w) / float(max(h, 1)),
            world_half_size=world_half,
            point_count=int(vertex_data.shape[0]),
            vertex_data=vertex_data,
            rgba_image=np.ascontiguousarray(rgba),
            depth_map=np.ascontiguousarray(depth_u8),
            bg_mode=bg_mode,
            brightness_threshold=brightness_threshold,
        )


class ImageProcessWorker(QThread):
    """Arayüzü dondurmadan görsel işleme ve rembg çalıştıran QThread işçisi."""

    status_changed = Signal(str)
    completed = Signal(object, int)  # (ProcessedImage, request_id)
    failed = Signal(str, int)  # (error_message, request_id)

    def __init__(
        self,
        processor: ImageProcessor,
        path: str,
        bg_mode: BackgroundMode,
        brightness_threshold: float,
        point_count: int,
        request_id: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._processor = processor
        self._path = path
        self._bg_mode = bg_mode
        self._brightness_threshold = brightness_threshold
        self._point_count = point_count
        self._request_id = request_id

    def run(self) -> None:
        try:
            result = self._processor.process(
                path=self._path,
                bg_mode=self._bg_mode,
                brightness_threshold=self._brightness_threshold,
                point_count=self._point_count,
                status_callback=self.status_changed.emit,
            )
            self.completed.emit(result, self._request_id)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), self._request_id)


class MultiImageProcessWorker(QThread):
    """Çoklu geçiş (Morph: 2-5, Zoom Tunnel: 2-10 görsel) için birden fazla görseli arka planda işler."""

    status_changed = Signal(str)
    completed = Signal(object, int)  # (list[ProcessedImage], request_id)
    failed = Signal(str, int)

    def __init__(
        self,
        processor: ImageProcessor,
        paths: list[str],
        bg_mode: BackgroundMode,
        brightness_threshold: float,
        point_count: int,
        request_id: int,
        label: str = "Görsel",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._processor = processor
        self._paths = list(paths)
        self._bg_mode = bg_mode
        self._brightness_threshold = brightness_threshold
        self._point_count = point_count
        self._request_id = request_id
        self._label = label

    def run(self) -> None:
        try:
            results: list[ProcessedImage] = []
            total = len(self._paths)
            for idx, path in enumerate(self._paths, start=1):
                name = Path(path).name
                self.status_changed.emit(f"{self._label} işleniyor ({idx}/{total}): {name}...")
                img = self._processor.process(
                    path=path,
                    bg_mode=self._bg_mode,
                    brightness_threshold=self._brightness_threshold,
                    point_count=self._point_count,
                )
                results.append(img)
            self.completed.emit(results, self._request_id)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc), self._request_id)
