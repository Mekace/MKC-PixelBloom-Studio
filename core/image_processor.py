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

        result = (rgb, orig_alpha, (orig_w, orig_h))
        # Bellek şişmesini önlemek için önbelleği son 8 görselle sınırla
        if len(self._source_cache) >= 8:
            self._source_cache.pop(next(iter(self._source_cache)))
        self._source_cache[key] = result
        return result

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
        bg_mode: BackgroundMode = BackgroundMode.BRIGHTNESS,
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
    """Çoklu geçiş (2-5 görsel) için birden fazla görseli sabit parçacık sayısıyla arka planda işler."""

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
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._processor = processor
        self._paths = list(paths)
        self._bg_mode = bg_mode
        self._brightness_threshold = brightness_threshold
        self._point_count = point_count
        self._request_id = request_id

    def run(self) -> None:
        try:
            results: list[ProcessedImage] = []
            total = len(self._paths)
            for idx, path in enumerate(self._paths, start=1):
                name = Path(path).name
                self.status_changed.emit(f"Morph görseli işleniyor ({idx}/{total}): {name}...")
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
