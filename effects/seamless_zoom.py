"""Seamless Zoom Tunnel: CIELAB Renk Uyumlu Otomatik Sıralama, Akıllı Portal ve 3B Üstel Zoom Tüneli."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

MAX_TUNNEL_IMAGES: int = 10
MIN_TUNNEL_IMAGES: int = 2
LOG_ZOOM_DEPTH: float = 2.45  # exp(2.45) ≈ 11.6x üstel derinlik yakınlaşması
TUNNEL_FOV_DEG: float = 45.0
TUNNEL_BASE_DIST: float = 1.0 / math.tan(math.radians(TUNNEL_FOV_DEG * 0.5))  # ≈ 2.4142
PARTICLES_PER_STAGE: int = 14_000


def _perspective(fov_y_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fov_y_rad * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _rot_xy(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array(
        [[cy, 0.0, sy, 0.0], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, cp, -sp, 0.0], [0.0, sp, cp, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rz = np.array(
        [[cr, -sr, 0.0, 0.0], [sr, cr, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return (rz @ rx @ ry).astype(np.float32)


def _rgb_u8_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """OpenCV uint8 RGB dizisini gerçek ölçekli CIELAB (L*∈[0,100], a*,b*∈[-128,127]) float32'ye çevirir."""
    lab_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = np.empty_like(lab_u8)
    lab[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab_u8[..., 1] - 128.0
    lab[..., 2] = lab_u8[..., 2] - 128.0
    return lab


@dataclass
class ColorSignature:
    """Bir görselin CIELAB baskın renk paleti ve parlaklık özeti."""

    centers_lab: np.ndarray  # (K, 3) float32
    centers_rgb: np.ndarray  # (K, 3) float32 [0..1]
    weights: np.ndarray      # (K,) float32 sum=1
    mean_lab: np.ndarray     # (3,) float32
    mean_rgb: np.ndarray     # (3,) float32 [0..1]


def extract_dominant_lab_palette(rgb_u8: np.ndarray, k: int = 4) -> ColorSignature:
    """Görselin CIELAB uzayında baskın renk paletini k-means ile çıkarır."""
    small = cv2.resize(rgb_u8, (96, 96), interpolation=cv2.INTER_AREA)
    lab_img = _rgb_u8_to_cie_lab(small)
    pixels_lab = lab_img.reshape(-1, 3).astype(np.float32)
    pixels_rgb = (small.reshape(-1, 3).astype(np.float32)) / 255.0

    # Merkez bölgeye hafif ekstra ağırlık vererek görselin ana konusunu öne çıkar
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    dist2 = ((xx - 47.5) / 48.0) ** 2 + ((yy - 47.5) / 48.0) ** 2
    spatial_w = (0.45 + 0.55 * np.exp(-dist2 * 1.4)).reshape(-1)
    spatial_w /= max(float(spatial_w.sum()), 1e-6)

    mean_lab = (pixels_lab * spatial_w[:, None]).sum(axis=0).astype(np.float32)
    mean_rgb = (pixels_rgb * spatial_w[:, None]).sum(axis=0).astype(np.float32)

    k_eff = max(1, min(int(k), pixels_lab.shape[0]))
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 0.8)
    _compactness, labels, centers = cv2.kmeans(
        pixels_lab, k_eff, None, criteria, 2, cv2.KMEANS_PP_CENTERS
    )
    labels_flat = labels.ravel()
    counts = np.bincount(labels_flat, minlength=k_eff).astype(np.float32)
    weights = counts / max(float(counts.sum()), 1.0)

    centers_rgb = np.zeros((k_eff, 3), dtype=np.float32)
    for c_idx in range(k_eff):
        mask = labels_flat == c_idx
        if np.any(mask):
            centers_rgb[c_idx] = pixels_rgb[mask].mean(axis=0)
        else:
            centers_rgb[c_idx] = mean_rgb

    order = np.argsort(-weights)
    return ColorSignature(
        centers_lab=np.ascontiguousarray(centers[order], dtype=np.float32),
        centers_rgb=np.ascontiguousarray(centers_rgb[order], dtype=np.float32),
        weights=np.ascontiguousarray(weights[order], dtype=np.float32),
        mean_lab=mean_lab,
        mean_rgb=mean_rgb,
    )


def compute_lab_palette_distance(sig_a: ColorSignature, sig_b: ColorSignature) -> float:
    """İki görselin CIELAB paletleri arasındaki algısal renk geçiş mesafesini hesaplar."""
    diff = sig_a.centers_lab[:, None, :] - sig_b.centers_lab[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)  # (Ka, Kb)

    # Çift yönlü ağırlıklı en yakın palet mesafesi (ortak ton köprüsünü ödüllendirir)
    d_a_to_b = float(np.sum(sig_a.weights * dist_mat.min(axis=1)))
    d_b_to_a = float(np.sum(sig_b.weights * dist_mat.min(axis=0)))
    palette_d = 0.5 * (d_a_to_b + d_b_to_a)

    # Küresel ağırlıklı ortalama Lab mesafesi
    mean_d = float(np.linalg.norm(sig_a.mean_lab - sig_b.mean_lab))
    return 0.65 * palette_d + 0.35 * mean_d


def auto_sort_images_by_cielab(
    images: list[ProcessedImage], loop: bool = True
) -> list[int]:
    """2–10 görseli CIELAB renk uyumuna göre en yumuşak geçiş sırasına dizer (tam optimal Held-Karp DP)."""
    n = len(images)
    if n <= 2:
        return list(range(n))

    sigs = [extract_dominant_lab_palette(img.rgba_image[:, :, :3]) for img in images]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = compute_lab_palette_distance(sigs[i], sigs[j])
            dist[i, j] = d
            dist[j, i] = d

    # N <= 10 için Held-Karp DP: 2^10 * 10 = 10.240 durum (< 2 ms) — küresel minimum garanti
    if n <= 12:
        full_mask = (1 << n) - 1
        inf = 1e18

        if loop:
            # Kapalı döngü (start = 0 sabit; döngü simetrisini kırar)
            dp = np.full((1 << n, n), inf, dtype=np.float64)
            parent = np.full((1 << n, n), -1, dtype=np.int32)
            dp[1, 0] = 0.0

            for mask in range(1, 1 << n):
                if not (mask & 1):
                    continue
                for u in range(n):
                    cur_cost = dp[mask, u]
                    if cur_cost >= inf * 0.5:
                        continue
                    rem = (~mask) & full_mask
                    v_bits = rem
                    while v_bits:
                        lsb = v_bits & -v_bits
                        v = lsb.bit_length() - 1
                        v_bits ^= lsb
                        nmask = mask | lsb
                        ncost = cur_cost + dist[u, v]
                        if ncost < dp[nmask, v]:
                            dp[nmask, v] = ncost
                            parent[nmask, v] = u

            best_last = 1
            best_total = inf
            for u in range(1, n):
                total = dp[full_mask, u] + dist[u, 0]
                if total < best_total:
                    best_total = total
                    best_last = u

            order: list[int] = []
            mask = full_mask
            cur = best_last
            while cur != -1:
                order.append(int(cur))
                prev = int(parent[mask, cur])
                mask ^= 1 << cur
                cur = prev
            order.reverse()
            return order

        # Açık yol (tüm başlangıç düğümleri denenir)
        dp = np.full((1 << n, n), inf, dtype=np.float64)
        parent = np.full((1 << n, n), -1, dtype=np.int32)
        for s in range(n):
            dp[1 << s, s] = 0.0

        for mask in range(1, 1 << n):
            for u in range(n):
                cur_cost = dp[mask, u]
                if cur_cost >= inf * 0.5:
                    continue
                rem = (~mask) & full_mask
                v_bits = rem
                while v_bits:
                    lsb = v_bits & -v_bits
                    v = lsb.bit_length() - 1
                    v_bits ^= lsb
                    nmask = mask | lsb
                    ncost = cur_cost + dist[u, v]
                    if ncost < dp[nmask, v]:
                        dp[nmask, v] = ncost
                        parent[nmask, v] = u

        best_last = int(np.argmin(dp[full_mask]))
        order = []
        mask = full_mask
        cur = best_last
        while cur != -1:
            order.append(int(cur))
            prev = int(parent[mask, cur])
            mask ^= 1 << cur
            cur = prev
        order.reverse()
        return order

    # Güvenlik yedeği (N > 12 durumunda en yakın komşu)
    visited = [0]
    remaining = set(range(1, n))
    while remaining:
        last = visited[-1]
        nxt = min(remaining, key=lambda j: dist[last, j])
        visited.append(nxt)
        remaining.remove(nxt)
    return visited


def find_smart_portal(
    img_a: ProcessedImage,
    img_b: ProcessedImage,
    sig_b: Optional[ColorSignature] = None,
) -> tuple[float, float, tuple[float, float, float]]:
    """Fotoğraf A içinde Fotoğraf B'nin baskın renk ve parlaklığına en uyumlu (u, v) portal noktasını bulur.

    Döndürür: (portal_u, portal_v, bridge_rgb) — u∈[0,1] soldan sağa, v∈[0,1] alttan üste (OpenGL UV).
    """
    rgb_a = img_a.rgba_image[:, :, :3]
    if sig_b is None:
        sig_b = extract_dominant_lab_palette(img_b.rgba_image[:, :, :3])

    grid = 128
    small_a = cv2.resize(rgb_a, (grid, grid), interpolation=cv2.INTER_AREA)
    lab_a = _rgb_u8_to_cie_lab(small_a)

    # Portal bölgesini tek piksel gürültüsü yerine yumuşak bir renk yaması (~%14 çap) olarak değerlendir
    smooth_lab = cv2.GaussianBlur(lab_a, (21, 21), sigmaX=6.5, sigmaY=6.5)
    smooth_rgb = cv2.GaussianBlur(small_a.astype(np.float32) / 255.0, (21, 21), sigmaX=6.5, sigmaY=6.5)

    # Fotoğraf B'nin en güçlü 2 baskın rengine + genel ortalamasına karşı CIELAB mesafe haritası
    k_use = min(2, sig_b.centers_lab.shape[0])
    target_l = float(sig_b.mean_lab[0])
    best_cluster_dist = np.full((grid, grid), 1e9, dtype=np.float32)
    for k_i in range(k_use):
        c_lab = sig_b.centers_lab[k_i]
        d_k = np.linalg.norm(smooth_lab - c_lab[None, None, :], axis=2)
        # Birincil baskın kümeye hafif öncelik ver
        priority_bias = 0.0 if k_i == 0 else 4.5
        best_cluster_dist = np.minimum(best_cluster_dist, d_k + priority_bias)

    mean_dist = np.linalg.norm(smooth_lab - sig_b.mean_lab[None, None, :], axis=2)
    lum_diff = np.abs(smooth_lab[:, :, 0] - target_l)

    score = 0.50 * best_cluster_dist + 0.22 * mean_dist + 0.28 * lum_diff

    # Kenarlardan uzak durma cezası (kamera zoom-pan yaparken çerçevenin dışına taşmaması için)
    yy, xx = np.mgrid[0:grid, 0:grid].astype(np.float32)
    nx = xx / float(grid - 1)
    ny = yy / float(grid - 1)
    border_pen = (
        np.maximum(0.0, 0.18 - nx)
        + np.maximum(0.0, nx - 0.82)
        + np.maximum(0.0, 0.18 - ny)
        + np.maximum(0.0, ny - 0.82)
    )
    score += border_pen * 180.0

    # Fotoğraf B koyu değilse, A'daki tamamen siyah boşluklardan kaçın (öznenin/çiçeğin içine odaklan)
    if target_l > 18.0:
        dark_pen = np.maximum(0.0, 12.0 - smooth_lab[:, :, 0]) * 1.45
        score += dark_pen

    # Hafif merkez dengesi (eşit skorlu alanlarda kompozisyonun kalbine yakın alanı tercih et)
    center_dist = np.hypot(nx - 0.5, ny - 0.5)
    score += center_dist * 6.0

    # En düşük skorlu havza etrafında ağırlıklı merkez rafinasyonu
    min_val = float(score.min())
    min_idx = int(np.argmin(score))
    best_r, best_c = divmod(min_idx, grid)

    r0, r1 = max(0, best_r - 8), min(grid, best_r + 9)
    c0, c1 = max(0, best_c - 8), min(grid, best_c + 9)
    patch = score[r0:r1, c0:c1]
    w_patch = np.exp(-np.maximum(0.0, patch - min_val) / 4.5)
    w_sum = max(float(w_patch.sum()), 1e-6)
    rr, cc = np.mgrid[r0:r1, c0:c1].astype(np.float32)
    ref_r = float((rr * w_patch).sum() / w_sum)
    ref_c = float((cc * w_patch).sum() / w_sum)

    portal_u = float(np.clip(ref_c / float(grid - 1), 0.14, 0.86))
    portal_v = float(np.clip(1.0 - (ref_r / float(grid - 1)), 0.14, 0.86))

    # Renk köprüsü (Color Bridge): A'nın portal rengi ile B'nin baskın renginin aydınlık harmanı
    ri = int(np.clip(round(ref_r), 0, grid - 1))
    ci = int(np.clip(round(ref_c), 0, grid - 1))
    rgb_a_local = smooth_rgb[ri, ci]
    rgb_b_dom = 0.65 * sig_b.centers_rgb[0] + 0.35 * sig_b.mean_rgb
    bridge = _compute_bridge_rgb(rgb_a_local, rgb_b_dom)
    return (portal_u, portal_v, bridge)


def _compute_bridge_rgb(rgb_a: np.ndarray, rgb_b: np.ndarray) -> tuple[float, float, float]:
    """İki uç rengin geçiş parıltısına (Color Bridge) uygun canlı, sıcak/dengeli tonunu üretir."""
    mix = 0.5 * np.asarray(rgb_a, dtype=np.float32) + 0.5 * np.asarray(rgb_b, dtype=np.float32)
    # Çok karanlık sahnelerde bile hafif ipeksi bir parıltı köprüsü hissedilsin
    lum = float(0.2126 * mix[0] + 0.7152 * mix[1] + 0.0722 * mix[2])
    if lum < 0.22:
        mix = mix + (0.22 - lum) * np.array([0.85, 0.72, 0.62], dtype=np.float32)
    # Hafif canlılık artışı
    gray = float(mix.mean())
    mix = np.clip(gray + (mix - gray) * 1.25, 0.05, 1.0)
    return (float(mix[0]), float(mix[1]), float(mix[2]))


def _sample_local_rgb_at_uv(rgb_u8: np.ndarray, u_img: float, v_img: float) -> np.ndarray:
    """OpenGL UV (u∈[0,1], v∈[0,1] alttan üste) konumundaki yerel ortalama RGB [0..1] değerini okur."""
    h, w = rgb_u8.shape[:2]
    cx = int(np.clip(round(u_img * (w - 1)), 0, w - 1))
    cy = int(np.clip(round((1.0 - v_img) * (h - 1)), 0, h - 1))
    rad = max(4, min(w, h) // 24)
    patch = rgb_u8[max(0, cy - rad) : min(h, cy + rad + 1), max(0, cx - rad) : min(w, cx + rad + 1)]
    if patch.size == 0:
        return np.array([0.5, 0.5, 0.5], dtype=np.float32)
    return (patch.reshape(-1, 3).mean(axis=0) / 255.0).astype(np.float32)


def _cover_fit_uv(screen_u: float, screen_v: float, view_aspect: float, img_aspect: float) -> tuple[float, float]:
    va = max(view_aspect, 0.05)
    ia = max(img_aspect, 0.05)
    if ia > va:
        scale = va / ia
        return (0.5 + (screen_u - 0.5) * scale, screen_v)
    scale = ia / va
    return (screen_u, 0.5 + (screen_v - 0.5) * scale)


def _inv_cover_fit_uv(img_u: float, img_v: float, view_aspect: float, img_aspect: float) -> tuple[float, float]:
    va = max(view_aspect, 0.05)
    ia = max(img_aspect, 0.05)
    if ia > va:
        scale = va / ia
        su = 0.5 + (img_u - 0.5) / max(scale, 1e-4)
        sv = img_v
    else:
        scale = ia / va
        su = img_u
        sv = 0.5 + (img_v - 0.5) / max(scale, 1e-4)
    return (float(np.clip(su, 0.10, 0.90)), float(np.clip(sv, 0.10, 0.90)))


def _build_plane_grid_mesh(cols: int = 44, rows: int = 44) -> np.ndarray:
    """Derinlik haritası kabartması destekli 3B katman ızgarası (üçgenler, (N, 3) float32)."""
    us = np.linspace(0.0, 1.0, cols + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, rows + 1, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)

    u00 = uu[:-1, :-1].ravel()
    v00 = vv[:-1, :-1].ravel()
    u10 = uu[:-1, 1:].ravel()
    v10 = vv[:-1, 1:].ravel()
    u01 = uu[1:, :-1].ravel()
    v01 = vv[1:, :-1].ravel()
    u11 = uu[1:, 1:].ravel()
    v11 = vv[1:, 1:].ravel()

    n = u00.size
    out = np.zeros((n * 6, 3), dtype=np.float32)
    out[0::6, 0], out[0::6, 1] = u00, v00
    out[1::6, 0], out[1::6, 1] = u10, v10
    out[2::6, 0], out[2::6, 1] = u11, v11
    out[3::6, 0], out[3::6, 1] = u00, v00
    out[4::6, 0], out[4::6, 1] = u11, v11
    out[5::6, 0], out[5::6, 1] = u01, v01
    return np.ascontiguousarray(out, dtype=np.float32)


def _build_stage_particles(image: ProcessedImage, count: int = PARTICLES_PER_STAGE, seed: int = 0) -> np.ndarray:
    """Portal geçişinde merkezden kenarlara 3B dağılan fotoğraf renkli parçacık dizisi (N, 10)."""
    rng = np.random.default_rng(7700 + seed * 97)
    rgb = image.rgba_image[:, :, :3]
    depth = image.depth_map
    h, w = rgb.shape[:2]

    # Tam çerçeveden (portal açılımında her bölge parçacık üretebilsin) + parlak alan ağırlıklı örnekleme
    gu = rng.uniform(0.02, 0.98, size=count).astype(np.float32)
    gv = rng.uniform(0.02, 0.98, size=count).astype(np.float32)

    px = np.clip((gu * (w - 1)).astype(np.int32), 0, w - 1)
    py = np.clip(((1.0 - gv) * (h - 1)).astype(np.int32), 0, h - 1)
    cols = (rgb[py, px].astype(np.float32)) / 255.0
    dz = (depth[py, px].astype(np.float32)) / 255.0

    # Çok karanlık pikselleri bile hafifçe parlat ki yıldız tozu gibi kenarlardan aksın
    cols = np.clip(cols * 1.12 + 0.04, 0.0, 1.0)
    rands = rng.random((count, 4), dtype=np.float32)

    out = np.empty((count, 10), dtype=np.float32)
    out[:, 0] = gu
    out[:, 1] = gv
    out[:, 2] = dz
    out[:, 3:6] = cols
    out[:, 6:10] = rands
    return np.ascontiguousarray(out, dtype=np.float32)


@dataclass
class _TunnelStageGPU:
    image: ProcessedImage
    signature: ColorSignature
    rgb_tex: moderngl.Texture
    depth_tex: moderngl.Texture
    particle_vbo: moderngl.Buffer
    particle_vao: moderngl.VertexArray
    particle_count: int
    aspect: float


class SeamlessZoomTunnelEffect(BaseEffect):
    """2–10 fotoğraf arasında CIELAB akıllı portal, 3B üstel zoom tüneli, radial blur ve renk köprüsü geçişi."""

    effect_id = "seamless_zoom"
    display_name = "Seamless Zoom Tunnel"
    description = (
        "2–10 fotoğraf arasında CIELAB renk uyumu, akıllı odak portalı, üstel 3B zoom tüneli, "
        "radial motion blur ve ışık/renk köprüsü ile kesintisiz geçiş yapar."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._plane_vbo: Optional[moderngl.Buffer] = None
        self._plane_vao: Optional[moderngl.VertexArray] = None
        self._plane_vert_count: int = 0
        self._quad_vbo: Optional[moderngl.Buffer] = None
        self._quad_vao: Optional[moderngl.VertexArray] = None

        self._stages: list[_TunnelStageGPU] = []
        self._has_explicit_stages: bool = False

        # Her görsel i -> next(i) için hesaplanan otomatik portallar ve manuel geçersiz kılmalar
        self._auto_portals: list[tuple[float, float]] = []
        self._auto_bridges: list[tuple[float, float, float]] = []
        self._manual_portals: dict[int, tuple[float, float]] = {}
        self._manual_bridges: dict[int, tuple[float, float, float]] = {}

        # Canlı zaman çizelgesi ve etkileşimli önizleme durumu
        self._manual_progress: Optional[float] = None
        self._last_timeline_info: tuple[int, int, float, float] = (0, 0, 0.0, 0.0)
        self._interactive_preview: bool = True
        self._current_bridge_pulse: float = 0.0

        # Manuel portal tıklaması için son karedeki kamera projeksiyon önbelleği
        self._last_front_idx: int = 0
        self._last_dist_a: float = TUNNEL_BASE_DIST
        self._last_center_a: tuple[float, float] = (0.0, 0.0)
        self._last_view_aspect: float = 1.0
        self._last_zoom_u: float = 0.0
        self._last_tunnel_mvp: Optional[np.ndarray] = None

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="portal_mode",
                label="Portal Modu",
                param_type="choice",
                default="auto",
                choices=(
                    ("auto", "Otomatik (CIELAB Akıllı)"),
                    ("manual", "Manuel (Ekrana Tıkla)"),
                ),
                tooltip="Otomatik modda her fotoğrafın içinde bir sonraki fotoğrafa en uyumlu renk/parlaklık bölgesi bulunur; Manuel modda önizlemeye tıklayarak portal noktasını seçebilirsiniz.",
            ),
            ParamSpec(
                key="transition_duration",
                label="Geçiş Süresi",
                param_type="float",
                default=3.2,
                min_val=1.0,
                max_val=8.0,
                step=0.1,
                decimals=1,
                unit="sn",
                tooltip="Her fotoğraf geçişinin süresi (Toplam süre = görsel sayısı × geçiş süresi).",
            ),
            ParamSpec(
                key="zoom_easing",
                label="Zoom Hızı (Easing)",
                param_type="float",
                default=3.0,
                min_val=1.0,
                max_val=5.5,
                step=0.1,
                decimals=1,
                tooltip="Üstel zoom ivmesi: exp(k·t) eğrisinin hızlanma keskinliği.",
            ),
            ParamSpec(
                key="radial_blur",
                label="Radial Blur Şiddeti",
                param_type="float",
                default=0.55,
                min_val=0.0,
                max_val=1.5,
                step=0.05,
                decimals=2,
                tooltip="Geçiş hızlandıkça kenarlara doğru uygulanan radyal hareket bulanıklığı.",
            ),
            ParamSpec(
                key="bloom_bridge",
                label="Geçiş Parıltısı (Bloom Bridge)",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
                decimals=2,
                tooltip="İki fotoğraf arasındaki renk köprüsü parıltısı ve HDR Bloom geçiş şiddeti.",
            ),
            ParamSpec(
                key="particle_dispersion",
                label="Portal Parçacık Dağılımı",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=1.5,
                step=0.05,
                decimals=2,
                tooltip="Kamera portala yaklaştığında merkezden kenarlara saçılan 3B ışık parçacıkları.",
            ),
            ParamSpec(
                key="loop_tunnel",
                label="Sonsuz Döngü (Loop)",
                param_type="bool",
                default=True,
                tooltip="Son fotoğraftan ilk fotoğrafa aynı uyumlu akıllı portal geçişiyle dön.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        bridge = float(self.params["bloom_bridge"])
        pulse = self._current_bridge_pulse
        # Fotoğraf netken çok temiz ve doğal, tam geçiş anında ipeksi HDR Bloom köprüsü
        intensity = bridge * (0.22 + 0.92 * pulse)
        threshold = max(0.32, 0.62 - 0.20 * pulse)
        return (intensity, threshold)

    def get_intro_duration(self) -> float:
        return float(self.params["transition_duration"])

    @property
    def stage_count(self) -> int:
        return len(self._stages)

    @property
    def last_timeline_info(self) -> tuple[int, int, float, float]:
        """(idx_a, idx_b, segment_t, normalized_0_to_1)."""
        return self._last_timeline_info

    def set_interactive_preview(self, enabled: bool) -> None:
        """Offscreen export sırasında manuel portal hedef işaretçisini kapatır."""
        self._interactive_preview = bool(enabled)

    def set_manual_progress(self, progress: Optional[float]) -> None:
        if progress is None:
            self._manual_progress = None
        else:
            self._manual_progress = max(0.0, min(1.0, float(progress)))

    def is_manual_portal_mode(self) -> bool:
        return str(self.params.get("portal_mode", "auto")) == "manual"

    def export_manual_portals(self) -> dict[int, tuple[float, float]]:
        return dict(self._manual_portals)

    def reset_manual_portals(self) -> None:
        self._manual_portals.clear()
        self._manual_bridges.clear()

    def active_portal_summary(self) -> tuple[int, float, float, bool]:
        """(stage_idx, u_img, v_img, is_manual) döndürür."""
        idx = self._last_front_idx
        if not self._stages:
            return (0, 0.5, 0.5, False)
        idx = max(0, min(len(self._stages) - 1, idx))
        u, v = self._get_portal_for_stage(idx)
        is_man = self.is_manual_portal_mode() and (idx in self._manual_portals)
        return (idx, u, v, is_man)

    def total_cycle_duration(self) -> float:
        """Deterministik toplam süre: görsel sayısı × geçiş süresi."""
        trans = max(0.2, float(self.params["transition_duration"]))
        k = max(1, len(self._stages))
        return float(k) * trans

    def compute_timeline(self, time_sec: float) -> tuple[int, int, float, float]:
        """Zaman bilgisine göre (idx_a, idx_b, seg_t, norm_progress) hesaplar."""
        k = len(self._stages)
        if k <= 1:
            return (0, 0, 0.0, 0.0)

        trans = max(0.2, float(self.params["transition_duration"]))
        loop = bool(self.params["loop_tunnel"])
        total = self.total_cycle_duration()

        if self._manual_progress is not None:
            t_cur = self._manual_progress * total
        elif loop:
            t_cur = float(time_sec) % total
        else:
            t_cur = max(0.0, min(total, float(time_sec)))

        norm = t_cur / max(total, 1e-4)

        if not loop:
            # 0..k-2 geçişler, son aralık (k-1..k) son fotoğrafın sakin yerleşimi
            if t_cur >= float(k - 1) * trans:
                return (k - 1, k - 1, 0.0, norm)
            seg_idx = min(k - 2, int(t_cur // trans))
            seg_t = max(0.0, min(1.0, (t_cur - seg_idx * trans) / trans))
            return (seg_idx, seg_idx + 1, seg_t, norm)

        seg_idx = int(t_cur // trans) % k
        seg_t = max(0.0, min(1.0, (t_cur - math.floor(t_cur / trans) * trans) / trans))
        idx_a = seg_idx
        idx_b = (seg_idx + 1) % k
        return (idx_a, idx_b, seg_t, norm)

    def _exp_zoom_progress(self, seg_t: float) -> float:
        """Doğrusal olmayan gerçek üstel hızlanma eğrisi: (exp(k*t) - 1) / (exp(k) - 1)."""
        t = max(0.0, min(1.0, float(seg_t)))
        k = max(0.4, float(self.params["zoom_easing"]))
        return (math.exp(k * t) - 1.0) / max(math.exp(k) - 1.0, 1e-5)

    def _get_portal_for_stage(self, idx: int) -> tuple[float, float]:
        if self.is_manual_portal_mode() and idx in self._manual_portals:
            return self._manual_portals[idx]
        if 0 <= idx < len(self._auto_portals):
            return self._auto_portals[idx]
        return (0.5, 0.5)

    def _get_bridge_for_stage(self, idx: int) -> tuple[float, float, float]:
        if self.is_manual_portal_mode() and idx in self._manual_bridges:
            return self._manual_bridges[idx]
        if 0 <= idx < len(self._auto_bridges):
            return self._auto_bridges[idx]
        return (0.85, 0.65, 0.45)

    def _recompute_auto_portals(self) -> None:
        self._auto_portals.clear()
        self._auto_bridges.clear()
        n = len(self._stages)
        if n == 0:
            return
        if n == 1:
            self._auto_portals.append((0.5, 0.5))
            c = self._stages[0].signature.mean_rgb
            self._auto_bridges.append((float(c[0]), float(c[1]), float(c[2])))
            return

        for i in range(n):
            nxt = (i + 1) % n
            u, v, bridge = find_smart_portal(
                self._stages[i].image,
                self._stages[nxt].image,
                sig_b=self._stages[nxt].signature,
            )
            self._auto_portals.append((u, v))
            self._auto_bridges.append(bridge)

        # Manuel geçersiz kılmalar varsa renk köprülerini güncel sıraya göre yenile
        for idx, (mu, mv) in list(self._manual_portals.items()):
            if 0 <= idx < n:
                nxt = (idx + 1) % n
                rgb_a = _sample_local_rgb_at_uv(self._stages[idx].image.rgba_image[:, :, :3], mu, mv)
                sig_b = self._stages[nxt].signature
                rgb_b = 0.65 * sig_b.centers_rgb[0] + 0.35 * sig_b.mean_rgb
                self._manual_bridges[idx] = _compute_bridge_rgb(rgb_a, rgb_b)
            else:
                self._manual_portals.pop(idx, None)
                self._manual_bridges.pop(idx, None)

    def set_manual_portal_from_viewport_uv(
        self, canvas_u: float, canvas_v: float, view_aspect: Optional[float] = None
    ) -> Optional[tuple[int, float, float]]:
        """Önizleme ekranında tıklanan (canvas_u, canvas_v ∈ [0,1], alttan üste) noktasını aktif fotoğrafın portalı yapar."""
        if not self._stages:
            return None
        idx = max(0, min(len(self._stages) - 1, self._last_front_idx))
        stage = self._stages[idx]
        va = float(view_aspect if view_aspect is not None else self._last_view_aspect)
        va = max(0.05, va)

        # Ekran NDC [-1..1] -> aktif ön katman düzlemindeki (z = -dist_a) noktaya tam ters izdüşüm
        ndc_x = float(canvas_u) * 2.0 - 1.0
        ndc_y = float(canvas_v) * 2.0 - 1.0
        world_x: float
        world_y: float
        hit_ok = False
        if self._last_tunnel_mvp is not None:
            try:
                inv_mvp = np.linalg.inv(self._last_tunnel_mvp)
                p_near = inv_mvp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float32)
                p_far = inv_mvp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float32)
                if abs(float(p_near[3])) > 1e-6 and abs(float(p_far[3])) > 1e-6:
                    n3 = p_near[:3] / p_near[3]
                    f3 = p_far[:3] / p_far[3]
                    dz = float(f3[2] - n3[2])
                    if abs(dz) > 1e-6:
                        t_hit = (-self._last_dist_a - float(n3[2])) / dz
                        hit = n3 + t_hit * (f3 - n3)
                        world_x, world_y = float(hit[0]), float(hit[1])
                        hit_ok = True
            except np.linalg.LinAlgError:
                hit_ok = False
        if not hit_ok:
            tan_half = math.tan(math.radians(TUNNEL_FOV_DEG * 0.5))
            world_x = ndc_x * self._last_dist_a * tan_half * va
            world_y = ndc_y * self._last_dist_a * tan_half

        gu = ((world_x - self._last_center_a[0]) / va + 1.0) * 0.5
        gv = ((world_y - self._last_center_a[1]) + 1.0) * 0.5
        gu = float(np.clip(gu, 0.08, 0.92))
        gv = float(np.clip(gv, 0.08, 0.92))

        u_img, v_img = _cover_fit_uv(gu, gv, va, stage.aspect)
        u_img = float(np.clip(u_img, 0.08, 0.92))
        v_img = float(np.clip(v_img, 0.08, 0.92))

        self._manual_portals[idx] = (u_img, v_img)
        nxt = (idx + 1) % len(self._stages)
        rgb_a = _sample_local_rgb_at_uv(stage.image.rgba_image[:, :, :3], u_img, v_img)
        sig_b = self._stages[nxt].signature
        rgb_b = 0.65 * sig_b.centers_rgb[0] + 0.35 * sig_b.mean_rgb
        self._manual_bridges[idx] = _compute_bridge_rgb(rgb_a, rgb_b)
        return (idx, u_img, v_img)

    def _release_stage_resources(self) -> None:
        for st in self._stages:
            st.particle_vao.release()
            st.particle_vbo.release()
            st.rgb_tex.release()
            st.depth_tex.release()
        self._stages.clear()
        self._auto_portals.clear()
        self._auto_bridges.clear()

    def upload_tunnel_images(
        self,
        ctx: moderngl.Context,
        images: list[ProcessedImage],
        manual_portals: Optional[dict[int, tuple[float, float]]] = None,
    ) -> None:
        """2–10 fotoğrafın mipmap'li RGB dokularını, derinlik haritalarını ve 3B dağılım parçacıklarını GPU'ya yükler."""
        if not self._initialized:
            self.initialize(ctx)
        assert self._program is not None

        self._release_stage_resources()
        if manual_portals is not None:
            self._manual_portals = dict(manual_portals)
        else:
            # Görsel sayısı veya sırası değiştiğinde geçersiz indeksleri temizle
            self._manual_portals = {
                k: v for k, v in self._manual_portals.items() if 0 <= k < len(images)
            }

        for idx, img in enumerate(images[:MAX_TUNNEL_IMAGES]):
            rgb = img.rgba_image[:, :, :3]
            h, w = rgb.shape[:2]
            rgb_gl = np.ascontiguousarray(rgb[::-1, :, :], dtype=np.uint8)
            rgb_tex = ctx.texture((w, h), 3, rgb_gl.tobytes())
            rgb_tex.build_mipmaps()
            rgb_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            rgb_tex.repeat_x = False
            rgb_tex.repeat_y = False

            depth_gl = np.ascontiguousarray(img.depth_map[::-1, :], dtype=np.uint8)
            depth_tex = ctx.texture((w, h), 1, depth_gl.tobytes())
            depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            depth_tex.repeat_x = False
            depth_tex.repeat_y = False

            part_arr = _build_stage_particles(img, count=PARTICLES_PER_STAGE, seed=idx)
            part_vbo = ctx.buffer(part_arr.tobytes())
            part_vao = ctx.vertex_array(
                self._program,
                [(part_vbo, "3f 3f 4f", "aPos", "aColor", "aRandom")],
            )

            sig = extract_dominant_lab_palette(rgb)
            self._stages.append(
                _TunnelStageGPU(
                    image=img,
                    signature=sig,
                    rgb_tex=rgb_tex,
                    depth_tex=depth_tex,
                    particle_vbo=part_vbo,
                    particle_vao=part_vao,
                    particle_count=int(part_arr.shape[0]),
                    aspect=float(w) / float(max(h, 1)),
                )
            )

        self._has_explicit_stages = len(self._stages) >= 1
        self._recompute_auto_portals()

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("seamless_zoom.vert"),
            fragment_shader=self.load_shader_source("seamless_zoom.frag"),
        )
        grid = _build_plane_grid_mesh(cols=44, rows=44)
        self._plane_vbo = ctx.buffer(grid.tobytes())
        self._plane_vert_count = int(grid.shape[0])
        self._plane_vao = ctx.vertex_array(
            self._program,
            [(self._plane_vbo, "3f", "aPos")],
        )

        quad = np.array(
            [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            dtype=np.float32,
        )
        self._quad_vbo = ctx.buffer(quad.tobytes())
        self._quad_vao = ctx.vertex_array(
            self._program,
            [(self._quad_vbo, "3f", "aPos")],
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
        if not self._has_explicit_stages:
            self.upload_tunnel_images(ctx, [image])
            self._has_explicit_stages = False

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if self._program is None or self._plane_vao is None or self._quad_vao is None or not self._stages:
            return

        vw, vh = max(1, int(state.resolution[0])), max(1, int(state.resolution[1]))
        view_aspect = float(vw) / float(vh)
        self._last_view_aspect = view_aspect

        n = len(self._stages)
        idx_a, idx_b, seg_t, norm = self.compute_timeline(state.time)
        self._last_timeline_info = (idx_a, idx_b, seg_t, norm)
        self._last_front_idx = idx_a

        stage_a = self._stages[idx_a]
        stage_b = self._stages[idx_b]
        has_transition = n >= 2 and (idx_a != idx_b)

        u_zoom = self._exp_zoom_progress(seg_t) if has_transition else 0.0
        self._last_zoom_u = u_zoom

        # Aktif fotoğrafın portal noktası (ekran cover-fit koordinatında)
        portal_u_img, portal_v_img = self._get_portal_for_stage(idx_a)
        portal_su, portal_sv = _inv_cover_fit_uv(portal_u_img, portal_v_img, view_aspect, stage_a.aspect)
        bridge_rgb = self._get_bridge_for_stage(idx_a)

        # Üstel 3B tünel katman derinlikleri ve kenar taşmasını engelleyen güvenli pan hareketi
        d0 = TUNNEL_BASE_DIST
        off_x = (portal_su * 2.0 - 1.0) * view_aspect
        off_y = portal_sv * 2.0 - 1.0

        dist_a = d0 * math.exp(-LOG_ZOOM_DEPTH * u_zoom)
        dist_b = d0 * math.exp(LOG_ZOOM_DEPTH * (1.0 - u_zoom))
        mag_a = math.exp(LOG_ZOOM_DEPTH * u_zoom) if has_transition else 1.0
        next_scale = math.exp(LOG_ZOOM_DEPTH * (u_zoom - 1.0)) if has_transition else 0.0

        # Güvenli üstel pan: top_ndc = mag_a * (1 - |off| * pan_w) >= 1.0 garantisi (ASLA siyah kenar açılmaz!)
        raw_pan = (1.0 - math.exp(-4.8 * u_zoom)) / (1.0 - math.exp(-4.8)) if has_transition else 0.0
        max_rel_off = max(abs(portal_su * 2.0 - 1.0), abs(portal_sv * 2.0 - 1.0), 1e-4)
        safe_pan_cap = max(0.0, (1.0 - 1.0 / max(mag_a, 1.0)) / max_rel_off)
        pan_w = min(raw_pan, safe_pan_cap, 1.0) if has_transition else 0.0

        center_a_x = -off_x * pan_w
        center_a_y = -off_y * pan_w
        self._last_dist_a = dist_a
        self._last_center_a = (center_a_x, center_a_y)

        # Portalın kamera düzlemindeki anlık konumu ve NDC izdüşümü
        portal_cam_x = off_x * (1.0 - pan_w)
        portal_cam_y = off_y * (1.0 - pan_w)
        tan_half = math.tan(math.radians(TUNNEL_FOV_DEG * 0.5))
        portal_ndc_x = portal_cam_x / max(dist_a * tan_half * view_aspect, 1e-4)
        portal_ndc_y = portal_cam_y / max(dist_a * tan_half, 1e-4)

        # Fotoğraf B'yi her karede Fotoğraf A'nın portal ışınına kilitle (u_zoom=1 -> (0, 0, -d0))
        ratio_ba = dist_b / max(dist_a, 1e-4)
        center_b_x = portal_cam_x * ratio_ba
        center_b_y = portal_cam_y * ratio_ba

        # Derinlik katmanı C (sonsuz tünel hissi için B'nin arkasında)
        idx_c = (idx_b + 1) % n if bool(self.params["loop_tunnel"]) else min(n - 1, idx_b + 1)
        stage_c = self._stages[idx_c]
        dist_c = d0 * math.exp(LOG_ZOOM_DEPTH * (2.0 - u_zoom))
        pu_b, pv_b = self._get_portal_for_stage(idx_b)
        psu_b, psv_b = _inv_cover_fit_uv(pu_b, pv_b, view_aspect, stage_b.aspect)
        off_bx = (psu_b * 2.0 - 1.0) * view_aspect
        off_by = psv_b * 2.0 - 1.0
        ratio_cb = dist_c / max(dist_b, 1e-4)
        center_c_x = (center_b_x + off_bx) * ratio_cb
        center_c_y = (center_b_y + off_by) * ratio_cb

        # Gerçek 3B perspektif + kullanıcı 2.5D orbit & yumuşak sinematik tünel dönüşü (sınırda 0)
        rush = math.sin(math.pi * u_zoom) if has_transition else 0.0
        orbit_yaw = float(np.clip(state.camera_yaw, -0.45, 0.45)) * 0.35
        orbit_pitch = float(np.clip(state.camera_pitch, -0.35, 0.35)) * 0.35
        tunnel_roll = (rush * rush) * 0.028 * (1.0 if (idx_a % 2 == 0) else -1.0)
        # Hafif dönüş/orbit sırasında köşelerin boşluk açmasını önleyen dinamik overscan (sınırda tam 1.0)
        layer_overscan = 1.0 + abs(tunnel_roll) * 1.6 + (abs(orbit_yaw) + abs(orbit_pitch)) * 0.35
        proj = _perspective(math.radians(TUNNEL_FOV_DEG), view_aspect, 0.04, 180.0)
        rot = _rot_xy(orbit_yaw, orbit_pitch, tunnel_roll)
        tunnel_mvp = (proj @ rot).astype(np.float32)
        self._last_tunnel_mvp = tunnel_mvp

        # Sınır sürekliliği için A ve B'nin Z-kabartma ölçeği geçiş sınırında tam eşleşir (0.06 == 0.06)
        def _ss(e0: float, e1: float, x: float) -> float:
            t = max(0.0, min(1.0, (x - e0) / max(e1 - e0, 1e-5)))
            return t * t * (3.0 - 2.0 * t)

        relief_a = 0.06 * (1.0 - _ss(0.05, 0.80, u_zoom))
        relief_b = 0.06 * _ss(0.20, 0.98, u_zoom)

        # Dinamik geçiş bloom nabzı (BloomRenderer bir sonraki adımda bunu okur)
        if has_transition:
            s_pulse = max(0.0, min(1.0, (u_zoom - 0.16) / 0.78))
            self._current_bridge_pulse = float(math.sin(math.pi * s_pulse) ** 2.0)
        else:
            self._current_bridge_pulse = 0.0

        radial_blur = float(self.params["radial_blur"])
        bloom_bridge = float(self.params["bloom_bridge"])
        dispersion = float(self.params["particle_dispersion"])

        prog = self._program
        self.set_uniform_if_present(prog, "uTunnelMVP", tunnel_mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uViewAspect", view_aspect)
        self.set_uniform_if_present(prog, "uLayerOverscan", float(layer_overscan))
        self.set_uniform_if_present(prog, "uZoomProgress", float(u_zoom))
        self.set_uniform_if_present(prog, "uNextScale", float(next_scale))
        self.set_uniform_if_present(prog, "uPortalScreenUv", (float(portal_su), float(portal_sv)))
        self.set_uniform_if_present(prog, "uPortalProjNdc", (float(portal_ndc_x), float(portal_ndc_y)))
        self.set_uniform_if_present(prog, "uRadialBlur", radial_blur)
        self.set_uniform_if_present(prog, "uBloomBridge", bloom_bridge)
        self.set_uniform_if_present(prog, "uBridgeColor", bridge_rgb)
        self.set_uniform_if_present(prog, "uDispersionAmt", dispersion)
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uResolution", (float(vw), float(vh)))
        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uImageTex", 0)
        self.set_uniform_if_present(prog, "uDepthTex", 1)

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        # --- PASS 0: 3B Z-Ekseni Tünel Katmanları (Arkadan Öne: C -> B -> A) ---
        self.set_uniform_if_present(prog, "uPassMode", 0)

        if has_transition and n >= 3 and u_zoom > 0.48:
            stage_c.rgb_tex.use(location=0)
            stage_c.depth_tex.use(location=1)
            self.set_uniform_if_present(prog, "uLayerRole", 2)
            self.set_uniform_if_present(prog, "uLayerDepth", float(dist_c))
            self.set_uniform_if_present(prog, "uLayerCenter", (float(center_c_x), float(center_c_y)))
            self.set_uniform_if_present(prog, "uReliefScale", 0.02)
            self.set_uniform_if_present(prog, "uImgAspect", float(stage_c.aspect))
            self._plane_vao.render(moderngl.TRIANGLES, vertices=self._plane_vert_count)

        if has_transition:
            stage_b.rgb_tex.use(location=0)
            stage_b.depth_tex.use(location=1)
            self.set_uniform_if_present(prog, "uLayerRole", 1)
            self.set_uniform_if_present(prog, "uLayerDepth", float(dist_b))
            self.set_uniform_if_present(prog, "uLayerCenter", (float(center_b_x), float(center_b_y)))
            self.set_uniform_if_present(prog, "uReliefScale", float(relief_b))
            self.set_uniform_if_present(prog, "uImgAspect", float(stage_b.aspect))
            self._plane_vao.render(moderngl.TRIANGLES, vertices=self._plane_vert_count)

        # Ön katman (Fotoğraf A)
        stage_a.rgb_tex.use(location=0)
        stage_a.depth_tex.use(location=1)
        self.set_uniform_if_present(prog, "uLayerRole", 0)
        self.set_uniform_if_present(prog, "uLayerDepth", float(dist_a))
        self.set_uniform_if_present(prog, "uLayerCenter", (float(center_a_x), float(center_a_y)))
        self.set_uniform_if_present(prog, "uReliefScale", float(relief_a))
        self.set_uniform_if_present(prog, "uImgAspect", float(stage_a.aspect))
        self._plane_vao.render(moderngl.TRIANGLES, vertices=self._plane_vert_count)

        # --- PASS 1: 3B Portal Parçacık Dağılımı (Additive Işık Parçacıkları) ---
        if has_transition and dispersion > 0.01 and u_zoom > 0.12 and u_zoom < 0.99:
            ctx.enable(moderngl.PROGRAM_POINT_SIZE)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.set_uniform_if_present(prog, "uPassMode", 1)
            self.set_uniform_if_present(prog, "uLayerDepth", float(dist_a))
            self.set_uniform_if_present(prog, "uLayerCenter", (float(center_a_x), float(center_a_y)))
            self.set_uniform_if_present(prog, "uImgAspect", float(stage_a.aspect))
            stage_a.particle_vao.render(moderngl.POINTS, vertices=stage_a.particle_count)

        # --- PASS 2: Renk Köprüsü Parıltısı & İsteğe Bağlı Etkileşimli Manuel Portal İşaretçisi ---
        show_marker = (
            self._interactive_preview
            and self.is_manual_portal_mode()
            and u_zoom < 0.65
        )
        if (has_transition and bloom_bridge > 0.01 and u_zoom > 0.16) or show_marker:
            ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            self.set_uniform_if_present(prog, "uPassMode", 2)
            self.set_uniform_if_present(prog, "uShowPortalMarker", 1.0 if show_marker else 0.0)
            self.set_uniform_if_present(
                prog,
                "uIsManualPortal",
                1.0 if (idx_a in self._manual_portals) else 0.0,
            )
            self._quad_vao.render(moderngl.TRIANGLE_STRIP)

        ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        self._release_stage_resources()
        for obj in (
            self._plane_vao,
            self._plane_vbo,
            self._quad_vao,
            self._quad_vbo,
            self._program,
        ):
            if obj is not None:
                obj.release()
        self._plane_vao = None
        self._plane_vbo = None
        self._quad_vao = None
        self._quad_vbo = None
        self._program = None
        self._initialized = False
