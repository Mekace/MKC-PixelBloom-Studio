"""Faz 4 Efekt 8: Buket Oluşturucu (Kokina Stili) — Tek Çiçekten Gerçek 3B Külahlı & Fiyonklu Buket."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

# (ana_renk, gölge_rengi, parlak_vurgu, iç_pelür_rengi)
PAPER_STYLES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    "kraft": (
        (0.46, 0.31, 0.17),
        (0.20, 0.12, 0.06),
        (0.68, 0.49, 0.28),
        (0.58, 0.57, 0.55),
    ),
    "dark": (
        (0.15, 0.16, 0.20),
        (0.06, 0.07, 0.09),
        (0.30, 0.31, 0.36),
        (0.46, 0.45, 0.43),
    ),
    "cream": (
        (0.70, 0.64, 0.55),
        (0.40, 0.35, 0.29),
        (0.88, 0.83, 0.74),
        (0.78, 0.73, 0.67),
    ),
    "blush": (
        (0.56, 0.37, 0.41),
        (0.30, 0.17, 0.20),
        (0.78, 0.58, 0.63),
        (0.74, 0.68, 0.70),
    ),
}

# (ana_saten, derin_gölge, parlak_saten_yansıması)
RIBBON_COLORS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    "red": ((0.58, 0.035, 0.06), (0.22, 0.01, 0.02), (0.94, 0.13, 0.15)),
    "burnt_orange": ((0.74, 0.28, 0.03), (0.34, 0.10, 0.01), (0.98, 0.52, 0.18)),
    "burgundy": ((0.42, 0.04, 0.10), (0.16, 0.01, 0.04), (0.72, 0.16, 0.24)),
    "gold": ((0.70, 0.53, 0.21), (0.35, 0.24, 0.08), (0.96, 0.82, 0.48)),
    "blush": ((0.70, 0.26, 0.40), (0.34, 0.11, 0.20), (0.94, 0.56, 0.68)),
    "black": ((0.12, 0.13, 0.17), (0.04, 0.05, 0.07), (0.34, 0.36, 0.42)),
}


def _rot_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (ry @ rx @ rz).astype(np.float32)


class BouquetEffect(BaseEffect):
    """Yüklediğiniz çiçek fotoğrafını 3B kraft külah, iç pelür, botanik yeşillik ve saten fiyonklu bukete dönüştürür."""

    effect_id = "bouquet_kokina"
    display_name = "Buket Oluşturucu"
    description = "Yüklediğiniz çiçeği örnek alarak 3B kraft külah, pelür, yeşillik ve saten fiyonklu buket oluşturur."

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0

        self._flower_prog: Optional[moderngl.Program] = None
        self._flower_vbo: Optional[moderngl.Buffer] = None
        self._flower_vao: Optional[moderngl.VertexArray] = None
        self._flower_vertex_count: int = 0

        self._cached_image: Optional[ProcessedImage] = None
        self._last_geo_key: tuple = ()

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="flower_count",
                label="Buket Çiçek Sayısı",
                param_type="int",
                default=7,
                min_val=3,
                max_val=13,
                step=1,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Yüklenen çiçeğin 3B buket kubbesindeki yerleşim sayısı.",
            ),
            ParamSpec(
                key="bouquet_spread",
                label="Buket Dolgunluğu",
                param_type="float",
                default=1.00,
                min_val=0.70,
                max_val=1.40,
                step=0.05,
                decimals=2,
                rebuilds_geometry=True,
                tooltip="Çiçeklerin yelpaze genişliği ve hacmi.",
            ),
            ParamSpec(
                key="greenery_amount",
                label="Yeşillik / Yaprak Dolgusu",
                param_type="float",
                default=0.85,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                rebuilds_geometry=True,
                tooltip="Çiçeklerin çevresine yerleştirilen koyu yeşil botanik yaprak dalları.",
            ),
            ParamSpec(
                key="paper_style",
                label="Buket Kâğıdı",
                param_type="choice",
                default="kraft",
                choices=(
                    ("kraft", "Kraft Kahve"),
                    ("dark", "Siyah Mat"),
                    ("cream", "Krem Parşömen"),
                    ("blush", "Gül Kurusu"),
                ),
                rebuilds_geometry=True,
                tooltip="Buket külahı ve iç pelür kâğıt renk paleti.",
            ),
            ParamSpec(
                key="ribbon_color",
                label="Kurdele Rengi",
                param_type="choice",
                default="red",
                choices=(
                    ("red", "Kırmızı"),
                    ("burnt_orange", "Burnt Orange"),
                    ("burgundy", "Bordo / Şarap"),
                    ("gold", "Şampanya / Altın"),
                    ("blush", "Gül Pembe"),
                    ("black", "Saten Siyah"),
                ),
                rebuilds_geometry=True,
                tooltip="Buket belindeki çift kuyruklu saten fiyonk rengi.",
            ),
            ParamSpec(
                key="stroke_length",
                label="Kâğıt / Lif Uzunluğu",
                param_type="float",
                default=1.25,
                min_val=0.55,
                max_val=2.40,
                step=0.05,
                decimals=2,
                tooltip="Buket kâğıdı, yeşillik ve kurdele liflerinin uzunluğu.",
            ),
            ParamSpec(
                key="sway_strength",
                label="Buket Rüzgar Salınımı",
                param_type="float",
                default=0.90,
                min_val=0.0,
                max_val=2.40,
                step=0.05,
                decimals=2,
                tooltip="Alttan sabitlenen yumuşak buket ve yaprak rüzgar hareketi.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.12,
                min_val=0.50,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="Buketin genel ışık ve renk canlılığı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.28,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Parlak yaprak kenarları ve saten fiyonktaki yumuşak parıltı.",
            ),
            ParamSpec(
                key="mouse_force",
                label="Fare İtme Gücü",
                param_type="float",
                default=0.70,
                min_val=0.0,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="İmleç yaklaşımında buket liflerinin tepkisi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.68)

    # ------------------------------------------------------------------
    # Prosedürel 3B Buket Katman Üreticileri
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_flower_crop_uv(
        image: ProcessedImage,
    ) -> tuple[float, float, float, float, float, float]:
        """Yüklenen görselden ana çiçeğin sıkı UV sınırlarını (u0, v0, u1, v1, crop_aspect, radial_soft) bulur."""
        rgba = image.rgba_image
        h, w = rgba.shape[:2]
        mask = rgba[:, :, 3].astype(np.float32) / 255.0

        # Üst/alt %4.5 kenarda ekran görüntüsü beyaz şeridi varsa kırpma kutusundan çıkar
        clean_mask = mask.copy()
        margin_y = max(2, int(h * 0.045))
        if (
            float(clean_mask[:margin_y, :].mean()) > 0.55
            and float(clean_mask[margin_y : margin_y * 2, :].mean()) < 0.15
        ):
            clean_mask[:margin_y, :] = 0.0

        fg_frac = float(np.mean(clean_mask > 0.16))

        # Tam kadrajlı çiçek fotoğraflarında (ör. daylily1/2) ortadaki ana çiçeğe odaklan ve organik yuvarlak kesim uygula
        if fg_frac > 0.62:
            side = min(w, h) * 0.78
            cx = w * 0.50
            cy = h * 0.48
            x0 = max(0.0, cx - side * 0.5)
            x1 = min(float(w), cx + side * 0.5)
            y0 = max(0.0, cy - side * 0.5)
            y1 = min(float(h), cy + side * 0.5)
            radial_soft = 1.0
        else:
            # Arka planı temizlenmiş (rembg / parlaklık eşiği) görselde çiçeğin gerçek siluetini koru
            ys, xs = np.nonzero(clean_mask > 0.16)
            if xs.size < 25:
                x0, x1, y0, y1 = 0.0, float(w), 0.0, float(h)
                radial_soft = 0.85
            else:
                x0, x1 = float(xs.min()), float(xs.max()) + 1.0
                y0, y1 = float(ys.min()), float(ys.max()) + 1.0
                # Kenar dokunuyorsa hafif organik yumuşatma, tamamen izole ise 0 (keskin doğal yaprak kenarı!)
                touches_border = (x0 <= 2.0 or x1 >= w - 2.0 or y0 <= 2.0 or y1 >= h - 2.0)
                radial_soft = 0.45 if touches_border else 0.0

        u0 = x0 / float(w)
        u1 = x1 / float(w)
        # OpenGL texture dikey çevrili (v=0 alt, v=1 üst)
        v_top = 1.0 - (y0 / float(h))
        v_bot = 1.0 - (y1 / float(h))
        crop_aspect = max(0.45, min(2.2, (x1 - x0) / max(y1 - y0, 1.0)))
        return (u0, v_bot, u1, v_top, crop_aspect, radial_soft)

    @staticmethod
    def _build_flower_meshes(
        image: ProcessedImage,
        flower_count: int,
        spread: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Yüklenen fotoğraftan TEKİL çiçek başlarını ayrıştırıp 3B bombeli çiçekler halinde bukete dizer."""
        from core.image_processor import ImageProcessor

        crops = ImageProcessor.extract_single_flower_crops(image, max_crops=4)
        depth_arr = image.depth_map.astype(np.float32) / 255.0
        dh, dw = depth_arr.shape

        segs = 14
        ls = np.linspace(-1.0, 1.0, segs + 1, dtype=np.float32)
        gx, gy = np.meshgrid(ls, ls)
        r2 = gx * gx + gy * gy

        # Grid üçgen indeksleri (tüm çiçek slotları paylaşır)
        idx_a, idx_b, idx_c = [], [], []
        stride = segs + 1
        for y in range(segs):
            r0 = y * stride
            r1 = (y + 1) * stride
            for x in range(segs):
                i0 = r0 + x
                i1 = i0 + 1
                i2 = r1 + x
                i3 = i2 + 1
                idx_a.extend([i0, i1])
                idx_b.extend([i1, i3])
                idx_c.extend([i2, i2])
        tri_idx = np.column_stack([idx_a, idx_b, idx_c]).ravel()
        base_loc_uv = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)[tri_idx]

        # Her ayrıştırılmış tekil çiçek başı için hazır 3B kubbe geometrisi
        crop_geoms: list[tuple[np.ndarray, np.ndarray, float]] = []
        for u0, v0, u1, v1, crop_aspect, radial_soft in crops:
            hw = crop_aspect if crop_aspect < 1.0 else 1.0
            hh = (1.0 / crop_aspect) if crop_aspect > 1.0 else 1.0
            lx = gx * hw
            ly = gy * hh
            img_u = u0 + (gx * 0.5 + 0.5) * (u1 - u0)
            img_v = v0 + (gy * 0.5 + 0.5) * (v1 - v0)
            px = np.clip((img_u * (dw - 1)).astype(np.int32), 0, dw - 1)
            py = np.clip(((1.0 - img_v) * (dh - 1)).astype(np.int32), 0, dh - 1)
            d_grid = depth_arr[py, px]
            lz = (d_grid - 0.45) * 0.22 + 0.14 * np.exp(-r2 * 1.6)
            b_pos = np.column_stack([lx.ravel(), ly.ravel(), lz.ravel()]).astype(np.float32)[tri_idx]
            b_uv = np.column_stack([img_u.ravel(), img_v.ravel()]).astype(np.float32)[tri_idx]
            crop_geoms.append((b_pos, b_uv, radial_soft))

        golden_angle = 2.39996323
        base_scale = (0.31 if flower_count <= 5 else (0.27 if flower_count <= 9 else 0.235)) * (0.88 + 0.18 * spread)

        all_verts = []
        n_crops = len(crop_geoms)
        for i in range(flower_count):
            base_pos, base_img_uv, radial_soft = crop_geoms[i % n_crops]
            n_v = base_pos.shape[0]
            if i == 0:
                # Merkez odak çiçeği (net, önde ve görkemli)
                fx, fy, fz = 0.0, 0.22, 0.17
                yaw, pitch, roll = 0.0, -0.06, rng.uniform(-0.14, 0.14)
                sc = base_scale * 1.14
                shade = 1.06
            else:
                frac = float(i) / float(flower_count)
                ang = i * golden_angle + 0.55
                r_dome = (0.17 + 0.34 * math.sqrt(frac)) * spread
                fx = math.cos(ang) * r_dome * 1.10
                fy = 0.18 + 0.25 * (1.0 - 0.50 * frac) + math.sin(ang) * 0.14 * spread
                fz = 0.14 * math.cos(frac * math.pi * 0.85) + math.sin(ang) * 0.07 + 0.02

                yaw = -fx * 0.55
                pitch = -(fy - 0.22) * 0.38
                roll = -fx * 0.72 + rng.uniform(-0.24, 0.24)
                sc = base_scale * rng.uniform(0.86, 1.06)
                shade = float(np.clip(0.80 + 0.26 * ((fz + 0.16) / 0.34), 0.74, 1.08))

            rot = _rot_matrix(yaw, pitch, roll)
            w_pos = (base_pos * sc) @ rot.T + np.array([fx, fy, fz], dtype=np.float32)

            v_arr = np.empty((n_v, 13), dtype=np.float32)
            v_arr[:, 0:3] = w_pos
            v_arr[:, 3:5] = base_img_uv
            v_arr[:, 5:7] = base_loc_uv
            v_arr[:, 7] = shade
            v_arr[:, 8] = radial_soft
            r4 = rng.random(4, dtype=np.float32)
            v_arr[:, 9:13] = r4[None, :]
            all_verts.append(v_arr)

        if not all_verts:
            return np.zeros((0, 13), dtype=np.float32)
        return np.ascontiguousarray(np.vstack(all_verts), dtype=np.float32)

    @staticmethod
    def _build_greenery_layer(
        greenery_amount: float,
        spread: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Kokina tarzı koyu yeşil çam/ruskus yaprak dalları ve altın tomurcuk noktaları."""
        n_total = int(round(10_500 * greenery_amount))
        if n_total < 200:
            z = np.zeros((0, 3), dtype=np.float32)
            return z, z, z, np.zeros((0, 2), dtype=np.float32)

        n_sprigs = max(18, int(round(32 * greenery_amount)))
        pts_per_sprig = max(80, n_total // n_sprigs)
        pos_list, col_list, tang_list, sz_list = [], [], [], []

        light_dir = np.array([0.32, 0.65, 0.68], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        for i in range(n_sprigs):
            # Çevresel yelpaze açıları (dış kenarlarda yaprak taçları + iç dolgu)
            ang = ((i + rng.uniform(-0.35, 0.35)) / float(n_sprigs)) * math.tau
            is_outer = (i % 3) != 0
            rad_max = (0.48 + rng.uniform(0.06, 0.22)) * spread if is_outer else rng.uniform(0.18, 0.40) * spread
            top_y = (0.36 + rng.uniform(0.04, 0.24)) if not is_outer else (0.16 + rng.uniform(0.05, 0.30))
            depth_z = math.sin(ang) * (0.20 if is_outer else 0.16) - 0.02

            # Dal boyunca eğri (u: 0.28..1.0 -> yalnızca külahın üstünden yükselen dallar!)
            u = rng.uniform(0.32, 1.0, size=pts_per_sprig).astype(np.float32)
            side = rng.choice([-1.0, 1.0], size=pts_per_sprig).astype(np.float32)
            blade_off = rng.uniform(0.0, 0.068, size=pts_per_sprig).astype(np.float32)

            sx = np.cos(ang) * rad_max * (u ** 0.85)
            sy = -0.14 + (top_y + 0.18) * u - 0.05 * (u * u) * (1.0 if is_outer else 0.2)
            # Yeşillikler çiçek yüzlerini kapatmayacak şekilde arka/çevre yaka katmanında durur
            sz = (depth_z * (u ** 0.8) - 0.06) + rng.uniform(-0.02, 0.02, size=pts_per_sprig).astype(np.float32)

            # Dal yönüne açılı iğne/yaprak çıkıntısı
            dx = np.cos(ang) * 0.65 + side * (-np.sin(ang) * 0.55)
            dy = 0.55 + rng.uniform(-0.25, 0.35, size=pts_per_sprig).astype(np.float32)
            dz = np.sin(ang) * 0.35 + rng.uniform(-0.25, 0.25, size=pts_per_sprig).astype(np.float32)
            t_vec = np.column_stack([dx, dy, dz]).astype(np.float32)
            t_vec /= np.maximum(np.linalg.norm(t_vec, axis=1, keepdims=True), 1e-4)

            p = np.column_stack([
                sx + t_vec[:, 0] * blade_off,
                sy + t_vec[:, 1] * blade_off,
                sz + t_vec[:, 2] * blade_off,
            ]).astype(np.float32)

            # Derin zümrüt / çam orman yeşili (kokina kontrastı!)
            nrm = np.column_stack([sx, sy + 0.2, sz + 0.35]).astype(np.float32)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-4)
            lit = np.clip(0.38 + 0.65 * np.maximum(nrm @ light_dir, 0.0), 0.28, 1.08)

            base_g = np.empty((pts_per_sprig, 3), dtype=np.float32)
            base_g[:, 0] = (0.04 + 0.09 * u) * lit
            base_g[:, 1] = (0.17 + 0.21 * u) * lit
            base_g[:, 2] = (0.05 + 0.06 * u) * lit

            # %4 ince altın/sarı mimoza tomurcuğu (kokina buket sıcaklığı!)
            bud = rng.random(pts_per_sprig) < 0.040
            base_g[bud] = np.array([0.88, 0.72, 0.16], dtype=np.float32)

            sz_k = np.column_stack([
                np.where(bud, 0.65, rng.uniform(0.95, 1.55, size=pts_per_sprig)).astype(np.float32),
                np.ones(pts_per_sprig, dtype=np.float32),  # kind=1 (yeşillik)
            ])

            pos_list.append(p)
            col_list.append(base_g)
            tang_list.append(t_vec)
            sz_list.append(sz_k)

        return (
            np.vstack(pos_list),
            np.vstack(col_list),
            np.vstack(tang_list),
            np.vstack(sz_list),
        )

    @staticmethod
    def _build_paper_wrap(
        paper_style: str,
        spread: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gerçek 3B arka pelür katları + ön/yan kıvrımlı kraft külah + alt sap sargısı."""
        main_c, shad_c, hi_c, tissue_c = PAPER_STYLES.get(paper_style, PAPER_STYLES["kraft"])
        main_v = np.array(main_c, dtype=np.float32)
        shad_v = np.array(shad_c, dtype=np.float32)
        hi_v = np.array(hi_c, dtype=np.float32)
        tiss_v = np.array(tissue_c, dtype=np.float32)

        light_dir = np.array([0.36, 0.52, 0.78], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        pos_parts, col_parts, tang_parts, sz_parts = [], [], [], []

        # --- 1. İç Pelür Kâğıt Tepeleri (çiçeklerin arkasında yükselen 4 sivri origami kıvrım!) ---
        n_tissue = 11_000
        u = rng.random(n_tissue).astype(np.float32)  # 0=alt, 1=üst tepe
        th = rng.uniform(-math.pi * 0.90, math.pi * 0.90, size=n_tissue).astype(np.float32)
        # 4 keskin üçgen pelür tepesi (kokina.js arka yaka)
        peak = 0.26 + 0.20 * np.abs(np.cos(th * 2.1 + 0.40))
        y_t = -0.32 + (peak + 0.32) * (u ** 0.82)
        r_t = (0.15 + 0.46 * spread * u) * (1.0 + 0.05 * np.sin(th * 8.0 + u * 4.0))
        x_t = np.sin(th) * r_t
        z_t = -np.abs(np.cos(th)) * r_t * 0.55 - 0.04

        crinkle = 0.5 + 0.5 * np.sin(th * 13.0 + u * 11.0) * np.cos(th * 7.0 - u * 6.0)
        c_t = tiss_v[None, :] * (0.64 + 0.38 * crinkle[:, None]) * (0.76 + 0.28 * u[:, None])
        ang_t = rng.uniform(0.0, math.tau, size=n_tissue).astype(np.float32)
        tg_t = np.column_stack([np.cos(ang_t), np.sin(ang_t), np.zeros(n_tissue, dtype=np.float32)]).astype(np.float32)

        pos_parts.append(np.column_stack([x_t, y_t, z_t]).astype(np.float32))
        col_parts.append(c_t.astype(np.float32))
        tang_parts.append(tg_t)
        sz_parts.append(np.column_stack([rng.uniform(0.95, 1.45, size=n_tissue), np.zeros(n_tissue)]).astype(np.float32))

        # --- 2. Dış Kraft Külah (Yoğun, tam opak 3B koni + ön V-kıvrım + belirgin kıvrım gölgeleri!) ---
        n_cone = 24_000
        u = rng.random(n_cone).astype(np.float32)
        th = rng.uniform(-math.pi, math.pi, size=n_cone).astype(np.float32)  # 0 = tam ön (+z)

        # Ön orta kısımda zarif V-kesim, yanlarda yukarı kalkan kraft kanatları
        rim_y = 0.04 + 0.20 * np.abs(np.sin(th * 1.12)) + 0.045 * np.cos(th * 3.0)
        y_c = -0.36 + (rim_y + 0.36) * (u ** 0.88)

        pleat = 0.028 * np.sin(th * 8.0 + u * 2.2) * u
        r_c = (0.128 + (0.43 * spread) * (u ** 0.90)) + pleat
        x_c = np.sin(th) * r_c
        # Ön yüzey z=+0.35'e kadar çıkar -> çiçek saplarını tamamen kapatır!
        z_c = np.cos(th) * r_c * 0.78

        # 3B yüzey normali ve güçlü kraft kıvrım gölgesi
        dpleat = 0.32 * np.cos(th * 8.0 + u * 2.2) * u
        nx = np.sin(th) + np.cos(th) * dpleat
        nz = np.cos(th) - np.sin(th) * dpleat
        ny = -0.35 * np.ones_like(nx)
        nrm = np.column_stack([nx, ny, nz]).astype(np.float32)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-4)
        ndotl = np.clip(nrm @ light_dir, -0.2, 1.0)
        lit = np.clip(0.46 + 0.72 * np.maximum(ndotl, 0.0) + 0.14 * u, 0.22, 1.20)

        c_c = np.where(
            (ndotl > 0.58)[:, None],
            main_v[None, :] * 0.50 + hi_v[None, :] * 0.50,
            shad_v[None, :] * (1.0 - np.clip(lit, 0, 1)[:, None]) + main_v[None, :] * np.clip(lit, 0, 1)[:, None],
        ) * lit[:, None]

        grain = rng.uniform(-0.85, 0.85, size=n_cone).astype(np.float32)
        tg_c = np.column_stack([
            np.cos(th) * np.sin(grain) + np.sin(th) * 0.45 * np.cos(grain),
            np.cos(grain) * 0.88,
            -np.sin(th) * np.sin(grain) * 0.65,
        ]).astype(np.float32)
        tg_c /= np.maximum(np.linalg.norm(tg_c, axis=1, keepdims=True), 1e-4)

        pos_parts.append(np.column_stack([x_c, y_c, z_c]).astype(np.float32))
        col_parts.append(np.clip(c_c, 0.0, 1.15).astype(np.float32))
        tang_parts.append(tg_c)
        sz_parts.append(np.column_stack([rng.uniform(1.05, 1.65, size=n_cone), np.zeros(n_cone)]).astype(np.float32))

        # --- 3. Alt Sap Tutacağı (Sıkı büzülmüş, tam dolu kraft silindiri: y=-0.76 .. -0.36) ---
        n_stem = 8_500
        v = rng.random(n_stem).astype(np.float32)  # 0=alt uç, 1=kurdele beli
        th_s = rng.uniform(-math.pi, math.pi, size=n_stem).astype(np.float32)
        y_s = -0.76 + 0.40 * v
        crinkle_s = 0.015 * np.cos(th_s * 10.0 + v * 1.2)
        r_s = (0.155 - 0.030 * v) + crinkle_s
        x_s = np.sin(th_s) * r_s
        z_s = np.cos(th_s) * r_s * 0.85

        nrm_s = np.column_stack([np.sin(th_s), np.zeros_like(th_s), np.cos(th_s)]).astype(np.float32)
        lit_s = np.clip(0.38 + 0.72 * np.maximum(nrm_s @ light_dir, 0.0) + 0.24 * np.cos(th_s * 10.0), 0.20, 1.22)
        c_s = (main_v[None, :] * 0.82 + hi_v[None, :] * 0.18) * lit_s[:, None]
        tg_s = np.column_stack([
            rng.uniform(-0.16, 0.16, size=n_stem),
            np.ones(n_stem, dtype=np.float32),
            rng.uniform(-0.14, 0.14, size=n_stem),
        ]).astype(np.float32)
        tg_s /= np.maximum(np.linalg.norm(tg_s, axis=1, keepdims=True), 1e-4)

        pos_parts.append(np.column_stack([x_s, y_s, z_s]).astype(np.float32))
        col_parts.append(np.clip(c_s, 0.0, 1.15).astype(np.float32))
        tang_parts.append(tg_s)
        sz_parts.append(np.column_stack([rng.uniform(1.0, 1.55, size=n_stem), np.zeros(n_stem)]).astype(np.float32))

        return (
            np.vstack(pos_parts),
            np.vstack(col_parts),
            np.vstack(tang_parts),
            np.vstack(sz_parts),
        )

    @staticmethod
    def _build_satin_bow(
        ribbon_color: str,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Buket belini saran parlak saten kurdele, 3B fiyonk halkaları ve V-kesimli iki kuyruk."""
        main_c, shad_c, hi_c = RIBBON_COLORS.get(ribbon_color, RIBBON_COLORS["red"])
        main_v = np.array(main_c, dtype=np.float32)
        shad_v = np.array(shad_c, dtype=np.float32)
        hi_v = np.array(hi_c, dtype=np.float32)

        waist_y = -0.36
        pos_parts, col_parts, tang_parts, sz_parts = [], [], [], []

        def shade_ribbon(spec: np.ndarray, ao: np.ndarray) -> np.ndarray:
            base = shad_v[None, :] * (1.0 - ao[:, None]) + main_v[None, :] * ao[:, None]
            return np.clip(base + hi_v[None, :] * (spec[:, None] * 0.65), 0.0, 1.35).astype(np.float32)

        # 1. Bel halkası (360° tam saten şerit)
        n_band = 1_800
        th = rng.uniform(-math.pi, math.pi, size=n_band).astype(np.float32)
        w_off = rng.uniform(-0.032, 0.032, size=n_band).astype(np.float32)
        r_b = 0.145
        x_b = np.sin(th) * r_b
        y_b = waist_y + w_off
        z_b = np.cos(th) * r_b * 0.85
        spec_b = np.power(np.clip(np.cos(th - 0.35), 0.0, 1.0), 4.0)
        ao_b = np.clip(0.45 + 0.55 * np.maximum(np.cos(th), 0.0), 0.25, 1.0)
        tg_b = np.column_stack([np.cos(th), np.zeros(n_band, dtype=np.float32), -np.sin(th)]).astype(np.float32)

        pos_parts.append(np.column_stack([x_b, y_b, z_b]).astype(np.float32))
        col_parts.append(shade_ribbon(spec_b, ao_b))
        tang_parts.append(tg_b)
        sz_parts.append(np.column_stack([rng.uniform(0.9, 1.35, size=n_band), np.full(n_band, 3.0)]).astype(np.float32))

        # 2. Sol & Sağ Fiyonk Kanatları (düğümde büzüşen, dışta zarifçe açılan gerçekçi 3B saten fiyonk!)
        n_loop = 3_000
        side = rng.choice([-1.0, 1.0], size=n_loop).astype(np.float32)
        t = rng.uniform(0.0, 1.0, size=n_loop).astype(np.float32)  # 0=düğüm, 1=dış kavis
        v = rng.uniform(-1.0, 1.0, size=n_loop).astype(np.float32)  # kurdele eni
        wing_len = 0.255
        # Düğümde dar büzüşme -> dışta geniş kıvrımlı kelebek kanadı
        out_frac = np.power(t, 0.78)
        arch_x = side * wing_len * out_frac
        band_w = 0.018 + 0.048 * np.sin(t * math.pi * 0.82)
        arch_y = waist_y + 0.036 * np.sin(t * math.pi * 0.90) + v * band_w - 0.015 * (out_frac ** 2)
        # 3B şişkinlik: kanat ortasında öne kabarır, dış kenarda buket etrafına zarifçe geri kıvrılır
        arch_z = 0.145 + 0.075 * np.sin(t * math.pi) - 0.025 * (v * v)

        # Saten kıvrım parlaklığı (ortada canlı ipek ışıltısı, düğüm kenarında derin kadife gölge)
        spec_l = np.power(np.sin(t * math.pi), 2.2) * np.exp(-v * v * 2.4)
        ao_l = 0.32 + 0.68 * np.sin(t * math.pi * 0.85)
        tg_l = np.column_stack([
            side * np.cos(t * math.pi * 0.55),
            0.28 * np.cos(t * math.pi * 0.9),
            0.35 * np.cos(t * math.pi),
        ]).astype(np.float32)
        tg_l /= np.maximum(np.linalg.norm(tg_l, axis=1, keepdims=True), 1e-4)

        pos_parts.append(np.column_stack([arch_x, arch_y, arch_z]).astype(np.float32))
        col_parts.append(shade_ribbon(spec_l, ao_l))
        tang_parts.append(tg_l)
        sz_parts.append(np.column_stack([rng.uniform(0.85, 1.30, size=n_loop), np.full(n_loop, 3.0)]).astype(np.float32))

        # 3. Merkez Düğüm
        n_knot = 600
        ku = rng.uniform(-1.0, 1.0, size=n_knot).astype(np.float32)
        kv = rng.uniform(-1.0, 1.0, size=n_knot).astype(np.float32)
        kx = ku * 0.042
        ky = waist_y + kv * 0.044
        kz = 0.175 + 0.032 * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * (ku * ku + kv * kv)))
        spec_k = np.exp(-(ku * ku + kv * kv) * 2.5)
        ao_k = np.clip(0.55 + 0.45 * (1.0 - np.abs(ku)), 0.3, 1.0)
        tg_k = np.column_stack([np.zeros(n_knot), np.ones(n_knot), np.zeros(n_knot)]).astype(np.float32)

        pos_parts.append(np.column_stack([kx, ky, kz]).astype(np.float32))
        col_parts.append(shade_ribbon(spec_k, ao_k))
        tang_parts.append(tg_k)
        sz_parts.append(np.column_stack([rng.uniform(0.75, 1.10, size=n_knot), np.full(n_knot, 3.0)]).astype(np.float32))

        # 4. İki Sarkan Kurdele Kuyruğu (V-çentikli şık uçlar!)
        n_tail = 1_900
        tside = rng.choice([-1.0, 1.0], size=n_tail).astype(np.float32)
        s = rng.uniform(0.0, 1.0, size=n_tail).astype(np.float32)  # 0=düğüm, 1=alt uç
        tv = rng.uniform(-1.0, 1.0, size=n_tail).astype(np.float32)  # en
        # V-çentik (swallowtail): uca yakın ortayı kes
        keep = s < (0.91 + 0.09 * np.abs(tv))
        tside, s, tv = tside[keep], s[keep], tv[keep]

        tail_len = 0.37
        width_t = 0.034 * (0.72 + 0.35 * s)
        tx = tside * (0.025 + 0.095 * (s ** 1.15) + 0.018 * np.sin(s * 4.5)) + tv * width_t
        ty = waist_y - 0.02 - s * tail_len
        tz = 0.165 + 0.028 * np.sin(s * 3.8) + 0.010 * (1.0 - s)

        spec_t = np.power(0.5 + 0.5 * np.sin(s * 5.2 + 0.6), 3.0) * np.exp(-tv * tv * 2.0)
        ao_t = 0.48 + 0.52 * (0.5 + 0.5 * np.sin(s * 4.0))
        tg_t = np.column_stack([tside * 0.25, -np.ones_like(s), 0.12 * np.cos(s * 3.8)]).astype(np.float32)
        tg_t /= np.maximum(np.linalg.norm(tg_t, axis=1, keepdims=True), 1e-4)

        pos_parts.append(np.column_stack([tx, ty, tz]).astype(np.float32))
        col_parts.append(shade_ribbon(spec_t, ao_t))
        tang_parts.append(tg_t)
        sz_parts.append(np.column_stack([rng.uniform(0.85, 1.35, size=s.size), np.full(s.size, 3.0)]).astype(np.float32))

        return (
            np.vstack(pos_parts),
            np.vstack(col_parts),
            np.vstack(tang_parts),
            np.vstack(sz_parts),
        )

    def _rebuild_bouquet(self, ctx: moderngl.Context, image: ProcessedImage) -> None:
        """Tüm 3B buket katmanlarını (pelür + yeşillik + çiçek kubbesi + kraft külah + saten fiyonk) derler."""
        flower_count = int(self.params["flower_count"])
        spread = float(self.params["bouquet_spread"])
        greenery = float(self.params["greenery_amount"])
        paper_style = str(self.params["paper_style"])
        ribbon_color = str(self.params["ribbon_color"])

        rng = np.random.default_rng(7070)

        pos_all, col_all, tang_all, sz_all = [], [], [], []

        # 1. Kâğıt (iç pelür + kraft külah + sap tutacağı)
        p_pos, p_col, p_tg, p_sz = self._build_paper_wrap(paper_style, spread, rng)
        pos_all.append(p_pos)
        col_all.append(p_col)
        tang_all.append(p_tg)
        sz_all.append(p_sz)

        # 2. Botanik Yeşillik
        if greenery > 0.02:
            g_pos, g_col, g_tg, g_sz = self._build_greenery_layer(greenery, spread, rng)
            if g_pos.shape[0] > 0:
                pos_all.append(g_pos)
                col_all.append(g_col)
                tang_all.append(g_tg)
                sz_all.append(g_sz)

        # 3. Saten Kurdele ve Çift Kuyruklu Fiyonk
        r_pos, r_col, r_tg, r_sz = self._build_satin_bow(ribbon_color, rng)
        pos_all.append(r_pos)
        col_all.append(r_col)
        tang_all.append(r_tg)
        sz_all.append(r_sz)

        # 4. Kullanıcının Gerçek Çiçeğinden Yüksek Çözünürlüklü 3B Çiçek Kubbesi (ayrı VAO!)
        flower_verts = self._build_flower_meshes(image, flower_count, spread, rng)
        if self._flower_vao is not None:
            self._flower_vao.release()
            self._flower_vao = None
        if self._flower_vbo is not None:
            self._flower_vbo.release()
            self._flower_vbo = None
        if flower_verts.shape[0] > 0 and self._flower_prog is not None:
            self._flower_vbo = ctx.buffer(flower_verts.tobytes())
            self._flower_vao = ctx.vertex_array(
                self._flower_prog,
                [(self._flower_vbo, "3f 2f 2f 2f 4f", "aPos", "aImgUv", "aLocalUv", "aShadeSoft", "aRandom")],
            )
            self._flower_vertex_count = int(flower_verts.shape[0])
        else:
            self._flower_vertex_count = 0

        all_pos = np.vstack(pos_all).astype(np.float32)
        all_col = np.vstack(col_all).astype(np.float32)
        all_tg = np.vstack(tang_all).astype(np.float32)
        all_sz = np.vstack(sz_all).astype(np.float32)

        n = all_pos.shape[0]
        if n == 0:
            self._vertex_count = 0
            self._geometry_dirty = False
            return

        # Arkadan öne yumuşak ön sıralama (+ GPU DEPTH_TEST tam 3B doğruluk sağlar)
        order = np.argsort(all_pos[:, 2] + rng.uniform(-0.015, 0.015, size=n).astype(np.float32))
        all_pos = all_pos[order]
        all_col = all_col[order]
        all_tg = all_tg[order]
        all_sz = all_sz[order]

        rand4 = rng.random((n, 4), dtype=np.float32)
        locals_quad = np.array(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            dtype=np.float32,
        )

        # (N, 6, 17): aPos(3) aColor(3) aTangent(3) aLocal(2) aSizeKind(2) aRandom(4)
        verts = np.empty((n, 6, 17), dtype=np.float32)
        verts[:, :, 0:3] = all_pos[:, None, :]
        verts[:, :, 3:6] = all_col[:, None, :]
        verts[:, :, 6:9] = all_tg[:, None, :]
        verts[:, :, 9:11] = locals_quad[None, :, :]
        verts[:, :, 11:13] = all_sz[:, None, :]
        verts[:, :, 13:17] = rand4[:, None, :]

        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None

        self._vbo = ctx.buffer(np.ascontiguousarray(verts.reshape(-1, 17)).tobytes())
        self._vao = ctx.vertex_array(
            self._program,
            [(self._vbo, "3f 3f 3f 2f 2f 4f", "aPos", "aColor", "aTangent", "aLocal", "aSizeKind", "aRandom")],
        )
        self._vertex_count = n * 6
        self._last_geo_key = (flower_count, spread, greenery, paper_style, ribbon_color)
        self._geometry_dirty = False

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("bouquet_kokina.vert"),
            fragment_shader=self.load_shader_source("bouquet_kokina.frag"),
        )
        self._flower_prog = ctx.program(
            vertex_shader=self.load_shader_source("bouquet_flower.vert"),
            fragment_shader=self.load_shader_source("bouquet_flower.frag"),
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
        self._cached_image = image
        self._rebuild_bouquet(ctx, image)

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if self._cached_image is None or self._program is None:
            return

        geo_key = (
            int(self.params["flower_count"]),
            float(self.params["bouquet_spread"]),
            float(self.params["greenery_amount"]),
            str(self.params["paper_style"]),
            str(self.params["ribbon_color"]),
        )
        if self._geometry_dirty or self._vao is None or geo_key != self._last_geo_key:
            self._rebuild_bouquet(ctx, self._cached_image)

        if self._vao is None or self._vertex_count <= 0:
            return

        prog = self._program
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uIntro", float(state.intro))
        self.set_uniform_if_present(prog, "uIntroMode", int(state.intro_mode))
        self.set_uniform_if_present(
            prog, "uResolution", (float(state.resolution[0]), float(state.resolution[1]))
        )

        self.set_uniform_if_present(prog, "uStrokeLength", float(self.params["stroke_length"]))
        self.set_uniform_if_present(prog, "uSwayStrength", float(self.params["sway_strength"]))
        self.set_uniform_if_present(prog, "uBrightness", float(self.params["brightness"]))

        self.set_uniform_if_present(prog, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(prog, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(prog, "uMouseRadius", 0.30)
        self.set_uniform_if_present(prog, "uMouseForce", float(self.params["mouse_force"]))

        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(prog, "uAudioTreble", float(state.audio_treble))

        # Gerçek 3B Z-buffer derinlik testi + alfa harmanlama!
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.depth_func = "<"
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        # 1. Buket kâğıdı, pelür, yeşillik ve saten fiyonk
        self._vao.render(moderngl.TRIANGLES, vertices=self._vertex_count)

        # 2. Kullanıcının gerçek çiçeğinden yüksek çözünürlüklü 3B çiçek kubbesi
        if (
            self._flower_prog is not None
            and self._flower_vao is not None
            and self._flower_vertex_count > 0
            and state.image_texture is not None
        ):
            state.image_texture.use(location=0)
            fp = self._flower_prog
            self.set_uniform_if_present(fp, "uMVP", state.mvp.T.tobytes())
            self.set_uniform_if_present(fp, "uImageTex", 0)
            self.set_uniform_if_present(fp, "uTime", float(state.time))
            self.set_uniform_if_present(fp, "uIntro", float(state.intro))
            self.set_uniform_if_present(fp, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(fp, "uSwayStrength", float(self.params["sway_strength"]))
            self.set_uniform_if_present(fp, "uBrightness", float(self.params["brightness"]))
            self.set_uniform_if_present(fp, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(fp, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(fp, "uMouseRadius", 0.30)
            self.set_uniform_if_present(fp, "uMouseForce", float(self.params["mouse_force"]))
            self.set_uniform_if_present(fp, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(fp, "uAudioMid", float(state.audio_mid))
            self.set_uniform_if_present(fp, "uAudioTreble", float(state.audio_treble))
            self._flower_vao.render(moderngl.TRIANGLES, vertices=self._flower_vertex_count)

        ctx.disable(moderngl.DEPTH_TEST)

    def release(self) -> None:
        for obj in (
            self._vao,
            self._vbo,
            self._program,
            self._flower_vao,
            self._flower_vbo,
            self._flower_prog,
        ):
            if obj is not None:
                obj.release()
        self._vao = None
        self._vbo = None
        self._program = None
        self._flower_vao = None
        self._flower_vbo = None
        self._flower_prog = None
        self._cached_image = None
        self._initialized = False
