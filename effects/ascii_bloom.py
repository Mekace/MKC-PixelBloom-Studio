"""Faz 5 Efekt 9: 3D ASCII Çiçek & Sanat — Gerçek 3B Açılan Çiçek Bahçesi + Görselden 3B ASCII Kabartma."""

from __future__ import annotations

import math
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
    "/usr/share/fonts/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)

# İnce, zarif teknik/terminal ASCII karakter havuzu (render edilip gerçek mürekkep yoğunluğuna göre sıralanır)
ASCII_CANDIDATE_CHARS: str = " .'`^,:;~-_!/\\|()<>[]{}rcvjtuxzn=+*#@"

# (petal_dark, petal_mid, petal_bright, stem_dark, stem_bright, pollen_a, pollen_b)
ASCII_PALETTES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "midnight_blue": (
        (0.025, 0.085, 0.42),
        (0.110, 0.370, 1.00),
        (0.460, 0.760, 1.00),
        (0.035, 0.200, 0.13),
        (0.200, 0.580, 0.38),
        (0.240, 0.540, 1.00),
        (0.680, 0.880, 1.00),
    ),
    "burnt_orange": (
        (0.28, 0.05, 0.01),
        (0.88, 0.34, 0.04),
        (1.00, 0.78, 0.48),
        (0.06, 0.16, 0.10),
        (0.24, 0.46, 0.28),
        (0.96, 0.44, 0.12),
        (1.00, 0.86, 0.64),
    ),
    "crimson": (
        (0.26, 0.02, 0.07),
        (0.88, 0.10, 0.26),
        (1.00, 0.56, 0.68),
        (0.04, 0.16, 0.10),
        (0.18, 0.46, 0.30),
        (0.96, 0.22, 0.42),
        (1.00, 0.74, 0.82),
    ),
    "emerald": (
        (0.02, 0.18, 0.09),
        (0.08, 0.78, 0.42),
        (0.52, 1.00, 0.76),
        (0.02, 0.12, 0.10),
        (0.12, 0.40, 0.32),
        (0.18, 0.90, 0.50),
        (0.72, 1.00, 0.86),
    ),
    "gold_violet": (
        (0.14, 0.03, 0.32),
        (0.54, 0.18, 0.94),
        (1.00, 0.80, 0.40),
        (0.05, 0.16, 0.14),
        (0.20, 0.46, 0.38),
        (0.74, 0.38, 1.00),
        (1.00, 0.86, 0.52),
    ),
}

# Bahçedeki çiçeklerin ferah 3B kompozisyon düzeni (ana çiçek nefes alır, yan çiçekler derinlik katar):
# (tip_x, tip_y, tip_z, base_x, base_y, base_z, scale, yaw, pitch, roll, delay)
GARDEN_FLOWER_SLOTS: tuple[tuple[float, ...], ...] = (
    # 0: Merkez Hero Çiçek (Önde, net, kameraya bakan görkemli ana yıldız)
    (0.00, 0.12, 0.26, 0.18, -1.28, -0.04, 0.58, -0.04, 1.30, 0.04, 0.00),
    # 1: Sağ Derin Eşlikçi (Kenardan çerçeveler, kamera gezintisinde öne gelir)
    (1.06, -0.18, -0.24, 0.62, -1.34, -0.46, 0.44, 0.38, 1.18, -0.14, 0.10),
    # 2: Sol Derin Eşlikçi
    (-1.08, -0.22, -0.30, -0.66, -1.34, -0.50, 0.44, -0.40, 1.20, 0.14, 0.13),
    # 3: Sağ Alt Ön Çiçek
    (0.72, -0.80, 0.06, 0.38, -1.46, -0.16, 0.34, 0.26, 1.22, -0.10, 0.16),
    # 4: Sol Üst Uzak Çiçek (Hero taç siluetine değmeden üst sol derinlik)
    (-1.02, 0.84, -0.62, -0.62, -1.30, -0.78, 0.36, -0.26, 1.22, 0.08, 0.18),
    # 5: Sağ Üst Uzak Çiçek (Hero taç siluetine değmeden üst sağ derinlik)
    (1.06, 0.80, -0.66, 0.66, -1.30, -0.82, 0.35, 0.30, 1.20, -0.10, 0.21),
    # 6: Sol Alt Derin Çiçek
    (-0.76, -0.78, -0.14, -0.42, -1.44, -0.34, 0.34, -0.28, 1.18, 0.10, 0.19),
    # 7..10: Geniş Bahçe Katmanı (8-11 çiçek seçildiğinde)
    (1.48, 0.26, -0.74, 1.02, -1.34, -0.90, 0.40, 0.46, 1.14, -0.16, 0.23),
    (-1.46, 0.30, -0.70, -1.00, -1.34, -0.86, 0.40, -0.48, 1.16, 0.16, 0.24),
    (0.06, 1.16, -0.84, 0.02, -1.30, -0.98, 0.36, 0.04, 1.24, -0.04, 0.26),
    (-0.14, -1.00, -0.44, -0.06, -1.54, -0.60, 0.34, -0.08, 1.16, 0.06, 0.25),
)


def _find_mono_font() -> Optional[str]:
    for candidate in MONO_FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _make_rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def _make_rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def _make_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def _boost_saturation(rgb: np.ndarray, factor: float) -> np.ndarray:
    avg = float(np.mean(rgb))
    out = avg + (rgb - avg) * factor
    return np.clip(out, 0.0, 1.0)


def _extract_image_palette(image: ProcessedImage) -> tuple[tuple[float, float, float], ...]:
    """Yüklenen görselin canlı ön plan renklerinden 3 kademeli çiçek ASCII paleti çıkarır."""
    rgba = image.rgba_image
    mask = rgba[:, :, 3] > 40
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0

    fg = rgb[mask] if int(np.count_nonzero(mask)) > 120 else rgb.reshape(-1, 3)
    lums = 0.299 * fg[:, 0] + 0.587 * fg[:, 1] + 0.114 * fg[:, 2]
    vivid_mask = lums > 0.08
    if int(np.count_nonzero(vivid_mask)) > 80:
        fg = fg[vivid_mask]
        lums = lums[vivid_mask]

    # Doygun piksel ağırlığı (gri arka plan kalıntılarını eleyip ana çiçek rengini yakalar)
    cmax = np.max(fg, axis=1)
    cmin = np.min(fg, axis=1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    if int(np.count_nonzero(sat > 0.18)) > 60:
        fg_sat = fg[sat > 0.18]
        lums_sat = lums[sat > 0.18]
    else:
        fg_sat = fg
        lums_sat = lums

    order = np.argsort(lums_sat)
    n = len(order)
    c_dark = fg_sat[order[int(n * 0.20)]]
    c_mid = fg_sat[order[int(n * 0.56)]]
    c_bright = fg_sat[order[min(n - 1, int(n * 0.90))]]

    # Karanlık gölgeyi zenginleştir, orta tonu doygunlaştır, parlamayı aydınlat
    petal_dark = _boost_saturation(c_dark * 0.65, 1.35)
    if float(np.max(petal_dark)) < 0.14:
        petal_dark = np.clip(c_mid * 0.35, 0.04, 0.45)

    petal_mid = _boost_saturation(c_mid, 1.32)
    mid_max = float(np.max(petal_mid))
    if mid_max < 0.72 and mid_max > 1e-3:
        petal_mid = np.clip(petal_mid * (0.88 / mid_max), 0.0, 1.0)

    petal_bright = _boost_saturation(c_bright * 0.65 + np.array([0.35, 0.35, 0.35], dtype=np.float32), 1.12)
    petal_bright = np.clip(petal_bright, 0.45, 1.0)

    # Sap ve yaprak için kontrastlı derin botanik zümrüt yeşili
    stem_dark = (0.04, 0.21, 0.14)
    stem_bright = (0.22, 0.58, 0.38)
    pollen_a = tuple(float(x) for x in np.clip(petal_mid * 1.05, 0.15, 1.0))
    pollen_b = tuple(float(x) for x in np.clip(petal_bright * 1.08, 0.50, 1.0))

    return (
        tuple(float(x) for x in petal_dark),
        tuple(float(x) for x in petal_mid),
        tuple(float(x) for x in petal_bright),
        stem_dark,
        stem_bright,
        pollen_a,
        pollen_b,
    )


def _eval_cubic_bezier(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: float
) -> tuple[np.ndarray, np.ndarray]:
    u = 1.0 - t
    pos = (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3
    tan = 3.0 * (u**2) * (p1 - p0) + 6.0 * u * t * (p2 - p1) + 3.0 * (t**2) * (p3 - p2)
    nrm = float(np.linalg.norm(tan))
    if nrm < 1e-6:
        tan = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        tan = tan / nrm
    return pos.astype(np.float32), tan.astype(np.float32)


def _append_petal_template(
    length: float, width: float, cup: float, seg_u: int = 5, seg_v: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dahlia / lotus tarzı sivri uçlu, hafif çukur 3B yaprak üçgen şablonu üretir."""
    grid_pos = np.zeros((seg_u + 1, seg_v + 1, 3), dtype=np.float32)
    grid_uv = np.zeros((seg_u + 1, seg_v + 1, 2), dtype=np.float32)

    for iu in range(seg_u + 1):
        u = iu / float(seg_u)
        # Dahlia yaprak genişlik profili: tabanda dar, gövdede dolgun, uçta zarif sivri
        w_profile = (math.sin(math.pi * (u ** 0.76)) ** 0.78) * (1.0 - 0.10 * u)
        if iu == 0:
            w_profile = 0.16
        elif iu == seg_u:
            w_profile = 0.0
        half_w = width * 0.5 * w_profile
        # Boyuna hafif doğal kemer
        arch_z = math.sin(math.pi * u) * length * 0.10 - (u * u) * length * 0.05

        for iv in range(seg_v + 1):
            v = -1.0 + 2.0 * (iv / float(seg_v))  # [-1, +1]
            x = v * half_w
            y = u * length
            # V-çukur kaşık kesiti + orta damar sırtı (3B ASCII gölge kontrastı için)
            cup_z = -cup * length * (1.0 - v * v) * math.sin(math.pi * u)
            ridge_z = cup * length * 0.22 * math.exp(-v * v * 12.0) * math.sin(math.pi * u)
            z = arch_z + cup_z + ridge_z
            grid_pos[iu, iv] = (x, y, z)
            grid_uv[iu, iv] = (u, v)

    # Analitik sonlu fark normalleri
    grid_nrm = np.zeros_like(grid_pos)
    for iu in range(seg_u + 1):
        iu0, iu1 = max(0, iu - 1), min(seg_u, iu + 1)
        for iv in range(seg_v + 1):
            iv0, iv1 = max(0, iv - 1), min(seg_v, iv + 1)
            du = grid_pos[iu1, iv] - grid_pos[iu0, iv]
            dv = grid_pos[iu, iv1] - grid_pos[iu, iv0]
            # du = +Y (uzunluk), dv = +X (genişlik) -> cross(dv, du) = +Z (dışa/yukarı bakan normal)
            n = np.cross(dv, du)
            ln = float(np.linalg.norm(n))
            if ln < 1e-6:
                n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            else:
                n = n / ln
            grid_nrm[iu, iv] = n

    tris_pos: list[np.ndarray] = []
    tris_nrm: list[np.ndarray] = []
    tris_u: list[float] = []
    tris_v: list[float] = []
    for iu in range(seg_u):
        for iv in range(seg_v):
            p00, p10 = grid_pos[iu, iv], grid_pos[iu + 1, iv]
            p01, p11 = grid_pos[iu, iv + 1], grid_pos[iu + 1, iv + 1]
            n00, n10 = grid_nrm[iu, iv], grid_nrm[iu + 1, iv]
            n01, n11 = grid_nrm[iu, iv + 1], grid_nrm[iu + 1, iv + 1]
            uv00, uv10 = grid_uv[iu, iv], grid_uv[iu + 1, iv]
            uv01, uv11 = grid_uv[iu, iv + 1], grid_uv[iu + 1, iv + 1]

            # Üçgen 1
            tris_pos.extend((p00, p01, p11))
            tris_nrm.extend((n00, n01, n11))
            tris_u.extend((float(uv00[0]), float(uv01[0]), float(uv11[0])))
            tris_v.extend((float(uv00[1]), float(uv01[1]), float(uv11[1])))
            # Üçgen 2
            tris_pos.extend((p00, p11, p10))
            tris_nrm.extend((n00, n11, n10))
            tris_u.extend((float(uv00[0]), float(uv11[0]), float(uv10[0])))
            tris_v.extend((float(uv00[1]), float(uv11[1]), float(uv10[1])))

    return (
        np.asarray(tris_pos, dtype=np.float32),
        np.asarray(tris_nrm, dtype=np.float32),
        np.asarray(tris_u, dtype=np.float32),
        np.asarray(tris_v, dtype=np.float32),
    )


def _build_garden_mesh(flower_count: int) -> np.ndarray:
    """Çok katmanlı açılan 3B çiçek bahçesi (saplar + yapraklar + dahlia taçları) vertex tamponu."""
    rng = np.random.default_rng(4207)
    chunks: list[np.ndarray] = []

    # 6 konsantrik dahlia taç halkası: (yaprak_sayısı, uzunluk, genişlik, açık_eğim_rad, ring_t)
    ring_specs: tuple[tuple[int, float, float, float, float], ...] = (
        (16, 1.00, 0.37, 1.44, 0.00),
        (14, 0.90, 0.34, 1.22, 0.18),
        (13, 0.78, 0.31, 0.98, 0.38),
        (11, 0.64, 0.28, 0.74, 0.58),
        (9, 0.49, 0.24, 0.48, 0.78),
        (6, 0.34, 0.20, 0.25, 0.96),
    )

    # Her halka için temel yaprak şablonlarını bir kez oluştur (hızlı ve temiz)
    ring_templates = [
        _append_petal_template(length=r[1], width=r[2], cup=0.12, seg_u=5, seg_v=4)
        for r in ring_specs
    ]
    leaf_template = _append_petal_template(length=1.0, width=0.42, cup=0.09, seg_u=5, seg_v=4)

    count = max(1, min(len(GARDEN_FLOWER_SLOTS), int(flower_count)))
    golden_offset = 2.39996323  # Altın açı (radyan)

    for f_idx in range(count):
        tx, ty, tz, bx, by, bz, scale, yaw, pitch, roll, delay = GARDEN_FLOWER_SLOTS[f_idx]
        seed = float(rng.uniform(0.05, 0.98))

        p0 = np.array([bx, by, bz], dtype=np.float32)
        p3 = np.array([tx, ty, tz], dtype=np.float32)
        bend_x = float(rng.uniform(-0.14, 0.14))
        bend_z = float(rng.uniform(-0.10, 0.10))
        p1 = p0 * 0.66 + p3 * 0.34 + np.array([bend_x, 0.12, bend_z], dtype=np.float32)
        p2 = p0 * 0.30 + p3 * 0.70 + np.array([-bend_x * 0.6, 0.08, -bend_z * 0.5], dtype=np.float32)

        # --- 1. EĞRİ 3B SAP (Tapered Bezier Tube) ---
        stem_segs = 18
        stem_sides = 7
        stem_rings: list[tuple[np.ndarray, np.ndarray, float]] = []
        ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        for iseg in range(stem_segs + 1):
            t = iseg / float(stem_segs)
            cpos, ctan = _eval_cubic_bezier(p0, p1, p2, p3, t)
            side_a = np.cross(ctan, ref_up)
            if float(np.linalg.norm(side_a)) < 1e-4:
                side_a = np.cross(ctan, np.array([1.0, 0.0, 0.0], dtype=np.float32))
            side_a = side_a / max(float(np.linalg.norm(side_a)), 1e-6)
            side_b = np.cross(ctan, side_a)
            radius = scale * (0.044 * (1.0 - 0.35 * t))

            ring_pts = np.zeros((stem_sides, 3), dtype=np.float32)
            ring_nrms = np.zeros((stem_sides, 3), dtype=np.float32)
            for k in range(stem_sides):
                ang = (2.0 * math.pi * k) / stem_sides
                nrm = math.cos(ang) * side_a + math.sin(ang) * side_b
                ring_pts[k] = (cpos - p0) + nrm * radius
                ring_nrms[k] = nrm
            stem_rings.append((ring_pts, ring_nrms, t))

        stem_verts = np.zeros((stem_segs * stem_sides * 6, 20), dtype=np.float32)
        vi = 0
        for iseg in range(stem_segs):
            r0_p, r0_n, t0 = stem_rings[iseg]
            r1_p, r1_n, t1 = stem_rings[iseg + 1]
            for k in range(stem_sides):
                kn = (k + 1) % stem_sides
                tri_data = (
                    (r0_p[k], r0_n[k], t0, 0.0),
                    (r0_p[kn], r0_n[kn], t0, 1.0),
                    (r1_p[kn], r1_n[kn], t1, 1.0),
                    (r0_p[k], r0_n[k], t0, 0.0),
                    (r1_p[kn], r1_n[kn], t1, 1.0),
                    (r1_p[k], r1_n[k], t1, 0.0),
                )
                for lp, ln, gt, vv in tri_data:
                    stem_verts[vi, 0:3] = lp
                    stem_verts[vi, 3:6] = ln
                    stem_verts[vi, 6:9] = p0
                    stem_verts[vi, 9:12] = (1.0, gt, seed)
                    stem_verts[vi, 12:16] = (0.0, 0.0, 0.0, gt)
                    stem_verts[vi, 16:20] = (delay, gt, vv * 2.0 - 1.0, seed)
                    vi += 1
        chunks.append(stem_verts)

        # --- 2. BOTANİK YAPRAKLAR (Sap Boyunca Sağlı-Sollu Zarif Açılan) ---
        leaf_nodes = (0.28, 0.44, 0.60, 0.74) if f_idx < 3 else (0.34, 0.56, 0.72)
        lp_base, ln_base, lu_base, lv_base = leaf_template
        n_lv = len(lp_base)
        for li, node_t in enumerate(leaf_nodes):
            node_pos, _ = _eval_cubic_bezier(p0, p1, p2, p3, node_t)
            # Sağ ve sola dönüşümlü uzanan botanik yaprak açıları (±pi/2 civarı, kameraya düz üçgen olmaz)
            side_sign = 1.0 if ((li + f_idx) % 2 == 0) else -1.0
            leaf_len = scale * float(rng.uniform(0.50, 0.72)) * (1.10 - node_t * 0.24)
            leaf_yaw = side_sign * float(rng.uniform(1.18, 1.75))
            leaf_pitch = float(rng.uniform(0.92, 1.24))

            lv_arr = np.zeros((n_lv, 20), dtype=np.float32)
            lv_arr[:, 0:3] = lp_base * leaf_len
            lv_arr[:, 3:6] = ln_base
            lv_arr[:, 6:9] = node_pos
            lv_arr[:, 9:12] = (leaf_yaw, leaf_pitch, node_t)
            lv_arr[:, 12:16] = (1.0, leaf_yaw, leaf_pitch, node_t)
            lv_arr[:, 16] = delay
            lv_arr[:, 17] = lu_base
            lv_arr[:, 18] = lv_base
            lv_arr[:, 19] = seed
            chunks.append(lv_arr)

        # --- 3. 6 KATMANLI AÇILAN 3B DAHLIA TAÇ YAPRAKLARI ---
        # Çiçek merkezi (tip) üzerinde her halka kademeli yerleşir
        head_axis = (yaw, pitch, roll)
        for r_idx, (p_cnt, _r_len, _r_w, open_pitch, ring_t) in enumerate(ring_specs):
            tp, tn, tu, tv = ring_templates[r_idx]
            nv = len(tp)
            # Her halkayı küçük bir merkez yarıçapı ve hafif yükseklik ofseti ile yerleştir
            ring_rad = scale * (0.095 * (1.0 - ring_t * 0.75))
            ring_y = scale * (0.045 * ring_t)

            for pi in range(p_cnt):
                az = (2.0 * math.pi * pi) / p_cnt + r_idx * golden_offset * 0.5 + seed * 1.5
                az += float(rng.uniform(-0.045, 0.045))
                p_scale = scale * float(rng.uniform(0.95, 1.06))
                p_open = open_pitch + float(rng.uniform(-0.05, 0.05))

                pv = np.zeros((nv, 20), dtype=np.float32)
                pv[:, 0:3] = tp * p_scale
                # Petal local +Y boyunca hafif taban ofseti + dışa radyal ofset
                pv[:, 1] += ring_y
                pv[:, 2] += ring_rad
                pv[:, 3:6] = tn
                pv[:, 6:9] = p3
                pv[:, 9:12] = head_axis
                pv[:, 12] = 2.0  # partType = petal
                pv[:, 13] = az
                pv[:, 14] = p_open
                pv[:, 15] = ring_t
                pv[:, 16] = delay
                pv[:, 17] = tu
                pv[:, 18] = tv
                pv[:, 19] = seed
                chunks.append(pv)

        # --- 4. PARLAK MERKEZ ÇİÇEK KALBİ (STAMEN CORE) ---
        stamen_tp, stamen_tn, stamen_tu, stamen_tv = _append_petal_template(
            length=0.20, width=0.14, cup=0.08, seg_u=3, seg_v=2
        )
        snv = len(stamen_tp)
        for si in range(7):
            az = (2.0 * math.pi * si) / 7.0 + seed * 3.0
            sv = np.zeros((snv, 20), dtype=np.float32)
            sv[:, 0:3] = stamen_tp * scale
            sv[:, 1] += scale * 0.05
            sv[:, 3:6] = stamen_tn
            sv[:, 6:9] = p3
            sv[:, 9:12] = head_axis
            sv[:, 12] = 3.0  # partType = stamen heart
            sv[:, 13] = az
            sv[:, 14] = 0.14
            sv[:, 15] = 1.0
            sv[:, 16] = delay
            sv[:, 17] = stamen_tu
            sv[:, 18] = stamen_tv
            sv[:, 19] = seed
            chunks.append(sv)

    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def _build_relief_grid_mesh(cols: int = 148, rows: int = 148) -> np.ndarray:
    """Görselden 3B ASCII kabartma modu için yüksek çözünürlüklü 2B UV üçgen ızgarası."""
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
    out = np.empty((n * 6, 2), dtype=np.float32)
    out[0::6, 0], out[0::6, 1] = u00, v00
    out[1::6, 0], out[1::6, 1] = u10, v10
    out[2::6, 0], out[2::6, 1] = u11, v11
    out[3::6, 0], out[3::6, 1] = u00, v00
    out[4::6, 0], out[4::6, 1] = u11, v11
    out[5::6, 0], out[5::6, 1] = u01, v01
    return np.ascontiguousarray(out, dtype=np.float32)


def _build_pollen_particles(count: int = 340) -> np.ndarray:
    """Çiçeklerin etrafında süzülen 3B parlayan polen / ateşböceği noktaları."""
    rng = np.random.default_rng(9091)
    data = np.zeros((count, 7), dtype=np.float32)
    data[:, 0] = rng.uniform(-1.35, 1.35, size=count)   # x
    data[:, 1] = rng.uniform(-1.25, 1.25, size=count)   # y
    data[:, 2] = rng.uniform(-0.85, 0.75, size=count)   # z
    data[:, 3] = rng.uniform(0.0, 6.2831, size=count)   # phase
    data[:, 4] = rng.uniform(0.55, 1.55, size=count)    # speed
    data[:, 5] = rng.uniform(0.65, 1.75, size=count)    # size
    data[:, 6] = rng.uniform(0.0, 1.0, size=count)      # colorMix
    return np.ascontiguousarray(data, dtype=np.float32)


class AsciiBloomEffect(BaseEffect):
    """GPU hızlandırmalı 3B açılan ASCII çiçek bahçesi ve görselden 3B ASCII kabartma efekti."""

    effect_id = "ascii_bloom"
    display_name = "3D ASCII Çiçek & Sanat"
    description = (
        "Gerçek 3B açılan ASCII çiçek bahçesi (sap, yaprak, çok katmanlı taç ve kamera gezintisi) "
        "veya yüklenen herhangi bir görselden 3B kabartmalı ASCII sanat üretir."
    )

    def __init__(self) -> None:
        super().__init__()
        self._garden_prog: Optional[moderngl.Program] = None
        self._relief_prog: Optional[moderngl.Program] = None
        self._post_prog: Optional[moderngl.Program] = None
        self._trail_prog: Optional[moderngl.Program] = None
        self._blit_prog: Optional[moderngl.Program] = None
        self._pollen_prog: Optional[moderngl.Program] = None

        self._quad_vbo: Optional[moderngl.Buffer] = None
        self._post_vao: Optional[moderngl.VertexArray] = None
        self._trail_vao: Optional[moderngl.VertexArray] = None
        self._blit_vao: Optional[moderngl.VertexArray] = None

        self._garden_vbo: Optional[moderngl.Buffer] = None
        self._garden_vao: Optional[moderngl.VertexArray] = None
        self._garden_vertex_count: int = 0
        self._built_flower_count: int = -1

        self._relief_vbo: Optional[moderngl.Buffer] = None
        self._relief_vao: Optional[moderngl.VertexArray] = None
        self._relief_vertex_count: int = 0

        self._pollen_vbo: Optional[moderngl.Buffer] = None
        self._pollen_vao: Optional[moderngl.VertexArray] = None
        self._pollen_count: int = 0

        self._atlas_tex: Optional[moderngl.Texture] = None
        self._glyph_count: int = 1
        self._glyph_aspect: float = 0.62

        # İç FBO'lar: 2x2 süper-örnekli 3B ızgara + tam çözünürlüklü ASCII + Ping-Pong Trail
        self._grid_size: tuple[int, int] = (0, 0)
        self._grid_tex: Optional[moderngl.Texture] = None
        self._grid_depth: Optional[moderngl.Renderbuffer] = None
        self._grid_fbo: Optional[moderngl.Framebuffer] = None

        self._screen_size: tuple[int, int] = (0, 0)
        self._ascii_tex: Optional[moderngl.Texture] = None
        self._ascii_fbo: Optional[moderngl.Framebuffer] = None
        self._trail_tex_a: Optional[moderngl.Texture] = None
        self._trail_fbo_a: Optional[moderngl.Framebuffer] = None
        self._trail_tex_b: Optional[moderngl.Texture] = None
        self._trail_fbo_b: Optional[moderngl.Framebuffer] = None
        self._trail_flip: bool = False
        self._trail_valid: bool = False
        self._last_time: float = -1.0

        self._image_palette: tuple[tuple[float, float, float], ...] = ASCII_PALETTES["midnight_blue"]

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="scene_mode",
                label="ASCII Sahne Modu",
                param_type="choice",
                default="garden",
                choices=(
                    ("garden", "3D Açan Çiçek Bahçesi"),
                    ("breathing_photo", "Nefes Alan ASCII Fotoğraf"),
                    ("image_relief", "Görselden 3D ASCII Kabartma"),
                ),
                tooltip="3B açılan çiçek bahçesi, çift ışıklı nefes alan ASCII fotoğraf veya 3B kabartma ASCII.",
            ),
            ParamSpec(
                key="color_palette",
                label="Renk Paleti",
                param_type="choice",
                default="midnight_blue",
                choices=(
                    ("midnight_blue", "Gece Mavisi (Midnight Blue)"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Amber"),
                    ("crimson", "Kızıl Gece"),
                    ("emerald", "Zümrüt Terminal"),
                    ("gold_violet", "Altın & Mor"),
                ),
                tooltip="ASCII çiçeklerinin ve parıltısının renk paleti ('Görselin Renkleri' yüklenen fotoğrafa uyum sağlar).",
            ),
            ParamSpec(
                key="cell_size",
                label="Karakter Boyutu",
                param_type="int",
                default=8,
                min_val=5,
                max_val=22,
                step=1,
                decimals=0,
                unit="px",
                tooltip="Her ASCII karakter hücresinin yüksekliği (küçük = ultra ince detay, büyük = retro terminal).",
            ),
            ParamSpec(
                key="flower_count",
                label="Bahçe Çiçek Sayısı",
                param_type="int",
                default=7,
                min_val=1,
                max_val=11,
                step=1,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="3D Açan Çiçek Bahçesi modundaki açılan çiçek sayısı.",
            ),
            ParamSpec(
                key="bloom_speed",
                label="Açılma & Salınım Hızı",
                param_type="float",
                default=1.00,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Yaprakların nefes alma, rüzgar salınımı ve polen akış hızı.",
            ),
            ParamSpec(
                key="camera_tour",
                label="3D Kamera Gezintisi",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=1.60,
                step=0.05,
                decimals=2,
                tooltip="Çiçekler açıldıktan sonra 3B bahçe içinde süzülen sinematik kamera hareketi (0 = sabit).",
            ),
            ParamSpec(
                key="trail_amount",
                label="Fosfor İz (Trail)",
                param_type="float",
                default=0.45,
                min_val=0.0,
                max_val=0.88,
                step=0.02,
                decimals=2,
                tooltip="Hareket eden ASCII karakterlerin bıraktığı yumuşak fosfor izi.",
            ),
            ParamSpec(
                key="pollen_amount",
                label="Uçuşan Işık Polenleri",
                param_type="float",
                default=0.90,
                min_val=0.0,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="3B uzayda çiçeklerin etrafında süzülen parlak ışık poleni noktaları.",
            ),
            ParamSpec(
                key="depth_scale",
                label="3D Derinlik / Taç Kıvrımı",
                param_type="float",
                default=0.60,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Taç yapraklarının dışa açılma/kıvrılma derinliği veya görselin 3B kabartma şiddeti.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık & Kontrast",
                param_type="float",
                default=1.48,
                min_val=0.50,
                max_val=2.60,
                step=0.05,
                decimals=2,
                tooltip="ASCII karakterlerinin parlaklık ve kontrast çarpanı.",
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
                tooltip="Parlak ASCII kenarları ve polenler etrafındaki atmosferik hale.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Açılış (Çiçeklenme) Süresi",
                param_type="float",
                default=4.6,
                min_val=1.5,
                max_val=10.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Sapların uzaması ve çiçeklerin tomurcuktan tam açılmasına kadar geçen süre.",
            ),
        ]

    def set_param(self, key: str, value) -> None:
        prev = self.params.get(key)
        super().set_param(key, value)
        if self.params.get(key) != prev and key in (
            "scene_mode",
            "color_palette",
            "cell_size",
            "flower_count",
            "trail_amount",
        ):
            self._trail_valid = False

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.48)

    # ------------------------------------------------------------------
    # Yoğunluğa Göre Sıralı Monospace ASCII Font Atlası
    # ------------------------------------------------------------------
    def _build_ascii_atlas(self, ctx: moderngl.Context) -> None:
        glyph_w, glyph_h = 32, 48
        self._glyph_aspect = glyph_w / float(glyph_h)
        font_path = _find_mono_font()
        font = ImageFont.truetype(font_path, 38) if font_path else ImageFont.load_default()

        # Her karakteri bağımsız çiz, gerçek piksel mürekkep yoğunluğunu ölç
        rendered: list[tuple[float, str, Image.Image]] = []
        seen: set[str] = set()
        for ch in ASCII_CANDIDATE_CHARS:
            if ch in seen:
                continue
            seen.add(ch)
            cell = Image.new("L", (glyph_w, glyph_h), 0)
            draw = ImageDraw.Draw(cell)
            if ch != " ":
                bbox = draw.textbbox((0, 0), ch, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                x = (glyph_w - tw) * 0.5 - bbox[0]
                y = (glyph_h - th) * 0.5 - bbox[1]
                draw.text((x, y), ch, fill=255, font=font)
            arr = np.asarray(cell, dtype=np.float32) / 255.0
            ink = float(arr.mean())
            rendered.append((ink, ch, cell))

        # Boşluk (ink == 0) 0. indekste, geri kalanlar artan görsel yoğunlukta sıralı
        rendered.sort(key=lambda item: (0.0 if item[1] == " " else 1.0, item[0]))

        # Çakışan çok benzer yoğunlukları yumuşakça koruyup tek yatay şerit dokuda birleştir
        n = len(rendered)
        strip = Image.new("L", (glyph_w * n, glyph_h), 0)
        for idx, (_ink, _ch, cell) in enumerate(rendered):
            strip.paste(cell, (idx * glyph_w, 0))

        # OpenGL texture v=0 altta; shader içinde 1.0 - cellUV.y kullanıldığı için dikey çevirme gerekmez
        raw = np.ascontiguousarray(np.asarray(strip, dtype=np.uint8))
        if self._atlas_tex is not None:
            self._atlas_tex.release()
        self._atlas_tex = ctx.texture((glyph_w * n, glyph_h), 1, raw.tobytes())
        self._atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._atlas_tex.repeat_x = False
        self._atlas_tex.repeat_y = False
        self._glyph_count = n

    # ------------------------------------------------------------------
    # Başlatma ve Geometri Güncelleme
    # ------------------------------------------------------------------
    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return

        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._quad_vbo = ctx.buffer(quad.tobytes())

        fs_vert = self.load_shader_source("fullscreen.vert")
        self._garden_prog = ctx.program(
            vertex_shader=self.load_shader_source("ascii_garden.vert"),
            fragment_shader=self.load_shader_source("ascii_garden.frag"),
        )
        self._relief_prog = ctx.program(
            vertex_shader=self.load_shader_source("ascii_relief.vert"),
            fragment_shader=self.load_shader_source("ascii_relief.frag"),
        )
        self._post_prog = ctx.program(
            vertex_shader=fs_vert,
            fragment_shader=self.load_shader_source("ascii_post.frag"),
        )
        self._trail_prog = ctx.program(
            vertex_shader=fs_vert,
            fragment_shader=self.load_shader_source("ascii_trail.frag"),
        )
        self._blit_prog = ctx.program(
            vertex_shader=fs_vert,
            fragment_shader=self.load_shader_source("overlay_blit.frag"),
        )
        self._pollen_prog = ctx.program(
            vertex_shader=self.load_shader_source("ascii_pollen.vert"),
            fragment_shader=self.load_shader_source("ascii_pollen.frag"),
        )

        self._post_vao = ctx.vertex_array(self._post_prog, [(self._quad_vbo, "2f", "aPos")])
        self._trail_vao = ctx.vertex_array(self._trail_prog, [(self._quad_vbo, "2f", "aPos")])
        self._blit_vao = ctx.vertex_array(self._blit_prog, [(self._quad_vbo, "2f", "aPos")])

        # Görsel kabartma ızgarası
        relief_verts = _build_relief_grid_mesh(148, 148)
        self._relief_vbo = ctx.buffer(relief_verts.tobytes())
        self._relief_vao = ctx.vertex_array(self._relief_prog, [(self._relief_vbo, "2f", "aUV")])
        self._relief_vertex_count = len(relief_verts)

        # Uçuşan 3B polen noktaları
        pollen_verts = _build_pollen_particles(340)
        self._pollen_vbo = ctx.buffer(pollen_verts.tobytes())
        self._pollen_vao = ctx.vertex_array(
            self._pollen_prog, [(self._pollen_vbo, "3f 4f", "aBasePos", "aSeed")]
        )
        self._pollen_count = len(pollen_verts)

        self._build_ascii_atlas(ctx)
        self._rebuild_garden_vbo(ctx, int(self.params["flower_count"]))
        self._initialized = True

    def _rebuild_garden_vbo(self, ctx: moderngl.Context, flower_count: int) -> None:
        if self._garden_vao is not None:
            self._garden_vao.release()
            self._garden_vao = None
        if self._garden_vbo is not None:
            self._garden_vbo.release()
            self._garden_vbo = None

        verts = _build_garden_mesh(flower_count)
        self._garden_vbo = ctx.buffer(verts.tobytes())
        assert self._garden_prog is not None
        self._garden_vao = ctx.vertex_array(
            self._garden_prog,
            [
                (
                    self._garden_vbo,
                    "3f 3f 3f 3f 4f 4f",
                    "aLocalPos",
                    "aLocalNormal",
                    "aAnchor",
                    "aFlowerAxis",
                    "aMeta",
                    "aExtra",
                )
            ],
        )
        self._garden_vertex_count = len(verts)
        self._built_flower_count = flower_count
        self._geometry_dirty = False
        self._trail_valid = False

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        self._image_palette = _extract_image_palette(image)
        self._trail_valid = False

    # ------------------------------------------------------------------
    # Dahili FBO Yönetimi (2x2 Grid + ASCII + Ping-Pong Trail)
    # ------------------------------------------------------------------
    def _release_internal_fbos(self) -> None:
        for obj in (
            self._grid_fbo,
            self._grid_tex,
            self._grid_depth,
            self._ascii_fbo,
            self._ascii_tex,
            self._trail_fbo_a,
            self._trail_tex_a,
            self._trail_fbo_b,
            self._trail_tex_b,
        ):
            if obj is not None:
                obj.release()
        self._grid_fbo = None
        self._grid_tex = None
        self._grid_depth = None
        self._ascii_fbo = None
        self._ascii_tex = None
        self._trail_fbo_a = None
        self._trail_tex_a = None
        self._trail_fbo_b = None
        self._trail_tex_b = None
        self._grid_size = (0, 0)
        self._screen_size = (0, 0)
        self._trail_valid = False

    def _ensure_internal_fbos(
        self, ctx: moderngl.Context, screen_w: int, screen_h: int, cols: int, rows: int
    ) -> None:
        gw, gh = max(32, cols * 2), max(32, rows * 2)
        if self._grid_size != (gw, gh) or self._grid_fbo is None:
            for obj in (self._grid_fbo, self._grid_tex, self._grid_depth):
                if obj is not None:
                    obj.release()
            self._grid_tex = ctx.texture((gw, gh), 4, dtype="f2")
            self._grid_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._grid_tex.repeat_x = False
            self._grid_tex.repeat_y = False
            self._grid_depth = ctx.depth_renderbuffer((gw, gh))
            self._grid_fbo = ctx.framebuffer(
                color_attachments=[self._grid_tex],
                depth_attachment=self._grid_depth,
            )
            self._grid_size = (gw, gh)

        sw, sh = max(16, screen_w), max(16, screen_h)
        if self._screen_size != (sw, sh) or self._ascii_fbo is None:
            for obj in (
                self._ascii_fbo,
                self._ascii_tex,
                self._trail_fbo_a,
                self._trail_tex_a,
                self._trail_fbo_b,
                self._trail_tex_b,
            ):
                if obj is not None:
                    obj.release()

            def _make_hdr() -> tuple[moderngl.Texture, moderngl.Framebuffer]:
                tex = ctx.texture((sw, sh), 4, dtype="f2")
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = False
                tex.repeat_y = False
                return tex, ctx.framebuffer(color_attachments=[tex])

            self._ascii_tex, self._ascii_fbo = _make_hdr()
            self._trail_tex_a, self._trail_fbo_a = _make_hdr()
            self._trail_tex_b, self._trail_fbo_b = _make_hdr()
            self._screen_size = (sw, sh)
            self._trail_valid = False

    def _compute_tour_matrix(self, time_sec: float, scene_mode: str) -> np.ndarray:
        """Çiçekler açıldıktan sonra 3B bahçe içinde akıcı süzülen sinematik kamera dönüşümü."""
        tour_amp = float(self.params["camera_tour"])
        if tour_amp <= 0.001:
            return np.eye(4, dtype=np.float32)

        intro_dur = max(1.0, float(self.params["intro_duration"]))
        speed = 0.24 + float(self.params["bloom_speed"]) * 0.14
        # Açılışta çiçek tam karşıda açılır; ardından kamera bahçede zarifçe süzülmeye başlar
        tour_t = max(0.0, time_sec - intro_dur * 0.85)
        blend = _smoothstep(0.0, 2.8, tour_t) * tour_amp
        if blend <= 1e-4:
            return np.eye(4, dtype=np.float32)

        phase = tour_t * speed
        if scene_mode in ("image_relief", "breathing_photo"):
            scale_mul = 0.35 if scene_mode == "breathing_photo" else 1.0
            yaw = math.sin(phase) * 0.28 * blend * scale_mul
            pitch = math.sin(phase * 0.72 + 0.6) * 0.14 * blend * scale_mul
            tx = math.sin(phase * 0.6) * 0.08 * blend * scale_mul
            ty = math.cos(phase * 0.5) * 0.05 * blend * scale_mul
            tz = math.sin(phase * 0.8) * 0.14 * blend * scale_mul
            return (_make_translate(tx, ty, tz) @ _make_rot_x(pitch) @ _make_rot_y(yaw)).astype(np.float32)

        # 3B Bahçe Gezintisi: hero çiçeğin etrafından yan çiçeklere ve üst/alt derinliğe akıcı süzülme
        yaw = math.sin(phase) * 0.44 * blend
        pitch = math.sin(phase * 0.65 + 0.8) * 0.18 * blend
        tx = -math.sin(phase * 0.90) * 0.58 * blend
        ty = -math.sin(phase * 0.58 + 1.1) * 0.36 * blend
        tz = (0.36 * (0.5 - 0.5 * math.cos(phase * 1.15))) * blend
        return (_make_translate(tx, ty, tz) @ _make_rot_x(pitch) @ _make_rot_y(yaw)).astype(np.float32)

    def _active_palette(self) -> tuple[tuple[float, float, float], ...]:
        key = str(self.params["color_palette"])
        if key == "image":
            return self._image_palette
        return ASCII_PALETTES.get(key, ASCII_PALETTES["midnight_blue"])

    # ------------------------------------------------------------------
    # Kare Render (4 Aşamalı GPU Hattı)
    # ------------------------------------------------------------------
    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            return

        target_fbo = ctx.fbo
        target_vp = ctx.viewport
        vw, vh = max(16, int(state.resolution[0])), max(16, int(state.resolution[1]))

        flower_count = int(self.params["flower_count"])
        if self._geometry_dirty or flower_count != self._built_flower_count:
            self._rebuild_garden_vbo(ctx, flower_count)

        # Çözünürlüğe ve karakter boyutuna göre gerçek monospace ASCII ızgara boyutları
        # Referans yükseklik 900px'e ölçekli ki 1080x1920 export ile canlı önizleme birebir oranlı olsun
        res_scale = max(0.55, min(2.6, min(vw, vh) / 900.0))
        cell_h_px = max(5.0, float(self.params["cell_size"]) * res_scale)
        cell_w_px = max(3.5, cell_h_px * self._glyph_aspect)
        cols = max(24, min(320, int(round(vw / cell_w_px))))
        rows = max(24, min(320, int(round(vh / cell_h_px))))

        self._ensure_internal_fbos(ctx, vw, vh, cols, rows)

        scene_mode = str(self.params["scene_mode"])
        palette = self._active_palette()
        petal_dark, petal_mid, petal_bright, stem_dark, stem_bright, pollen_a, pollen_b = palette

        tour_mat = self._compute_tour_matrix(state.time, scene_mode)
        mvp_bytes = state.mvp.T.astype(np.float32).tobytes()
        tour_bytes = tour_mat.T.astype(np.float32).tobytes()

        # --- AŞAMA 1: 3B Sahneyi 2x2 Süper-Örnekli Derinlikli FBO'ya Çiz ---
        assert self._grid_fbo is not None and self._grid_tex is not None
        self._grid_fbo.use()
        ctx.viewport = (0, 0, self._grid_size[0], self._grid_size[1])
        ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)

        if (
            scene_mode in ("image_relief", "breathing_photo")
            and state.image_texture is not None
            and state.depth_texture is not None
        ):
            assert self._relief_prog is not None and self._relief_vao is not None
            state.image_texture.use(location=0)
            state.depth_texture.use(location=1)
            self.set_uniform_if_present(self._relief_prog, "uImageTex", 0)
            self.set_uniform_if_present(self._relief_prog, "uDepthTex", 1)
            self.set_uniform_if_present(self._relief_prog, "uMVP", mvp_bytes)
            self.set_uniform_if_present(self._relief_prog, "uTourMatrix", tour_bytes)
            self.set_uniform_if_present(self._relief_prog, "uWorldHalfSize", state.world_half_size)
            self.set_uniform_if_present(self._relief_prog, "uTime", float(state.time))
            self.set_uniform_if_present(self._relief_prog, "uIntro", float(state.intro))
            self.set_uniform_if_present(self._relief_prog, "uIntroMode", int(state.intro_mode))
            self.set_uniform_if_present(self._relief_prog, "uBreathMode", 1 if scene_mode == "breathing_photo" else 0)
            self.set_uniform_if_present(self._relief_prog, "uBloomSpeed", float(self.params["bloom_speed"]))
            self.set_uniform_if_present(self._relief_prog, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(self._relief_prog, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(self._relief_prog, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(self._relief_prog, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(self._relief_prog, "uAudioMid", float(state.audio_mid))
            use_pal = 0 if str(self.params["color_palette"]) == "image" else 1
            self.set_uniform_if_present(self._relief_prog, "uUsePalette", use_pal)
            self.set_uniform_if_present(self._relief_prog, "uPetalDark", petal_dark)
            self.set_uniform_if_present(self._relief_prog, "uPetalMid", petal_mid)
            self.set_uniform_if_present(self._relief_prog, "uPetalBright", petal_bright)
            self._relief_vao.render(moderngl.TRIANGLES, vertices=self._relief_vertex_count)
        else:
            assert self._garden_prog is not None and self._garden_vao is not None
            self.set_uniform_if_present(self._garden_prog, "uMVP", mvp_bytes)
            self.set_uniform_if_present(self._garden_prog, "uTourMatrix", tour_bytes)
            self.set_uniform_if_present(self._garden_prog, "uTime", float(state.time))
            self.set_uniform_if_present(self._garden_prog, "uIntro", float(state.intro))
            self.set_uniform_if_present(self._garden_prog, "uBloomSpeed", float(self.params["bloom_speed"]))
            self.set_uniform_if_present(self._garden_prog, "uDepthScale", float(self.params["depth_scale"]))
            self.set_uniform_if_present(self._garden_prog, "uMouseWorld", state.mouse_world)
            self.set_uniform_if_present(self._garden_prog, "uMouseActive", float(state.mouse_active))
            self.set_uniform_if_present(self._garden_prog, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(self._garden_prog, "uAudioMid", float(state.audio_mid))
            self.set_uniform_if_present(self._garden_prog, "uPetalDark", petal_dark)
            self.set_uniform_if_present(self._garden_prog, "uPetalMid", petal_mid)
            self.set_uniform_if_present(self._garden_prog, "uPetalBright", petal_bright)
            self.set_uniform_if_present(self._garden_prog, "uStemDark", stem_dark)
            self.set_uniform_if_present(self._garden_prog, "uStemBright", stem_bright)
            self._garden_vao.render(moderngl.TRIANGLES, vertices=self._garden_vertex_count)

        # --- AŞAMA 2: GPU Monospace ASCII Karakter Sentezi ---
        assert self._ascii_fbo is not None and self._ascii_tex is not None
        assert self._post_prog is not None and self._post_vao is not None and self._atlas_tex is not None
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self._ascii_fbo.use()
        ctx.viewport = (0, 0, vw, vh)
        self._grid_tex.use(location=0)
        self._atlas_tex.use(location=1)
        self.set_uniform_if_present(self._post_prog, "uGridTex", 0)
        self.set_uniform_if_present(self._post_prog, "uAsciiAtlas", 1)
        self.set_uniform_if_present(self._post_prog, "uCols", float(cols))
        self.set_uniform_if_present(self._post_prog, "uRows", float(rows))
        self.set_uniform_if_present(self._post_prog, "uGlyphCount", int(self._glyph_count))
        self.set_uniform_if_present(self._post_prog, "uBrightness", float(self.params["brightness"]))
        self.set_uniform_if_present(self._post_prog, "uTime", float(state.time))
        self.set_uniform_if_present(self._post_prog, "uAudioMid", float(state.audio_mid))
        self._post_vao.render(moderngl.TRIANGLE_STRIP)

        # --- AŞAMA 3: Fosfor İz (Ping-Pong Trail) ---
        trail_amt = float(self.params["trail_amount"])
        dt = state.time - self._last_time
        # Zaman geriye sarıldıysa, büyük sıçrama olduysa veya aynı karede duraklatıldıysa izi sıfırla
        if dt < -1e-4 or dt > 0.35 or state.time < 0.02:
            self._trail_valid = False
        self._last_time = state.time

        output_tex = self._ascii_tex
        if (
            trail_amt > 0.01
            and dt > 1e-5
            and self._trail_fbo_a is not None
            and self._trail_fbo_b is not None
        ):
            assert self._trail_tex_a is not None and self._trail_tex_b is not None
            assert self._trail_prog is not None and self._trail_vao is not None
            dst_fbo = self._trail_fbo_b if self._trail_flip else self._trail_fbo_a
            dst_tex = self._trail_tex_b if self._trail_flip else self._trail_tex_a
            prev_tex = self._trail_tex_a if self._trail_flip else self._trail_tex_b

            # FPS bağımsız fosfor sönümlemesi (60 FPS referanslı)
            eff_dt = max(0.004, min(dt, 0.05))
            decay = (trail_amt ** (eff_dt * 60.0)) if self._trail_valid else 0.0

            dst_fbo.use()
            ctx.viewport = (0, 0, vw, vh)
            self._ascii_tex.use(location=0)
            prev_tex.use(location=1)
            self.set_uniform_if_present(self._trail_prog, "uCurrentTex", 0)
            self.set_uniform_if_present(self._trail_prog, "uPrevTrailTex", 1)
            self.set_uniform_if_present(self._trail_prog, "uTrailDecay", float(decay))
            self._trail_vao.render(moderngl.TRIANGLE_STRIP)

            self._trail_flip = not self._trail_flip
            self._trail_valid = True
            output_tex = dst_tex
        elif trail_amt <= 0.01:
            self._trail_valid = False

        # --- AŞAMA 4: Ana HDR Scene FBO'ya Blit + Uçuşan 3B Işık Polenleri ---
        target_fbo.use()
        ctx.viewport = target_vp
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        assert self._blit_prog is not None and self._blit_vao is not None
        output_tex.use(location=0)
        self.set_uniform_if_present(self._blit_prog, "uOverlayTex", 0)
        self._blit_vao.render(moderngl.TRIANGLE_STRIP)

        # Uçuşan 3B parlayan polen / ateşböceği noktaları (HDR additive)
        pollen_amt = float(self.params["pollen_amount"])
        if pollen_amt > 0.01 and self._pollen_vao is not None and self._pollen_prog is not None:
            ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.set_uniform_if_present(self._pollen_prog, "uMVP", mvp_bytes)
            self.set_uniform_if_present(self._pollen_prog, "uTourMatrix", tour_bytes)
            self.set_uniform_if_present(self._pollen_prog, "uTime", float(state.time))
            self.set_uniform_if_present(self._pollen_prog, "uIntro", float(state.intro))
            self.set_uniform_if_present(self._pollen_prog, "uBloomSpeed", float(self.params["bloom_speed"]))
            self.set_uniform_if_present(self._pollen_prog, "uPollenAmount", pollen_amt)
            self.set_uniform_if_present(self._pollen_prog, "uResolution", (float(vw), float(vh)))
            self.set_uniform_if_present(self._pollen_prog, "uAudioBass", float(state.audio_bass))
            self.set_uniform_if_present(self._pollen_prog, "uAudioTreble", float(state.audio_treble))
            self.set_uniform_if_present(self._pollen_prog, "uPollenColorA", pollen_a)
            self.set_uniform_if_present(self._pollen_prog, "uPollenColorB", pollen_b)
            self.set_uniform_if_present(self._pollen_prog, "uBrightness", float(self.params["brightness"]))
            self._pollen_vao.render(moderngl.POINTS, vertices=self._pollen_count)
            ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        self._release_internal_fbos()
        for obj in (
            self._garden_vao,
            self._garden_vbo,
            self._relief_vao,
            self._relief_vbo,
            self._pollen_vao,
            self._pollen_vbo,
            self._post_vao,
            self._trail_vao,
            self._blit_vao,
            self._quad_vbo,
            self._atlas_tex,
            self._garden_prog,
            self._relief_prog,
            self._post_prog,
            self._trail_prog,
            self._blit_prog,
            self._pollen_prog,
        ):
            if obj is not None:
                obj.release()
        self._initialized = False
