"""Faz 5 Efekt 12: 3D Parçacık Buket & Kelebek — Hacimsel 3B Gül + Stargazer Zambak Buketi & Kanat Çırpan Kelebek."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

TAU = 2.0 * math.pi
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

# Palet sözlüğü:
# (lily_base, lily_edge, lily_spot, rose_dark, rose_light, paper_dark, paper_light, ribbon_col, leaf_dark, leaf_light, bfly_core, bfly_rim)
BOUQUET_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "blush_lily": {
        "lily_base": (0.92, 0.30, 0.58),
        "lily_edge": (1.00, 0.94, 0.96),
        "lily_spot": (0.58, 0.08, 0.24),
        "rose_dark": (0.48, 0.05, 0.16),
        "rose_light": (0.94, 0.28, 0.44),
        "paper_dark": (0.52, 0.32, 0.38),
        "paper_light": (0.92, 0.78, 0.82),
        "ribbon": (0.96, 0.88, 0.90),
        "leaf_dark": (0.07, 0.24, 0.12),
        "leaf_light": (0.24, 0.54, 0.26),
        "bfly_core": (0.14, 0.62, 1.00),
        "bfly_rim": (0.04, 0.14, 0.38),
    },
    "burnt_orange": {
        "lily_base": (0.92, 0.40, 0.08),
        "lily_edge": (1.00, 0.93, 0.84),
        "lily_spot": (0.48, 0.14, 0.02),
        "rose_dark": (0.42, 0.12, 0.02),
        "rose_light": (0.96, 0.54, 0.18),
        "paper_dark": (0.36, 0.24, 0.14),
        "paper_light": (0.78, 0.62, 0.44),
        "ribbon": (0.86, 0.34, 0.06),
        "leaf_dark": (0.07, 0.20, 0.11),
        "leaf_light": (0.24, 0.46, 0.24),
        "bfly_core": (0.98, 0.64, 0.18),
        "bfly_rim": (0.28, 0.10, 0.03),
    },
    "midnight_blue": {
        "lily_base": (0.14, 0.42, 0.96),
        "lily_edge": (0.86, 0.95, 1.00),
        "lily_spot": (0.06, 0.14, 0.48),
        "rose_dark": (0.06, 0.12, 0.42),
        "rose_light": (0.32, 0.68, 1.00),
        "paper_dark": (0.12, 0.14, 0.22),
        "paper_light": (0.44, 0.50, 0.64),
        "ribbon": (0.64, 0.82, 1.00),
        "leaf_dark": (0.04, 0.20, 0.18),
        "leaf_light": (0.16, 0.46, 0.42),
        "bfly_core": (0.48, 0.88, 1.00),
        "bfly_rim": (0.06, 0.18, 0.46),
    },
    "crimson_noir": {
        "lily_base": (0.84, 0.10, 0.22),
        "lily_edge": (1.00, 0.84, 0.86),
        "lily_spot": (0.38, 0.02, 0.08),
        "rose_dark": (0.36, 0.02, 0.07),
        "rose_light": (0.90, 0.16, 0.26),
        "paper_dark": (0.10, 0.10, 0.13),
        "paper_light": (0.30, 0.30, 0.36),
        "ribbon": (0.82, 0.10, 0.18),
        "leaf_dark": (0.05, 0.18, 0.10),
        "leaf_light": (0.18, 0.42, 0.22),
        "bfly_core": (0.96, 0.72, 0.26),
        "bfly_rim": (0.28, 0.06, 0.10),
    },
}


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(n > 1e-5, v / np.maximum(n, 1e-5), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return np.nan_to_num(safe, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _sheet_normals(grid: np.ndarray) -> np.ndarray:
    """(Nu, Nv, 3) yüzey ızgarasından sonlu fark 3B yüzey normalleri hesaplar."""
    du = np.empty_like(grid)
    du[1:-1] = grid[2:] - grid[:-2]
    du[0] = grid[1] - grid[0]
    du[-1] = grid[-1] - grid[-2]

    dv = np.empty_like(grid)
    dv[:, 1:-1] = grid[:, 2:] - grid[:, :-2]
    dv[:, 0] = grid[:, 1] - grid[:, 0]
    dv[:, -1] = grid[:, -1] - grid[:, -2]

    nrm = np.cross(du, dv)
    return _normalize(nrm).astype(np.float32)


def _flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    """Verilen eksen (+Y yerel) etrafında ortonormal 3x3 dönüş matrisi (satır bazlı)."""
    y = axis / max(float(np.linalg.norm(axis)), 1e-6)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(y[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x0 = np.cross(ref, y)
    x0 = x0 / max(float(np.linalg.norm(x0)), 1e-6)
    z0 = np.cross(y, x0)
    c, s = math.cos(spin), math.sin(spin)
    x = c * x0 + s * z0
    z = -s * x0 + c * z0
    return np.stack([x, y, z], axis=0).astype(np.float32)


def _extract_bouquet_palette_from_image(image: ProcessedImage) -> dict[str, tuple[float, float, float]]:
    """Yüklenen görselin canlı çiçek renklerinden 3B parçacık buketi paleti üretir."""
    rgba = image.rgba_image
    mask = rgba[:, :, 3] > 40
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    fg = rgb[mask] if int(np.count_nonzero(mask)) > 120 else rgb.reshape(-1, 3)
    lums = 0.299 * fg[:, 0] + 0.587 * fg[:, 1] + 0.114 * fg[:, 2]
    if int(np.count_nonzero(lums > 0.08)) > 80:
        fg = fg[lums > 0.08]
        lums = lums[lums > 0.08]
    cmax = np.max(fg, axis=1)
    cmin = np.min(fg, axis=1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    if int(np.count_nonzero(sat > 0.18)) > 60:
        fg = fg[sat > 0.18]
        lums = lums[sat > 0.18]

    order = np.argsort(lums)
    n = len(order)
    c_dark = fg[order[int(n * 0.22)]]
    c_mid = fg[order[int(n * 0.58)]]
    c_bright = fg[order[min(n - 1, int(n * 0.90))]]

    def boost(c: np.ndarray, f: float) -> np.ndarray:
        avg = float(np.mean(c))
        return np.clip(avg + (c - avg) * f, 0.0, 1.0)

    mid_b = boost(c_mid, 1.30)
    dark_b = boost(c_dark * 0.65, 1.35)
    edge_b = np.clip(c_bright * 0.50 + np.array([0.50, 0.48, 0.48], dtype=np.float32), 0.55, 1.0)
    paper_dark = np.clip(mid_b * 0.42 + np.array([0.22, 0.18, 0.18], dtype=np.float32), 0.15, 0.65)
    paper_light = np.clip(mid_b * 0.35 + np.array([0.58, 0.54, 0.52], dtype=np.float32), 0.50, 0.95)

    return {
        "lily_base": tuple(float(x) for x in mid_b),
        "lily_edge": tuple(float(x) for x in edge_b),
        "lily_spot": tuple(float(x) for x in np.clip(dark_b * 0.85, 0.04, 0.65)),
        "rose_dark": tuple(float(x) for x in np.clip(dark_b * 0.75, 0.04, 0.55)),
        "rose_light": tuple(float(x) for x in np.clip(mid_b * 1.08, 0.15, 1.0)),
        "paper_dark": tuple(float(x) for x in paper_dark),
        "paper_light": tuple(float(x) for x in paper_light),
        "ribbon": tuple(float(x) for x in edge_b),
        "leaf_dark": (0.06, 0.22, 0.12),
        "leaf_light": (0.22, 0.52, 0.26),
        "bfly_core": (0.14, 0.62, 1.00),
        "bfly_rim": (0.04, 0.14, 0.38),
    }


def _pack_points(
    pts: np.ndarray,
    nrm: np.ndarray,
    col: np.ndarray,
    order: np.ndarray,
    part_type: float,
    size_mul: float,
    rng: np.random.Generator,
    jitter: float = 0.0032,
) -> np.ndarray:
    n = len(pts)
    out = np.empty((n, 13), dtype=np.float32)
    p_clean = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    if jitter > 0.0:
        p_clean = p_clean + rng.normal(0.0, jitter, size=(n, 3)).astype(np.float32)
    out[:, 0:3] = p_clean
    out[:, 3:6] = _normalize(np.nan_to_num(nrm, nan=0.0, posinf=0.0, neginf=0.0))
    out[:, 6:9] = np.clip(np.nan_to_num(col, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.2)
    out[:, 9] = np.clip(order, 0.0, 1.0)
    out[:, 10] = float(part_type)
    out[:, 11] = float(size_mul)
    out[:, 12] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    return out


def _build_wrapping_paper(
    pal: dict[str, tuple[float, float, float]], density: float, rng: np.random.Generator
) -> list[np.ndarray]:
    """Katmanlı kıvrımlı 3B buket kâğıdı + saten bel kuşağı ve fiyonk noktaları."""
    chunks: list[np.ndarray] = []
    p_dark = np.array(pal["paper_dark"], dtype=np.float32)
    p_light = np.array(pal["paper_light"], dtype=np.float32)
    ribbon = np.array(pal["ribbon"], dtype=np.float32)

    # 2 katmanlı katlanmış kıvrımlı buket külahı (dış kâğıt + iç yaka)
    for layer in range(2):
        na = int(160 * density)
        ns = int(115 * density)
        a = np.linspace(0.0, TAU, na, endpoint=False, dtype=np.float32)[:, None]
        s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[None, :]  # 0=alt etek, 0.34=bel, 1.0=üst kıvrımlı yaka

        corners = 6.0 if layer == 0 else 5.0
        turn = 0.25 * layer
        wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2.0 - 1.0)
        fold = np.sin(a * corners * 2.0 + layer * 1.4) + 0.45 * np.sin(a * corners * 4.0 + 1.8)

        # Buket profili: alt etek geniş (0.24) -> bel dar (0.11) -> üst yaka geniş (0.64)
        stops = np.array([0.0, 0.18, 0.34, 0.62, 0.88, 1.0], dtype=np.float32)
        radii = np.array([0.23, 0.16, 0.115, 0.34, 0.56, 0.65], dtype=np.float32) + layer * 0.025
        heights = np.array([-0.96, -0.76, -0.56, -0.18, 0.18, 0.34], dtype=np.float32) + layer * 0.04

        r = np.interp(s[0], stops, radii)[None, :]
        y = np.interp(s[0], stops, heights)[None, :]

        # Üst yakada belirgin kâğıt kıvrımları ve arka yükseklik eğimi
        upper_mask = np.clip((s - 0.34) / 0.66, 0.0, 1.0)
        back_lift = np.clip((-np.cos(a) + 0.35) * 0.5, 0.0, 1.0) * upper_mask * (0.16 if layer == 0 else 0.10)
        r = r * (1.0 + 0.10 * fold * (upper_mask ** 1.2) + 0.06 * wedge * upper_mask)
        y = y + back_lift + 0.055 * (wedge ** 1.3) * upper_mask + 0.02 * fold * upper_mask

        grid = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1).astype(np.float32)
        nrm = _sheet_normals(grid)

        tone = np.clip(0.32 + 0.36 * upper_mask + 0.18 * fold * upper_mask + 0.25 * layer, 0.0, 1.0)
        col = p_dark * (1.0 - tone[..., None]) + p_light * tone[..., None]
        # İnce parlak kâğıt kenar şeridi
        rim_edge = np.clip((s - 0.94) / 0.06, 0.0, 1.0)
        col = col * (1.0 - 0.55 * rim_edge[..., None]) + np.array([1.0, 0.96, 0.95], dtype=np.float32) * (0.55 * rim_edge[..., None])

        # Dikey yığılma sırası (alttan yukarıya kristalize olur)
        order = np.clip((grid[..., 1] + 1.0) * 0.32 + rng.uniform(0.0, 0.08, size=grid.shape[:2]), 0.0, 0.55)
        chunks.append(
            _pack_points(
                grid.reshape(-1, 3),
                nrm.reshape(-1, 3),
                col.reshape(-1, 3),
                order.ravel(),
                part_type=0.0,
                size_mul=1.05,
                rng=rng,
            )
        )

    # Bel kurdelesi + çift halkalı saten fiyonk + iki sarkan kuyruk
    # 1. Bel bandı
    na_b, ns_b = int(95 * density), int(16 * density)
    ab = np.linspace(0.0, TAU, na_b, endpoint=False, dtype=np.float32)[:, None]
    sb = np.linspace(-1.0, 1.0, ns_b, dtype=np.float32)[None, :]
    rb = 0.145 + 0.008 * (1.0 - sb * sb)
    yb = np.broadcast_to(-0.56 + sb * 0.042, (na_b, ns_b))
    gb = np.stack([rb * np.sin(ab), yb, rb * np.cos(ab)], axis=-1).astype(np.float32)
    nb = _sheet_normals(gb)
    cb = np.broadcast_to(ribbon, gb.shape).copy()
    chunks.append(_pack_points(gb.reshape(-1, 3), nb.reshape(-1, 3), cb.reshape(-1, 3), np.full(gb.shape[0] * gb.shape[1], 0.25, dtype=np.float32), 0.0, 1.10, rng))

    # 2. Çift fiyonk halkası (ön yüzde +Z)
    for side in (-1.0, 1.0):
        nu, nv = int(52 * density), int(22 * density)
        u = np.linspace(0.0, TAU, nu, dtype=np.float32)[:, None]
        v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]
        lx = np.broadcast_to(side * (0.04 + 0.165 * (0.5 - 0.5 * np.cos(u))), (nu, nv))
        ly = -0.55 + 0.085 * np.sin(u) * (0.65 + 0.35 * np.sin(u * 0.5)) + v * 0.028 * (0.4 + 0.6 * np.abs(np.sin(u * 0.5)))
        lz = 0.155 + 0.055 * np.sin(u * 0.5) + 0.015 * np.cos(v * 1.5)
        gl = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        nl = _sheet_normals(gl)
        cl = np.broadcast_to(ribbon * (0.82 + 0.26 * (0.5 + 0.5 * np.sin(u))[..., None]), gl.shape).copy()
        chunks.append(_pack_points(gl.reshape(-1, 3), nl.reshape(-1, 3), cl.reshape(-1, 3), np.full(nu * nv, 0.28, dtype=np.float32), 0.0, 1.12, rng))

    # 3. İki sarkan saten kuyruk
    for side in (-1.0, 1.0):
        nu, nv = int(48 * density), int(14 * density)
        u = np.linspace(0.0, 1.0, nu, dtype=np.float32)[:, None]
        v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]
        tx = side * (0.025 + 0.12 * u + 0.028 * np.sin(u * 4.2)) + v * (0.020 + 0.012 * u)
        ty = np.broadcast_to(-0.57 - 0.34 * u, (nu, nv))
        tz = np.broadcast_to(0.165 + 0.045 * u + 0.018 * np.sin(u * 5.0), (nu, nv))
        gt = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
        nt = _sheet_normals(gt)
        ct = np.broadcast_to(ribbon * (0.78 + 0.28 * (1.0 - u)[..., None]), gt.shape).copy()
        chunks.append(_pack_points(gt.reshape(-1, 3), nt.reshape(-1, 3), ct.reshape(-1, 3), np.full(nu * nv, 0.24, dtype=np.float32), 0.0, 1.05, rng))

    return chunks


def _build_lily(
    center: np.ndarray,
    axis: np.ndarray,
    size: float,
    spin: float,
    pal: dict[str, tuple[float, float, float]],
    density: float,
    order_base: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """6 kıvrımlı benekli Stargazer zambak taç yaprağı + 6 altın polenli stamen."""
    chunks: list[np.ndarray] = []
    frame = _flower_frame(axis, spin)
    c_base = np.array(pal["lily_base"], dtype=np.float32)
    c_edge = np.array(pal["lily_edge"], dtype=np.float32)
    c_spot = np.array(pal["lily_spot"], dtype=np.float32)
    anther_col = np.array([0.98, 0.62, 0.14], dtype=np.float32)
    stamen_col = np.array([0.82, 0.90, 0.72], dtype=np.float32)

    nu = max(22, int(44 * density))
    nv = max(12, int(20 * density))
    u = np.linspace(0.02, 1.0, nu, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]

    for k in range(6):
        ang = TAU * k / 6.0 + (0.06 if k % 2 == 1 else 0.0)
        ca, sa = math.cos(ang), math.sin(ang)
        layer_lift = 0.04 if k % 2 == 1 else -0.02

        # Zarif sivrilen geniş zambak yaprağı + geri kıvrılan uç
        w_prof = (np.maximum(np.sin(math.pi * (u ** 0.72)), 0.0) ** 0.78) * (1.0 - 0.14 * u)
        lat = v * w_prof * size * 0.28
        reach = u * size * 0.96
        # Zambak karakteristik dışa/geriye kemer + orta oluk
        cup = (0.34 * u - 0.56 * (u ** 2.3) + layer_lift * u) * size
        groove = -0.032 * size * (1.0 - v * v) * np.sin(math.pi * u)
        ruffle = 0.014 * size * np.sin(u * 14.0 + k * 2.1) * (v * v) * u
        y_loc = cup + groove + ruffle

        # Yerel çerçevede açıya döndür
        px = reach * ca - lat * sa
        pz = reach * sa + lat * ca
        local = np.stack([px, y_loc, pz], axis=-1).astype(np.float32)
        world = (local @ frame) + center
        nrm = _sheet_normals(world)

        # Beyaz/krem dış kenar + pembe-koyu gövde + iç boğazda doğal koyu benekler!
        edge_t = np.clip((np.abs(v) ** 1.55) * 0.82 + np.clip((u - 0.78) / 0.22, 0.0, 1.0) * 0.55, 0.0, 1.0)
        throat_t = np.exp(-((u / 0.18) ** 2))
        col = c_base * (1.0 - edge_t[..., None]) + c_edge * edge_t[..., None]
        # Boğazda hafif açık fıstık yeşili-krem ışıltı
        col = col * (1.0 - 0.55 * throat_t[..., None]) + np.array([0.74, 0.88, 0.52], dtype=np.float32) * (0.55 * throat_t[..., None])

        # Stargazer benekleri (iç %15-%62 arasında)
        spot_zone = (u > 0.14) & (u < 0.64) & (np.abs(v) < 0.68)
        spot_field = np.sin(u * 46.0 + k * 5.7) * np.cos(v * 22.0 + u * 11.0)
        spots = spot_zone & (spot_field > 0.74)
        col[spots] = c_spot

        order = np.full(nu * nv, order_base, dtype=np.float32) + (u * 0.14).repeat(nv, axis=1).ravel()
        chunks.append(_pack_points(world.reshape(-1, 3), nrm.reshape(-1, 3), col.reshape(-1, 3), order, 2.0, 1.08, rng))

    # 6 zarif kıvrımlı stamen + parlak altın-turuncu polen başları (anther)
    ns_s = max(14, int(24 * density))
    t_s = np.linspace(0.02, 1.0, ns_s, dtype=np.float32)
    for k in range(6):
        ang = TAU * (k + 0.5) / 6.0
        rad = size * (0.28 * t_s + 0.10 * (t_s ** 2))
        sy = size * (0.48 * t_s - 0.16 * (t_s ** 2.4))
        sp_loc = np.stack([rad * math.cos(ang), sy, rad * math.sin(ang)], axis=-1).astype(np.float32)
        sp_w = (sp_loc @ frame) + center
        sn_w = _normalize(sp_w - center)
        sc = np.broadcast_to(stamen_col, sp_w.shape).copy()
        sc[-4:] = anther_col
        chunks.append(_pack_points(sp_w, sn_w, sc, np.full(ns_s, order_base + 0.16, dtype=np.float32), 2.0, 1.38, rng))

    return chunks


def _build_rose(
    center: np.ndarray,
    axis: np.ndarray,
    size: float,
    spin: float,
    pal: dict[str, tuple[float, float, float]],
    density: float,
    order_base: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """17 altın açılı spiral kıvrımlı yapraktan oluşan 3B parçacık gülü."""
    chunks: list[np.ndarray] = []
    frame = _flower_frame(axis, spin)
    r_dark = np.array(pal["rose_dark"], dtype=np.float32)
    r_light = np.array(pal["rose_light"], dtype=np.float32)

    petals = 17
    for k in range(petals):
        q = k / float(petals - 1)  # 0=en iç tomurcuk -> 1=en dış kıvrımlı yaprak
        reach = size * (0.48 + 0.58 * q)
        span = 1.28 - 0.42 * q
        lean = math.radians(10.0 + 58.0 * (q ** 1.12))
        curl = 0.52 * q
        ns = max(10, int(19 * density * (0.72 + 0.35 * q)))
        nu = max(8, int(15 * density * (0.70 + 0.40 * q)))

        s = np.linspace(0.16, 1.0, ns, dtype=np.float32)[:, None]
        u = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[None, :]

        edge = 1.0 - 0.24 * (np.abs(u) ** 2.4)
        base_r = size * (0.04 + 0.14 * q)
        rad = base_r + reach * s * edge * math.sin(lean) + 0.08 * size * curl * ((np.clip((s - 0.55) / 0.45, 0.0, 1.0)) ** 2)
        rad = rad * (1.0 - 0.06 * (u * u) * (1.0 - q * 0.4))
        h = reach * s * edge * math.cos(lean) * (1.0 - 0.14 * q) + 0.03 * size * np.cos(u * 1.4)

        ang = GOLDEN_ANGLE * k + u * span
        local = np.stack([rad * np.cos(ang), h, rad * np.sin(ang)], axis=-1).astype(np.float32)
        world = (local @ frame) + center
        nrm = _sheet_normals(world)

        tone = np.clip(0.20 + 0.58 * s + 0.24 * q + 0.08 * math.sin(k * 2.1), 0.0, 1.0)
        col = r_dark * (1.0 - tone[..., None]) + r_light * tone[..., None]
        # Dış yaprak uçlarında kadife parıltı
        rim = np.clip((s - 0.78) / 0.22, 0.0, 1.0)
        col = np.broadcast_to(col * (1.0 + 0.22 * rim[..., None]), world.shape).copy()

        order = np.full(ns * nu, order_base + q * 0.10, dtype=np.float32)
        chunks.append(_pack_points(world.reshape(-1, 3), nrm.reshape(-1, 3), col.reshape(-1, 3), order, 2.0, 1.06, rng))

    return chunks


def _build_greenery_and_gypsophila(
    pal: dict[str, tuple[float, float, float]], density: float, rng: np.random.Generator
) -> list[np.ndarray]:
    """Buket yakasını saran zümrüt yapraklar ve parlayan cipsofilya (gelin çiçeği) noktaları."""
    chunks: list[np.ndarray] = []
    l_dark = np.array(pal["leaf_dark"], dtype=np.float32)
    l_light = np.array(pal["leaf_light"], dtype=np.float32)
    gypso = np.array([1.00, 0.96, 0.94], dtype=np.float32)

    leaf_cnt = 18
    nu, nv = max(12, int(22 * density)), max(7, int(11 * density))
    u = np.linspace(0.0, 1.0, nu, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]

    for i in range(leaf_cnt):
        ang = TAU * i / leaf_cnt + float(rng.uniform(-0.14, 0.14))
        rad = float(rng.uniform(0.32, 0.50))
        origin = np.array([rad * math.cos(ang), float(rng.uniform(0.02, 0.20)), rad * math.sin(ang)], dtype=np.float32)
        axis = np.array([math.cos(ang) * 0.85, float(rng.uniform(0.45, 0.88)), math.sin(ang) * 0.85], dtype=np.float32)
        frame = _flower_frame(axis, float(rng.uniform(0.0, TAU)))

        length = float(rng.uniform(0.26, 0.42))
        w = (np.maximum(np.sin(math.pi * (u ** 0.78)), 0.0) ** 0.82) * length * 0.34
        lx = v * w
        ly = np.broadcast_to(u * length, (nu, nv))
        lz = -0.14 * length * (u ** 2) - 0.03 * length * (1.0 - v * v)
        local = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        world = (local @ frame) + origin
        nrm = _sheet_normals(world)

        tone = np.clip(0.25 + 0.65 * u + 0.15 * np.abs(v), 0.0, 1.0)
        col = l_dark * (1.0 - tone[..., None]) + l_light * tone[..., None]
        chunks.append(_pack_points(world.reshape(-1, 3), nrm.reshape(-1, 3), col.reshape(-1, 3), np.full(nu * nv, 0.48, dtype=np.float32), 1.0, 1.02, rng))

    # Parlayan cipsofilya / ince yıldız tozu tomurcukları (buket içinde ve çevresinde)
    n_g = int(1600 * density)
    g_pts = np.zeros((n_g, 3), dtype=np.float32)
    g_nrm = np.zeros((n_g, 3), dtype=np.float32)
    g_col = np.zeros((n_g, 3), dtype=np.float32)
    for i in range(n_g):
        th = float(rng.uniform(0.0, TAU))
        ph = float(rng.uniform(0.15, 1.35))
        r = float(rng.uniform(0.32, 0.68))
        g_pts[i] = (r * math.sin(ph) * math.cos(th), 0.18 + r * math.cos(ph) * 0.72, r * math.sin(ph) * math.sin(th))
        g_nrm[i] = (math.sin(ph) * math.cos(th), math.cos(ph), math.sin(ph) * math.sin(th))
        g_col[i] = gypso * float(rng.uniform(0.75, 1.15))
    chunks.append(_pack_points(g_pts, _normalize(g_nrm), g_col, rng.uniform(0.55, 0.92, size=n_g).astype(np.float32), 3.0, 1.25, rng))

    return chunks


def _build_morpho_butterfly(
    pal: dict[str, tuple[float, float, float]], density: float, rng: np.random.Generator
) -> list[np.ndarray]:
    """Kanat çırpan 3B parlayan Morpho kelebeği (sağ kanat partType=4, sol kanat=5, gövde=6)."""
    chunks: list[np.ndarray] = []
    c_core = np.array(pal["bfly_core"], dtype=np.float32)
    c_rim = np.array(pal["bfly_rim"], dtype=np.float32)
    spot_col = np.array([0.92, 0.98, 1.00], dtype=np.float32)

    scale = 0.24
    # Üst ön kanat + alt arka kanat (her iki taraf için simetrik)
    for side_idx, side in enumerate((1.0, -1.0)):  # 1.0 -> right (partType=4), -1.0 -> left (partType=5)
        ptype = 4.0 if side > 0 else 5.0
        for wing in (0, 1):  # 0=forewing, 1=hindwing
            nu = max(18, int(34 * density))
            nv = max(16, int(28 * density))
            u = np.linspace(0.04, 1.0, nu, dtype=np.float32)[:, None]   # kanat açıklığı
            v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]   # kanat genişliği

            if wing == 0:
                # Geniş zarif üst kanat
                span = scale * (0.98 * u)
                chord = scale * (0.48 * (np.maximum(np.sin(math.pi * (u ** 0.72)), 0.0) ** 0.65) * (0.55 + 0.45 * u))
                wx = np.broadcast_to(side * span, (nu, nv))
                wz = -0.14 * scale * u + v * chord * 0.85 - 0.10 * scale
                wy = np.broadcast_to(0.04 * scale * np.sin(u * math.pi), (nu, nv))
            else:
                # Zarif yuvarlak alt kanat
                span = scale * (0.68 * u)
                chord = scale * (0.42 * (np.maximum(np.sin(math.pi * (u ** 0.68)), 0.0) ** 0.72))
                wx = np.broadcast_to(side * span, (nu, nv))
                wz = 0.24 * scale * u + v * chord * 0.78 + 0.14 * scale
                wy = np.broadcast_to(-0.02 * scale * np.sin(u * math.pi), (nu, nv))

            grid = np.stack([wx, wy, wz], axis=-1).astype(np.float32)
            nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), grid.shape).copy()

            # Parlak elektrik Morpho içi + koyu kadife kanat kenarı + ince beyaz benekler
            rim_t = np.clip((u - 0.78) / 0.22, 0.0, 1.0)
            vein = np.exp(-((np.sin(v * 7.5 + u * 2.0)) ** 2) * 18.0) * 0.28
            col = c_core * (1.0 - rim_t[..., None]) + c_rim * rim_t[..., None]
            col = col * (0.85 + 0.35 * (1.0 - u)[..., None] + vein[..., None])
            # Kenar beyaz incileri
            edge_spots = (u > 0.86) & (u < 0.95) & (np.sin(v * 14.0) > 0.76)
            col[edge_spots] = spot_col

            chunks.append(_pack_points(grid.reshape(-1, 3), nrm.reshape(-1, 3), col.reshape(-1, 3), np.full(nu * nv, 0.85, dtype=np.float32), ptype, 1.15, rng))

    # Kelebek gövdesi + ince antenler (partType=6)
    nb = 180
    tb = np.linspace(-1.0, 1.0, nb, dtype=np.float32)
    b_pts = np.stack([np.zeros_like(tb), 0.01 * np.cos(tb * 1.5), tb * scale * 0.34], axis=-1).astype(np.float32)
    b_nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), b_pts.shape).copy()
    b_col = np.broadcast_to(np.array([0.14, 0.16, 0.24], dtype=np.float32), b_pts.shape).copy()
    chunks.append(_pack_points(b_pts, b_nrm, b_col, np.full(nb, 0.85, dtype=np.float32), 6.0, 1.45, rng))

    return chunks


def _build_full_bouquet(
    pal: dict[str, tuple[float, float, float]], density: float
) -> np.ndarray:
    """Tüm hacimsel 3B buket + Stargazer zambaklar + güller + yapraklar + kelebek tamponu."""
    rng = np.random.default_rng(2026)
    chunks: list[np.ndarray] = []

    chunks.extend(_build_wrapping_paper(pal, density, rng))
    chunks.extend(_build_greenery_and_gypsophila(pal, density, rng))

    # 6 Stargazer Zambak yerleşimi (kubbe üstü ve çevresi)
    lily_slots = (
        ((0.00, 0.34, 0.06), (0.04, 1.00, 0.22), 0.38, 0.4, 0.56),
        ((-0.28, 0.26, 0.20), (-0.52, 0.86, 0.44), 0.34, 1.2, 0.60),
        ((0.30, 0.25, 0.16), (0.56, 0.85, 0.38), 0.34, 2.3, 0.62),
        ((-0.24, 0.30, -0.22), (-0.48, 0.88, -0.46), 0.34, 3.5, 0.65),
        ((0.26, 0.29, -0.22), (0.50, 0.86, -0.44), 0.34, 4.7, 0.67),
        ((0.02, 0.24, -0.34), (0.04, 0.84, -0.68), 0.33, 5.4, 0.70),
    )
    for pos, ax, sz, sp, ob in lily_slots:
        chunks.extend(
            _build_lily(
                np.array(pos, dtype=np.float32),
                np.array(ax, dtype=np.float32),
                sz,
                sp,
                pal,
                density,
                ob,
                rng,
            )
        )

    # 9 Spiral Gül yerleşimi (zambakların arasında dolgun kubbe)
    rose_slots = (
        ((0.00, 0.20, 0.30), (0.02, 0.72, 0.72), 0.22, 0.3, 0.54),
        ((-0.34, 0.16, 0.02), (-0.76, 0.68, 0.08), 0.21, 1.1, 0.58),
        ((0.35, 0.17, -0.02), (0.78, 0.66, -0.06), 0.21, 2.0, 0.60),
        ((-0.18, 0.20, 0.28), (-0.38, 0.76, 0.62), 0.20, 2.9, 0.62),
        ((0.18, 0.20, 0.27), (0.40, 0.75, 0.60), 0.20, 3.8, 0.64),
        ((-0.30, 0.18, -0.24), (-0.64, 0.72, -0.52), 0.20, 4.5, 0.66),
        ((0.30, 0.18, -0.24), (0.64, 0.72, -0.52), 0.20, 5.2, 0.68),
        ((-0.14, 0.36, -0.06), (-0.26, 0.96, -0.14), 0.20, 0.9, 0.72),
        ((0.15, 0.35, -0.08), (0.28, 0.95, -0.18), 0.20, 1.8, 0.74),
    )
    for pos, ax, sz, sp, ob in rose_slots:
        chunks.extend(
            _build_rose(
                np.array(pos, dtype=np.float32),
                np.array(ax, dtype=np.float32),
                sz,
                sp,
                pal,
                density,
                ob,
                rng,
            )
        )

    # Kanat çırpan 3B kelebek
    chunks.extend(_build_morpho_butterfly(pal, density, rng))

    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


class ParticleBouquetEffect(BaseEffect):
    """Hacimsel 3B parçacık buketi (Stargazer zambaklar, spiral güller, kıvrımlı kâğıt, fiyonk ve uçan kelebek)."""

    effect_id = "particle_bouquet"
    display_name = "3D Parçacık Buket & Kelebek"
    description = (
        "130.000+ derinlik-testli 3B parçacıktan oluşan Stargazer zambak & gül buketi, "
        "katlanmış kâğıt külah, saten fiyonk, 360° dönüş ve etrafında kanat çırpan 3B kelebek."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0
        self._image_palette: dict[str, tuple[float, float, float]] = BOUQUET_PALETTES["blush_lily"]
        self._built_key: tuple = ()

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="palette",
                label="Buket Renk Paleti",
                param_type="choice",
                default="blush_lily",
                choices=(
                    ("blush_lily", "Stargazer Pembe & Bordo"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Şampanya"),
                    ("midnight_blue", "Gece Mavisi & Gümüş"),
                    ("crimson_noir", "Kızıl Gül & Siyah Kâğıt"),
                ),
                rebuilds_geometry=True,
                tooltip="3B buketin çiçek, kâğıt ve kurdele renk paleti.",
            ),
            ParamSpec(
                key="show_butterfly",
                label="Uçan 3D Kelebek",
                param_type="bool",
                default=True,
                tooltip="Buketin etrafında uçup üstüne konan kanat çırpan 3B Morpho kelebeğini aç/kapat.",
            ),
            ParamSpec(
                key="density",
                label="Parçacık Yoğunluğu",
                param_type="float",
                default=1.00,
                min_val=0.60,
                max_val=1.40,
                step=0.10,
                decimals=2,
                rebuilds_geometry=True,
                tooltip="Buketi oluşturan 3B nokta yoğunluğu (yüksek = kadife dolgunluk).",
            ),
            ParamSpec(
                key="turn_speed",
                label="360° Dönüş Hızı",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Buketin kendi ekseninde 360° vitrin dönüş hızı.",
            ),
            ParamSpec(
                key="point_size",
                label="Parçacık Boyutu",
                param_type="float",
                default=3.60,
                min_val=1.50,
                max_val=6.50,
                step=0.10,
                decimals=1,
                tooltip="Her 3B parçacığın piksel boyutu.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık & Işıltı",
                param_type="float",
                default=1.18,
                min_val=0.50,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="Buket yüzeylerinin ışık ve parlaklık çarpanı.",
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
                tooltip="Parlak yaprak kenarları, yıldız tozu ve kelebek etrafındaki hale.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Oluşum Süresi",
                param_type="float",
                default=4.2,
                min_val=1.5,
                max_val=10.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Parçacıkların girdap gibi toplanıp buketi oluşturma süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.52)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("particle_bouquet.vert"),
            fragment_shader=self.load_shader_source("particle_bouquet.frag"),
        )
        self._rebuild_vbo(ctx)
        self._initialized = True

    def _active_palette(self) -> dict[str, tuple[float, float, float]]:
        key = str(self.params["palette"])
        if key == "image":
            return self._image_palette
        return BOUQUET_PALETTES.get(key, BOUQUET_PALETTES["blush_lily"])

    def _rebuild_vbo(self, ctx: moderngl.Context) -> None:
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None

        pal = self._active_palette()
        dens = float(self.params["density"])
        verts = _build_full_bouquet(pal, dens)
        self._vbo = ctx.buffer(verts.tobytes())
        assert self._program is not None
        self._vao = ctx.vertex_array(
            self._program,
            [(self._vbo, "3f 3f 3f 4f", "aPos", "aNormal", "aColor", "aMeta")],
        )
        self._vertex_count = len(verts)
        self._built_key = (str(self.params["palette"]), round(dens, 2), pal["lily_base"])
        self._geometry_dirty = False

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        self._image_palette = _extract_bouquet_palette_from_image(image)
        if str(self.params["palette"]) == "image":
            self._geometry_dirty = True

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized or self._program is None:
            return

        pal = self._active_palette()
        key = (str(self.params["palette"]), round(float(self.params["density"]), 2), pal["lily_base"])
        if self._geometry_dirty or key != self._built_key or self._vao is None:
            self._rebuild_vbo(ctx)
        if self._vao is None or self._vertex_count == 0:
            return

        # Donanım Z-tamponlu opak/kadife 3B parçacık çizimi
        ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.BLEND)

        self.set_uniform_if_present(self._program, "uMVP", state.mvp.T.astype(np.float32).tobytes())
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uIntro", float(state.intro))
        self.set_uniform_if_present(self._program, "uTurnSpeed", float(self.params["turn_speed"]))
        self.set_uniform_if_present(self._program, "uPointSize", float(self.params["point_size"]))
        self.set_uniform_if_present(self._program, "uShowButterfly", 1.0 if bool(self.params["show_butterfly"]) else 0.0)
        self.set_uniform_if_present(self._program, "uResolution", (float(state.resolution[0]), float(state.resolution[1])))
        self.set_uniform_if_present(self._program, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(self._program, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(self._program, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(self._program, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(self._program, "uBrightness", float(self.params["brightness"]))

        self._vao.render(moderngl.POINTS, vertices=self._vertex_count)

    def release(self) -> None:
        for obj in (self._vao, self._vbo, self._program):
            if obj is not None:
                obj.release()
        self._initialized = False
