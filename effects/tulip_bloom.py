"""Faz 5 Efekt 13: 3D Açılan Lale Buketi — Katı 3B Kraft Külah, Geniş Saten Fiyonk, Çiğ Taneli GPU Morphing Laleler & Gün Işığı Huzmesi."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from core.mosaic_pass import DiamondMosaicPass
from effects.base_effect import BaseEffect, ParamSpec, RenderState

TAU = 2.0 * math.pi

TULIP_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "pink_cream": {
        "petal_pale": (0.98, 0.82, 0.84),
        "petal_mid": (0.90, 0.26, 0.42),
        "petal_deep": (0.58, 0.07, 0.20),
        "petal_base": (0.96, 0.86, 0.58),
        "stem": (0.12, 0.40, 0.14),
        "leaf_dark": (0.05, 0.22, 0.08),
        "leaf_light": (0.20, 0.50, 0.16),
        "wrap_dark": (0.30, 0.22, 0.15),
        "wrap_light": (0.68, 0.54, 0.40),
        "ribbon": (0.86, 0.42, 0.52),
    },
    "burnt_orange": {
        "petal_pale": (1.00, 0.88, 0.70),
        "petal_mid": (0.94, 0.36, 0.06),
        "petal_deep": (0.56, 0.12, 0.02),
        "petal_base": (1.00, 0.84, 0.38),
        "stem": (0.12, 0.36, 0.14),
        "leaf_dark": (0.05, 0.20, 0.08),
        "leaf_light": (0.20, 0.46, 0.16),
        "wrap_dark": (0.24, 0.17, 0.11),
        "wrap_light": (0.60, 0.46, 0.32),
        "ribbon": (0.90, 0.40, 0.10),
    },
    "crimson_velvet": {
        "petal_pale": (0.98, 0.68, 0.74),
        "petal_mid": (0.84, 0.08, 0.18),
        "petal_deep": (0.38, 0.02, 0.06),
        "petal_base": (0.96, 0.82, 0.44),
        "stem": (0.09, 0.32, 0.12),
        "leaf_dark": (0.04, 0.18, 0.08),
        "leaf_light": (0.16, 0.42, 0.16),
        "wrap_dark": (0.12, 0.11, 0.14),
        "wrap_light": (0.36, 0.34, 0.40),
        "ribbon": (0.82, 0.12, 0.20),
    },
    "midnight_tulip": {
        "petal_pale": (0.82, 0.92, 1.00),
        "petal_mid": (0.14, 0.40, 0.96),
        "petal_deep": (0.04, 0.10, 0.44),
        "petal_base": (0.58, 0.84, 1.00),
        "stem": (0.06, 0.28, 0.22),
        "leaf_dark": (0.03, 0.16, 0.14),
        "leaf_light": (0.14, 0.40, 0.34),
        "wrap_dark": (0.14, 0.15, 0.24),
        "wrap_light": (0.42, 0.46, 0.60),
        "ribbon": (0.54, 0.76, 1.00),
    },
}


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(n > 1e-5, v / np.maximum(n, 1e-5), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return np.nan_to_num(safe, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _sheet_normals(grid: np.ndarray) -> np.ndarray:
    du = np.empty_like(grid)
    du[1:-1] = grid[2:] - grid[:-2]
    du[0] = grid[1] - grid[0]
    du[-1] = grid[-1] - grid[-2]
    dv = np.empty_like(grid)
    dv[:, 1:-1] = grid[:, 2:] - grid[:, :-2]
    dv[:, 0] = grid[:, 1] - grid[:, 0]
    dv[:, -1] = grid[:, -1] - grid[:, -2]
    return _normalize(np.cross(du, dv))


def _flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    y = axis / max(float(np.linalg.norm(axis)), 1e-6)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(y[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x0 = np.cross(ref, y)
    x0 = x0 / max(float(np.linalg.norm(x0)), 1e-6)
    z0 = np.cross(y, x0)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * x0 + s * z0, y, -s * x0 + c * z0], axis=0).astype(np.float32)


def _grid_to_morph_tris(
    p_closed: np.ndarray,
    p_open: np.ndarray,
    n_closed: np.ndarray,
    n_open: np.ndarray,
    col: np.ndarray,
    order: np.ndarray,
    ao: np.ndarray,
    part_type: float,
    delay: float,
    wrap_u: bool = False,
) -> np.ndarray:
    """Çift-durumlu (kapalı -> açık) katı 3B yüzey ızgarasını (N*6, 19) üçgen tamponuna dönüştürür."""
    nu, nv = p_closed.shape[:2]
    col_b = np.broadcast_to(col, (nu, nv, 3))
    ord_b = np.broadcast_to(order, (nu, nv))
    ao_b = np.broadcast_to(ao, (nu, nv))

    if wrap_u:
        p_closed = np.concatenate([p_closed, p_closed[:1]], axis=0)
        p_open = np.concatenate([p_open, p_open[:1]], axis=0)
        n_closed = np.concatenate([n_closed, n_closed[:1]], axis=0)
        n_open = np.concatenate([n_open, n_open[:1]], axis=0)
        col_b = np.concatenate([col_b, col_b[:1]], axis=0)
        ord_b = np.concatenate([ord_b, ord_b[:1]], axis=0)
        ao_b = np.concatenate([ao_b, ao_b[:1]], axis=0)
        nu += 1

    verts = np.empty((nu, nv, 19), dtype=np.float32)
    verts[:, :, 0:3] = np.nan_to_num(p_closed, nan=0.0, posinf=0.0, neginf=0.0)
    verts[:, :, 3:6] = np.nan_to_num(p_open, nan=0.0, posinf=0.0, neginf=0.0)
    verts[:, :, 6:9] = _normalize(n_closed)
    verts[:, :, 9:12] = _normalize(n_open)
    verts[:, :, 12:15] = np.clip(np.nan_to_num(col_b, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.3)
    verts[:, :, 15] = np.clip(ord_b, 0.0, 1.0)
    verts[:, :, 16] = float(part_type)
    verts[:, :, 17] = float(delay)
    verts[:, :, 18] = np.clip(ao_b, 0.18, 1.0)

    v00 = verts[:-1, :-1].reshape(-1, 19)
    v10 = verts[1:, :-1].reshape(-1, 19)
    v01 = verts[:-1, 1:].reshape(-1, 19)
    v11 = verts[1:, 1:].reshape(-1, 19)

    n_q = v00.shape[0]
    out = np.empty((n_q * 6, 19), dtype=np.float32)
    out[0::6] = v00
    out[1::6] = v10
    out[2::6] = v11
    out[3::6] = v00
    out[4::6] = v11
    out[5::6] = v01
    return out


def _extract_tulip_palette_from_image(image: ProcessedImage) -> dict[str, tuple[float, float, float]]:
    rgba = image.rgba_image
    mask = rgba[:, :, 3] > 40
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    fg = rgb[mask] if int(np.count_nonzero(mask)) > 120 else rgb.reshape(-1, 3)
    lums = 0.299 * fg[:, 0] + 0.587 * fg[:, 1] + 0.114 * fg[:, 2]
    if int(np.count_nonzero(lums > 0.08)) > 80:
        fg = fg[lums > 0.08]
        lums = lums[lums > 0.08]
    sat = (np.max(fg, axis=1) - np.min(fg, axis=1)) / np.maximum(np.max(fg, axis=1), 1e-4)
    if int(np.count_nonzero(sat > 0.18)) > 60:
        fg = fg[sat > 0.18]
        lums = lums[sat > 0.18]
    order = np.argsort(lums)
    n = len(order)
    c_dark = fg[order[int(n * 0.20)]]
    c_mid = fg[order[int(n * 0.56)]]
    c_bright = fg[order[min(n - 1, int(n * 0.90))]]

    def boost(c: np.ndarray, f: float) -> np.ndarray:
        avg = float(np.mean(c))
        return np.clip(avg + (c - avg) * f, 0.0, 1.0)

    mid_b = boost(c_mid, 1.32)
    deep_b = boost(c_dark * 0.65, 1.35)
    pale_b = np.clip(c_bright * 0.45 + np.array([0.55, 0.51, 0.50], dtype=np.float32), 0.60, 1.0)
    return {
        "petal_pale": tuple(float(x) for x in pale_b),
        "petal_mid": tuple(float(x) for x in mid_b),
        "petal_deep": tuple(float(x) for x in deep_b),
        "petal_base": (0.98, 0.88, 0.54),
        "stem": (0.12, 0.40, 0.14),
        "leaf_dark": (0.05, 0.22, 0.08),
        "leaf_light": (0.20, 0.50, 0.16),
        "wrap_dark": (0.30, 0.22, 0.15),
        "wrap_light": (0.68, 0.54, 0.40),
        "ribbon": tuple(float(x) for x in np.clip(mid_b * 0.92 + 0.10, 0.25, 0.95)),
    }


def _build_solid_tulip_bouquet(
    pal: dict[str, tuple[float, float, float]], tulip_count: int
) -> np.ndarray:
    """07_tulip_closed & 07_tulip_open ruhunda katı 3B kraft külah, büyük saten fiyonk ve 11 açılan lale."""
    rng = np.random.default_rng(7077)
    chunks: list[np.ndarray] = []

    c_pale = np.array(pal["petal_pale"], dtype=np.float32)
    c_mid = np.array(pal["petal_mid"], dtype=np.float32)
    c_deep = np.array(pal["petal_deep"], dtype=np.float32)
    c_base = np.array(pal["petal_base"], dtype=np.float32)
    c_stem = np.array(pal["stem"], dtype=np.float32)
    c_ldark = np.array(pal["leaf_dark"], dtype=np.float32)
    c_llight = np.array(pal["leaf_light"], dtype=np.float32)
    c_wdark = np.array(pal["wrap_dark"], dtype=np.float32)
    c_wlight = np.array(pal["wrap_light"], dtype=np.float32)
    c_ribbon = np.array(pal["ribbon"], dtype=np.float32)
    c_anther = np.array([0.22, 0.12, 0.16], dtype=np.float32)
    c_pistil = np.array([0.72, 0.86, 0.36], dtype=np.float32)

    # --- 1. YÜKSEK, GENİŞ, KATLANMIŞ KRAFT KÂĞIT KÜLAH (07_tulip: laleleri arkadan ve yanlardan sarar!) ---
    for layer in range(2):
        na, ns = 96, 38
        a = np.linspace(0.0, TAU, na, endpoint=False, dtype=np.float32)[:, None]
        s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[None, :]

        # Bel y=-0.34, alt etek y=-0.92, üst yaka önde +0.08, arkada +0.62'ye kadar yükselir!
        stops = np.array([0.0, 0.28, 0.42, 0.72, 0.90, 1.0], dtype=np.float32)
        radii = np.array([0.24, 0.145, 0.14, 0.42, 0.62, 0.70], dtype=np.float32) + layer * 0.022
        heights = np.array([-0.92, -0.52, -0.34, 0.06, 0.34, 0.46], dtype=np.float32) + layer * 0.03

        r = np.interp(s[0], stops, radii)[None, :]
        y = np.interp(s[0], stops, heights)[None, :]

        up = np.clip((s - 0.40) / 0.60, 0.0, 1.0)
        # Ön yüzde (+Z, cos(a) > 0) derin V açıklığı (laleler net görünür), arka yüzde (-Z) yüksek kraft yaka!
        front_dip = np.clip((np.cos(a) - 0.10) / 0.90, 0.0, 1.0) * (up ** 1.2)
        back_rise = np.clip((-np.cos(a) + 0.35) / 1.35, 0.0, 1.0) * (up ** 1.1)
        pleat = np.sin(a * 10.0 + layer * 1.5) * 0.055 + np.sin(a * 5.0 + 0.6) * 0.065

        r = r * (1.0 + pleat * up + 0.06 * back_rise)
        y = y + back_rise * (0.28 if layer == 0 else 0.16) - front_dip * (0.24 if layer == 0 else 0.18)

        gw = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1).astype(np.float32)
        nw = _sheet_normals(gw)
        # Kraft kâğıt lif dokusu + kat gölgesi
        grain = 0.06 * np.sin(a * 36.0 + s * 22.0)
        tone = np.clip(0.32 + 0.42 * up + 0.24 * pleat * 5.0 + grain + 0.12 * layer, 0.0, 1.0)
        cw = c_wdark * (1.0 - tone[..., None]) + c_wlight * tone[..., None]
        ao = np.clip(0.50 + 0.45 * up + 0.15 * np.sin(a * 10.0) * up, 0.34, 1.0)
        ow = np.clip((gw[:, :, 1] + 0.95) * 0.30, 0.0, 0.46)
        chunks.append(_grid_to_morph_tris(gw, gw, nw, nw, cw, ow, ao, 0.0, 0.0, wrap_u=True))

    # --- 2. GENİŞ, DOLGUN 3B PEMBE SATEN FİYONK + ÇİFT KUYRUK (07_tulip'in ikonik bel fiyongu!) ---
    waist_y = -0.34
    ab = np.linspace(0.0, TAU, 56, endpoint=False, dtype=np.float32)[:, None]
    sb = np.linspace(-1.0, 1.0, 8, dtype=np.float32)[None, :]
    rb = 0.172 + 0.012 * (1.0 - sb * sb)
    yb = np.broadcast_to(waist_y + sb * 0.058, (56, 8))
    gb = np.stack([rb * np.sin(ab), yb, rb * np.cos(ab)], axis=-1).astype(np.float32)
    chunks.append(_grid_to_morph_tris(gb, gb, _sheet_normals(gb), _sheet_normals(gb), c_ribbon, np.full((56, 8), 0.24, dtype=np.float32), np.full((56, 8), 0.94, dtype=np.float32), 0.0, 0.0, wrap_u=True))

    # Merkez düğüm yastığı
    ak = np.linspace(0.0, TAU, 24, endpoint=False, dtype=np.float32)[:, None]
    vk = np.linspace(-1.0, 1.0, 10, dtype=np.float32)[None, :]
    rk = 0.068 * np.sqrt(np.maximum(1.0 - 0.55 * vk * vk, 0.05))
    gk = np.stack([rk * np.cos(ak) * 1.15, np.broadcast_to(waist_y + vk * 0.058, (24, 10)), 0.178 + rk * np.sin(ak) * 0.72], axis=-1).astype(np.float32)
    chunks.append(_grid_to_morph_tris(gk, gk, _sheet_normals(gk), _sheet_normals(gk), c_ribbon * 1.06, np.full((24, 10), 0.25, dtype=np.float32), np.full((24, 10), 0.98, dtype=np.float32), 0.0, 0.0, wrap_u=True))

    for side in (-1.0, 1.0):
        # Büyük dolgun 3B fiyonk halkası
        nu, nv = 36, 12
        u = np.linspace(0.0, TAU, nu, dtype=np.float32)[:, None]
        v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]
        lx = np.broadcast_to(side * (0.04 + 0.29 * (0.5 - 0.5 * np.cos(u))), (nu, nv))
        ly = waist_y + 0.125 * np.sin(u) * (0.62 + 0.38 * np.sin(u * 0.5)) + v * 0.056 * (0.45 + 0.55 * np.abs(np.sin(u * 0.5)))
        lz = 0.195 + 0.088 * np.sin(u * 0.5) + 0.020 * np.cos(v * 1.5)
        gl = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        ao_l = np.clip(0.62 + 0.38 * np.sin(u * 0.5), 0.42, 1.0)
        chunks.append(_grid_to_morph_tris(gl, gl, _sheet_normals(gl), _sheet_normals(gl), c_ribbon, np.full((nu, nv), 0.26, dtype=np.float32), ao_l, 0.0, 0.0))

        # Geniş dalgalı sarkan kuyruk (07_tulip'teki gibi alt eteğe kadar uzanan uzun şeritler!)
        nu_t, nv_t = 30, 8
        ut = np.linspace(0.0, 1.0, nu_t, dtype=np.float32)[:, None]
        vt = np.linspace(-1.0, 1.0, nv_t, dtype=np.float32)[None, :]
        tx = side * (0.04 + 0.22 * ut + 0.045 * np.sin(ut * 4.0)) + vt * (0.046 + 0.018 * ut)
        ty = np.broadcast_to(waist_y - 0.02 - 0.52 * ut, (nu_t, nv_t))
        tz = np.broadcast_to(0.215 + 0.060 * ut + 0.025 * np.sin(ut * 4.8), (nu_t, nv_t))
        gt = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
        chunks.append(_grid_to_morph_tris(gt, gt, _sheet_normals(gt), _sheet_normals(gt), c_ribbon * (0.86 + 0.20 * (1.0 - ut)[..., None]), np.full((nu_t, nv_t), 0.23, dtype=np.float32), np.full((nu_t, nv_t), 0.92, dtype=np.float32), 0.0, 0.0))

    # --- 3. 11 DOLGUN KATI 3B GPU-MORPHING LALE (Kraft yakanın içinde sıkıca kümelenmiş!) ---
    all_slots = (
        # (tip_x, tip_y, tip_z, size, delay, lean_x, lean_z)
        (0.00, 0.44, 0.08, 0.30, 0.00, 0.02, 0.20),
        (-0.22, 0.32, 0.20, 0.29, 0.06, -0.28, 0.36),
        (0.22, 0.30, 0.18, 0.29, 0.10, 0.30, 0.34),
        (-0.04, 0.20, 0.28, 0.28, 0.14, -0.06, 0.52),
        (-0.36, 0.26, 0.04, 0.28, 0.18, -0.52, 0.18),
        (0.36, 0.24, 0.02, 0.28, 0.20, 0.54, 0.16),
        (-0.18, 0.48, -0.10, 0.28, 0.22, -0.22, -0.06),
        (0.18, 0.46, -0.10, 0.28, 0.24, 0.24, -0.06),
        (-0.24, 0.14, 0.22, 0.27, 0.26, -0.36, 0.44),
        (0.24, 0.14, 0.22, 0.27, 0.28, 0.38, 0.44),
        (0.00, 0.56, -0.08, 0.28, 0.16, 0.00, -0.08),
    )
    count = max(3, min(len(all_slots), int(tulip_count)))

    # Referans videodaki gerçek lale profili: kapalı tombul yumurta -> geniş açılan kupa!
    knots = np.array([0.0, 0.16, 0.44, 0.76, 1.0], dtype=np.float32)
    closed_prof = np.array([0.04, 0.27, 0.38, 0.29, 0.10], dtype=np.float32)
    open_prof = np.array([0.04, 0.32, 0.48, 0.54, 0.58], dtype=np.float32)
    poly_closed = np.polyfit(knots, closed_prof, 4)
    poly_open = np.polyfit(knots, open_prof, 4)

    ns_p, nu_p = 22, 14
    s_col = np.linspace(0.0, 1.0, ns_p, dtype=np.float32)[:, None]
    u_row = np.linspace(-1.0, 1.0, nu_p, dtype=np.float32)[None, :]
    outline = (np.maximum(np.sin(math.pi * (0.14 + 0.64 * s_col)), 0.0) ** 0.65) * ((1.0 - (s_col ** 6)) ** 0.52)

    for idx in range(count):
        tx, ty, tz, size, delay, lx_ax, lz_ax = all_slots[idx]
        tip = np.array([tx, ty, tz], dtype=np.float32)
        axis = _normalize(np.array([lx_ax, 1.0, lz_ax], dtype=np.float32))
        frame = _flower_frame(axis, float(rng.uniform(0.0, TAU)))

        # Koyu yeşil lale sapı (buket belinden çiçek tabanına)
        st_s = np.linspace(0.0, 1.0, 12, dtype=np.float32)[:, None]
        st_a = np.linspace(0.0, TAU, 6, endpoint=False, dtype=np.float32)[None, :]
        base_s = np.array([tx * 0.18, waist_y, tz * 0.18], dtype=np.float32)
        c_line = base_s[None, :] * (1.0 - st_s) + tip[None, :] * st_s
        r_st = 0.018
        gs = np.stack([c_line[:, 0:1] + r_st * np.cos(st_a), np.broadcast_to(c_line[:, 1:2], (12, 6)), c_line[:, 2:3] + r_st * np.sin(st_a)], axis=-1).astype(np.float32)
        chunks.append(_grid_to_morph_tris(gs, gs, _sheet_normals(gs), _sheet_normals(gs), c_stem, np.full((12, 6), 0.36, dtype=np.float32), np.full((12, 6), 0.72, dtype=np.float32), 0.0, delay, wrap_u=False))

        tulip_h = size * 1.15
        tulip_w = size * 1.02

        for k in range(6):
            outer = (k % 2 == 0)
            turn = float(rng.uniform(-0.08, 0.08))
            tall = float(rng.uniform(0.95, 1.05))
            wave_ph = float(rng.uniform(0.0, TAU))
            ang = TAU * k / 6.0 + turn + math.radians(64.0) * outline * u_row

            grids: list[np.ndarray] = []
            for is_open, poly in ((False, poly_closed), (True, poly_open)):
                r_p = np.polyval(poly, s_col) * tulip_w
                r_p = r_p * (1.08 if outer else 0.94) + 0.022 * size * (u_row * u_row)
                if is_open:
                    flare = 0.22 * size * (s_col ** 1.8) * (1.18 if outer else 0.86)
                    r_p = r_p + flare
                r_p = r_p + 0.008 * size * np.cos(u_row * 10.0 + wave_ph) * np.sin(math.pi * s_col)
                h_p = tulip_h * tall * s_col * (1.0 if outer else 1.03)
                if is_open:
                    h_p = h_p * (0.90 if outer else 0.95) - 0.04 * size * (s_col ** 3)
                h_p_b = np.broadcast_to(h_p, (ns_p, nu_p))
                loc = np.stack([r_p * np.cos(ang), h_p_b, r_p * np.sin(ang)], axis=-1).astype(np.float32)
                grids.append((loc @ frame) + tip)

            g_closed, g_open = grids[0], grids[1]
            n_closed, n_open = _sheet_normals(g_closed), _sheet_normals(g_open)

            # Gerçekçi damarlı alev gradyanı + çiğ damlası gölge/parlaması (07_tulip kodundan doğrudan!)
            border = 0.70 + 0.06 * np.sin(16.0 * s_col + wave_ph) + 0.04 * np.sin(29.0 * s_col)
            flame = np.clip((border - np.abs(u_row)) / 0.40 + 0.48, 0.0, 1.0) * np.clip((s_col - 0.05) / 0.42, 0.0, 1.0)
            heart = np.exp(-((u_row / 0.48) ** 2)) * np.clip((s_col - 0.14) / 0.55, 0.0, 1.0)
            vein = (0.5 + 0.5 * np.cos(u_row * 15.0 * (1.0 - 0.2 * s_col))) ** 3
            base_g = np.exp(-((s_col / 0.18) ** 2))

            col = c_pale * (1.0 - flame[..., None]) + c_mid * flame[..., None]
            col = col * (1.0 - 0.48 * heart[..., None] * flame[..., None]) + c_deep * (0.48 * heart[..., None] * flame[..., None])
            col = col * (1.0 - 0.22 * vein[..., None] * flame[..., None]) + c_deep * (0.22 * vein[..., None] * flame[..., None])
            col = col * (1.0 - 0.72 * base_g[..., None]) + c_base * (0.72 * base_g[..., None])

            # Dış yaprak yüzeyine doğrudan boyalı kristal çiğ damlaları (07_tulip satır 326-331!)
            if outer:
                for _d in range(3):
                    ds = (s_col - float(rng.uniform(0.25, 0.82))) * 1.15
                    du = (u_row - float(rng.uniform(-0.65, 0.65))) * 0.45
                    drop = float(rng.uniform(0.032, 0.048))
                    # Alt gölge + parlak beyaz çiğ parıltısı
                    shadow = 1.0 - 0.34 * np.exp(-((ds + 0.85 * drop) ** 2 + du ** 2) / (drop ** 2))
                    col = col * shadow[..., None]
                    glint = 0.92 * np.exp(-(ds ** 2 + du ** 2) / ((0.72 * drop) ** 2))
                    col = col * (1.0 - glint[..., None]) + np.array([1.0, 1.0, 1.0], dtype=np.float32) * glint[..., None]

            ao = np.clip((0.46 if outer else 0.34) + 0.54 * s_col, 0.28, 1.0)
            ord_p = 0.44 + 0.32 * s_col + delay * 0.12
            chunks.append(_grid_to_morph_tris(g_closed, g_open, n_closed, n_open, col, ord_p, ao, 1.0, delay))

        # İç 6 stamen + yeşil pistil
        ns_st, sides = 10, 5
        t_st = np.linspace(0.04, 1.0, ns_st, dtype=np.float32)[:, None]
        a_st = np.linspace(0.0, TAU, sides, endpoint=False, dtype=np.float32)[None, :]
        for j in range(7):
            is_p = (j == 6)
            ang_j = TAU * j / 6.0
            h_j = tulip_h * (0.42 if is_p else 0.50) * t_st
            rc_j = np.zeros_like(t_st) if is_p else 0.045 * size * (0.3 + 0.7 * t_st)
            ro_j = np.zeros_like(t_st) if is_p else 0.115 * size * (0.3 + 0.7 * t_st)
            tr = size * (0.028 if is_p else 0.016)
            lc = np.stack([rc_j * math.cos(ang_j) + tr * np.cos(a_st), np.broadcast_to(h_j, (ns_st, sides)), rc_j * math.sin(ang_j) + tr * np.sin(a_st)], axis=-1).astype(np.float32)
            lo = np.stack([ro_j * math.cos(ang_j) + tr * np.cos(a_st), np.broadcast_to(h_j, (ns_st, sides)), ro_j * math.sin(ang_j) + tr * np.sin(a_st)], axis=-1).astype(np.float32)
            wc = (lc @ frame) + tip
            wo = (lo @ frame) + tip
            sc = np.where(t_st[..., None] > 0.75, c_pistil if is_p else c_anther, c_base).astype(np.float32)
            chunks.append(_grid_to_morph_tris(wc, wo, _sheet_normals(wc), _sheet_normals(wo), sc, np.full((ns_st, sides), 0.70, dtype=np.float32), np.full((ns_st, sides), 0.85, dtype=np.float32), 2.0, delay))

    # --- 4. KRAFT KÜLAH İÇİNDEKİ GENİŞ PARLAK ZÜMRÜT LALE YAPRAKLARI ---
    nu_l, nv_l = 18, 8
    ul = np.linspace(0.0, 1.0, nu_l, dtype=np.float32)[:, None]
    vl = np.linspace(-1.0, 1.0, nv_l, dtype=np.float32)[None, :]
    for li in range(14):
        ang = TAU * li / 14.0 + float(rng.uniform(-0.14, 0.14))
        length = float(rng.uniform(0.62, 0.88))
        flare_r = float(rng.uniform(0.26, 0.44))
        w = (np.maximum(np.sin(math.pi * (ul ** 0.75)), 0.0) ** 0.76) * 0.12 * (1.0 - 0.22 * ul)
        reach = 0.08 + flare_r * (ul ** 1.32)
        ly = -0.30 + length * (ul - 0.18 * (ul ** 2.6)) - 0.02 * (1.0 - vl * vl) * np.sin(math.pi * ul)
        lx = reach * math.cos(ang) - vl * w * math.sin(ang)
        lz = reach * math.sin(ang) + vl * w * math.cos(ang)
        gl = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        nl = _sheet_normals(gl)
        ltone = np.clip(0.18 + 0.68 * ul + 0.15 * np.abs(vl), 0.0, 1.0)
        cl = c_ldark * (1.0 - ltone[..., None]) + c_llight * ltone[..., None]
        ao_l = np.clip(0.36 + 0.60 * ul, 0.30, 1.0)
        chunks.append(_grid_to_morph_tris(gl, gl, nl, nl, cl, 0.34 + 0.26 * ul, ao_l, 0.0, 0.0))

    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


class TulipBloomEffect(BaseEffect):
    """Katı 3B kraft külah, büyük saten fiyonk, çiğ taneli açılan laleler ve sinematik gün ışığı huzmesi."""

    effect_id = "tulip_bloom"
    display_name = "3D Açılan Lale Buketi"
    description = (
        "Katlanmış kraft külah ve geniş saten fiyonk içinde kapalı tomurcuktan gerçek zamanlı "
        "GPU morphing ile açılan, çiğ damlalı 3B laleler, gün ışığı huzmesi ve uçuşan piksel yapraklar."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0
        self._mosaic: Optional[DiamondMosaicPass] = None
        self._image_palette: dict[str, tuple[float, float, float]] = TULIP_PALETTES["pink_cream"]
        self._built_key: tuple = ()

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="render_style",
                label="Görsel Doku Stili",
                param_type="choice",
                default="mosaic",
                choices=(
                    ("mosaic", "Kod Mozaiği (diamondart)"),
                    ("shimmer", "Işıltılı Kadife (hamko)"),
                    ("silk", "Sinematik İpek 3B"),
                ),
                tooltip="Mikro-kod mozaiği, parıltılı kadife veya pürüzsüz sinematik 3B doku.",
            ),
            ParamSpec(
                key="palette",
                label="Lale Renk Paleti",
                param_type="choice",
                default="pink_cream",
                choices=(
                    ("pink_cream", "Pembe & Kraft Lale"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Altın"),
                    ("crimson_velvet", "Kızıl Kadife"),
                    ("midnight_tulip", "Gece Mavisi & İnci"),
                ),
                rebuilds_geometry=True,
                tooltip="Lale taçlarının, yapraklarının, kraft külah ve fiyonkun renk paleti.",
            ),
            ParamSpec(
                key="tulip_count",
                label="Lale Sayısı",
                param_type="int",
                default=11,
                min_val=5,
                max_val=11,
                step=1,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Kraft külah içindeki açılan 3B lale sayısı.",
            ),
            ParamSpec(
                key="bloom_amount",
                label="Açılma Derecesi",
                param_type="float",
                default=1.00,
                min_val=0.0,
                max_val=1.15,
                step=0.05,
                decimals=2,
                tooltip="0 = kapalı tomurcuk, 1.0 = tamamen açılmış lale (Intro ile otomatik açılır).",
            ),
            ParamSpec(
                key="tile_size",
                label="Mozaik Hücre Boyutu",
                param_type="float",
                default=6.5,
                min_val=4.0,
                max_val=14.0,
                step=0.5,
                decimals=1,
                unit="px",
                tooltip="Kod Mozaiği modundaki mikro karakter hücresi boyutu.",
            ),
            ParamSpec(
                key="god_ray",
                label="Gün Işığı Huzmesi",
                param_type="float",
                default=1.05,
                min_val=0.0,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="Sol üstten buketin üzerine düşen sıcak sinematik ışık huzmesi.",
            ),
            ParamSpec(
                key="floating_petals",
                label="Uçuşan Piksel Yapraklar",
                param_type="float",
                default=1.00,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Buket etrafında süzülen mini pembe piksel yapraklar ve yıldız pırıltıları.",
            ),
            ParamSpec(
                key="turn_speed",
                label="Salınım / 360° Dönüş",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Yumuşak vitrin salınımı (<=1.15) veya tam 360° dönüş (>1.15).",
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
                tooltip="Genel ışık ve çiğ damlası parlaklığı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.40,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Çiğ damlaları ve sıcak ışık kenarlarındaki yumuşak hale.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Açılma Süresi",
                param_type="float",
                default=5.4,
                min_val=2.0,
                max_val=12.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Buketin oluşup lalelerin kapalı tomurcuktan açılma süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.56)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("tulip_bloom.vert"),
            fragment_shader=self.load_shader_source("tulip_bloom.frag"),
        )
        self._mosaic = DiamondMosaicPass(ctx)
        self._rebuild_vbo(ctx)
        self._initialized = True

    def _active_palette(self) -> dict[str, tuple[float, float, float]]:
        key = str(self.params["palette"])
        if key == "image":
            return self._image_palette
        return TULIP_PALETTES.get(key, TULIP_PALETTES["pink_cream"])

    def _rebuild_vbo(self, ctx: moderngl.Context) -> None:
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None

        pal = self._active_palette()
        cnt = int(self.params["tulip_count"])
        verts = _build_solid_tulip_bouquet(pal, cnt)
        self._vbo = ctx.buffer(verts.tobytes())
        assert self._program is not None
        self._vao = ctx.vertex_array(
            self._program,
            [
                (
                    self._vbo,
                    "3f 3f 3f 3f 3f 4f",
                    "aPosClosed",
                    "aPosOpen",
                    "aNrmClosed",
                    "aNrmOpen",
                    "aColor",
                    "aMeta",
                )
            ],
        )
        self._vertex_count = len(verts)
        self._built_key = (str(self.params["palette"]), cnt, pal["petal_mid"])
        self._geometry_dirty = False

    def requires_image(self) -> bool:
        return False

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        self._image_palette = _extract_tulip_palette_from_image(image)
        if str(self.params["palette"]) == "image":
            self._geometry_dirty = True

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized or self._program is None or self._mosaic is None:
            return
        pal = self._active_palette()
        key = (str(self.params["palette"]), int(self.params["tulip_count"]), pal["petal_mid"])
        if self._geometry_dirty or key != self._built_key or self._vao is None:
            self._rebuild_vbo(ctx)
        if self._vao is None or self._vertex_count == 0:
            return

        vw, vh = max(16, int(state.resolution[0])), max(16, int(state.resolution[1]))
        target_fbo, target_vp = self._mosaic.begin_solid_pass(vw, vh)

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)

        self.set_uniform_if_present(self._program, "uMVP", state.mvp.T.astype(np.float32).tobytes())
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uIntro", float(state.intro))
        self.set_uniform_if_present(self._program, "uBloomAmount", float(self.params["bloom_amount"]))
        self.set_uniform_if_present(self._program, "uTurnSpeed", float(self.params["turn_speed"]))
        self.set_uniform_if_present(self._program, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(self._program, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(self._program, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(self._program, "uAudioMid", float(state.audio_mid))

        self._vao.render(moderngl.TRIANGLES, vertices=self._vertex_count)

        style_map = {"mosaic": 0, "shimmer": 1, "silk": 2}
        self._mosaic.composite_to_target(
            target_fbo=target_fbo,
            target_vp=target_vp,
            render_style=style_map.get(str(self.params["render_style"]), 0),
            tile_size=float(self.params["tile_size"]),
            god_ray=float(self.params["god_ray"]),
            petal_tint=pal["petal_mid"],
            floating_petals=float(self.params["floating_petals"]),
            time_sec=float(state.time),
            intro=float(state.intro),
            brightness=float(self.params["brightness"]),
            audio_mid=float(state.audio_mid),
        )

    def release(self) -> None:
        if self._mosaic is not None:
            self._mosaic.release()
            self._mosaic = None
        for obj in (self._vao, self._vbo, self._program):
            if obj is not None:
                obj.release()
        self._initialized = False
