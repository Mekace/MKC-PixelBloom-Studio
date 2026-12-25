"""Faz 5 Efekt 13: 3D Açılan Lale Buketi — GPU Morphing Tomurcuktan Açılan Çiğ Taneli 3B Laleler."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

TAU = 2.0 * math.pi

TULIP_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "pink_cream": {
        "petal_pale": (1.00, 0.94, 0.92),
        "petal_mid": (0.96, 0.42, 0.56),
        "petal_deep": (0.74, 0.14, 0.30),
        "petal_base": (0.98, 0.90, 0.62),
        "stem": (0.14, 0.42, 0.20),
        "leaf_dark": (0.07, 0.26, 0.14),
        "leaf_light": (0.22, 0.54, 0.26),
        "wrap_dark": (0.34, 0.24, 0.18),
        "wrap_light": (0.68, 0.54, 0.42),
        "ribbon": (0.86, 0.72, 0.66),
    },
    "burnt_orange": {
        "petal_pale": (1.00, 0.93, 0.76),
        "petal_mid": (0.95, 0.40, 0.08),
        "petal_deep": (0.66, 0.16, 0.02),
        "petal_base": (1.00, 0.84, 0.36),
        "stem": (0.14, 0.38, 0.18),
        "leaf_dark": (0.06, 0.22, 0.12),
        "leaf_light": (0.22, 0.48, 0.24),
        "wrap_dark": (0.22, 0.16, 0.12),
        "wrap_light": (0.56, 0.42, 0.30),
        "ribbon": (0.92, 0.44, 0.12),
    },
    "crimson_velvet": {
        "petal_pale": (1.00, 0.76, 0.80),
        "petal_mid": (0.88, 0.10, 0.20),
        "petal_deep": (0.42, 0.02, 0.08),
        "petal_base": (0.96, 0.82, 0.44),
        "stem": (0.10, 0.34, 0.16),
        "leaf_dark": (0.05, 0.20, 0.11),
        "leaf_light": (0.18, 0.44, 0.22),
        "wrap_dark": (0.12, 0.12, 0.15),
        "wrap_light": (0.34, 0.34, 0.40),
        "ribbon": (0.82, 0.12, 0.20),
    },
    "midnight_tulip": {
        "petal_pale": (0.88, 0.95, 1.00),
        "petal_mid": (0.16, 0.44, 0.98),
        "petal_deep": (0.05, 0.12, 0.48),
        "petal_base": (0.62, 0.86, 1.00),
        "stem": (0.08, 0.32, 0.26),
        "leaf_dark": (0.04, 0.18, 0.16),
        "leaf_light": (0.14, 0.42, 0.36),
        "wrap_dark": (0.12, 0.14, 0.22),
        "wrap_light": (0.38, 0.44, 0.58),
        "ribbon": (0.56, 0.78, 1.00),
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
    return _normalize(np.cross(du, dv)).astype(np.float32)


def _flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    y = axis / max(float(np.linalg.norm(axis)), 1e-6)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(y[2])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x0 = np.cross(ref, y)
    x0 = x0 / max(float(np.linalg.norm(x0)), 1e-6)
    z0 = np.cross(y, x0)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * x0 + s * z0, y, -s * x0 + c * z0], axis=0).astype(np.float32)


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
    deep_b = boost(c_dark * 0.72, 1.35)
    pale_b = np.clip(c_bright * 0.45 + np.array([0.55, 0.53, 0.51], dtype=np.float32), 0.62, 1.0)
    return {
        "petal_pale": tuple(float(x) for x in pale_b),
        "petal_mid": tuple(float(x) for x in mid_b),
        "petal_deep": tuple(float(x) for x in deep_b),
        "petal_base": (0.98, 0.90, 0.56),
        "stem": (0.14, 0.42, 0.20),
        "leaf_dark": (0.07, 0.25, 0.13),
        "leaf_light": (0.22, 0.52, 0.25),
        "wrap_dark": (0.30, 0.22, 0.16),
        "wrap_light": (0.64, 0.52, 0.40),
        "ribbon": tuple(float(x) for x in pale_b),
    }


def _pack_tulip_pts(
    p_closed: np.ndarray,
    p_open: np.ndarray,
    n_closed: np.ndarray,
    n_open: np.ndarray,
    col: np.ndarray,
    order: np.ndarray,
    part_type: float,
    delay: float,
    rng: np.random.Generator,
    jitter: float = 0.0028,
) -> np.ndarray:
    n = len(p_closed)
    out = np.empty((n, 19), dtype=np.float32)
    j = rng.normal(0.0, jitter, size=(n, 3)).astype(np.float32) if jitter > 0.0 else 0.0
    out[:, 0:3] = np.nan_to_num(p_closed, nan=0.0, posinf=0.0, neginf=0.0) + j
    out[:, 3:6] = np.nan_to_num(p_open, nan=0.0, posinf=0.0, neginf=0.0) + j
    out[:, 6:9] = _normalize(np.nan_to_num(n_closed, nan=0.0, posinf=0.0, neginf=0.0))
    out[:, 9:12] = _normalize(np.nan_to_num(n_open, nan=0.0, posinf=0.0, neginf=0.0))
    out[:, 12:15] = np.clip(np.nan_to_num(col, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.2)
    out[:, 15] = np.clip(order, 0.0, 1.0)
    out[:, 16] = float(part_type)
    out[:, 17] = float(delay)
    out[:, 18] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    return out


def _eval_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, ts: np.ndarray) -> np.ndarray:
    t = ts[:, None]
    u = 1.0 - t
    return ((u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3).astype(np.float32)


def _build_tulip_bouquet(
    pal: dict[str, tuple[float, float, float]], tulip_count: int, density: float
) -> np.ndarray:
    """Tomurcuktan açılan 3B parçacık laleler, çiğ damlaları, uzun şerit yapraklar ve sargı."""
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
    c_anther = np.array([0.22, 0.14, 0.18], dtype=np.float32)
    c_pistil = np.array([0.74, 0.86, 0.42], dtype=np.float32)

    # --- 1. ŞIK ALT BUKET SARGISI + KURDELE BAĞI ---
    na, ns = int(125 * density), int(85 * density)
    a = np.linspace(0.0, TAU, na, endpoint=False, dtype=np.float32)[:, None]
    s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[None, :]
    fold = np.sin(a * 8.0) * 0.08 + np.sin(a * 14.0 + 1.1) * 0.03
    stops = np.array([0.0, 0.30, 0.56, 0.84, 1.0], dtype=np.float32)
    radii = np.array([0.16, 0.105, 0.17, 0.30, 0.36], dtype=np.float32)
    heights = np.array([-0.96, -0.64, -0.38, -0.14, -0.02], dtype=np.float32)
    r = np.interp(s[0], stops, radii)[None, :] * (1.0 + fold * np.clip((s - 0.32) / 0.68, 0.0, 1.0))
    y = np.interp(s[0], stops, heights)[None, :] + 0.03 * np.sin(a * 4.0) * np.clip((s - 0.35) / 0.65, 0.0, 1.0)
    gw = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1).astype(np.float32)
    nw = _sheet_normals(gw)
    tone = np.clip(0.28 + 0.52 * s + 0.20 * fold, 0.0, 1.0)
    cw = c_wdark * (1.0 - tone[..., None]) + c_wlight * tone[..., None]
    # Bel kurdelesi bandı (s 0.25..0.37 arası)
    rib_mask = (s > 0.25) & (s < 0.37)
    cw[:, rib_mask[0]] = c_ribbon
    ow = np.clip((gw[..., 1] + 1.0) * 0.35, 0.0, 0.45).ravel()
    chunks.append(_pack_tulip_pts(gw.reshape(-1, 3), gw.reshape(-1, 3), nw.reshape(-1, 3), nw.reshape(-1, 3), cw.reshape(-1, 3), ow, 0.0, 0.0, rng))

    # --- 2. 7-11 LALE KONUMU (Doğal Katmanlı Demet) ---
    all_slots = (
        # (tip_x, tip_y, tip_z, size, delay)
        (0.00, 0.54, 0.02, 0.36, 0.00),
        (-0.26, 0.42, 0.16, 0.34, 0.08),
        (0.27, 0.40, 0.14, 0.34, 0.12),
        (-0.18, 0.46, -0.22, 0.33, 0.16),
        (0.20, 0.44, -0.20, 0.33, 0.20),
        (-0.42, 0.24, -0.02, 0.31, 0.24),
        (0.42, 0.22, -0.04, 0.31, 0.28),
        (0.02, 0.28, 0.32, 0.31, 0.18),
        (-0.04, 0.32, -0.34, 0.30, 0.26),
        (-0.34, 0.18, 0.24, 0.29, 0.30),
        (0.34, 0.16, 0.24, 0.29, 0.32),
    )
    count = max(3, min(len(all_slots), int(tulip_count)))

    # Lale profil düğümleri (Video #7 kodundaki kapalı/açık kupa profilleri!)
    knots = np.array([0.0, 0.16, 0.44, 0.76, 1.0], dtype=np.float32)
    closed_prof = np.array([0.045, 0.24, 0.34, 0.26, 0.08], dtype=np.float32)
    open_prof = np.array([0.045, 0.30, 0.48, 0.56, 0.62], dtype=np.float32)
    poly_closed = np.polyfit(knots, closed_prof, 4)
    poly_open = np.polyfit(knots, open_prof, 4)

    ns_p = max(24, int(46 * density))
    nu_p = max(14, int(24 * density))
    s_col = np.linspace(0.0, 1.0, ns_p, dtype=np.float32)[:, None]
    u_row = np.linspace(-1.0, 1.0, nu_p, dtype=np.float32)[None, :]
    outline = (np.sin(math.pi * (0.14 + 0.64 * s_col)) ** 0.65) * ((1.0 - (s_col ** 6)) ** 0.52)

    for idx in range(count):
        tx, ty, tz, size, delay = all_slots[idx]
        tip = np.array([tx, ty, tz], dtype=np.float32)
        base = np.array([tx * 0.14, -0.66, tz * 0.14], dtype=np.float32)
        p1 = base * 0.65 + tip * 0.35 + np.array([tx * 0.10, 0.10, tz * 0.10], dtype=np.float32)
        p2 = base * 0.28 + tip * 0.72 + np.array([tx * 0.06, 0.06, tz * 0.06], dtype=np.float32)

        # Sap noktaları (tüp)
        st_n = max(26, int(42 * density))
        st_sides = 8
        ts = np.linspace(0.0, 1.0, st_n, dtype=np.float32)
        curve = _eval_bezier(base, p1, p2, tip, ts)
        tang = np.gradient(curve, axis=0)
        tang = _normalize(tang)
        axis = _normalize(tang[-1] + np.array([tx * 0.24, 0.35, tz * 0.24], dtype=np.float32))

        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        sa = _normalize(np.cross(tang, ref))
        sb = _normalize(np.cross(tang, sa))
        ang_s = np.linspace(0.0, TAU, st_sides, endpoint=False, dtype=np.float32)[None, :]
        rad_s = 0.015 * (1.0 - 0.18 * ts)[:, None]
        tube = (
            curve[:, None, :]
            + (sa[:, None, :] * np.cos(ang_s)[..., None] + sb[:, None, :] * np.sin(ang_s)[..., None]) * rad_s[..., None]
        ).astype(np.float32)
        tnrm = _normalize(tube - curve[:, None, :]).astype(np.float32)
        tcol = np.broadcast_to(c_stem * (0.78 + 0.34 * ts[:, None, None]), tube.shape).copy()
        tord = (0.28 + 0.32 * ts[:, None]).repeat(st_sides, axis=1).ravel()
        chunks.append(_pack_tulip_pts(tube.reshape(-1, 3), tube.reshape(-1, 3), tnrm.reshape(-1, 3), tnrm.reshape(-1, 3), tcol.reshape(-1, 3), tord, 0.0, delay, rng))

        # --- 6 MORPHING LALE TAÇ YAPRAĞI (KAPALI -> AÇIK) ---
        frame = _flower_frame(axis, float(rng.uniform(0.0, TAU)))
        tulip_h = size * 1.18
        tulip_w = size * 0.96

        for k in range(6):
            outer = (k % 2 == 0)
            turn = float(rng.uniform(-0.08, 0.08))
            tall = float(rng.uniform(0.95, 1.05))
            wave_ph = float(rng.uniform(0.0, TAU))
            ang = TAU * k / 6.0 + turn + math.radians(60.0) * outline * u_row

            grids: list[np.ndarray] = []
            for is_open, poly in ((False, poly_closed), (True, poly_open)):
                r_p = np.polyval(poly, s_col) * tulip_w
                r_p = r_p * (1.07 if outer else 0.97) + 0.025 * size * (u_row * u_row)
                if is_open:
                    flare = 0.24 * size * (s_col ** 1.8) * (1.15 if outer else 0.88)
                    r_p = r_p + flare
                # İnce organik kıvrım dalgası
                r_p = r_p + 0.008 * size * np.cos(u_row * 9.0 + wave_ph) * np.sin(math.pi * s_col)
                h_p = tulip_h * tall * s_col * (1.0 if outer else 1.03)
                if is_open:
                    h_p = h_p * (0.90 if outer else 0.95) - 0.05 * size * (s_col ** 3)
                h_p_b = np.broadcast_to(h_p, (ns_p, nu_p))
                loc = np.stack([r_p * np.cos(ang), h_p_b, r_p * np.sin(ang)], axis=-1).astype(np.float32)
                grids.append((loc @ frame) + tip)

            g_closed, g_open = grids[0], grids[1]
            n_closed, n_open = _sheet_normals(g_closed), _sheet_normals(g_open)

            # Lale renk alevi (krem taban -> canlı pembe/alev orta damar -> zarif ince çizgiler!)
            border = 0.68 + 0.06 * np.sin(15.0 * s_col + wave_ph) + 0.05 * np.sin(27.0 * s_col)
            flame = np.clip((border - np.abs(u_row)) / 0.42 + 0.45, 0.0, 1.0) * np.clip((s_col - 0.08) / 0.45, 0.0, 1.0)
            heart = np.exp(-((u_row / 0.46) ** 2)) * np.clip((s_col - 0.15) / 0.55, 0.0, 1.0)
            vein = (0.5 + 0.5 * np.cos(u_row * 16.0 * (1.0 - 0.2 * s_col))) ** 3
            base_glow = np.exp(-((s_col / 0.18) ** 2))

            col = c_pale * (1.0 - flame[..., None]) + c_mid * flame[..., None]
            col = col * (1.0 - 0.45 * heart[..., None] * flame[..., None]) + c_deep * (0.45 * heart[..., None] * flame[..., None])
            col = col * (1.0 - 0.18 * vein[..., None] * flame[..., None]) + c_deep * (0.18 * vein[..., None] * flame[..., None])
            col = col * (1.0 - 0.72 * base_glow[..., None]) + c_base * (0.72 * base_glow[..., None])

            ord_p = (0.52 + 0.28 * s_col + delay * 0.12).repeat(nu_p, axis=1).ravel()
            chunks.append(
                _pack_tulip_pts(
                    g_closed.reshape(-1, 3),
                    g_open.reshape(-1, 3),
                    n_closed.reshape(-1, 3),
                    n_open.reshape(-1, 3),
                    col.reshape(-1, 3),
                    ord_p,
                    1.0,
                    delay,
                    rng,
                )
            )

            # Dış yaprakların üzerinde parlayan çiğ damlaları (DEWDROPS — Video #7!)
            if outer:
                dew_pts_c = []
                dew_pts_o = []
                dew_n_c = []
                dew_n_o = []
                for _d in range(3):
                    si = int(rng.integers(int(ns_p * 0.30), int(ns_p * 0.84)))
                    ui = int(rng.integers(int(nu_p * 0.18), int(nu_p * 0.82)))
                    # Dışa hafif taşan parlak damla kümesi (9 mikro nokta)
                    pc_center = g_closed[si, ui] + n_closed[si, ui] * 0.008
                    po_center = g_open[si, ui] + n_open[si, ui] * 0.008
                    for _sub in range(6):
                        off = rng.normal(0.0, 0.005, size=3).astype(np.float32)
                        dew_pts_c.append(pc_center + off)
                        dew_pts_o.append(po_center + off)
                        dew_n_c.append(n_closed[si, ui])
                        dew_n_o.append(n_open[si, ui])
                dc = np.asarray(dew_pts_c, dtype=np.float32)
                do = np.asarray(dew_pts_o, dtype=np.float32)
                dnc = np.asarray(dew_n_c, dtype=np.float32)
                dno = np.asarray(dew_n_o, dtype=np.float32)
                dcol = np.full((len(dc), 3), 1.0, dtype=np.float32)
                chunks.append(_pack_tulip_pts(dc, do, dnc, dno, dcol, np.full(len(dc), 0.78, dtype=np.float32), 2.0, delay, rng))

        # --- 6 STAMEN + ORTA PİSTİL (Lale açılınca içinden görünür!) ---
        ns_st = max(12, int(18 * density))
        t_st = np.linspace(0.04, 1.0, ns_st, dtype=np.float32)
        for j in range(7):
            is_pistil = (j == 6)
            rad_j = np.zeros_like(t_st) if is_pistil else 0.055 * size * (0.4 + 0.6 * t_st)
            ang_j = TAU * j / 6.0
            h_j = tulip_h * (0.42 if is_pistil else 0.50) * t_st
            loc_c = np.stack([rad_j * 0.55 * math.cos(ang_j), h_j, rad_j * 0.55 * math.sin(ang_j)], axis=-1).astype(np.float32)
            loc_o = np.stack([rad_j * 1.45 * math.cos(ang_j), h_j, rad_j * 1.45 * math.sin(ang_j)], axis=-1).astype(np.float32)
            wc = (loc_c @ frame) + tip
            wo = (loc_o @ frame) + tip
            wn = _normalize(wo - tip)
            sc = np.broadcast_to(c_pistil if is_pistil else c_base, wc.shape).copy()
            if not is_pistil:
                sc[-4:] = c_anther
            chunks.append(_pack_tulip_pts(wc, wo, wn, wn, sc, np.full(ns_st, 0.72, dtype=np.float32), 3.0, delay, rng))

    # --- 3. UZUN KIVRIMLI LALE YAPRAKLARI (Şerit gibi dışa kavisli) ---
    leaf_cnt = 12
    nu_l, nv_l = max(24, int(44 * density)), max(9, int(14 * density))
    ul = np.linspace(0.0, 1.0, nu_l, dtype=np.float32)[:, None]
    vl = np.linspace(-1.0, 1.0, nv_l, dtype=np.float32)[None, :]
    for li in range(leaf_cnt):
        ang = TAU * li / leaf_cnt + float(rng.uniform(-0.15, 0.15))
        length = float(rng.uniform(0.72, 1.06))
        flare_r = float(rng.uniform(0.28, 0.54))
        w = (np.maximum(np.sin(math.pi * (ul ** 0.75)), 0.0) ** 0.78) * 0.105 * (1.0 - 0.25 * ul)
        # Uzun lale yaprağı: aşağıdan yukarı çıkar, sonra zarifçe dışa kıvrılır
        reach = 0.08 + flare_r * (ul ** 1.35)
        ly = -0.50 + length * (ul - 0.22 * (ul ** 2.6))
        lx = reach * math.cos(ang) - vl * w * math.sin(ang)
        lz = reach * math.sin(ang) + vl * w * math.cos(ang)
        # Boyuna içbükey oluk
        ly = ly - 0.018 * (1.0 - vl * vl) * np.sin(math.pi * ul)
        gl = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        nl = _sheet_normals(gl)
        ltone = np.clip(0.20 + 0.68 * ul + 0.15 * np.abs(vl), 0.0, 1.0)
        cl = c_ldark * (1.0 - ltone[..., None]) + c_llight * ltone[..., None]
        ol = (0.34 + 0.30 * ul).repeat(nv_l, axis=1).ravel()
        chunks.append(_pack_tulip_pts(gl.reshape(-1, 3), gl.reshape(-1, 3), nl.reshape(-1, 3), nl.reshape(-1, 3), cl.reshape(-1, 3), ol, 0.0, 0.0, rng))

    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


class TulipBloomEffect(BaseEffect):
    """GPU morphing ile kapalı tomurcuktan çiğ taneli açık lalelere dönüşen 3B parçacık buketi."""

    effect_id = "tulip_bloom"
    display_name = "3D Açılan Lale Buketi"
    description = (
        "Kapalı tomurcuklardan gerçek zamanlı GPU morphing ile açılan, çiğ damlalı ve "
        "damarlı 3B hacimsel parçacık lale buketi."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0
        self._image_palette: dict[str, tuple[float, float, float]] = TULIP_PALETTES["pink_cream"]
        self._built_key: tuple = ()

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="palette",
                label="Lale Renk Paleti",
                param_type="choice",
                default="pink_cream",
                choices=(
                    ("pink_cream", "Pembe & Krem Lale"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Altın"),
                    ("crimson_velvet", "Kızıl Kadife"),
                    ("midnight_tulip", "Gece Mavisi & İnci"),
                ),
                rebuilds_geometry=True,
                tooltip="Lale taçlarının, yapraklarının ve sargısının renk paleti.",
            ),
            ParamSpec(
                key="tulip_count",
                label="Lale Sayısı",
                param_type="int",
                default=9,
                min_val=3,
                max_val=11,
                step=1,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Buketteki 3B açılan lale sayısı.",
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
                key="density",
                label="Parçacık Yoğunluğu",
                param_type="float",
                default=1.00,
                min_val=0.60,
                max_val=1.40,
                step=0.10,
                decimals=2,
                rebuilds_geometry=True,
                tooltip="Lale yüzeylerindeki 3B nokta yoğunluğu.",
            ),
            ParamSpec(
                key="turn_speed",
                label="360° Dönüş Hızı",
                param_type="float",
                default=0.70,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Lale buketinin kendi ekseninde 360° dönüş hızı.",
            ),
            ParamSpec(
                key="point_size",
                label="Parçacık Boyutu",
                param_type="float",
                default=3.55,
                min_val=1.50,
                max_val=6.50,
                step=0.10,
                decimals=1,
                tooltip="Her 3B parçacığın piksel boyutu.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.18,
                min_val=0.50,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="Genel ışık ve çiğ tanesi parlaklığı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.48,
                min_val=0.0,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="Çiğ damlaları ve krem yaprak kenarlarındaki yumuşak hale.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Açılma Süresi",
                param_type="float",
                default=5.2,
                min_val=2.0,
                max_val=12.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Tomurcuk oluşumu ve lalelerin tek tek açılma süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.54)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("tulip_bloom.vert"),
            fragment_shader=self.load_shader_source("tulip_bloom.frag"),
        )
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
        dens = float(self.params["density"])
        verts = _build_tulip_bouquet(pal, cnt, dens)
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
        self._built_key = (str(self.params["palette"]), cnt, round(dens, 2), pal["petal_mid"])
        self._geometry_dirty = False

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
        if not self._initialized or self._program is None:
            return
        pal = self._active_palette()
        key = (str(self.params["palette"]), int(self.params["tulip_count"]), round(float(self.params["density"]), 2), pal["petal_mid"])
        if self._geometry_dirty or key != self._built_key or self._vao is None:
            self._rebuild_vbo(ctx)
        if self._vao is None or self._vertex_count == 0:
            return

        ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.BLEND)

        self.set_uniform_if_present(self._program, "uMVP", state.mvp.T.astype(np.float32).tobytes())
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uIntro", float(state.intro))
        self.set_uniform_if_present(self._program, "uBloomAmount", float(self.params["bloom_amount"]))
        self.set_uniform_if_present(self._program, "uTurnSpeed", float(self.params["turn_speed"]))
        self.set_uniform_if_present(self._program, "uPointSize", float(self.params["point_size"]))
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
