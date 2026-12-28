"""Faz 5 Efekt 12: 3D Buket & Kelebek — Katı 3B Stargazer Zambak, Spiral Gül, Külah, Fiyonk & Morpho Kelebek (diamondart / hamko ruhu)."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from core.mosaic_pass import DiamondMosaicPass
from effects.base_effect import BaseEffect, ParamSpec, RenderState

TAU = 2.0 * math.pi
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

BOUQUET_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "blush_lily": {
        "lily_base": (0.88, 0.18, 0.48),
        "lily_edge": (1.00, 0.94, 0.96),
        "lily_spot": (0.42, 0.04, 0.18),
        "rose_dark": (0.36, 0.05, 0.14),
        "rose_light": (0.86, 0.34, 0.48),
        "paper_dark": (0.42, 0.24, 0.30),
        "paper_light": (0.86, 0.68, 0.74),
        "ribbon": (0.94, 0.78, 0.84),
        "leaf_dark": (0.04, 0.18, 0.08),
        "leaf_light": (0.18, 0.46, 0.20),
        "bfly_core": (0.10, 0.58, 1.00),
        "bfly_rim": (0.03, 0.14, 0.40),
    },
    "burnt_orange": {
        "lily_base": (0.90, 0.34, 0.05),
        "lily_edge": (1.00, 0.93, 0.82),
        "lily_spot": (0.42, 0.10, 0.02),
        "rose_dark": (0.38, 0.09, 0.02),
        "rose_light": (0.95, 0.50, 0.14),
        "paper_dark": (0.34, 0.22, 0.13),
        "paper_light": (0.76, 0.60, 0.42),
        "ribbon": (0.88, 0.36, 0.06),
        "leaf_dark": (0.05, 0.18, 0.09),
        "leaf_light": (0.20, 0.44, 0.20),
        "bfly_core": (1.00, 0.62, 0.16),
        "bfly_rim": (0.28, 0.09, 0.02),
    },
    "midnight_blue": {
        "lily_base": (0.10, 0.36, 0.96),
        "lily_edge": (0.88, 0.96, 1.00),
        "lily_spot": (0.04, 0.10, 0.42),
        "rose_dark": (0.04, 0.09, 0.38),
        "rose_light": (0.28, 0.64, 1.00),
        "paper_dark": (0.12, 0.14, 0.24),
        "paper_light": (0.44, 0.50, 0.66),
        "ribbon": (0.64, 0.82, 1.00),
        "leaf_dark": (0.03, 0.17, 0.15),
        "leaf_light": (0.14, 0.42, 0.38),
        "bfly_core": (0.46, 0.88, 1.00),
        "bfly_rim": (0.05, 0.16, 0.44),
    },
    "crimson_noir": {
        "lily_base": (0.82, 0.08, 0.20),
        "lily_edge": (1.00, 0.86, 0.88),
        "lily_spot": (0.32, 0.02, 0.06),
        "rose_dark": (0.28, 0.02, 0.06),
        "rose_light": (0.88, 0.16, 0.26),
        "paper_dark": (0.09, 0.09, 0.12),
        "paper_light": (0.28, 0.28, 0.34),
        "ribbon": (0.84, 0.12, 0.20),
        "leaf_dark": (0.04, 0.16, 0.08),
        "leaf_light": (0.16, 0.38, 0.18),
        "bfly_core": (0.98, 0.72, 0.24),
        "bfly_rim": (0.26, 0.06, 0.08),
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


def _grid_to_tris(
    pos: np.ndarray,
    nrm: np.ndarray,
    col: np.ndarray,
    order: np.ndarray,
    ao: np.ndarray,
    part_type: float,
    seed: float,
    wrap_u: bool = False,
) -> np.ndarray:
    """(Nu, Nv, 3) katı 3B yüzey ızgarasını su geçirmez (N_tri*3, 13) üçgen tamponuna çevirir."""
    nu, nv = pos.shape[:2]
    col_b = np.broadcast_to(col, (nu, nv, 3))
    ord_b = np.broadcast_to(order, (nu, nv))
    ao_b = np.broadcast_to(ao, (nu, nv))

    if wrap_u:
        pos = np.concatenate([pos, pos[:1]], axis=0)
        nrm = np.concatenate([nrm, nrm[:1]], axis=0)
        col_b = np.concatenate([col_b, col_b[:1]], axis=0)
        ord_b = np.concatenate([ord_b, ord_b[:1]], axis=0)
        ao_b = np.concatenate([ao_b, ao_b[:1]], axis=0)
        nu += 1

    # (nu, nv, 13)
    verts = np.empty((nu, nv, 13), dtype=np.float32)
    verts[:, :, 0:3] = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
    verts[:, :, 3:6] = _normalize(nrm)
    verts[:, :, 6:9] = np.clip(np.nan_to_num(col_b, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.3)
    verts[:, :, 9] = np.clip(ord_b, 0.0, 1.0)
    verts[:, :, 10] = float(part_type)
    verts[:, :, 11] = np.clip(ao_b, 0.15, 1.0)
    verts[:, :, 12] = float(seed)

    # Vektörleştirilmiş üçgen indeksleme (2 üçgen / dörtgen)
    v00 = verts[:-1, :-1].reshape(-1, 13)
    v10 = verts[1:, :-1].reshape(-1, 13)
    v01 = verts[:-1, 1:].reshape(-1, 13)
    v11 = verts[1:, 1:].reshape(-1, 13)

    n_quads = v00.shape[0]
    out = np.empty((n_quads * 6, 13), dtype=np.float32)
    out[0::6] = v00
    out[1::6] = v10
    out[2::6] = v11
    out[3::6] = v00
    out[4::6] = v11
    out[5::6] = v01
    return out


def _extract_bouquet_palette_from_image(image: ProcessedImage) -> dict[str, tuple[float, float, float]]:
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
    dark_b = boost(c_dark * 0.62, 1.35)
    edge_b = np.clip(c_bright * 0.45 + np.array([0.55, 0.52, 0.52], dtype=np.float32), 0.60, 1.0)
    p_dark = np.clip(mid_b * 0.38 + np.array([0.22, 0.17, 0.18], dtype=np.float32), 0.16, 0.62)
    p_light = np.clip(mid_b * 0.30 + np.array([0.60, 0.52, 0.54], dtype=np.float32), 0.52, 0.94)
    return {
        "lily_base": tuple(float(x) for x in mid_b),
        "lily_edge": tuple(float(x) for x in edge_b),
        "lily_spot": tuple(float(x) for x in np.clip(dark_b * 0.78, 0.04, 0.55)),
        "rose_dark": tuple(float(x) for x in np.clip(dark_b * 0.68, 0.04, 0.50)),
        "rose_light": tuple(float(x) for x in np.clip(mid_b * 1.04, 0.18, 0.98)),
        "paper_dark": tuple(float(x) for x in p_dark),
        "paper_light": tuple(float(x) for x in p_light),
        "ribbon": tuple(float(x) for x in edge_b),
        "leaf_dark": (0.04, 0.18, 0.08),
        "leaf_light": (0.18, 0.46, 0.20),
        "bfly_core": (0.10, 0.58, 1.00),
        "bfly_rim": (0.03, 0.14, 0.40),
    }


def _build_solid_wrapping_and_bow(
    pal: dict[str, tuple[float, float, float]], rng: np.random.Generator
) -> list[np.ndarray]:
    """Katı katlanmış 2 katmanlı buket külahı + dolgun 3B saten fiyonk ve sarkan kurdeleler."""
    chunks: list[np.ndarray] = []
    p_dark = np.array(pal["paper_dark"], dtype=np.float32)
    p_light = np.array(pal["paper_light"], dtype=np.float32)
    ribbon = np.array(pal["ribbon"], dtype=np.float32)

    for layer in range(2):
        na, ns = 96, 36
        a = np.linspace(0.0, TAU, na, endpoint=False, dtype=np.float32)[:, None]
        s = np.linspace(0.0, 1.0, ns, dtype=np.float32)[None, :]
        corners = 6.0 if layer == 0 else 5.0
        turn = 0.28 * layer
        wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2.0 - 1.0)
        fold = np.sin(a * corners * 2.0 + layer * 1.4) + 0.45 * np.sin(a * corners * 4.0 + 1.8)

        stops = np.array([0.0, 0.18, 0.34, 0.64, 0.88, 1.0], dtype=np.float32)
        radii = np.array([0.24, 0.155, 0.125, 0.40, 0.66, 0.76], dtype=np.float32) + layer * 0.025
        heights = np.array([-0.96, -0.74, -0.52, -0.14, 0.14, 0.28], dtype=np.float32) + layer * 0.030

        r = np.interp(s[0], stops, radii)[None, :]
        y = np.interp(s[0], stops, heights)[None, :]
        up = np.clip((s - 0.34) / 0.66, 0.0, 1.0)
        # Ön yüzde yumuşak V açıklığı (çiçek kubbesi öne taşar, kâğıt yaprakları kesmez!), arkada yüksek yaka!
        front_dip = np.clip((np.cos(a) - 0.15) / 0.85, 0.0, 1.0) * (up ** 1.15)
        back_lift = np.clip((-np.cos(a) + 0.35) / 1.35, 0.0, 1.0) * up * (0.24 if layer == 0 else 0.14)
        r = r * (1.0 + 0.09 * fold * (up ** 1.15) + 0.06 * wedge * up)
        y = y + back_lift - front_dip * (0.18 if layer == 0 else 0.14) + 0.05 * (wedge ** 1.3) * up + 0.018 * fold * up

        grid = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1).astype(np.float32)
        nrm = _sheet_normals(grid)
        tone = np.clip(0.28 + 0.38 * up + 0.22 * fold * up + 0.18 * layer, 0.0, 1.0)
        col = p_dark * (1.0 - tone[..., None]) + p_light * tone[..., None]
        rim_e = np.clip((s - 0.94) / 0.06, 0.0, 1.0)
        col = col * (1.0 - 0.55 * rim_e[..., None]) + np.array([1.0, 0.96, 0.95], dtype=np.float32) * (0.55 * rim_e[..., None])
        ao = np.clip(0.55 + 0.45 * up + 0.14 * fold * up, 0.38, 1.0)
        order = np.clip((grid[:, :, 1] + 1.0) * 0.30, 0.0, 0.48)
        chunks.append(_grid_to_tris(grid, nrm, col, order, ao, 0.0, 0.1 + layer * 0.1, wrap_u=True))

    # Bel kurdelesi + dolgun 3B çift fiyonk + iki uzun dalgalı saten kuyruk
    ab = np.linspace(0.0, TAU, 56, endpoint=False, dtype=np.float32)[:, None]
    sb = np.linspace(-1.0, 1.0, 8, dtype=np.float32)[None, :]
    rb = 0.152 + 0.010 * (1.0 - sb * sb)
    yb = np.broadcast_to(-0.52 + sb * 0.052, (56, 8))
    gb = np.stack([rb * np.sin(ab), yb, rb * np.cos(ab)], axis=-1).astype(np.float32)
    chunks.append(_grid_to_tris(gb, _sheet_normals(gb), ribbon, np.full((56, 8), 0.24, dtype=np.float32), np.full((56, 8), 0.92, dtype=np.float32), 0.0, 0.3, wrap_u=True))

    # Merkez düğüm yastığı
    ak = np.linspace(0.0, TAU, 24, endpoint=False, dtype=np.float32)[:, None]
    vk = np.linspace(-1.0, 1.0, 10, dtype=np.float32)[None, :]
    rk = 0.058 * np.sqrt(np.maximum(1.0 - 0.55 * vk * vk, 0.05))
    gk = np.stack([rk * np.cos(ak) * 1.1, np.broadcast_to(-0.52 + vk * 0.052, (24, 10)), 0.158 + rk * np.sin(ak) * 0.65], axis=-1).astype(np.float32)
    chunks.append(_grid_to_tris(gk, _sheet_normals(gk), ribbon * 1.05, np.full((24, 10), 0.25, dtype=np.float32), np.full((24, 10), 0.96, dtype=np.float32), 0.0, 0.32, wrap_u=True))

    for side in (-1.0, 1.0):
        # Geniş dolgun fiyonk halkası
        nu, nv = 36, 12
        u = np.linspace(0.0, TAU, nu, dtype=np.float32)[:, None]
        v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]
        lx = np.broadcast_to(side * (0.04 + 0.24 * (0.5 - 0.5 * np.cos(u))), (nu, nv))
        ly = -0.52 + 0.105 * np.sin(u) * (0.65 + 0.35 * np.sin(u * 0.5)) + v * 0.044 * (0.45 + 0.55 * np.abs(np.sin(u * 0.5)))
        lz = 0.175 + 0.075 * np.sin(u * 0.5) + 0.018 * np.cos(v * 1.5)
        gl = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        ao_l = np.clip(0.65 + 0.35 * np.sin(u * 0.5), 0.45, 1.0)
        chunks.append(_grid_to_tris(gl, _sheet_normals(gl), ribbon, np.full((nu, nv), 0.26, dtype=np.float32), ao_l, 0.0, 0.35))

        # Sarkan dalgalı kuyruk
        nu_t, nv_t = 28, 8
        ut = np.linspace(0.0, 1.0, nu_t, dtype=np.float32)[:, None]
        vt = np.linspace(-1.0, 1.0, nv_t, dtype=np.float32)[None, :]
        tx = side * (0.03 + 0.17 * ut + 0.035 * np.sin(ut * 4.5)) + vt * (0.036 + 0.016 * ut)
        ty = np.broadcast_to(-0.54 - 0.44 * ut, (nu_t, nv_t))
        tz = np.broadcast_to(0.185 + 0.055 * ut + 0.022 * np.sin(ut * 5.2), (nu_t, nv_t))
        gt = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
        chunks.append(_grid_to_tris(gt, _sheet_normals(gt), ribbon * (0.85 + 0.20 * (1.0 - ut)[..., None]), np.full((nu_t, nv_t), 0.22, dtype=np.float32), np.full((nu_t, nv_t), 0.90, dtype=np.float32), 0.0, 0.38))

    return chunks


def _build_solid_lily(
    center: np.ndarray,
    axis: np.ndarray,
    size: float,
    spin: float,
    pal: dict[str, tuple[float, float, float]],
    order_base: float,
    seed: float,
) -> list[np.ndarray]:
    """Büyük, dramatik, benekli katı 3B Stargazer zambak + 6 altın polenli stamen."""
    chunks: list[np.ndarray] = []
    frame = _flower_frame(axis, spin)
    c_base = np.array(pal["lily_base"], dtype=np.float32)
    c_edge = np.array(pal["lily_edge"], dtype=np.float32)
    c_spot = np.array(pal["lily_spot"], dtype=np.float32)
    anther_col = np.array([0.96, 0.48, 0.10], dtype=np.float32)
    stamen_col = np.array([0.82, 0.92, 0.68], dtype=np.float32)

    nu, nv = 24, 14
    u = np.linspace(0.01, 1.0, nu, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]

    for k in range(6):
        ang = TAU * k / 6.0 + (0.05 if k % 2 == 1 else 0.0)
        ca, sa = math.cos(ang), math.sin(ang)
        layer_lift = 0.045 if k % 2 == 1 else -0.02

        w_prof = (np.maximum(np.sin(math.pi * (u ** 0.72)), 0.0) ** 0.75) * (1.0 - 0.10 * u)
        lat = v * w_prof * size * 0.31
        reach = u * size * 1.02
        cup = (0.36 * u - 0.54 * (u ** 2.3) + layer_lift * u) * size
        groove = -0.036 * size * (1.0 - v * v) * np.sin(math.pi * u)
        ruffle = 0.018 * size * np.sin(u * 13.0 + k * 2.1) * (v * v) * u
        y_loc = cup + groove + ruffle

        px = reach * ca - lat * sa
        pz = reach * sa + lat * ca
        world = (np.stack([px, y_loc, pz], axis=-1).astype(np.float32) @ frame) + center
        nrm = _sheet_normals(world)

        # Beyaz kenar + canlı fuşya/pembe gövde + yeşil yıldız boğaz + koyu Stargazer benekleri!
        edge_t = np.clip((np.abs(v) ** 1.55) * 0.85 + np.clip((u - 0.78) / 0.22, 0.0, 1.0) * 0.55, 0.0, 1.0)
        throat_t = np.exp(-((u / 0.20) ** 2))
        midrib_line = np.exp(-((v / 0.14) ** 2)) * np.clip(1.0 - u * 0.85, 0.0, 1.0) * 0.35
        col = c_base * (1.0 - edge_t[..., None]) + c_edge * edge_t[..., None]
        col = col * (1.0 - 0.65 * throat_t[..., None]) + np.array([0.70, 0.88, 0.44], dtype=np.float32) * (0.65 * throat_t[..., None])
        col = col * (1.0 - midrib_line[..., None]) + np.array([0.96, 0.94, 0.86], dtype=np.float32) * midrib_line[..., None]

        # Organik benekler (iç boğaz çevresinde)
        spot_zone = (u > 0.12) & (u < 0.66) & (np.abs(v) < 0.66)
        spot_f = np.sin(u * 42.0 + k * 5.7) * np.cos(v * 20.0 + u * 9.0)
        spots = spot_zone & (spot_f > 0.68)
        col[spots] = c_spot

        ao = np.clip(0.45 + 0.55 * np.clip(u / 0.45, 0.0, 1.0), 0.38, 1.0)
        ord_g = order_base + u * 0.14
        chunks.append(_grid_to_tris(world, nrm, col, ord_g, ao, 2.0, seed + k * 0.03))

    # 6 katı 3B kavisli stamen tüpü + turuncu polen başları
    ns_s, sides = 12, 5
    ts = np.linspace(0.02, 1.0, ns_s, dtype=np.float32)[:, None]
    angs = np.linspace(0.0, TAU, sides, endpoint=False, dtype=np.float32)[None, :]
    for k in range(6):
        ang = TAU * (k + 0.5) / 6.0
        rad_c = size * (0.28 * ts + 0.12 * (ts ** 2))
        sy_c = size * (0.50 * ts - 0.16 * (ts ** 2.4))
        tube_r = np.where(ts > 0.82, size * 0.034, size * 0.011)
        lx = rad_c * math.cos(ang) + tube_r * np.cos(angs)
        ly = sy_c + tube_r * np.sin(angs) * 0.6
        lz = rad_c * math.sin(ang) + tube_r * np.sin(angs)
        world = (np.stack([lx, ly, lz], axis=-1).astype(np.float32) @ frame) + center
        nrm = _sheet_normals(world)
        col = np.where(ts[..., None] > 0.80, anther_col, stamen_col).astype(np.float32)
        chunks.append(_grid_to_tris(world, nrm, col, np.full((ns_s, sides), order_base + 0.16, dtype=np.float32), np.full((ns_s, sides), 0.96, dtype=np.float32), 2.0, seed + 0.2, wrap_u=False))

    return chunks


def _build_solid_rose(
    center: np.ndarray,
    axis: np.ndarray,
    size: float,
    spin: float,
    pal: dict[str, tuple[float, float, float]],
    order_base: float,
    seed: float,
) -> list[np.ndarray]:
    """18 spiral kıvrımlı katı 3B yapraktan oluşan derin gölgeli kadife gül (06_bouquet_end.jpg!)."""
    chunks: list[np.ndarray] = []
    frame = _flower_frame(axis, spin)
    r_dark = np.array(pal["rose_dark"], dtype=np.float32)
    r_light = np.array(pal["rose_light"], dtype=np.float32)

    petals = 18
    ns, nu = 10, 10
    s = np.linspace(0.20, 1.0, ns, dtype=np.float32)[:, None]
    u = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[None, :]

    for k in range(petals):
        q = k / float(petals - 1)
        reach = size * (0.48 + 0.62 * q)
        span = 1.32 - 0.44 * q
        lean = math.radians(6.0 + 62.0 * (q ** 1.15))
        curl = 0.56 * q * np.clip((s - 0.56) / 0.44, 0.0, 1.0) ** 2

        edge = 1.0 - 0.22 * (np.abs(u) ** 2.4)
        rad = size * (0.03 + 0.14 * q) + reach * s * edge * math.sin(lean) * 0.84 + size * 0.14 * curl
        rad = rad + size * 0.03 * u * (1.0 - 0.4 * q)
        h = reach * s * edge * math.cos(lean) * (1.0 - 0.14 * q) - size * 0.08 * curl + size * 0.05 * (1.0 - q)

        ang = GOLDEN_ANGLE * k + u * span
        local = np.stack([rad * np.cos(ang), h, rad * np.sin(ang)], axis=-1).astype(np.float32)
        world = (local @ frame) + center
        nrm = _sheet_normals(world)

        tone = np.clip(0.16 + 0.60 * ((s - 0.2) / 0.8) * (0.75 + 0.25 * q) + 0.12 * q + 0.06 * math.sin(k * 2.1), 0.0, 1.0)
        col = r_dark * (1.0 - tone[..., None]) + r_light * tone[..., None]
        # Derin iç gül kıvrım gölgesi (AO) -> spiral katmanlar kristal gibi okunur!
        ao = np.clip(0.30 + 0.48 * ((s - 0.2) / 0.8) + 0.26 * q, 0.26, 1.0)
        chunks.append(_grid_to_tris(world, nrm, col, np.full((ns, nu), order_base + q * 0.10, dtype=np.float32), ao, 2.0, seed + k * 0.02))

    return chunks


def _build_solid_foliage(
    pal: dict[str, tuple[float, float, float]], rng: np.random.Generator
) -> list[np.ndarray]:
    """Buketin etrafını ve çiçek aralarını saran parlak koyu zümrüt katı yapraklar."""
    chunks: list[np.ndarray] = []
    l_dark = np.array(pal["leaf_dark"], dtype=np.float32)
    l_light = np.array(pal["leaf_light"], dtype=np.float32)

    nu, nv = 14, 8
    u = np.linspace(0.0, 1.0, nu, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]
    for i in range(20):
        ang = TAU * i / 20.0 + float(rng.uniform(-0.12, 0.12))
        rad = float(rng.uniform(0.30, 0.48))
        origin = np.array([rad * math.cos(ang), float(rng.uniform(0.04, 0.24)), rad * math.sin(ang)], dtype=np.float32)
        axis = np.array([math.cos(ang) * 0.82, float(rng.uniform(0.45, 0.90)), math.sin(ang) * 0.82], dtype=np.float32)
        frame = _flower_frame(axis, float(rng.uniform(0.0, TAU)))

        length = float(rng.uniform(0.28, 0.44))
        w = (np.maximum(np.sin(math.pi * (u ** 0.78)), 0.0) ** 0.80) * length * 0.38
        lx = v * w
        ly = np.broadcast_to(u * length, (nu, nv))
        lz = -0.15 * length * (u ** 2) - 0.03 * length * (1.0 - v * v)
        world = (np.stack([lx, ly, lz], axis=-1).astype(np.float32) @ frame) + origin
        nrm = _sheet_normals(world)
        tone = np.clip(0.20 + 0.65 * u + 0.15 * np.abs(v), 0.0, 1.0)
        col = l_dark * (1.0 - tone[..., None]) + l_light * tone[..., None]
        ao = np.clip(0.42 + 0.58 * u, 0.38, 1.0)
        chunks.append(_grid_to_tris(world, nrm, col, np.full((nu, nv), 0.42, dtype=np.float32), ao, 1.0, 0.5 + i * 0.02))

    return chunks


def _build_solid_butterfly(pal: dict[str, tuple[float, float, float]]) -> list[np.ndarray]:
    """Katı, elektrik parıltılı 3B Morpho kelebeği (sağ kanat=4, sol kanat=5, gövde=6)."""
    chunks: list[np.ndarray] = []
    c_core = np.array(pal["bfly_core"], dtype=np.float32)
    c_rim = np.array(pal["bfly_rim"], dtype=np.float32)
    spot_col = np.array([0.92, 0.98, 1.00], dtype=np.float32)
    scale = 0.28

    nu, nv = 18, 16
    u = np.linspace(0.03, 1.0, nu, dtype=np.float32)[:, None]
    v = np.linspace(-1.0, 1.0, nv, dtype=np.float32)[None, :]
    for side in (1.0, -1.0):
        ptype = 4.0 if side > 0 else 5.0
        for wing in (0, 1):
            if wing == 0:
                span = scale * (1.02 * u)
                chord = scale * (0.50 * (np.maximum(np.sin(math.pi * (u ** 0.70)), 0.0) ** 0.62) * (0.55 + 0.45 * u))
                wx = np.broadcast_to(side * span, (nu, nv))
                wz = -0.15 * scale * u + v * chord * 0.86 - 0.10 * scale
                wy = np.broadcast_to(0.04 * scale * np.sin(u * math.pi), (nu, nv))
            else:
                span = scale * (0.72 * u)
                chord = scale * (0.44 * (np.maximum(np.sin(math.pi * (u ** 0.66)), 0.0) ** 0.68))
                wx = np.broadcast_to(side * span, (nu, nv))
                wz = 0.24 * scale * u + v * chord * 0.80 + 0.14 * scale
                wy = np.broadcast_to(-0.02 * scale * np.sin(u * math.pi), (nu, nv))
            grid = np.stack([wx, wy, wz], axis=-1).astype(np.float32)
            nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), grid.shape).copy()

            rim_t = np.clip((u - 0.78) / 0.22, 0.0, 1.0)
            vein = np.exp(-((np.sin(v * 7.0 + u * 2.0)) ** 2) * 18.0) * 0.28
            col = c_core * (1.0 - rim_t[..., None]) + c_rim * rim_t[..., None]
            col = col * (0.88 + 0.35 * (1.0 - u)[..., None] + vein[..., None])
            spots = (u > 0.86) & (u < 0.96) & (np.sin(v * 14.0) > 0.72)
            col[spots] = spot_col
            chunks.append(_grid_to_tris(grid, nrm, col, np.full((nu, nv), 0.82, dtype=np.float32), np.full((nu, nv), 0.98, dtype=np.float32), ptype, 0.9))

    # Gövde tüpü
    tb = np.linspace(-1.0, 1.0, 12, dtype=np.float32)[:, None]
    ab = np.linspace(0.0, TAU, 8, endpoint=False, dtype=np.float32)[None, :]
    rb = scale * 0.055 * np.sqrt(np.maximum(1.0 - 0.75 * tb * tb, 0.05))
    gb = np.stack([rb * np.cos(ab), rb * np.sin(ab), np.broadcast_to(tb * scale * 0.36, (12, 8))], axis=-1).astype(np.float32)
    chunks.append(_grid_to_tris(gb, _sheet_normals(gb), np.array([0.12, 0.16, 0.28], dtype=np.float32), np.full((12, 8), 0.82, dtype=np.float32), np.full((12, 8), 0.90, dtype=np.float32), 6.0, 0.95, wrap_u=False))
    return chunks


def _build_full_solid_bouquet(pal: dict[str, tuple[float, float, float]]) -> np.ndarray:
    rng = np.random.default_rng(2026)
    chunks: list[np.ndarray] = []
    chunks.extend(_build_solid_wrapping_and_bow(pal, rng))
    chunks.extend(_build_solid_foliage(pal, rng))

    # 6 Büyük Dramatik Stargazer Zambak (kubbenin üzerine dolgun ve kesintisiz yerleşir!)
    lily_slots = (
        ((0.02, 0.44, 0.22), (0.06, 0.76, 0.64), 0.46, 0.4, 0.50),
        ((-0.34, 0.38, 0.16), (-0.58, 0.72, 0.46), 0.42, 1.3, 0.56),
        ((0.36, 0.36, 0.14), (0.62, 0.70, 0.40), 0.42, 2.4, 0.58),
        ((-0.24, 0.48, -0.18), (-0.42, 0.86, -0.38), 0.41, 3.6, 0.62),
        ((0.26, 0.46, -0.18), (0.46, 0.84, -0.38), 0.41, 4.8, 0.64),
        ((0.00, 0.42, -0.30), (0.02, 0.78, -0.62), 0.40, 5.5, 0.68),
    )
    for idx, (pos, ax, sz, sp, ob) in enumerate(lily_slots):
        chunks.extend(_build_solid_lily(np.array(pos, dtype=np.float32), np.array(ax, dtype=np.float32), sz, sp, pal, ob, 0.1 + idx * 0.11))

    # 10 Dolgun Spiral Kadife Gül (zambakların aralarına sıkıca yerleşmiş)
    rose_slots = (
        ((-0.20, 0.32, 0.32), (-0.34, 0.62, 0.74), 0.24, 0.2, 0.48),
        ((0.22, 0.32, 0.30), (0.38, 0.62, 0.72), 0.24, 1.1, 0.52),
        ((-0.44, 0.30, -0.02), (-0.82, 0.60, 0.04), 0.23, 2.0, 0.55),
        ((0.44, 0.30, -0.04), (0.82, 0.60, 0.02), 0.23, 2.9, 0.57),
        ((0.00, 0.56, 0.02), (0.02, 0.96, 0.18), 0.23, 3.7, 0.60),
        ((-0.26, 0.34, -0.26), (-0.58, 0.66, -0.56), 0.22, 4.4, 0.63),
        ((0.28, 0.34, -0.24), (0.60, 0.66, -0.54), 0.22, 5.1, 0.65),
        ((-0.16, 0.50, -0.08), (-0.28, 0.92, -0.14), 0.22, 0.8, 0.67),
        ((0.18, 0.50, -0.08), (0.30, 0.92, -0.14), 0.22, 1.7, 0.69),
        ((0.00, 0.24, 0.36), (0.00, 0.48, 0.88), 0.22, 2.6, 0.50),
    )
    for idx, (pos, ax, sz, sp, ob) in enumerate(rose_slots):
        chunks.extend(_build_solid_rose(np.array(pos, dtype=np.float32), np.array(ax, dtype=np.float32), sz, sp, pal, ob, 0.3 + idx * 0.07))

    chunks.extend(_build_solid_butterfly(pal))
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


class ParticleBouquetEffect(BaseEffect):
    """Katı 3B Stargazer zambak & spiral gül buketi, katlı kâğıt külah, fiyonk ve uçan 3B Morpho kelebek."""

    effect_id = "particle_bouquet"
    display_name = "3D Parçacık Buket & Kelebek"
    description = (
        "Katı 3B Stargazer zambaklar, spiral kadife güller, katlı kâğıt külah, fiyonk, "
        "kanat çırpan 3B Morpho kelebek ve diamondart Kod Mozaiği / hamko Kadife Parıltı stilleri."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._vbo: Optional[moderngl.Buffer] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._vertex_count: int = 0
        self._mosaic: Optional[DiamondMosaicPass] = None
        self._image_palette: dict[str, tuple[float, float, float]] = BOUQUET_PALETTES["blush_lily"]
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
                tooltip="Katı 3B buketin yüzey işleme stili: mikro-kod mozaiği, parıltılı kadife veya saf ipek 3B.",
            ),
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
                tooltip="3B buketin çiçek, kâğıt, kurdele ve kelebek renk paleti.",
            ),
            ParamSpec(
                key="show_butterfly",
                label="Uçan 3D Kelebek",
                param_type="bool",
                default=True,
                tooltip="Buketin etrafında uçup üstüne konan kanat çırpan 3B Morpho kelebeğini aç/kapat.",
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
                tooltip="Kod Mozaiği modundaki mikro karakter kutucuğu boyutu.",
            ),
            ParamSpec(
                key="god_ray",
                label="Sinematik Işık Huzmesi",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=1.60,
                step=0.05,
                decimals=2,
                tooltip="Sol üstten buketin üzerine vuran sıcak atmosferik gün ışığı huzmesi.",
            ),
            ParamSpec(
                key="floating_petals",
                label="Uçuşan Piksel Yapraklar",
                param_type="float",
                default=0.80,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Buketin etrafında süzülen mini piksel yapraklar ve pırıltılar.",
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
                tooltip="Buketin kendi ekseninde 360° vitrin dönüş hızı.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık & Işıltı",
                param_type="float",
                default=1.12,
                min_val=0.50,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="Buket yüzeylerinin ışık ve parlaklık çarpanı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.42,
                min_val=0.0,
                max_val=1.50,
                step=0.05,
                decimals=2,
                tooltip="Parlak yaprak kenarları ve elektrik kelebek etrafındaki yumuşak hale.",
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
                tooltip="Buketin alttan yukarıya kristalize olarak oluşma süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.56)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("particle_bouquet.vert"),
            fragment_shader=self.load_shader_source("particle_bouquet.frag"),
        )
        self._mosaic = DiamondMosaicPass(ctx)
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
        verts = _build_full_solid_bouquet(pal)
        self._vbo = ctx.buffer(verts.tobytes())
        assert self._program is not None
        self._vao = ctx.vertex_array(
            self._program,
            [(self._vbo, "3f 3f 3f 4f", "aPos", "aNormal", "aColor", "aMeta")],
        )
        self._vertex_count = len(verts)
        self._built_key = (str(self.params["palette"]), pal["lily_base"])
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
        self._image_palette = _extract_bouquet_palette_from_image(image)
        if str(self.params["palette"]) == "image":
            self._geometry_dirty = True

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized or self._program is None or self._mosaic is None:
            return

        pal = self._active_palette()
        key = (str(self.params["palette"]), pal["lily_base"])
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
        self.set_uniform_if_present(self._program, "uTurnSpeed", float(self.params["turn_speed"]))
        self.set_uniform_if_present(self._program, "uShowButterfly", 1.0 if bool(self.params["show_butterfly"]) else 0.0)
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
            petal_tint=pal["lily_base"],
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
