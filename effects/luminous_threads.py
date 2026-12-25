"""Faz 5 Efekt 14: Işık İplikleri & 3D Çiçekler — Ruffled 3B Çiçekler veya Yüklenen Görsel Etrafında Akan İpek Işık İplikleri."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState

TAU = 2.0 * math.pi

THREAD_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "peach_rose": {
        "petal_deep": (0.72, 0.16, 0.36),
        "petal_mid": (0.98, 0.46, 0.56),
        "petal_pale": (1.00, 0.86, 0.78),
        "core": (1.00, 0.82, 0.36),
        "stem": (0.10, 0.36, 0.20),
        "thread_warm": (1.00, 0.64, 0.34),
        "thread_cool": (0.96, 0.44, 0.72),
    },
    "burnt_orange": {
        "petal_deep": (0.58, 0.14, 0.03),
        "petal_mid": (0.96, 0.42, 0.08),
        "petal_pale": (1.00, 0.90, 0.74),
        "core": (1.00, 0.92, 0.56),
        "stem": (0.09, 0.30, 0.16),
        "thread_warm": (1.00, 0.54, 0.14),
        "thread_cool": (1.00, 0.88, 0.62),
    },
    "sapphire_silk": {
        "petal_deep": (0.08, 0.18, 0.62),
        "petal_mid": (0.20, 0.52, 1.00),
        "petal_pale": (0.78, 0.94, 1.00),
        "core": (1.00, 0.90, 0.55),
        "stem": (0.05, 0.28, 0.24),
        "thread_warm": (0.34, 0.76, 1.00),
        "thread_cool": (0.76, 0.52, 1.00),
    },
    "magenta_gold": {
        "petal_deep": (0.56, 0.06, 0.40),
        "petal_mid": (0.96, 0.24, 0.68),
        "petal_pale": (1.00, 0.82, 0.94),
        "core": (1.00, 0.86, 0.34),
        "stem": (0.08, 0.28, 0.18),
        "thread_warm": (1.00, 0.78, 0.30),
        "thread_cool": (0.96, 0.30, 0.76),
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


def _extract_thread_palette_from_image(image: ProcessedImage) -> dict[str, tuple[float, float, float]]:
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
    c_dark = fg[order[int(n * 0.22)]]
    c_mid = fg[order[int(n * 0.58)]]
    c_bright = fg[order[min(n - 1, int(n * 0.90))]]

    def boost(c: np.ndarray, f: float) -> np.ndarray:
        avg = float(np.mean(c))
        return np.clip(avg + (c - avg) * f, 0.0, 1.0)

    mid_b = boost(c_mid, 1.32)
    deep_b = boost(c_dark * 0.68, 1.35)
    pale_b = np.clip(c_bright * 0.50 + np.array([0.50, 0.48, 0.46], dtype=np.float32), 0.58, 1.0)
    return {
        "petal_deep": tuple(float(x) for x in deep_b),
        "petal_mid": tuple(float(x) for x in mid_b),
        "petal_pale": tuple(float(x) for x in pale_b),
        "core": (1.00, 0.86, 0.42),
        "stem": (0.09, 0.34, 0.18),
        "thread_warm": tuple(float(x) for x in np.clip(mid_b * 1.10, 0.20, 1.0)),
        "thread_cool": tuple(float(x) for x in np.clip(pale_b * 1.05, 0.45, 1.0)),
    }


def _pack(
    pts: np.ndarray,
    dirs: np.ndarray,
    cols: np.ndarray,
    u_along: np.ndarray,
    phases: np.ndarray,
    size_mul: float,
    kind: float,
) -> np.ndarray:
    n = len(pts)
    out = np.empty((n, 13), dtype=np.float32)
    out[:, 0:3] = pts
    out[:, 3:6] = dirs
    out[:, 6:9] = np.clip(cols, 0.0, 1.4)
    out[:, 9] = u_along
    out[:, 10] = phases
    out[:, 11] = float(size_mul)
    out[:, 12] = float(kind)
    return out


def _build_ruffled_flowers_and_threads(
    pal: dict[str, tuple[float, float, float]],
    thread_count: int,
    density: float,
    image: Optional[ProcessedImage],
    source_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """(opak_çiçek_ve_saplar_arr, eklemeli_ışık_iplikleri_ve_kıvılcımlar_arr) çiftini üretir."""
    rng = np.random.default_rng(8088)
    solid_chunks: list[np.ndarray] = []
    glow_chunks: list[np.ndarray] = []

    c_deep = np.array(pal["petal_deep"], dtype=np.float32)
    c_mid = np.array(pal["petal_mid"], dtype=np.float32)
    c_pale = np.array(pal["petal_pale"], dtype=np.float32)
    c_core = np.array(pal["core"], dtype=np.float32)
    c_stem = np.array(pal["stem"], dtype=np.float32)
    t_warm = np.array(pal["thread_warm"], dtype=np.float32)
    t_cool = np.array(pal["thread_cool"], dtype=np.float32)

    anchor_centers: list[tuple[np.ndarray, np.ndarray, float]] = []

    if source_mode == "image" and image is not None and image.point_count > 0:
        # --- MOD 2: YÜKLENEN GÖRSEL + GÖRSELDEN AKAN 3B IŞIK İPLİKLERİ ---
        vdata = image.vertex_data  # (N, 7): x, y, z, r, g, b, rand
        n_pts = len(vdata)
        pos = vdata[:, 0:3].astype(np.float32)
        col = vdata[:, 3:6].astype(np.float32)
        nrm = np.zeros_like(pos)
        nrm[:, 2] = 1.0
        nrm[:, 0] = pos[:, 0] * 0.35
        nrm[:, 1] = pos[:, 1] * 0.35
        nrm = _normalize(nrm)
        order = np.clip((pos[:, 1] + 1.0) * 0.45, 0.0, 1.0).astype(np.float32)
        phases = vdata[:, 6].astype(np.float32) * TAU
        solid_chunks.append(_pack(pos, nrm, col, order, phases, 1.15, 0.0))

        # Görselin parlak noktalarından ışık iplikleri için 5 çekim/çıkış odağı seç
        lums = 0.299 * col[:, 0] + 0.587 * col[:, 1] + 0.114 * col[:, 2]
        top_idx = np.argsort(lums)[-min(n_pts, 400):]
        for k in range(5):
            pick = int(rng.choice(top_idx))
            c = pos[pick]
            ax = _normalize(np.array([c[0] * 0.5, 0.65, 0.75], dtype=np.float32))
            anchor_centers.append((c, ax, 0.42))
    else:
        # --- MOD 1: 4 KIRÇILLI 3B RÜZGAR ÇİÇEĞİ + İNCE SAPLAR (Video #8!) ---
        flower_slots = (
            # (tip_x, tip_y, tip_z, base_x, base_y, base_z, size, axis)
            (0.02, 0.28, 0.14, -0.06, -1.16, -0.08, 0.46, (0.08, 0.34, 0.94)),
            (-0.46, -0.04, -0.04, -0.18, -1.20, -0.16, 0.38, (-0.36, 0.38, 0.85)),
            (0.46, -0.10, -0.08, 0.16, -1.20, -0.18, 0.37, (0.40, 0.34, 0.85)),
            (0.04, -0.44, 0.10, 0.02, -1.24, -0.04, 0.32, (0.06, 0.42, 0.90)),
        )

        nu_p = max(24, int(44 * density))
        nv_p = max(16, int(28 * density))
        s_col = np.linspace(0.0, 1.0, nu_p, dtype=np.float32)[:, None]
        v_row = np.linspace(-1.0, 1.0, nv_p, dtype=np.float32)[None, :]

        for fi, (tx, ty, tz, bx, by, bz, size, ax_t) in enumerate(flower_slots):
            tip = np.array([tx, ty, tz], dtype=np.float32)
            base = np.array([bx, by, bz], dtype=np.float32)
            axis = _normalize(np.array(ax_t, dtype=np.float32))
            anchor_centers.append((tip, axis, size))

            # İnce zarif kavisli sap (Bezier)
            p1 = base * 0.65 + tip * 0.35 + np.array([tx * 0.22, 0.12, -0.05], dtype=np.float32)
            p2 = base * 0.28 + tip * 0.72 + np.array([-tx * 0.12, 0.08, 0.04], dtype=np.float32)
            ts = np.linspace(0.0, 1.0, int(48 * density), dtype=np.float32)
            tt = ts[:, None]
            uu = 1.0 - tt
            curve = ((uu**3) * base + 3.0 * (uu**2) * tt * p1 + 3.0 * uu * (tt**2) * p2 + (tt**3) * tip).astype(np.float32)
            tang = _normalize(np.gradient(curve, axis=0))
            sa = _normalize(np.cross(tang, np.array([0.0, 0.0, 1.0], dtype=np.float32)))
            sb = _normalize(np.cross(tang, sa))
            ang_s = np.linspace(0.0, TAU, 6, endpoint=False, dtype=np.float32)[None, :]
            rad_s = 0.011 * (1.0 - 0.25 * ts)[:, None]
            tube = (curve[:, None, :] + (sa[:, None, :] * np.cos(ang_s)[..., None] + sb[:, None, :] * np.sin(ang_s)[..., None]) * rad_s[..., None]).astype(np.float32)
            tnrm = _normalize(tube - curve[:, None, :])
            tcol = np.broadcast_to(c_stem * (0.75 + 0.45 * ts[:, None, None]), tube.shape).copy()
            solid_chunks.append(
                _pack(
                    tube.reshape(-1, 3),
                    tnrm.reshape(-1, 3),
                    tcol.reshape(-1, 3),
                    (ts[:, None] * 0.35).repeat(6, axis=1).ravel(),
                    np.full(len(ts) * 6, fi * 1.7, dtype=np.float32),
                    0.95,
                    0.0,
                )
            )

            # 2 katmanlı fırfırlı, çentikli ipeksi taç yaprakları (PETAL_CUP + PETAL_RUFFLE + PETAL_NOTCH!)
            frame = _flower_frame(axis, fi * 0.85)
            for layer in (0, 1):
                p_cnt = 7 if layer == 0 else 6
                for k in range(p_cnt):
                    ang = TAU * k / p_cnt + layer * (math.pi / p_cnt) + float(rng.uniform(-0.08, 0.08))
                    ca, sa_a = math.cos(ang), math.sin(ang)
                    wph = float(rng.uniform(0.0, TAU))

                    # Geniş yelpaze form + üst kenarda ince çentik ve fırfır (Video #8!)
                    notch = 1.0 - 0.08 * np.exp(-((v_row * 3.5) ** 2)) * (s_col ** 2)
                    base_w = 0.22 + 0.78 * (np.sin(math.pi * 0.5 * np.clip(s_col / 0.62, 0.0, 1.0)) ** 1.1)
                    tip_cap = np.sqrt(np.clip(1.0 - (np.clip((s_col - 0.65) / 0.35, 0.0, 1.0) ** 2), 0.0, 1.0))
                    half_w = size * (0.34 * (1.12 - 0.14 * layer)) * base_w * (0.45 + 0.55 * tip_cap)

                    reach = size * (0.98 - 0.14 * layer) * s_col * notch
                    lat = v_row * half_w
                    # Çukur kupa + dalgalı fırfırlı uçlar (PETAL_RUFFLE!)
                    cup = size * (0.20 * (v_row * v_row) * (1.4 - 0.5 * layer) + 0.22 * (s_col ** 1.5) * (0.4 + 0.5 * layer))
                    ruffle = size * 0.048 * np.sin(v_row * 6.5 + wph) * (s_col ** 1.8) * (0.4 + 0.6 * np.abs(v_row))
                    y_loc = cup + ruffle - size * 0.16 * (s_col ** 2.6) * (1.0 - 0.4 * layer)

                    px = reach * ca - lat * sa_a
                    pz = reach * sa_a + lat * ca
                    world = (np.stack([px, y_loc, pz], axis=-1).astype(np.float32) @ frame) + tip
                    nrm = _sheet_normals(world)

                    # Renk: parlak sıcak kalp -> derin orta -> soluk ince damarlı kenarlar!
                    core_t = np.exp(-((s_col / 0.24) ** 2))
                    vein = np.abs(np.sin(math.pi * (4.5 * v_row + 0.4 * np.sin(3.0 * s_col + wph)))) ** 10
                    body_t = np.clip((s_col - 0.16) / 0.62, 0.0, 1.0)
                    edge_t = np.clip((s_col - 0.68) / 0.32, 0.0, 1.0) * 0.65 + (np.abs(v_row) ** 2.4) * 0.38

                    col = c_deep * (1.0 - body_t[..., None]) + c_mid * body_t[..., None]
                    col = col * (1.0 - np.clip(edge_t, 0.0, 0.85)[..., None]) + c_pale * np.clip(edge_t, 0.0, 0.85)[..., None]
                    col = col * (1.0 + 0.22 * vein[..., None] * s_col[..., None])
                    col = col * (1.0 - 0.78 * core_t[..., None]) + c_core * (0.78 * core_t[..., None])

                    ord_arr = (0.28 + 0.38 * s_col + fi * 0.06).repeat(nv_p, axis=1).ravel()
                    solid_chunks.append(
                        _pack(
                            world.reshape(-1, 3),
                            nrm.reshape(-1, 3),
                            col.reshape(-1, 3),
                            ord_arr,
                            np.full(nu_p * nv_p, fi * 1.9 + k * 0.4, dtype=np.float32),
                            1.05,
                            0.0,
                        )
                    )

            # Parlayan merkez polen yastığı
            nc = int(260 * density)
            r_c = size * 0.14 * np.sqrt(rng.uniform(0.0, 1.0, size=nc)).astype(np.float32)
            a_c = rng.uniform(0.0, TAU, size=nc).astype(np.float32)
            y_c = size * (0.06 + 0.05 * (1.0 - (r_c / max(size * 0.14, 1e-4)) ** 2))
            c_loc = np.stack([r_c * np.cos(a_c), y_c, r_c * np.sin(a_c)], axis=-1).astype(np.float32)
            c_w = (c_loc @ frame) + tip
            c_n = _normalize(c_w - tip)
            c_col = c_core * rng.uniform(0.85, 1.30, size=(nc, 1)).astype(np.float32)
            solid_chunks.append(_pack(c_w, c_n, c_col, np.full(nc, 0.42, dtype=np.float32), rng.uniform(0.0, TAU, size=nc).astype(np.float32), 1.32, 0.0))

    # --- 2. AKAN İPEK IŞIK İPLİKLERİ (Video #8 _strands / THREAD_FAN!) ---
    pts_per_strand = max(96, int(156 * density))
    us = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    n_anchors = max(1, len(anchor_centers))

    for si in range(int(thread_count)):
        center, axis, sz = anchor_centers[si % n_anchors]
        # Her çiçekten 3B yelpaze şeklinde dışarı ve yukarı/yana akan ipek şeritler
        ang = rng.uniform(0.0, TAU)
        elev = rng.uniform(-0.28, 0.98)
        span_len = float(rng.uniform(0.65, 1.38)) * (0.75 + sz)
        curve_bend = float(rng.uniform(-0.46, 0.46))
        rise_bend = float(rng.uniform(0.22, 0.68))

        d0 = _normalize(np.array([math.cos(ang), elev, math.sin(ang)], dtype=np.float32))
        side_v = _normalize(np.cross(d0, np.array([0.0, 1.0, 0.0], dtype=np.float32)) + np.array([0.01, 0.0, 0.01], dtype=np.float32))
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        p0 = center + rng.normal(0.0, sz * 0.14, size=3).astype(np.float32)
        p1 = p0 + d0 * (span_len * 0.38) + side_v * (curve_bend * 0.45) + up_v * (rise_bend * 0.35)
        p2 = p0 + d0 * (span_len * 0.74) - side_v * (curve_bend * 0.35) + up_v * (rise_bend * 0.78)
        p3 = p0 + d0 * span_len + side_v * (curve_bend * 0.55) + up_v * (rise_bend * 0.48)

        tt = us[:, None]
        uu = 1.0 - tt
        strand = ((uu**3) * p0 + 3.0 * (uu**2) * tt * p1 + 3.0 * uu * (tt**2) * p2 + (tt**3) * p3).astype(np.float32)
        tang = _normalize(np.gradient(strand, axis=0))

        # Sıcak kehribar/altın ve soğuk şeftali/lila ipek renk geçişi
        mix_k = float(rng.uniform(0.0, 1.0))
        base_tc = t_warm * (1.0 - mix_k) + t_cool * mix_k
        # Kökten uca ince parlak renk geçişi
        scol = base_tc[None, :] * (0.85 + 0.55 * (1.0 - us)[:, None]) + np.array([0.28, 0.24, 0.20], dtype=np.float32) * (us[:, None] * 0.45)
        ph = np.full(pts_per_strand, float(rng.uniform(0.0, TAU)), dtype=np.float32)
        glow_chunks.append(_pack(strand, tang, scol, us, ph, 1.24, 1.0))

    # --- 3. SÜZÜLEN IŞIK KIVILCIMLARI ---
    n_sp = 260
    sp_pos = np.column_stack([
        rng.uniform(-1.15, 1.15, size=n_sp),
        rng.uniform(-1.10, 1.10, size=n_sp),
        rng.uniform(-0.65, 0.65, size=n_sp),
    ]).astype(np.float32)
    sp_dir = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n_sp, 1))
    mix_sp = rng.uniform(0.0, 1.0, size=(n_sp, 1)).astype(np.float32)
    sp_col = t_warm[None, :] * (1.0 - mix_sp) + t_cool[None, :] * mix_sp
    glow_chunks.append(
        _pack(
            sp_pos,
            sp_dir,
            sp_col,
            rng.uniform(0.0, 1.0, size=n_sp).astype(np.float32),
            rng.uniform(0.0, TAU, size=n_sp).astype(np.float32),
            1.45,
            2.0,
        )
    )

    solid_arr = np.ascontiguousarray(np.concatenate(solid_chunks, axis=0), dtype=np.float32)
    glow_arr = np.ascontiguousarray(np.concatenate(glow_chunks, axis=0), dtype=np.float32)
    return solid_arr, glow_arr


class LuminousThreadsEffect(BaseEffect):
    """3B fırfırlı çiçeklerin (veya yüklenen görselin) etrafından akan ipeksi parlayan ışık iplikleri."""

    effect_id = "luminous_threads"
    display_name = "Işık İplikleri & 3D Çiçekler"
    description = (
        "Yumuşak fırfırlı 3B çiçeklerin veya yüklediğiniz fotoğrafın etrafında "
        "dalgalanan yüzlerce ipeksi 3B ışık ipliği ve süzülen ışık kıvılcımları."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._solid_vbo: Optional[moderngl.Buffer] = None
        self._solid_vao: Optional[moderngl.VertexArray] = None
        self._solid_count: int = 0

        self._glow_vbo: Optional[moderngl.Buffer] = None
        self._glow_vao: Optional[moderngl.VertexArray] = None
        self._glow_count: int = 0

        self._cached_image: Optional[ProcessedImage] = None
        self._image_palette: dict[str, tuple[float, float, float]] = THREAD_PALETTES["peach_rose"]
        self._built_key: tuple = ()

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="source_mode",
                label="Sahne Kaynağı",
                param_type="choice",
                default="flowers",
                choices=(
                    ("flowers", "3D Fırfırlı Çiçekler"),
                    ("image", "Yüklenen Görsel Etrafında"),
                ),
                rebuilds_geometry=True,
                tooltip="3B prosedürel fırfırlı çiçekler veya yüklediğiniz fotoğrafın etrafında ışık iplikleri.",
            ),
            ParamSpec(
                key="palette",
                label="Işık & Çiçek Paleti",
                param_type="choice",
                default="peach_rose",
                choices=(
                    ("peach_rose", "Şeftali Gül & Altın İpek"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Kehribar"),
                    ("sapphire_silk", "Safir & Lila İpek"),
                    ("magenta_gold", "Fuşya & Altın"),
                ),
                rebuilds_geometry=True,
                tooltip="Çiçek ve ışık ipliklerinin renk paleti.",
            ),
            ParamSpec(
                key="thread_count",
                label="Işık İpliği Sayısı",
                param_type="int",
                default=220,
                min_val=60,
                max_val=380,
                step=20,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Çiçeklerden dışarı akan 3B ipek ışık ipliği sayısı.",
            ),
            ParamSpec(
                key="thread_speed",
                label="İplik Akış Hızı",
                param_type="float",
                default=1.00,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Işık darbelerinin ve dalgaların iplik boyunca akış hızı.",
            ),
            ParamSpec(
                key="thread_swing",
                label="İpek Salınım Genliği",
                param_type="float",
                default=1.00,
                min_val=0.0,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="Işık ipliklerinin havadaki yumuşak dalgalanma genliği.",
            ),
            ParamSpec(
                key="thread_glow",
                label="İplik Parıltısı",
                param_type="float",
                default=1.05,
                min_val=0.0,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="Işık ipliklerinin görünürlük ve parlaklık şiddeti.",
            ),
            ParamSpec(
                key="turn_speed",
                label="Kamera Salınım / Dönüş",
                param_type="float",
                default=0.75,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Yumuşak salınım (<=1.25) veya 360° tam dönüş (>1.25).",
            ),
            ParamSpec(
                key="point_size",
                label="Parçacık Boyutu",
                param_type="float",
                default=3.00,
                min_val=1.50,
                max_val=5.50,
                step=0.10,
                decimals=1,
                tooltip="Çiçek ve ışık ipliklerinin piksel boyutu.",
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
                tooltip="Genel sahne parlaklığı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.78,
                min_val=0.0,
                max_val=1.80,
                step=0.05,
                decimals=2,
                tooltip="İpek ışık ipliklerinin yumuşak atmosferik halesi.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Akış Açılış Süresi",
                param_type="float",
                default=4.6,
                min_val=1.5,
                max_val=10.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Çiçeklerin belirip ışık ipliklerinin dışarı doğru uzama süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.42)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("luminous_threads.vert"),
            fragment_shader=self.load_shader_source("luminous_threads.frag"),
        )
        self._rebuild_vbos(ctx)
        self._initialized = True

    def _active_palette(self) -> dict[str, tuple[float, float, float]]:
        key = str(self.params["palette"])
        if key == "image":
            return self._image_palette
        return THREAD_PALETTES.get(key, THREAD_PALETTES["peach_rose"])

    def _rebuild_vbos(self, ctx: moderngl.Context) -> None:
        for obj in (self._solid_vao, self._solid_vbo, self._glow_vao, self._glow_vbo):
            if obj is not None:
                obj.release()
        self._solid_vao = None
        self._solid_vbo = None
        self._glow_vao = None
        self._glow_vbo = None

        pal = self._active_palette()
        t_cnt = int(self.params["thread_count"])
        s_mode = str(self.params["source_mode"])
        solid_arr, glow_arr = _build_ruffled_flowers_and_threads(pal, t_cnt, 1.0, self._cached_image, s_mode)

        assert self._program is not None
        self._solid_vbo = ctx.buffer(solid_arr.tobytes())
        self._solid_vao = ctx.vertex_array(
            self._program, [(self._solid_vbo, "3f 3f 3f 4f", "aPos", "aDir", "aColor", "aMeta")]
        )
        self._solid_count = len(solid_arr)

        self._glow_vbo = ctx.buffer(glow_arr.tobytes())
        self._glow_vao = ctx.vertex_array(
            self._program, [(self._glow_vbo, "3f 3f 3f 4f", "aPos", "aDir", "aColor", "aMeta")]
        )
        self._glow_count = len(glow_arr)

        img_id = id(self._cached_image) if s_mode == "image" else 0
        self._built_key = (s_mode, str(self.params["palette"]), t_cnt, pal["petal_mid"], img_id)
        self._geometry_dirty = False

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        self._cached_image = image
        self._image_palette = _extract_thread_palette_from_image(image)
        if str(self.params["palette"]) == "image" or str(self.params["source_mode"]) == "image":
            self._geometry_dirty = True

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized or self._program is None:
            return
        pal = self._active_palette()
        s_mode = str(self.params["source_mode"])
        img_id = id(self._cached_image) if s_mode == "image" else 0
        key = (s_mode, str(self.params["palette"]), int(self.params["thread_count"]), pal["petal_mid"], img_id)
        if self._geometry_dirty or key != self._built_key or self._solid_vao is None:
            self._rebuild_vbos(ctx)
        if self._solid_vao is None or self._glow_vao is None:
            return

        self.set_uniform_if_present(self._program, "uMVP", state.mvp.T.astype(np.float32).tobytes())
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uIntro", float(state.intro))
        self.set_uniform_if_present(self._program, "uThreadSpeed", float(self.params["thread_speed"]))
        self.set_uniform_if_present(self._program, "uThreadSwing", float(self.params["thread_swing"]))
        self.set_uniform_if_present(self._program, "uThreadGlow", float(self.params["thread_glow"]))
        self.set_uniform_if_present(self._program, "uTurnSpeed", float(self.params["turn_speed"]))
        self.set_uniform_if_present(self._program, "uPointSize", float(self.params["point_size"]))
        self.set_uniform_if_present(self._program, "uResolution", (float(state.resolution[0]), float(state.resolution[1])))
        self.set_uniform_if_present(self._program, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(self._program, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(self._program, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(self._program, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(self._program, "uBrightness", float(self.params["brightness"]))

        # Geçiş 1: Z-tamponlu opak 3B çiçekler / görsel
        ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.BLEND)
        self._solid_vao.render(moderngl.POINTS, vertices=self._solid_count)

        # Geçiş 2: Z-test açık ama Z-yazma kapalı — eklemeli ipek ışık iplikleri çiçeklerin etrafını 3B sarar!
        ctx.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self._glow_vao.render(moderngl.POINTS, vertices=self._glow_count)
        ctx.depth_mask = True
        ctx.disable(moderngl.BLEND)

    def release(self) -> None:
        for obj in (self._solid_vao, self._solid_vbo, self._glow_vao, self._glow_vbo, self._program):
            if obj is not None:
                obj.release()
        self._initialized = False
