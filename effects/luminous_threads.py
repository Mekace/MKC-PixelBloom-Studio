"""Faz 5 Efekt 14: Işık İplikleri & 3D Çiçekler — Katı Kadife 3B Şakayık/Güller & Yaprakları Saran İpek Işık Kurdeleleri (08_threads ruhu)."""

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

THREAD_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "peach_rose": {
        "petal_deep": (0.38, 0.04, 0.18),
        "petal_mid": (0.82, 0.22, 0.44),
        "petal_pale": (0.98, 0.68, 0.80),
        "core": (0.98, 0.72, 0.36),
        "stem": (0.24, 0.14, 0.16),
        "leaf": (0.12, 0.28, 0.18),
        "thread_warm": (1.00, 0.72, 0.84),
        "thread_cool": (0.96, 0.88, 1.00),
    },
    "burnt_orange": {
        "petal_deep": (0.36, 0.06, 0.01),
        "petal_mid": (0.86, 0.28, 0.04),
        "petal_pale": (1.00, 0.74, 0.48),
        "core": (1.00, 0.84, 0.38),
        "stem": (0.18, 0.20, 0.12),
        "leaf": (0.10, 0.26, 0.14),
        "thread_warm": (1.00, 0.56, 0.18),
        "thread_cool": (1.00, 0.88, 0.66),
    },
    "sapphire_silk": {
        "petal_deep": (0.06, 0.14, 0.52),
        "petal_mid": (0.20, 0.48, 0.98),
        "petal_pale": (0.80, 0.94, 1.00),
        "core": (1.00, 0.88, 0.52),
        "stem": (0.08, 0.22, 0.24),
        "leaf": (0.06, 0.26, 0.24),
        "thread_warm": (0.44, 0.82, 1.00),
        "thread_cool": (0.82, 0.64, 1.00),
    },
    "magenta_gold": {
        "petal_deep": (0.42, 0.04, 0.30),
        "petal_mid": (0.92, 0.22, 0.60),
        "petal_pale": (1.00, 0.82, 0.92),
        "core": (1.00, 0.84, 0.32),
        "stem": (0.20, 0.16, 0.22),
        "leaf": (0.10, 0.26, 0.18),
        "thread_warm": (1.00, 0.80, 0.40),
        "thread_cool": (1.00, 0.44, 0.80),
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
    p2: np.ndarray,
    p3: np.ndarray,
    kind: float,
    wrap_u: bool = False,
) -> np.ndarray:
    nu, nv = pos.shape[:2]
    col_b = np.broadcast_to(col, (nu, nv, 3))
    ord_b = np.broadcast_to(order, (nu, nv))
    p2_b = np.broadcast_to(p2, (nu, nv))
    p3_b = np.broadcast_to(p3, (nu, nv))

    if wrap_u:
        pos = np.concatenate([pos, pos[:1]], axis=0)
        nrm = np.concatenate([nrm, nrm[:1]], axis=0)
        col_b = np.concatenate([col_b, col_b[:1]], axis=0)
        ord_b = np.concatenate([ord_b, ord_b[:1]], axis=0)
        p2_b = np.concatenate([p2_b, p2_b[:1]], axis=0)
        p3_b = np.concatenate([p3_b, p3_b[:1]], axis=0)
        nu += 1

    verts = np.empty((nu, nv, 13), dtype=np.float32)
    verts[:, :, 0:3] = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
    verts[:, :, 3:6] = _normalize(nrm)
    verts[:, :, 6:9] = np.clip(np.nan_to_num(col_b, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.3)
    verts[:, :, 9] = ord_b
    verts[:, :, 10] = p2_b
    verts[:, :, 11] = p3_b
    verts[:, :, 12] = float(kind)

    v00 = verts[:-1, :-1].reshape(-1, 13)
    v10 = verts[1:, :-1].reshape(-1, 13)
    v01 = verts[:-1, 1:].reshape(-1, 13)
    v11 = verts[1:, 1:].reshape(-1, 13)

    n_q = v00.shape[0]
    out = np.empty((n_q * 6, 13), dtype=np.float32)
    out[0::6] = v00
    out[1::6] = v10
    out[2::6] = v11
    out[3::6] = v00
    out[4::6] = v11
    out[5::6] = v01
    return out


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

    mid_b = boost(c_mid, 1.30)
    deep_b = boost(c_dark * 0.62, 1.35)
    pale_b = np.clip(c_bright * 0.45 + np.array([0.55, 0.52, 0.52], dtype=np.float32), 0.62, 1.0)
    return {
        "petal_deep": tuple(float(x) for x in deep_b),
        "petal_mid": tuple(float(x) for x in mid_b),
        "petal_pale": tuple(float(x) for x in pale_b),
        "core": (1.00, 0.84, 0.44),
        "stem": (0.24, 0.18, 0.20),
        "leaf": (0.12, 0.28, 0.20),
        "thread_warm": tuple(float(x) for x in np.clip(mid_b * 0.65 + 0.35, 0.40, 1.0)),
        "thread_cool": tuple(float(x) for x in pale_b),
    }


def _build_ribbon_strip(
    curve: np.ndarray,
    width: float,
    col_start: np.ndarray,
    col_end: np.ndarray,
    phase: float,
) -> np.ndarray:
    """(N, 3) eğrisini yumuşak sivrilen kesintisiz 3B ipek ışık kurdelesi üçgen şeridine çevirir."""
    n = len(curve)
    us = np.linspace(0.0, 1.0, n, dtype=np.float32)
    tang = _normalize(np.gradient(curve, axis=0))
    # Kamera-dostu kurdele genişlik ekseni (her açıdan hacimli görünür)
    cam_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    side = _normalize(np.cross(tang, cam_ref))
    # İki uçta sıfıra sivrilen zarif şerit profili
    w_prof = width * (np.maximum(np.sin(math.pi * us), 0.0) ** 0.65)[:, None]

    # 3 şerit kesiti: sol kenar (-1), parlak merkez (0), sağ kenar (+1)
    cross_vals = np.array([-1.0, 0.0, 1.0], dtype=np.float32)[None, :]
    pos = curve[:, None, :] + side[:, None, :] * (w_prof[:, :, None] * cross_vals[:, :, None])
    nrm = np.broadcast_to(tang[:, None, :], (n, 3, 3)).copy()
    col = col_start[None, None, :] * (1.0 - us[:, None, None]) + col_end[None, None, :] * us[:, None, None]
    u_g = np.broadcast_to(us[:, None], (n, 3))
    c_g = np.broadcast_to(cross_vals, (n, 3))
    p_g = np.full((n, 3), float(phase), dtype=np.float32)
    return _grid_to_tris(pos, nrm, col, u_g, c_g, p_g, kind=1.0)


def _build_peonies_and_silk_ribbons(
    pal: dict[str, tuple[float, float, float]], thread_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """08_threads_hero.jpg ruhunda 3 katı kadife 3B şakayık + yaprak kenarlarını saran kıvrımlı ipek ışık şeritleri."""
    rng = np.random.default_rng(8088)
    solid_chunks: list[np.ndarray] = []
    ribbon_chunks: list[np.ndarray] = []

    c_deep = np.array(pal["petal_deep"], dtype=np.float32)
    c_mid = np.array(pal["petal_mid"], dtype=np.float32)
    c_pale = np.array(pal["petal_pale"], dtype=np.float32)
    c_core = np.array(pal["core"], dtype=np.float32)
    c_stem = np.array(pal["stem"], dtype=np.float32)
    t_warm = np.array(pal["thread_warm"], dtype=np.float32)
    t_cool = np.array(pal["thread_cool"], dtype=np.float32)

    # 08_threads_hero.jpg'deki romantik 3'lü şakayık/bahçe gülü üçgeni!
    # (tip_x, tip_y, tip_z, base_x, base_y, base_z, size, axis)
    bloom_slots = (
        (0.14, 0.44, 0.04, -0.14, -1.08, -0.08, 0.46, (0.14, 0.24, 0.96)),
        (-0.34, 0.12, 0.02, -0.16, -1.08, -0.10, 0.43, (-0.32, 0.22, 0.92)),
        (0.20, -0.14, 0.14, -0.12, -1.08, -0.06, 0.42, (0.24, 0.18, 0.95)),
    )

    stem_curves: list[np.ndarray] = []
    bloom_centers: list[tuple[np.ndarray, np.ndarray, float]] = []

    ns_p, nv_p = 14, 12
    s_col = np.linspace(0.08, 1.0, ns_p, dtype=np.float32)[:, None]
    v_row = np.linspace(-1.0, 1.0, nv_p, dtype=np.float32)[None, :]

    for fi, (tx, ty, tz, bx, by, bz, size, ax_t) in enumerate(bloom_slots):
        tip = np.array([tx, ty, tz], dtype=np.float32)
        base = np.array([bx, by, bz], dtype=np.float32)
        axis = _normalize(np.array(ax_t, dtype=np.float32))
        bloom_centers.append((tip, axis, size))

        # Zarif ince kıvrımlı sap (Bezier katı tüp)
        p1 = base * 0.65 + tip * 0.35 + np.array([tx * 0.28 + 0.06, 0.14, -0.04], dtype=np.float32)
        p2 = base * 0.28 + tip * 0.72 + np.array([-tx * 0.10, 0.08, 0.02], dtype=np.float32)
        ts = np.linspace(0.0, 1.0, 28, dtype=np.float32)
        tt = ts[:, None]
        uu = 1.0 - tt
        curve = ((uu**3) * base + 3.0 * (uu**2) * tt * p1 + 3.0 * uu * (tt**2) * p2 + (tt**3) * tip).astype(np.float32)
        stem_curves.append(curve)

        tang = _normalize(np.gradient(curve, axis=0))
        sa = _normalize(np.cross(tang, np.array([0.0, 0.0, 1.0], dtype=np.float32)))
        sb = _normalize(np.cross(tang, sa))
        ang_s = np.linspace(0.0, TAU, 8, endpoint=False, dtype=np.float32)[None, :]
        rad_s = 0.020 * (1.0 - 0.28 * ts)[:, None]
        tube = (curve[:, None, :] + (sa[:, None, :] * np.cos(ang_s)[..., None] + sb[:, None, :] * np.sin(ang_s)[..., None]) * rad_s[..., None]).astype(np.float32)
        tnrm = _normalize(tube - curve[:, None, :])
        tcol = c_stem * (0.75 + 0.45 * ts[:, None, None])
        solid_chunks.append(_grid_to_tris(tube, tnrm, tcol, ts[:, None] * 0.35, np.full((len(ts), 8), fi * 1.6, dtype=np.float32), np.full((len(ts), 8), 0.76, dtype=np.float32), 0.0, wrap_u=False))

        # --- 28 KATMANLI KATI KADİFE 3B ŞAKAYIK / BAHÇE GÜLÜ TAÇ YAPRAKLARI ---
        frame = _flower_frame(axis, fi * 1.15)
        petals = 28
        for k in range(petals):
            q = k / float(petals - 1)  # 0=en iç sıkı kalp -> 1=en dış geniş fırfırlı taç
            ang_c = GOLDEN_ANGLE * k
            wph = float(rng.uniform(0.0, TAU))

            # İç yapraklar dik ve sıkı sarılı, dış yapraklar geniş, çukur ve dalgalı fırfırlı!
            lean = math.radians(14.0 + 66.0 * (q ** 1.08))
            span = (1.18 - 0.36 * q) * 0.92
            reach = size * (0.34 + 0.68 * (q ** 0.85))
            curl = 0.48 * q * (np.clip((s_col - 0.54) / 0.46, 0.0, 1.0) ** 2)

            # Üst kenarda ince şakayık çentiği & fırfır dalgası
            edge_shape = 1.0 - 0.22 * (np.abs(v_row) ** 2.4)
            ruffle = size * 0.036 * (0.35 + 0.65 * q) * np.sin(v_row * 5.5 + wph) * (s_col ** 1.8)

            base_r = size * (0.04 + 0.16 * q)
            rad = base_r + reach * s_col * edge_shape * math.sin(lean) * 0.88 + size * 0.14 * curl
            rad = rad + ruffle * 0.65
            h_loc = reach * s_col * edge_shape * math.cos(lean) * (1.0 - 0.18 * q) - size * 0.09 * curl + ruffle * 0.45 + size * 0.04 * (1.0 - q)

            ang = ang_c + v_row * span
            local = np.stack([rad * np.cos(ang), h_loc, rad * np.sin(ang)], axis=-1).astype(np.float32)
            world = (local @ frame) + tip
            nrm = _sheet_normals(world)

            # Derin kadife gölge kalp -> gül pembe gövde -> ince ipeksi kenar & sıcak çekirdek ışıltısı
            core_t = np.exp(-(((q * 2.2) ** 2) + ((s_col / 0.38) ** 2)))
            body_t = np.clip((s_col - 0.12) / 0.65, 0.0, 1.0) * (0.55 + 0.45 * q)
            rim_t = np.clip((s_col - 0.74) / 0.26, 0.0, 1.0) * 0.62 + (np.abs(v_row) ** 2.5) * 0.25
            vein = (np.abs(np.sin(math.pi * (4.0 * v_row + 0.35 * np.sin(3.0 * s_col + wph)))) ** 10) * 0.16

            col = c_deep * (1.0 - body_t[..., None]) + c_mid * body_t[..., None]
            col = col * (1.0 - np.clip(rim_t, 0.0, 0.80)[..., None]) + c_pale * np.clip(rim_t, 0.0, 0.80)[..., None]
            col = col * (1.0 + vein[..., None] * s_col[..., None])
            col = col * (1.0 - 0.72 * core_t[..., None]) + c_core * (0.72 * core_t[..., None])

            # Derin iç kupa AO gölgesi (şakayığın her katmanını heykel gibi ayırır!)
            ao = np.clip(0.24 + 0.50 * s_col + 0.30 * q, 0.22, 1.0)
            ord_g = 0.26 + 0.36 * s_col + fi * 0.08 + q * 0.06
            solid_chunks.append(_grid_to_tris(world, nrm, col, ord_g, np.full((ns_p, nv_p), fi * 1.9 + k * 0.3, dtype=np.float32), ao, 0.0))

    # --- 2. ÇİÇEKLERİ VE SAPLARI YAKINDAN SARAN KIVRIMLI İPEK IŞIK ŞERİTLERİ (08_threads_hero.jpg!) ---
    n_ribbons = max(24, min(140, int(thread_count)))
    n_pts = 56
    us = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)

    for ri in range(n_ribbons):
        if ri < n_ribbons * 0.25:
            # Sapların etrafında yukarı doğru sarılan ince ışık kurdeleleri
            scurve = stem_curves[ri % len(stem_curves)]
            idx_f = np.linspace(0, len(scurve) - 1, n_pts)
            base_c = np.column_stack([np.interp(idx_f, np.arange(len(scurve)), scurve[:, d]) for d in range(3)]).astype(np.float32)
            turns = float(rng.uniform(1.4, 2.8))
            ph0 = float(rng.uniform(0.0, TAU))
            rad_s = float(rng.uniform(0.04, 0.14)) * (0.4 + 0.6 * np.sin(math.pi * us))
            helix = np.column_stack([
                rad_s * np.cos(us * TAU * turns + ph0),
                np.zeros_like(us),
                rad_s * np.sin(us * TAU * turns + ph0),
            ]).astype(np.float32)
            curve = base_c + helix
            width = float(rng.uniform(0.008, 0.017))
        else:
            # Şakayık yaprak kenarlarını zarifçe kucaklayan & uçta küçük S-kıvrımı yapan ipek kurdeleler!
            center, axis, sz = bloom_centers[ri % len(bloom_centers)]
            frame = _flower_frame(axis, float(rng.uniform(0.0, TAU)))

            # Çiçek çevresinde kucaklayıcı yay (radius ~ 0.65..1.25 * sz — ASLA havai fişek gibi uzağa fırlamaz!)
            a0 = float(rng.uniform(0.0, TAU))
            arc_span = float(rng.uniform(1.6, 3.8)) * (1.0 if (ri % 2 == 0) else -1.0)
            r_start = sz * float(rng.uniform(0.32, 0.72))
            r_mid = sz * float(rng.uniform(0.82, 1.24))
            r_end = sz * float(rng.uniform(0.75, 1.32))
            curl_hook = float(rng.uniform(0.08, 0.22)) * sz

            angs = a0 + arc_span * us + 0.55 * np.sin(us * math.pi * 2.0)
            rads = r_start * ((1.0 - us) ** 2) + 2.0 * r_mid * (1.0 - us) * us + r_end * (us ** 2)
            # Uçta zarif kıvrımlı ipek kanca (08_threads_hero.jpg'deki imza S-kıvrımları!)
            rads = rads + curl_hook * np.sin(us * math.pi * 2.4) * (us ** 1.3)
            z_wave = sz * (0.28 * np.sin(us * math.pi) - 0.16 * np.cos(us * math.pi * 1.5)) + float(rng.uniform(-0.08, 0.12))

            local = np.stack([rads * np.cos(angs), z_wave, rads * np.sin(angs)], axis=-1).astype(np.float32)
            curve = (local @ frame) + center
            width = float(rng.uniform(0.009, 0.022))

        mix_k = float(rng.uniform(0.0, 1.0))
        c0 = t_warm * (1.0 - mix_k) + t_cool * mix_k
        c1 = t_cool * (1.0 - mix_k * 0.5) + np.array([1.0, 0.96, 0.98], dtype=np.float32) * (mix_k * 0.5)
        ribbon_chunks.append(_build_ribbon_strip(curve, width, c0, c1, float(rng.uniform(0.0, TAU))))

    solid_arr = np.ascontiguousarray(np.concatenate(solid_chunks, axis=0), dtype=np.float32)
    ribbon_arr = np.ascontiguousarray(np.concatenate(ribbon_chunks, axis=0), dtype=np.float32)
    return solid_arr, ribbon_arr


class LuminousThreadsEffect(BaseEffect):
    """Katı kadife 3B şakayıklar ve yaprak kenarlarını zarifçe saran kıvrımlı ipek ışık kurdeleleri (08_threads ruhu)."""

    effect_id = "luminous_threads"
    display_name = "Işık İplikleri & 3D Çiçekler"
    description = (
        "Derin katmanlı kadife 3B şakayık çiçekleri ve taç yapraklarını zarif S-kıvrımlarıyla "
        "saran yarı saydam parlayan ipek ışık şeritleri."
    )

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._solid_vbo: Optional[moderngl.Buffer] = None
        self._solid_vao: Optional[moderngl.VertexArray] = None
        self._solid_count: int = 0

        self._ribbon_vbo: Optional[moderngl.Buffer] = None
        self._ribbon_vao: Optional[moderngl.VertexArray] = None
        self._ribbon_count: int = 0

        self._mosaic: Optional[DiamondMosaicPass] = None
        self._image_palette: dict[str, tuple[float, float, float]] = THREAD_PALETTES["peach_rose"]
        self._built_key: tuple = ()

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="render_style",
                label="Görsel Doku Stili",
                param_type="choice",
                default="silk",
                choices=(
                    ("silk", "Sinematik İpek 3B (08 ruhu)"),
                    ("mosaic", "Kod Mozaiği (diamondart)"),
                    ("shimmer", "Işıltılı Kadife (hamko)"),
                ),
                tooltip="İnce kadife ipek dokusu, mikro-kod mozaiği veya parıltılı kadife.",
            ),
            ParamSpec(
                key="palette",
                label="Işık & Çiçek Paleti",
                param_type="choice",
                default="peach_rose",
                choices=(
                    ("peach_rose", "Şeftali Gül & İnci İpek"),
                    ("image", "Görselin Renkleri"),
                    ("burnt_orange", "Burnt Orange & Kehribar"),
                    ("sapphire_silk", "Safir & Lila İpek"),
                    ("magenta_gold", "Fuşya & Altın"),
                ),
                rebuilds_geometry=True,
                tooltip="3B şakayıkların ve ipek ışık kurdelelerinin renk paleti.",
            ),
            ParamSpec(
                key="thread_count",
                label="İpek Şerit Sayısı",
                param_type="int",
                default=64,
                min_val=24,
                max_val=130,
                step=8,
                decimals=0,
                rebuilds_geometry=True,
                tooltip="Çiçeklerin ve sapların etrafında kıvrılan yarı saydam ışık şeridi sayısı.",
            ),
            ParamSpec(
                key="thread_speed",
                label="İpek Akış Hızı",
                param_type="float",
                default=0.90,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Işık kurdelelerindeki parıltı ve dalgalanma hızı.",
            ),
            ParamSpec(
                key="thread_swing",
                label="Salınım Genliği",
                param_type="float",
                default=0.95,
                min_val=0.0,
                max_val=2.20,
                step=0.05,
                decimals=2,
                tooltip="İpek şeritlerin havadaki yumuşak nefes alma hareketi.",
            ),
            ParamSpec(
                key="thread_glow",
                label="İpek Parıltısı",
                param_type="float",
                default=1.05,
                min_val=0.0,
                max_val=2.00,
                step=0.05,
                decimals=2,
                tooltip="İpek ışık kurdelelerinin parlaklık yoğunluğu.",
            ),
            ParamSpec(
                key="turn_speed",
                label="Kamera Salınım / Dönüş",
                param_type="float",
                default=0.70,
                min_val=0.0,
                max_val=2.50,
                step=0.05,
                decimals=2,
                tooltip="Yumuşak salınım (<=1.25) veya 360° tam dönüş (>1.25).",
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
                tooltip="Genel sahne parlaklığı.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.68,
                min_val=0.0,
                max_val=1.60,
                step=0.05,
                decimals=2,
                tooltip="İpek ışık kurdelelerinin yumuşak atmosferik halesi.",
            ),
            ParamSpec(
                key="intro_duration",
                label="Açılış Süresi",
                param_type="float",
                default=4.6,
                min_val=1.5,
                max_val=10.0,
                step=0.2,
                decimals=1,
                unit="sn",
                tooltip="Çiçeklerin belirip ipek şeritlerin yaprakları sarma süresi.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.44)

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("luminous_threads.vert"),
            fragment_shader=self.load_shader_source("luminous_threads.frag"),
        )
        self._mosaic = DiamondMosaicPass(ctx)
        self._rebuild_vbos(ctx)
        self._initialized = True

    def _active_palette(self) -> dict[str, tuple[float, float, float]]:
        key = str(self.params["palette"])
        if key == "image":
            return self._image_palette
        return THREAD_PALETTES.get(key, THREAD_PALETTES["peach_rose"])

    def _rebuild_vbos(self, ctx: moderngl.Context) -> None:
        for obj in (self._solid_vao, self._solid_vbo, self._ribbon_vao, self._ribbon_vbo):
            if obj is not None:
                obj.release()
        self._solid_vao = None
        self._solid_vbo = None
        self._ribbon_vao = None
        self._ribbon_vbo = None

        pal = self._active_palette()
        t_cnt = int(self.params["thread_count"])
        solid_arr, ribbon_arr = _build_peonies_and_silk_ribbons(pal, t_cnt)

        assert self._program is not None
        self._solid_vbo = ctx.buffer(solid_arr.tobytes())
        self._solid_vao = ctx.vertex_array(
            self._program, [(self._solid_vbo, "3f 3f 3f 4f", "aPos", "aDir", "aColor", "aMeta")]
        )
        self._solid_count = len(solid_arr)

        self._ribbon_vbo = ctx.buffer(ribbon_arr.tobytes())
        self._ribbon_vao = ctx.vertex_array(
            self._program, [(self._ribbon_vbo, "3f 3f 3f 4f", "aPos", "aDir", "aColor", "aMeta")]
        )
        self._ribbon_count = len(ribbon_arr)

        self._built_key = (str(self.params["palette"]), t_cnt, pal["petal_mid"])
        self._geometry_dirty = False

    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        self._image_palette = _extract_thread_palette_from_image(image)
        if str(self.params["palette"]) == "image":
            self._geometry_dirty = True

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized or self._program is None or self._mosaic is None:
            return
        pal = self._active_palette()
        key = (str(self.params["palette"]), int(self.params["thread_count"]), pal["petal_mid"])
        if self._geometry_dirty or key != self._built_key or self._solid_vao is None:
            self._rebuild_vbos(ctx)
        if self._solid_vao is None or self._ribbon_vao is None:
            return

        vw, vh = max(16, int(state.resolution[0])), max(16, int(state.resolution[1]))
        target_fbo, target_vp = self._mosaic.begin_solid_pass(vw, vh)

        self.set_uniform_if_present(self._program, "uMVP", state.mvp.T.astype(np.float32).tobytes())
        self.set_uniform_if_present(self._program, "uTime", float(state.time))
        self.set_uniform_if_present(self._program, "uIntro", float(state.intro))
        self.set_uniform_if_present(self._program, "uThreadSpeed", float(self.params["thread_speed"]))
        self.set_uniform_if_present(self._program, "uThreadSwing", float(self.params["thread_swing"]))
        self.set_uniform_if_present(self._program, "uThreadGlow", float(self.params["thread_glow"]))
        self.set_uniform_if_present(self._program, "uTurnSpeed", float(self.params["turn_speed"]))
        self.set_uniform_if_present(self._program, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(self._program, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(self._program, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(self._program, "uAudioMid", float(state.audio_mid))

        # Geçiş 1: Z-tamponlu katı kadife 3B şakayıklar ve saplar
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        self._solid_vao.render(moderngl.TRIANGLES, vertices=self._solid_count)

        # Geçiş 2: Z-test açık / Z-yazma kapalı — şakayıkları saran yarı saydam eklemeli ipek ışık kurdeleleri!
        ctx.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self._ribbon_vao.render(moderngl.TRIANGLES, vertices=self._ribbon_count)
        ctx.depth_mask = True
        ctx.disable(moderngl.BLEND)

        style_map = {"mosaic": 0, "shimmer": 1, "silk": 2}
        self._mosaic.composite_to_target(
            target_fbo=target_fbo,
            target_vp=target_vp,
            render_style=style_map.get(str(self.params["render_style"]), 2),
            tile_size=6.0,
            god_ray=0.30,
            petal_tint=pal["petal_mid"],
            floating_petals=0.28,
            time_sec=float(state.time),
            intro=float(state.intro),
            brightness=float(self.params["brightness"]),
            audio_mid=float(state.audio_mid),
        )

    def release(self) -> None:
        if self._mosaic is not None:
            self._mosaic.release()
            self._mosaic = None
        for obj in (self._solid_vao, self._solid_vbo, self._ribbon_vao, self._ribbon_vbo, self._program):
            if obj is not None:
                obj.release()
        self._initialized = False
