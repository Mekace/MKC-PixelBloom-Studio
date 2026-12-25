"""Faz 3 Efekt 5: Çoklu Görsel Arası 3B Curl/Simplex Noise Parçacık Geçişi (Morphing)."""

from __future__ import annotations

import math
from typing import Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage
from effects.base_effect import BaseEffect, ParamSpec, RenderState


def sort_points_spatially(vertex_data: np.ndarray, bands: int = 32) -> np.ndarray:
    """Parçacıkları yılan (boustrophedon) taramayla sıralayarak uyumlu morph eşleşmesi sağlar."""
    n = vertex_data.shape[0]
    if n <= 1:
        return vertex_data[:, :6].copy()

    x = vertex_data[:, 0]
    y = vertex_data[:, 1]
    y_min, y_max = float(y.min()), float(y.max())
    y_norm = (y - y_min) / max(y_max - y_min, 1e-5)
    row = np.clip((y_norm * bands).astype(np.int32), 0, bands - 1)
    # Tek satırlarda x yönünü ters çevirerek satır geçişlerinde sıçrama olmasını engelle
    x_key = np.where((row & 1) == 0, x, -x)
    order = np.lexsort((x_key, row))
    return np.ascontiguousarray(vertex_data[order, :6], dtype=np.float32)


def _match_point_count(arr: np.ndarray, target_n: int) -> np.ndarray:
    """Farklı nokta sayılarına sahip aşamaları sabit parçacık sayısına (target_n) hizalar."""
    cur = arr.shape[0]
    if cur == target_n:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if cur == 0:
        return np.zeros((target_n, 6), dtype=np.float32)
    idx = np.linspace(0, cur - 1, target_n, dtype=np.int32)
    return np.ascontiguousarray(arr[idx], dtype=np.float32)


class MultiImageMorphEffect(BaseEffect):
    """2–5 görsel arasında sabit parçacık sayısı ve 3B Curl/Simplex Noise eşliğinde akıcı geçiş yapar."""

    effect_id = "multi_morph"
    display_name = "Çoklu Geçiş (Morphing)"
    description = "2–5 görsel arasında sabit parçacık sayısı ve 3B Curl/Simplex Noise ile akıcı geçiş animasyonu."

    def __init__(self) -> None:
        super().__init__()
        self._program: Optional[moderngl.Program] = None
        self._stage_vbos: list[moderngl.Buffer] = []
        self._random_vbo: Optional[moderngl.Buffer] = None
        self._pair_vaos: dict[tuple[int, int], moderngl.VertexArray] = {}
        self._point_count: int = 0
        self._stage_count: int = 0
        self._has_explicit_stages: bool = False

        # Manuel zaman çizelgesi kontrolü (None = otomatik uTime)
        self._manual_progress: Optional[float] = None
        self._last_timeline_info: tuple[int, int, float, float] = (0, 0, 0.0, 0.0)

    def get_param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                key="hold_duration",
                label="Görsel Bekleme Süresi",
                param_type="float",
                default=1.6,
                min_val=0.2,
                max_val=6.0,
                step=0.1,
                decimals=1,
                unit="sn",
                tooltip="Her görselin net şekilde bekleme süresi.",
            ),
            ParamSpec(
                key="transition_duration",
                label="Geçiş (Morph) Süresi",
                param_type="float",
                default=2.4,
                min_val=0.6,
                max_val=6.0,
                step=0.1,
                decimals=1,
                unit="sn",
                tooltip="İki görsel arasındaki curl/simplex noise akış süresi.",
            ),
            ParamSpec(
                key="loop_morph",
                label="Sonsuz Döngü (Son → İlk)",
                param_type="bool",
                default=True,
                tooltip="Son görselden ilk görsele akıcı şekilde geri dön.",
            ),
            ParamSpec(
                key="curl_strength",
                label="Curl Girdap Şiddeti",
                param_type="float",
                default=0.80,
                min_val=0.0,
                max_val=2.4,
                step=0.05,
                decimals=2,
                tooltip="Geçiş sırasında 3B Curl/Simplex türbülans genliği.",
            ),
            ParamSpec(
                key="curl_freq",
                label="Curl Frekansı",
                param_type="float",
                default=1.80,
                min_val=0.4,
                max_val=4.5,
                step=0.05,
                decimals=2,
                tooltip="3B Curl alanının uzamsal detay ölçeği.",
            ),
            ParamSpec(
                key="particle_size",
                label="Parçacık Boyutu",
                param_type="float",
                default=4.4,
                min_val=1.5,
                max_val=12.0,
                step=0.1,
                decimals=1,
                tooltip="Morph parçacıklarının piksel boyutu.",
            ),
            ParamSpec(
                key="depth_scale",
                label="Derinlik (Z)",
                param_type="float",
                default=0.44,
                min_val=0.0,
                max_val=1.5,
                step=0.02,
                decimals=2,
                tooltip="Parlaklık tabanlı 2.5D kabartma derinliği.",
            ),
            ParamSpec(
                key="brightness",
                label="Parlaklık",
                param_type="float",
                default=1.32,
                min_val=0.4,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="Parçacık ışık enerjisi.",
            ),
            ParamSpec(
                key="bloom_intensity",
                label="Bloom Parıltı",
                param_type="float",
                default=0.95,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="HDR Bloom parıltı şiddeti.",
            ),
            ParamSpec(
                key="mouse_force",
                label="Fare İtme Gücü",
                param_type="float",
                default=0.80,
                min_val=0.0,
                max_val=2.5,
                step=0.05,
                decimals=2,
                tooltip="İmleç yaklaşımında parçacık itme kuvveti.",
            ),
        ]

    def get_bloom_settings(self) -> tuple[float, float]:
        return (float(self.params["bloom_intensity"]), 0.52)

    @property
    def stage_count(self) -> int:
        return self._stage_count

    @property
    def last_timeline_info(self) -> tuple[int, int, float, float]:
        """(idx_a, idx_b, morph_t, normalized_0_to_1)."""
        return self._last_timeline_info

    def set_manual_progress(self, progress: Optional[float]) -> None:
        """Zaman çizelgesi scrubber sürüklenirken [0..1] konumunu sabitler; None otomatik oynatmaya döner."""
        if progress is None:
            self._manual_progress = None
        else:
            self._manual_progress = max(0.0, min(1.0, float(progress)))

    def total_cycle_duration(self) -> float:
        hold = float(self.params["hold_duration"])
        trans = float(self.params["transition_duration"])
        seg = max(0.2, hold + trans)
        k = max(1, self._stage_count)
        if k == 1:
            return seg
        if bool(self.params["loop_morph"]):
            return float(k) * seg
        return float(k - 1) * seg + hold

    def compute_timeline(self, time_sec: float) -> tuple[int, int, float, float]:
        """Zaman bilgisine göre (idx_a, idx_b, morph_t, norm_progress) hesaplar."""
        k = self._stage_count
        if k <= 1:
            return (0, 0, 0.0, 0.0)

        hold = float(self.params["hold_duration"])
        trans = max(0.05, float(self.params["transition_duration"]))
        seg = hold + trans
        loop = bool(self.params["loop_morph"])
        total = self.total_cycle_duration()

        if self._manual_progress is not None:
            t_cur = self._manual_progress * total
        elif loop:
            t_cur = float(time_sec) % total
        else:
            t_cur = max(0.0, min(total, float(time_sec)))

        norm = t_cur / max(total, 1e-4)

        if not loop and t_cur >= float(k - 1) * seg:
            return (k - 1, k - 1, 0.0, norm)

        seg_idx = int(t_cur // seg)
        local_t = t_cur - seg_idx * seg
        idx_a = seg_idx % k
        idx_b = (seg_idx + 1) % k if loop else min(k - 1, seg_idx + 1)

        if local_t <= hold:
            morph_t = 0.0
        else:
            morph_t = max(0.0, min(1.0, (local_t - hold) / trans))

        return (idx_a, idx_b, morph_t, norm)

    def _release_stage_resources(self) -> None:
        for vao in self._pair_vaos.values():
            vao.release()
        self._pair_vaos.clear()
        for vbo in self._stage_vbos:
            vbo.release()
        self._stage_vbos.clear()
        if self._random_vbo is not None:
            self._random_vbo.release()
            self._random_vbo = None
        self._point_count = 0
        self._stage_count = 0

    def upload_morph_images(self, ctx: moderngl.Context, images: list[ProcessedImage]) -> None:
        """2–5 görselin uzamsal sıralı sabit parçacık VBO'larını GPU'ya yükler."""
        if not self._initialized:
            self.initialize(ctx)
        self._release_stage_resources()

        valid = [img for img in images if img.point_count > 0]
        if not valid:
            self._has_explicit_stages = False
            return

        target_n = valid[0].point_count
        for img in valid:
            sorted_pos_col = sort_points_spatially(img.vertex_data)
            matched = _match_point_count(sorted_pos_col, target_n)
            self._stage_vbos.append(ctx.buffer(matched.tobytes()))

        rng = np.random.default_rng(3030)
        rand4 = rng.random((target_n, 4), dtype=np.float32)
        self._random_vbo = ctx.buffer(np.ascontiguousarray(rand4).tobytes())
        self._point_count = target_n
        self._stage_count = len(self._stage_vbos)
        self._has_explicit_stages = len(valid) >= 1

    def _get_pair_vao(self, ctx: moderngl.Context, idx_a: int, idx_b: int) -> Optional[moderngl.VertexArray]:
        if self._program is None or self._random_vbo is None or not self._stage_vbos:
            return None
        key = (idx_a, idx_b)
        if key not in self._pair_vaos:
            vbo_a = self._stage_vbos[idx_a]
            vbo_b = self._stage_vbos[idx_b]
            self._pair_vaos[key] = ctx.vertex_array(
                self._program,
                [
                    (vbo_a, "3f 3f", "aPosA", "aColorA"),
                    (vbo_b, "3f 3f", "aPosB", "aColorB"),
                    (self._random_vbo, "4f", "aRandom"),
                ],
            )
        return self._pair_vaos[key]

    def initialize(self, ctx: moderngl.Context) -> None:
        if self._initialized:
            return
        self._program = ctx.program(
            vertex_shader=self.load_shader_source("multi_morph.vert"),
            fragment_shader=self.load_shader_source("multi_morph.frag"),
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
        # Eğer çoklu morph listesi henüz kurulmadıysa ana görseli 1. aşama olarak yükle
        if not self._has_explicit_stages:
            self.upload_morph_images(ctx, [image])
            self._has_explicit_stages = False

    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        if not self._initialized:
            self.initialize(ctx)
        if self._program is None or self._stage_count <= 0 or self._point_count <= 0:
            return

        idx_a, idx_b, morph_t, norm = self.compute_timeline(state.time)
        self._last_timeline_info = (idx_a, idx_b, morph_t, norm)

        vao = self._get_pair_vao(ctx, idx_a, idx_b)
        if vao is None:
            return

        pt_size = float(self.params["particle_size"])
        count_factor = math.sqrt(60_000.0 / max(float(self._point_count), 10_000.0))
        size_factor = math.pow(4.4 / max(pt_size, 1.5), 0.78)
        density_energy = max(0.14, min(1.35, 0.37 * count_factor * size_factor))

        prog = self._program
        self.set_uniform_if_present(prog, "uMVP", state.mvp.T.tobytes())
        self.set_uniform_if_present(prog, "uTime", float(state.time))
        self.set_uniform_if_present(prog, "uIntro", float(state.intro))
        self.set_uniform_if_present(prog, "uIntroMode", int(state.intro_mode))
        self.set_uniform_if_present(prog, "uWorldHalfSize", state.world_half_size)
        self.set_uniform_if_present(
            prog, "uResolution", (float(state.resolution[0]), float(state.resolution[1]))
        )
        self.set_uniform_if_present(prog, "uMorphT", float(morph_t))
        self.set_uniform_if_present(prog, "uCurlStrength", float(self.params["curl_strength"]))
        self.set_uniform_if_present(prog, "uCurlFreq", float(self.params["curl_freq"]))
        self.set_uniform_if_present(prog, "uParticleSize", pt_size)
        self.set_uniform_if_present(prog, "uDepthScale", float(self.params["depth_scale"]))
        self.set_uniform_if_present(prog, "uBrightness", float(self.params["brightness"]))
        self.set_uniform_if_present(prog, "uDensityEnergy", density_energy)

        self.set_uniform_if_present(prog, "uMouseWorld", state.mouse_world)
        self.set_uniform_if_present(prog, "uMouseActive", float(state.mouse_active))
        self.set_uniform_if_present(prog, "uMouseRadius", 0.28)
        self.set_uniform_if_present(prog, "uMouseForce", float(self.params["mouse_force"]))

        self.set_uniform_if_present(prog, "uAudioBass", float(state.audio_bass))
        self.set_uniform_if_present(prog, "uAudioMid", float(state.audio_mid))
        self.set_uniform_if_present(prog, "uAudioTreble", float(state.audio_treble))

        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        vao.render(moderngl.POINTS, vertices=self._point_count)

    def release(self) -> None:
        self._release_stage_resources()
        if self._program is not None:
            self._program.release()
            self._program = None
        self._initialized = False
