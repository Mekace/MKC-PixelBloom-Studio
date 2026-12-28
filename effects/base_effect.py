"""Tüm üretken sanat efektleri için soyut temel sınıf ve dinamik UI parametre şeması."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import moderngl
import numpy as np

from core.image_processor import ProcessedImage

SHADERS_DIR: Path = Path(__file__).resolve().parent.parent / "shaders"

INTRO_MODES: tuple[tuple[int, str], ...] = (
    (1, "Aşağıdan Büyüme (Çiçek Açma)"),
    (4, "Işık Kristalleşmesi"),
    (2, "Yatay Işık Akışı"),
    (3, "Merkezden Çiçeklenme"),
    (0, "Kozmik Dağılma (Klasik)"),
)
DEFAULT_INTRO_MODE: int = 1


@dataclass(frozen=True)
class ParamSpec:
    """Sağ kontrol panelinin otomatik bileşene dönüştürdüğü parametre tanımı."""

    key: str
    label: str
    param_type: Literal["float", "int", "choice", "bool", "text"] = "float"
    default: Any = 0.0
    min_val: float = 0.0
    max_val: float = 1.0
    step: float = 0.01
    decimals: int = 2
    choices: tuple[tuple[str, str], ...] = ()
    tooltip: str = ""
    unit: str = ""
    rebuilds_geometry: bool = False


@dataclass
class RenderState:
    """Renderer tarafından her karede aktif efekte iletilen standart durum paketi."""

    mvp: np.ndarray  # 4x4 float32 matris (column-major bytes uyumlu)
    time: float
    intro: float
    intro_mode: int
    resolution: tuple[int, int]
    image_aspect: float
    world_half_size: tuple[float, float]
    mouse_world: tuple[float, float, float]
    mouse_active: float
    point_vbo: Optional[moderngl.Buffer]
    point_count: int
    image_texture: Optional[moderngl.Texture]
    depth_texture: Optional[moderngl.Texture]
    # Faz 3 ses tepkisi için rezerve edilmiş standart alanlar
    audio_bass: float = 0.0
    audio_mid: float = 0.0
    audio_treble: float = 0.0
    # 3B tünel / kamera yönelim bilgisi (mevcut efektler için isteğe bağlı)
    camera_yaw: float = 0.0
    camera_pitch: float = 0.0


class BaseEffect(ABC):
    """Tüm PixelBloom Studio efektlerinin miras aldığı soyut temel sınıf."""

    effect_id: str = "base"
    display_name: str = "Temel Efekt"
    description: str = ""

    def __init__(self) -> None:
        self._specs: list[ParamSpec] = self.get_param_specs()
        self._spec_map: dict[str, ParamSpec] = {spec.key: spec for spec in self._specs}
        self.params: dict[str, Any] = {spec.key: spec.default for spec in self._specs}
        self._initialized: bool = False
        self._geometry_dirty: bool = True

    @abstractmethod
    def get_param_specs(self) -> list[ParamSpec]:
        """Efektin kullanıcı arayüzünde gösterilecek parametre şemasını döndürür."""

    @property
    def param_specs(self) -> list[ParamSpec]:
        return self._specs

    def get_param(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def set_param(self, key: str, value: Any) -> None:
        spec = self._spec_map.get(key)
        if spec is None:
            return
        if spec.param_type == "float":
            value = float(np.clip(float(value), spec.min_val, spec.max_val))
        elif spec.param_type == "int":
            value = int(np.clip(int(round(float(value))), int(spec.min_val), int(spec.max_val)))
        elif spec.param_type == "bool":
            value = bool(value)
        elif spec.param_type == "text":
            value = str(value)

        if self.params.get(key) != value:
            self.params[key] = value
            if spec.rebuilds_geometry:
                self._geometry_dirty = True

    def reset_params(self) -> None:
        for spec in self._specs:
            self.params[spec.key] = spec.default
            if spec.rebuilds_geometry:
                self._geometry_dirty = True

    def export_params(self) -> dict[str, Any]:
        """Faz 2 JSON preset sistemi için parametre sözlüğü döndürür."""
        return dict(self.params)

    def import_params(self, values: dict[str, Any]) -> None:
        """Preset veya dışa aktarım kopyasından parametreleri yükler."""
        for key, val in values.items():
            if key in self._spec_map:
                self.set_param(key, val)

    def get_bloom_settings(self) -> tuple[float, float]:
        """(bloom_intensity, bloom_threshold) çiftini döndürür."""
        return (
            float(self.params.get("bloom_intensity", 0.85)),
            float(self.params.get("bloom_threshold", 0.55)),
        )

    def get_intro_duration(self) -> float:
        """Açılış (uIntro 0->1) animasyon süresini saniye cinsinden döndürür."""
        return float(self.params.get("intro_duration", 2.8))

    def requires_image(self) -> bool:
        """Efektin çalışması için yüklü bir kaynak görsel gerekip gerekmediğini döndürür."""
        return True

    def wants_transparent_background(self) -> bool:
        """Şeffaf RGBA PNG çıktı modu aktifse True döndürür."""
        return False

    @staticmethod
    def load_shader_source(filename: str) -> str:
        """shaders/ dizininden GLSL kaynak dosyasını okur."""
        path = SHADERS_DIR / filename
        return path.read_text(encoding="utf-8")

    @staticmethod
    def set_uniform_if_present(program: moderngl.Program, name: str, value: Any) -> None:
        """Uniform shader'da derlenmişse güvenli şekilde değer atar."""
        if name in program:
            uniform = program[name]
            if isinstance(value, (bytes, bytearray, memoryview)):
                uniform.write(value)
            else:
                uniform.value = value

    @abstractmethod
    def initialize(self, ctx: moderngl.Context) -> None:
        """GLSL programlarını derler ve GPU kaynaklarını hazırlar."""

    @abstractmethod
    def on_image_updated(
        self,
        ctx: moderngl.Context,
        image: ProcessedImage,
        point_vbo: Optional[moderngl.Buffer],
        image_tex: Optional[moderngl.Texture],
        depth_tex: Optional[moderngl.Texture],
    ) -> None:
        """Yeni görsel veya nokta bulutu yüklendiğinde VAO/geometriyi günceller."""

    @abstractmethod
    def render(self, ctx: moderngl.Context, state: RenderState) -> None:
        """Aktif HDR FBO üzerine efekti çizer."""

    @abstractmethod
    def release(self) -> None:
        """Efektin oluşturduğu tüm ModernGL kaynaklarını serbest bırakır."""
