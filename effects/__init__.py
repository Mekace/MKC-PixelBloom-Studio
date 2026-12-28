"""MKC's PixelBloom Studio üretken sanat efekt kayıt defteri."""

from __future__ import annotations

from effects.ascii_bloom import AsciiBloomEffect
from effects.ascii_burn import AsciiBurnRevealEffect
from effects.ascii_swirl import AsciiSwirlEffect
from effects.base_effect import BaseEffect, ParamSpec, RenderState
from effects.bouquet_kokina import BouquetEffect
from effects.brush_strokes import BrushStrokesEffect
from effects.diamond_glow import DiamondGlowEffect
from effects.glass_smoke import GlassSmokeEffect
from effects.luminous_threads import LuminousThreadsEffect
from effects.multi_morph import MultiImageMorphEffect
from effects.particle_bouquet import ParticleBouquetEffect
from effects.particle_wind import ParticleWindEffect
from effects.pixel_streaks import PixelStreaksEffect
from effects.seamless_zoom import SeamlessZoomTunnelEffect
from effects.text_cloud import TextCloudEffect
from effects.tulip_bloom import TulipBloomEffect
from effects.typography_fx import TypographyFXEffect

EFFECT_CLASSES: tuple[type[BaseEffect], ...] = (
    ParticleWindEffect,
    DiamondGlowEffect,
    BrushStrokesEffect,
    BouquetEffect,
    ParticleBouquetEffect,
    TulipBloomEffect,
    LuminousThreadsEffect,
    GlassSmokeEffect,
    AsciiBloomEffect,
    AsciiSwirlEffect,
    AsciiBurnRevealEffect,
    TextCloudEffect,
    PixelStreaksEffect,
    MultiImageMorphEffect,
    SeamlessZoomTunnelEffect,
    TypographyFXEffect,
)


def create_effect_registry() -> dict[str, BaseEffect]:
    """Kayıtlı tüm efektlerin yeni örneklerini döndürür."""
    return {cls.effect_id: cls() for cls in EFFECT_CLASSES}


def create_effect_by_id(effect_id: str) -> BaseEffect:
    """ID'ye göre yeni bir efekt örneği oluşturur (offscreen export için idealdir)."""
    for cls in EFFECT_CLASSES:
        if cls.effect_id == effect_id:
            return cls()
    raise ValueError(f"Bilinmeyen efekt kimliği: {effect_id}")


__all__ = [
    "BaseEffect",
    "ParamSpec",
    "RenderState",
    "ParticleWindEffect",
    "DiamondGlowEffect",
    "BrushStrokesEffect",
    "BouquetEffect",
    "ParticleBouquetEffect",
    "TulipBloomEffect",
    "LuminousThreadsEffect",
    "GlassSmokeEffect",
    "AsciiBloomEffect",
    "AsciiSwirlEffect",
    "AsciiBurnRevealEffect",
    "TextCloudEffect",
    "PixelStreaksEffect",
    "MultiImageMorphEffect",
    "SeamlessZoomTunnelEffect",
    "TypographyFXEffect",
    "EFFECT_CLASSES",
    "create_effect_registry",
    "create_effect_by_id",
]
