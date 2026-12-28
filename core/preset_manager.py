"""JSON tabanlı stüdyo preset kaydetme, listeleme ve yükleme yöneticisi."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PRESETS_DIR: Path = Path(__file__).resolve().parent.parent / "presets"


@dataclass
class PresetData:
    """Tek bir kaydedilmiş PixelBloom Studio preset'inin tam durumu."""

    name: str
    effect_id: str
    effect_params: dict[str, Any]
    bg_mode: str = "brightness"
    brightness_threshold: float = 0.14
    point_count: int = 65_000
    aspect_preset: str = "9:16 Reels"
    intro_mode: int = 1
    auto_sway: bool = False
    code_overlay: bool = False
    typo_overlay: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": 2,
            "name": self.name,
            "effect_id": self.effect_id,
            "effect_params": dict(self.effect_params),
            "bg_mode": self.bg_mode,
            "brightness_threshold": float(self.brightness_threshold),
            "point_count": int(self.point_count),
            "aspect_preset": self.aspect_preset,
            "intro_mode": int(self.intro_mode),
            "auto_sway": bool(self.auto_sway),
            "code_overlay": bool(self.code_overlay),
        }
        if self.typo_overlay:
            payload["typo_overlay"] = dict(self.typo_overlay)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any], fallback_name: str = "Preset") -> PresetData:
        raw_ov = payload.get("typo_overlay")
        return cls(
            name=str(payload.get("name") or fallback_name),
            effect_id=str(payload["effect_id"]),
            effect_params=dict(payload.get("effect_params", {})),
            bg_mode=str(payload.get("bg_mode", "brightness")),
            brightness_threshold=float(payload.get("brightness_threshold", 0.14)),
            point_count=int(payload.get("point_count", 65_000)),
            aspect_preset=str(payload.get("aspect_preset", "9:16 Reels")),
            intro_mode=int(payload.get("intro_mode", 1)),
            auto_sway=bool(payload.get("auto_sway", False)),
            code_overlay=bool(payload.get("code_overlay", False)),
            typo_overlay=dict(raw_ov) if isinstance(raw_ov, dict) else None,
        )


class PresetManager:
    """presets/ dizini altındaki .json preset dosyalarını yönetir."""

    def __init__(self, presets_dir: Path | None = None) -> None:
        self.presets_dir = presets_dir or PRESETS_DIR
        self.presets_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _slugify(name: str) -> str:
        cleaned = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
        return cleaned or "preset"

    def _path_for_name(self, name: str) -> Path:
        return self.presets_dir / f"{self._slugify(name)}.json"

    def list_presets(self) -> list[tuple[str, Path]]:
        """Kayıtlı tüm preset'leri (görünen_ad, dosya_yolu) çifti olarak döndürür."""
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        items: list[tuple[str, Path]] = []
        for path in sorted(self.presets_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                display = str(data.get("name") or path.stem)
            except Exception:  # noqa: BLE001
                display = path.stem
            items.append((display, path))
        return items

    def save_preset(self, preset: PresetData) -> Path:
        """Preset'i JSON dosyası olarak kaydeder ve dosya yolunu döndürür."""
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        target = self._path_for_name(preset.name)
        target.write_text(
            json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    def load_preset(self, path: str | Path) -> PresetData:
        """JSON dosyasından PresetData okur."""
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        return PresetData.from_dict(payload, fallback_name=p.stem)

    def delete_preset(self, path: str | Path) -> bool:
        """Belirtilen preset dosyasını siler."""
        p = Path(path)
        if p.exists() and p.is_file():
            p.unlink()
            return True
        return False
