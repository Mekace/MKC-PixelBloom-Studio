"""MP3/WAV/OGG/FLAC/M4A ses yükleme ve FFT tabanlı Bas/Mid/Tiz enerji analizi."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PySide6.QtCore import QThread, Signal
from scipy.fft import rfft, rfftfreq

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}
)


@dataclass
class AudioTrackData:
    """Önceden analiz edilmiş, hem canlı önizleme hem deterministik MP4 için senkron ses FFT verisi."""

    source_path: str
    filename: str
    duration: float
    sample_rate: int
    hop_rate: float  # Saniyedeki analiz penceresi sayısı
    bass: np.ndarray  # float32 [0..1] (20 - 250 Hz)
    mid: np.ndarray  # float32 [0..1] (250 - 2500 Hz)
    treble: np.ndarray  # float32 [0..1] (2500 - 12000 Hz)

    def sample_at(
        self,
        time_sec: float,
        sensitivity: float = 1.0,
        loop: bool = True,
    ) -> tuple[float, float, float]:
        """Belirtilen saniyedeki (bass, mid, treble) enerjilerini doğrusal enterpolasyonla döndürür."""
        n = self.bass.size
        if n == 0 or self.duration <= 0.0:
            return (0.0, 0.0, 0.0)

        t = float(time_sec)
        if loop and self.duration > 1e-4:
            t = t % self.duration
        else:
            t = max(0.0, min(self.duration, t))

        pos = t * self.hop_rate
        i0 = int(np.clip(int(pos), 0, n - 1))
        i1 = min(n - 1, i0 + 1)
        frac = max(0.0, min(1.0, pos - i0))

        b = float(self.bass[i0] * (1.0 - frac) + self.bass[i1] * frac) * sensitivity
        m = float(self.mid[i0] * (1.0 - frac) + self.mid[i1] * frac) * sensitivity
        tr = float(self.treble[i0] * (1.0 - frac) + self.treble[i1] * frac) * sensitivity
        return (
            max(0.0, min(2.0, b)),
            max(0.0, min(2.0, m)),
            max(0.0, min(2.0, tr)),
        )


def _smooth_envelope(arr: np.ndarray, attack: float = 0.55, release: float = 0.16) -> np.ndarray:
    """Müzikal tepki için hızlı yükseliş (attack) ve pürüzsüz sönümleme (release) zarfı."""
    if arr.size == 0:
        return arr
    out = np.empty_like(arr, dtype=np.float32)
    val = float(arr[0])
    out[0] = val
    for i in range(1, arr.size):
        target = float(arr[i])
        coeff = attack if target > val else release
        val += (target - val) * coeff
        out[i] = val
    return out


def _normalize_band(raw: np.ndarray) -> np.ndarray:
    """Gürültü tabanını temizleyip 97. yüzdeliğe göre [0..1] aralığına normalize eder."""
    if raw.size == 0:
        return np.zeros(0, dtype=np.float32)
    compressed = np.power(np.maximum(raw, 0.0), 0.72)
    floor = float(np.percentile(compressed, 12))
    ceil = float(np.percentile(compressed, 97.5))
    span = max(ceil - floor, 1e-5)
    normed = np.clip((compressed - floor) / span, 0.0, 1.0).astype(np.float32)
    return _smooth_envelope(normed, attack=0.58, release=0.16)


class AudioAnalyzer:
    """FFmpeg ile ses çözme + scipy.fft.rfft ile Bas/Mid/Tiz bant analizi."""

    SAMPLE_RATE: int = 44_100
    FFT_SIZE: int = 2048
    HOP_SIZE: int = 512

    @staticmethod
    def is_supported_audio(path: str | Path) -> bool:
        p = Path(path)
        return p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS

    @classmethod
    def analyze(cls, path: str | Path) -> AudioTrackData:
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Ses dosyası bulunamadı: {p}")

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-v", "error",
            "-i", str(p),
            "-vn",
            "-f", "f32le",
            "-ac", "1",
            "-ar", str(cls.SAMPLE_RATE),
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode != 0:
            err = res.stderr.decode(errors="ignore").strip()
            raise RuntimeError(f"Ses dosyası çözülemedi ({p.name}): {err}")

        pcm = np.frombuffer(res.stdout, dtype=np.float32)
        if pcm.size < cls.FFT_SIZE:
            pcm = np.pad(pcm, (0, max(0, cls.FFT_SIZE - pcm.size)))

        duration = float(pcm.size) / float(cls.SAMPLE_RATE)

        # Vektörize pencereli STFT (scipy.fft.rfft)
        windows = np.lib.stride_tricks.sliding_window_view(pcm, cls.FFT_SIZE)[:: cls.HOP_SIZE]
        hann = np.hanning(cls.FFT_SIZE).astype(np.float32)
        framed = windows * hann[None, :]
        spec = np.abs(rfft(framed, axis=1)).astype(np.float32)
        freqs = rfftfreq(cls.FFT_SIZE, d=1.0 / float(cls.SAMPLE_RATE))

        bass_mask = (freqs >= 20.0) & (freqs < 250.0)
        mid_mask = (freqs >= 250.0) & (freqs < 2500.0)
        treble_mask = (freqs >= 2500.0) & (freqs <= 12000.0)

        bass_raw = np.sqrt(np.mean(spec[:, bass_mask] ** 2, axis=1)) if np.any(bass_mask) else np.zeros(spec.shape[0])
        mid_raw = np.sqrt(np.mean(spec[:, mid_mask] ** 2, axis=1)) if np.any(mid_mask) else np.zeros(spec.shape[0])
        treble_raw = np.sqrt(np.mean(spec[:, treble_mask] ** 2, axis=1)) if np.any(treble_mask) else np.zeros(spec.shape[0])

        hop_rate = float(cls.SAMPLE_RATE) / float(cls.HOP_SIZE)
        return AudioTrackData(
            source_path=str(p),
            filename=p.name,
            duration=duration,
            sample_rate=cls.SAMPLE_RATE,
            hop_rate=hop_rate,
            bass=_normalize_band(bass_raw),
            mid=_normalize_band(mid_raw),
            treble=_normalize_band(treble_raw),
        )


class AudioAnalyzeWorker(QThread):
    """Ses dosyası çözümleme ve FFT analizini arayüzü dondurmadan QThread içinde çalıştırır."""

    completed = Signal(object)  # AudioTrackData
    failed = Signal(str)

    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self._path = path

    def run(self) -> None:
        try:
            data = AudioAnalyzer.analyze(self._path)
            self.completed.emit(data)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
