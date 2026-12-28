"""Gerçek zamanlı canlı mikrofon ve sistem sesi (PipeWire/PulseAudio Monitor) FFT motoru."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import QIODevice, QObject


@dataclass(frozen=True)
class LiveAudioSourceEntry:
    """Seçilebilir canlı ses giriş kaynağı (Sistem Sesi Monitor veya Mikrofon)."""

    source_id: str
    label: str
    backend: str  # "parec" | "qt"
    device_name: str


def discover_live_audio_sources() -> list[LiveAudioSourceEntry]:
    """Sistemdeki canlı ses kaynaklarını (önce Sistem Sesi Monitor, sonra Mikrofonlar) listeler."""
    sources: list[LiveAudioSourceEntry] = []

    # 1. Linux PipeWire / PulseAudio sistem sesi monitor kaynakları (Spotify/YouTube vb.)
    if shutil.which("pactl") and shutil.which("parec"):
        try:
            proc = subprocess.run(
                ["pactl", "list", "short", "sources"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            monitors: list[tuple[int, str, str]] = []
            for raw_line in proc.stdout.splitlines():
                parts = raw_line.split("\t")
                if len(parts) < 2:
                    continue
                src_name = parts[1].strip()
                state = parts[-1].strip().upper() if len(parts) >= 5 else ""
                if ".monitor" in src_name:
                    priority = 0 if state == "RUNNING" else 1
                    nice = src_name.replace(".monitor", "")
                    if "bluez" in nice:
                        friendly = "Bluetooth / Kulaklık Çıkışı"
                    elif "pci" in nice or "analog" in nice:
                        friendly = "Dahili Hoparlör / Analog Çıkış"
                    elif "hdmi" in nice:
                        friendly = "HDMI Çıkışı"
                    else:
                        friendly = nice[:36]
                    tag = "Aktif" if state == "RUNNING" else "Hazır"
                    monitors.append((priority, src_name, f"Sistem Sesi: {friendly} ({tag})"))

            monitors.sort(key=lambda item: item[0])
            for _prio, src_name, label in monitors:
                sources.append(
                    LiveAudioSourceEntry(
                        source_id=f"parec:{src_name}",
                        label=label,
                        backend="parec",
                        device_name=src_name,
                    )
                )
        except Exception:  # noqa: BLE001
            pass

    # 2. Çapraz platform Qt QMediaDevices mikrofon girişleri
    try:
        from PySide6.QtMultimedia import QMediaDevices

        for dev in QMediaDevices.audioInputs():
            desc = str(dev.description()).strip() or "Varsayılan Mikrofon"
            dev_id = bytes(dev.id()).decode("utf-8", errors="ignore") or desc
            sources.append(
                LiveAudioSourceEntry(
                    source_id=f"qt:{dev_id}",
                    label=f"Mikrofon: {desc}",
                    backend="qt",
                    device_name=dev_id,
                )
            )
    except Exception:  # noqa: BLE001
        pass

    return sources


class _QtPcmSink(QIODevice):
    """QAudioSource'tan gelen 16-bit mono PCM verisini doğrudan FFT halkasına aktaran QIODevice."""

    def __init__(self, on_pcm_bytes, parent=None) -> None:
        super().__init__(parent)
        self._on_pcm_bytes = on_pcm_bytes

    def readData(self, maxlen: int) -> bytes:  # noqa: N802
        return b""

    def writeData(self, data) -> int:  # noqa: N802
        raw = bytes(data)
        if raw:
            self._on_pcm_bytes(raw)
        return len(raw)


class LiveAudioEngine(QObject):
    """Canlı mikrofon veya sistem sesinden 60 FPS Bas / Mid / Tiz FFT enerjisi üretir."""

    SAMPLE_RATE: int = 44_100
    FFT_SIZE: int = 2048

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._ring = np.zeros(self.FFT_SIZE, dtype=np.float32)
        self._window = np.hanning(self.FFT_SIZE).astype(np.float32)

        freqs = np.fft.rfftfreq(self.FFT_SIZE, d=1.0 / float(self.SAMPLE_RATE))
        self._bass_mask = (freqs >= 24.0) & (freqs < 250.0)
        self._mid_mask = (freqs >= 250.0) & (freqs < 2500.0)
        self._treble_mask = (freqs >= 2500.0) & (freqs <= 12000.0)

        # Uyarlanabilir kazanç (AGC) + yumuşak zarf takibi
        self._smooth = np.zeros(3, dtype=np.float32)
        self._peak_env = np.array([0.08, 0.06, 0.04], dtype=np.float32)

        self._running: bool = False
        self._active_source: Optional[LiveAudioSourceEntry] = None

        # Backend durumları
        self._parec_proc: Optional[subprocess.Popen] = None
        self._parec_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._qt_source = None
        self._qt_sink: Optional[_QtPcmSink] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_source(self) -> Optional[LiveAudioSourceEntry]:
        return self._active_source

    def start(self, source: LiveAudioSourceEntry) -> tuple[bool, str]:
        """Seçili canlı ses kaynağını başlatır."""
        self.stop()
        with self._lock:
            self._ring.fill(0.0)
            self._smooth.fill(0.0)
            self._peak_env[:] = (0.08, 0.06, 0.04)

        if source.backend == "parec":
            ok, msg = self._start_parec(source)
        else:
            ok, msg = self._start_qt_mic(source)

        if ok:
            self._running = True
            self._active_source = source
        else:
            self._running = False
            self._active_source = None
        return (ok, msg)

    def _start_parec(self, source: LiveAudioSourceEntry) -> tuple[bool, str]:
        parec_bin = shutil.which("parec")
        if not parec_bin:
            return (False, "Sistem sesi yakalama için 'parec' bulunamadı.")
        self._stop_event.clear()
        cmd = [
            parec_bin,
            "--format=s16le",
            "--channels=1",
            f"--rate={self.SAMPLE_RATE}",
            "--latency-msec=25",
            "-d",
            source.device_name,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except Exception as exc:  # noqa: BLE001
            return (False, f"Sistem sesi başlatılamadı: {exc}")

        self._parec_proc = proc

        def _reader() -> None:
            chunk_bytes = 2048  # 1024 int16 örnek (~23 ms)
            assert proc.stdout is not None
            try:
                while not self._stop_event.is_set() and proc.poll() is None:
                    raw = proc.stdout.read(chunk_bytes)
                    if not raw:
                        break
                    self._ingest_pcm_s16(raw)
            except Exception:  # noqa: BLE001
                pass

        t = threading.Thread(target=_reader, name="pixelbloom_live_audio", daemon=True)
        self._parec_thread = t
        t.start()
        return (True, f"Canlı ses aktif: {source.label}")

    def _start_qt_mic(self, source: LiveAudioSourceEntry) -> tuple[bool, str]:
        try:
            from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices

            target_dev = QMediaDevices.defaultAudioInput()
            for dev in QMediaDevices.audioInputs():
                dev_id = bytes(dev.id()).decode("utf-8", errors="ignore") or str(dev.description())
                if dev_id == source.device_name:
                    target_dev = dev
                    break

            if target_dev.isNull():
                return (False, "Aktif mikrofon girişi bulunamadı.")

            fmt = QAudioFormat()
            fmt.setSampleRate(self.SAMPLE_RATE)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if not target_dev.isFormatSupported(fmt):
                fmt = target_dev.preferredFormat()
                fmt.setChannelCount(1)
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

            sink = _QtPcmSink(self._ingest_pcm_s16, parent=self)
            sink.open(QIODevice.OpenModeFlag.WriteOnly)
            audio_src = QAudioSource(target_dev, fmt, parent=self)
            audio_src.setBufferSize(4096)
            audio_src.start(sink)

            self._qt_sink = sink
            self._qt_source = audio_src
            return (True, f"Canlı mikrofon aktif: {source.label}")
        except Exception as exc:  # noqa: BLE001
            return (False, f"Mikrofon başlatılamadı: {exc}")

    def _ingest_pcm_s16(self, raw: bytes) -> None:
        n_bytes = len(raw) & ~1
        if n_bytes <= 0:
            return
        samples = np.frombuffer(raw[:n_bytes], dtype="<i2").astype(np.float32) / 32768.0
        n = samples.size
        with self._lock:
            if n >= self.FFT_SIZE:
                self._ring[:] = samples[-self.FFT_SIZE :]
            else:
                self._ring[:-n] = self._ring[n:]
                self._ring[-n:] = samples

    def sample_levels(self, sensitivity: float = 1.2) -> tuple[float, float, float]:
        """Anlık (bass, mid, treble) ∈ [0.0 .. 1.0] enerjilerini hesaplar."""
        if not self._running:
            return (0.0, 0.0, 0.0)
        with self._lock:
            buf = self._ring.copy()

        # Sessiz gürültü tabanı (noise gate)
        rms_total = float(np.sqrt(np.mean(buf * buf)))
        if rms_total < 0.0018:
            raw_bands = np.zeros(3, dtype=np.float32)
        else:
            spec = np.abs(np.fft.rfft(buf * self._window)) / float(self.FFT_SIZE * 0.5)
            b_val = float(np.sqrt(np.mean(spec[self._bass_mask] ** 2))) if self._bass_mask.any() else 0.0
            m_val = float(np.sqrt(np.mean(spec[self._mid_mask] ** 2))) if self._mid_mask.any() else 0.0
            t_val = float(np.sqrt(np.mean(spec[self._treble_mask] ** 2))) if self._treble_mask.any() else 0.0

            # Logaritmik algısal sıkıştırma + yumuşak AGC
            raw = np.array([b_val, m_val * 1.45, t_val * 2.1], dtype=np.float32)
            self._peak_env = np.maximum(raw, self._peak_env * 0.992)
            self._peak_env = np.maximum(self._peak_env, np.array([0.045, 0.030, 0.020], dtype=np.float32))
            raw_bands = np.clip((raw / self._peak_env) ** 0.85, 0.0, 1.0)

        # Hızlı atak, akıcı sönümleme
        alpha = np.where(raw_bands > self._smooth, 0.48, 0.16).astype(np.float32)
        self._smooth = self._smooth + (raw_bands - self._smooth) * alpha

        sens = max(0.0, float(sensitivity))
        out = np.clip(self._smooth * sens, 0.0, 1.0)
        return (float(out[0]), float(out[1]), float(out[2]))

    def stop(self) -> None:
        """Aktif canlı ses yakalamayı güvenli şekilde durdurur."""
        self._running = False
        self._active_source = None
        self._stop_event.set()

        if self._parec_proc is not None:
            try:
                self._parec_proc.terminate()
                self._parec_proc.wait(timeout=0.8)
            except Exception:  # noqa: BLE001
                try:
                    self._parec_proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            self._parec_proc = None

        if self._parec_thread is not None and self._parec_thread.is_alive():
            self._parec_thread.join(timeout=0.8)
        self._parec_thread = None

        if self._qt_source is not None:
            try:
                self._qt_source.stop()
            except Exception:  # noqa: BLE001
                pass
            self._qt_source = None
        if self._qt_sink is not None:
            try:
                self._qt_sink.close()
            except Exception:  # noqa: BLE001
                pass
            self._qt_sink = None
