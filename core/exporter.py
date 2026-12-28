"""QThread tabanlı bağımsız ModernGL Offscreen PNG / MP4 / GIF dışa aktarım motoru."""

from __future__ import annotations

import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg
import moderngl
import numpy as np
from PIL import Image
from PySide6.QtCore import QThread, Signal

from core.audio_analyzer import AudioTrackData
from core.image_processor import BackgroundMode, ImageProcessor, ProcessedImage
from core.renderer import BloomRenderer, CameraState, TypographyOverlayConfig
from effects import MultiImageMorphEffect, SeamlessZoomTunnelEffect, create_effect_by_id
from effects.base_effect import DEFAULT_INTRO_MODE


class ExportFormat(str, Enum):
    PNG = "png"
    MP4 = "mp4"
    GIF = "gif"
    WEBP = "webp"


# (deadband, black_cut, max_colors, dither_expr)
GIF_QUALITY_PROFILES: dict[str, tuple[int, int, int, str]] = {
    "balanced": (20, 10, 64, "bayer:bayer_scale=5"),
    "ultra_compact": (28, 14, 48, "none"),
    "high_quality": (12, 8, 96, "bayer:bayer_scale=5"),
}


@dataclass
class ExportConfig:
    """Dışa aktarım görevi için tam anlık görüntü yapılandırması."""

    output_path: str
    fmt: ExportFormat
    width: int
    height: int
    fps: int
    duration: float
    start_with_intro: bool
    current_time: float
    current_intro: float
    effect_id: str
    effect_params: dict[str, Any]
    camera: CameraState
    intro_mode: int = DEFAULT_INTRO_MODE
    code_overlay: bool = False
    gif_profile: str = "balanced"
    morph_images: list[ProcessedImage] | None = None
    tunnel_images: list[ProcessedImage] | None = None
    tunnel_manual_portals: dict[int, tuple[float, float]] | None = None
    audio_track: AudioTrackData | None = None
    audio_sensitivity: float = 1.2
    include_audio_in_mp4: bool = True
    typo_overlay: TypographyOverlayConfig | None = None


def create_offscreen_context() -> moderngl.Context:
    """Arka plan iş parçacığında GUI bağlamından bağımsız OpenGL 3.3 Core context açar."""
    last_err: Exception | None = None
    for kwargs in (
        {"require": 330, "backend": "egl"},
        {"require": 330},
    ):
        try:
            return moderngl.create_standalone_context(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Offscreen OpenGL 3.3 bağlamı oluşturulamadı: {last_err}")


class ExportWorker(QThread):
    """Arayüzü dondurmadan deterministik zaman adımlı PNG / MP4 / GIF üreten işçi."""

    progress = Signal(int, int, str)  # (done_frames, total_frames, status_text)
    finished_export = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, image: ProcessedImage | None, config: ExportConfig, parent=None) -> None:
        super().__init__(parent)
        self._image = image
        self._config = config
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        ctx: moderngl.Context | None = None
        renderer: BloomRenderer | None = None
        out_tex: moderngl.Texture | None = None
        out_fbo: moderngl.Framebuffer | None = None
        out_path = Path(self._config.output_path)

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self.progress.emit(0, 1, "Offscreen GPU bağlamı başlatılıyor...")

            ctx = create_offscreen_context()
            effect = create_effect_by_id(self._config.effect_id)
            effect.import_params(self._config.effect_params)

            renderer = BloomRenderer(ctx, effects={effect.effect_id: effect})
            renderer.camera = self._config.camera.copy()
            if self._config.typo_overlay is not None:
                renderer.typo_overlay = self._config.typo_overlay.copy()
            if self._image is not None:
                renderer.upload_image(self._image)

            if isinstance(effect, MultiImageMorphEffect) and self._config.morph_images:
                effect.upload_morph_images(ctx, self._config.morph_images)
            elif isinstance(effect, SeamlessZoomTunnelEffect):
                effect.set_interactive_preview(False)
                if self._config.tunnel_images:
                    effect.upload_tunnel_images(
                        ctx,
                        self._config.tunnel_images,
                        manual_portals=self._config.tunnel_manual_portals,
                    )

            w = max(16, int(self._config.width))
            h = max(16, int(self._config.height))
            if self._config.fmt == ExportFormat.MP4:
                # H.264 yuv420p için çift piksel boyutu garantisi
                w = max(16, w & ~1)
                h = max(16, h & ~1)

            out_tex = ctx.texture((w, h), 3)
            out_fbo = ctx.framebuffer(color_attachments=[out_tex])

            if self._config.fmt == ExportFormat.PNG:
                self._export_png(renderer, out_fbo, w, h, out_path)
            elif self._config.fmt == ExportFormat.MP4:
                self._export_mp4(renderer, out_fbo, w, h, out_path)
            elif self._config.fmt == ExportFormat.GIF:
                self._export_gif(renderer, out_fbo, w, h, out_path)
            elif self._config.fmt == ExportFormat.WEBP:
                self._export_webp(renderer, out_fbo, w, h, out_path)
            else:
                raise ValueError(f"Desteklenmeyen format: {self._config.fmt}")

            if self._cancel_event.is_set():
                if out_path.exists():
                    out_path.unlink(missing_ok=True)
                self.cancelled.emit()
            else:
                self.finished_export.emit(str(out_path))

        except Exception as exc:  # noqa: BLE001
            if out_path.exists() and self._cancel_event.is_set():
                out_path.unlink(missing_ok=True)
            self.failed.emit(str(exc))
        finally:
            if renderer is not None:
                renderer.release()
            if out_fbo is not None:
                out_fbo.release()
            if out_tex is not None:
                out_tex.release()
            if ctx is not None:
                ctx.release()

    def _sample_audio(self, t: float) -> tuple[float, float, float]:
        track = self._config.audio_track
        if track is None:
            return (0.0, 0.0, 0.0)
        return track.sample_at(t, sensitivity=self._config.audio_sensitivity, loop=True)

    def _export_png(
        self,
        renderer: BloomRenderer,
        out_fbo: moderngl.Framebuffer,
        width: int,
        height: int,
        out_path: Path,
    ) -> None:
        self.progress.emit(0, 1, f"PNG render ediliyor ({width}×{height})...")
        t = self._config.current_time
        intro = self._config.current_intro
        bass, mid, treble = self._sample_audio(t)
        if renderer.active_effect.wants_transparent_background():
            frame_rgba = renderer.render_offscreen_rgba(
                width,
                height,
                time_sec=t,
                intro=intro,
                intro_mode=self._config.intro_mode,
                audio_bass=bass,
                audio_mid=mid,
                audio_treble=treble,
                code_overlay=self._config.code_overlay,
            )
            if self._cancel_event.is_set():
                return
            Image.fromarray(frame_rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)
            self.progress.emit(1, 1, "Şeffaf RGBA PNG kaydedildi.")
            return

        frame = renderer.render_offscreen_rgb(
            width,
            height,
            time_sec=t,
            intro=intro,
            intro_mode=self._config.intro_mode,
            output_fbo=out_fbo,
            audio_bass=bass,
            audio_mid=mid,
            audio_treble=treble,
            code_overlay=self._config.code_overlay,
        )
        if self._cancel_event.is_set():
            return
        Image.fromarray(frame, mode="RGB").save(out_path, format="PNG", optimize=True)
        self.progress.emit(1, 1, "PNG kaydedildi.")

    def _export_mp4(
        self,
        renderer: BloomRenderer,
        out_fbo: moderngl.Framebuffer,
        width: int,
        height: int,
        out_path: Path,
    ) -> None:
        fps = max(1, int(self._config.fps))
        total_frames = max(1, int(round(self._config.duration * fps)))
        dt = 1.0 / float(fps)
        intro_dur = max(0.1, renderer.active_effect.get_intro_duration())
        t0 = time.perf_counter()

        mux_audio = (
            self._config.audio_track is not None
            and self._config.include_audio_in_mp4
            and Path(self._config.audio_track.source_path).is_file()
        )

        with tempfile.TemporaryDirectory(prefix="pixelbloom_mp4_") as tmp_dir:
            video_target = Path(tmp_dir) / "silent.mp4" if mux_audio else out_path

            writer = imageio.get_writer(
                str(video_target),
                format="FFMPEG",
                mode="I",
                fps=fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
                ffmpeg_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"],
            )
            try:
                for idx in range(total_frames):
                    if self._cancel_event.is_set():
                        break

                    if self._config.start_with_intro:
                        t = idx * dt
                        intro = min(1.0, t / intro_dur)
                    else:
                        t = self._config.current_time + idx * dt
                        intro = self._config.current_intro

                    audio_t = idx * dt if mux_audio else t
                    bass, mid, treble = self._sample_audio(audio_t)
                    frame = renderer.render_offscreen_rgb(
                        width,
                        height,
                        time_sec=t,
                        intro=intro,
                        intro_mode=self._config.intro_mode,
                        output_fbo=out_fbo,
                        audio_bass=bass,
                        audio_mid=mid,
                        audio_treble=treble,
                        code_overlay=self._config.code_overlay,
                    )
                    writer.append_data(frame)

                    if idx == 0 or (idx + 1) % 3 == 0 or idx + 1 == total_frames:
                        elapsed = time.perf_counter() - t0
                        rate = (idx + 1) / max(elapsed, 1e-4)
                        eta = (total_frames - (idx + 1)) / max(rate, 1e-4)
                        done_pct = int((idx + 1) * (0.92 if mux_audio else 1.0))
                        self.progress.emit(
                            done_pct,
                            total_frames,
                            f"MP4 işleniyor: {idx + 1}/{total_frames} kare ({rate:.1f} fps, ~{eta:.1f} sn kaldı)",
                        )
            finally:
                writer.close()

            if self._cancel_event.is_set() or not mux_audio:
                return

            assert self._config.audio_track is not None
            self.progress.emit(
                int(total_frames * 0.96),
                total_frames,
                f"Ses parçası MP4'e senkron ekleniyor ({self._config.audio_track.filename})...",
            )
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i", str(video_target),
                "-stream_loop", "-1",
                "-i", str(self._config.audio_track.source_path),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                str(out_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg ses birleştirme hatası: {res.stderr[-400:]}")
            self.progress.emit(total_frames, total_frames, "Sesli MP4 kaydedildi.")

    def _export_gif(
        self,
        renderer: BloomRenderer,
        out_fbo: moderngl.Framebuffer,
        width: int,
        height: int,
        out_path: Path,
    ) -> None:
        """Zamansal algısal sabitleme (deadband) + FFmpeg 2 geçişli transdiff ile kompakt yüksek kaliteli GIF."""
        fps = max(8, min(30, int(self._config.fps)))
        total_frames = max(1, int(round(self._config.duration * fps)))
        dt = 1.0 / float(fps)
        intro_dur = max(0.1, renderer.active_effect.get_intro_duration())
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        deadband, black_cut, max_colors, dither_expr = GIF_QUALITY_PROFILES.get(
            self._config.gif_profile, GIF_QUALITY_PROFILES["balanced"]
        )

        with tempfile.TemporaryDirectory(prefix="pixelbloom_gif_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_path = tmp_path / "frames.rgb"
            palette_path = tmp_path / "palette.png"

            # 1. Kareleri deterministik üret + siyah zemin temizliği + algısal zamansal sabitleme
            prev_frame: np.ndarray | None = None
            with raw_path.open("wb") as raw_file:
                for idx in range(total_frames):
                    if self._cancel_event.is_set():
                        return

                    if self._config.start_with_intro:
                        t = idx * dt
                        intro = min(1.0, t / intro_dur)
                    else:
                        t = self._config.current_time + idx * dt
                        intro = self._config.current_intro

                    bass, mid, treble = self._sample_audio(t)
                    frame = renderer.render_offscreen_rgb(
                        width,
                        height,
                        time_sec=t,
                        intro=intro,
                        intro_mode=self._config.intro_mode,
                        output_fbo=out_fbo,
                        audio_bass=bass,
                        audio_mid=mid,
                        audio_treble=treble,
                        code_overlay=self._config.code_overlay,
                    ).copy()

                    # Gözle görülmeyen çok koyu Bloom kalıntılarını saf siyaha çek
                    if black_cut > 0:
                        frame[frame.max(axis=2) < black_cut] = 0

                    # Algısal deadband: bir önceki kareyle farkı eşik altındaki pikselleri sabit tutarak
                    # FFmpeg transdiff + LZW sıkıştırmasını 2x-4x güçlendir
                    if deadband > 0 and prev_frame is not None:
                        diff = np.abs(frame.astype(np.int16) - prev_frame.astype(np.int16)).max(axis=2)
                        frame = np.where((diff < deadband)[:, :, None], prev_frame, frame)
                    prev_frame = frame

                    raw_file.write(frame.tobytes())

                    if idx == 0 or (idx + 1) % 3 == 0 or idx + 1 == total_frames:
                        self.progress.emit(
                            int((idx + 1) * 0.8),
                            total_frames,
                            f"GIF kareleri işleniyor: {idx + 1}/{total_frames}",
                        )

            if self._cancel_event.is_set():
                return

            input_args = [
                ffmpeg_exe,
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", str(raw_path),
            ]

            # 2. Geçiş 1: Optimal global palet
            self.progress.emit(
                int(total_frames * 0.86),
                total_frames,
                f"Optimal {max_colors}-renk paleti hesaplanıyor (Pass 1/2)...",
            )
            cmd_palette = input_args + [
                "-vf", f"palettegen=max_colors={max_colors}:stats_mode=diff:reserve_transparent=1",
                str(palette_path),
            ]
            res1 = subprocess.run(cmd_palette, capture_output=True, text=True, check=False)
            if res1.returncode != 0:
                raise RuntimeError(f"FFmpeg palettegen hatası: {res1.stderr[-400:]}")

            if self._cancel_event.is_set():
                return

            # 3. Geçiş 2: transdiff + offsetting + rectangle delta sıkıştırma
            self.progress.emit(
                int(total_frames * 0.94),
                total_frames,
                "GIF transdiff sıkıştırması uygulanıyor (Pass 2/2)...",
            )
            cmd_gif = input_args + [
                "-i", str(palette_path),
                "-lavfi", f"paletteuse=dither={dither_expr}:diff_mode=rectangle",
                "-gifflags", "+transdiff+offsetting",
                "-loop", "0",
                str(out_path),
            ]
            res2 = subprocess.run(cmd_gif, capture_output=True, text=True, check=False)
            if res2.returncode != 0:
                raise RuntimeError(f"FFmpeg GIF oluşturma hatası: {res2.stderr[-400:]}")

            self.progress.emit(total_frames, total_frames, "Optimize GIF kaydedildi.")

    def _export_webp(
        self,
        renderer: BloomRenderer,
        out_fbo: moderngl.Framebuffer,
        width: int,
        height: int,
        out_path: Path,
    ) -> None:
        """Tam renkli (16.7M renk), döngülenen ve çok düşük boyutlu Animasyonlu WebP çıktısı."""
        fps = max(10, min(30, int(self._config.fps)))
        total_frames = max(1, int(round(self._config.duration * fps)))
        dt = 1.0 / float(fps)
        intro_dur = max(0.1, renderer.active_effect.get_intro_duration())
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-vcodec", "libwebp",
            "-lossless", "0",
            "-compression_level", "5",
            "-q:v", "74",
            "-loop", "0",
            "-an",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for idx in range(total_frames):
                if self._cancel_event.is_set():
                    break
                if self._config.start_with_intro:
                    t = idx * dt
                    intro = min(1.0, t / intro_dur)
                else:
                    t = self._config.current_time + idx * dt
                    intro = self._config.current_intro

                bass, mid, treble = self._sample_audio(t)
                frame = renderer.render_offscreen_rgb(
                    width,
                    height,
                    time_sec=t,
                    intro=intro,
                    intro_mode=self._config.intro_mode,
                    output_fbo=out_fbo,
                    audio_bass=bass,
                    audio_mid=mid,
                    audio_treble=treble,
                    code_overlay=self._config.code_overlay,
                )
                proc.stdin.write(frame.tobytes())

                if idx == 0 or (idx + 1) % 3 == 0 or idx + 1 == total_frames:
                    self.progress.emit(
                        idx + 1,
                        total_frames,
                        f"WebP animasyon işleniyor: {idx + 1}/{total_frames}",
                    )
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            stderr = proc.stderr.read() if proc.stderr is not None else b""
            proc.wait()

        if not self._cancel_event.is_set() and proc.returncode != 0:
            raise RuntimeError(f"FFmpeg WebP hatası: {stderr.decode(errors='ignore')[-400:]}")


@dataclass
class BatchExportItem:
    """Toplu (Batch) dışa aktarım kuyruğundaki tek bir iş öğesi."""

    label: str
    config: ExportConfig
    image: ProcessedImage | None = None
    image_path: str | None = None
    bg_mode: BackgroundMode = BackgroundMode.SMART_SUBJECT
    brightness_threshold: float = 0.14
    point_count: int = 65_000


class BatchExportWorker(QThread):
    """Birden fazla Preset, Görsel veya Metin satırını tek GPU bağlamıyla arka arkaya dışa aktarır."""

    # (item_idx_1based, total_items, item_done_frames, item_total_frames, status_text)
    progress = Signal(int, int, int, int, str)
    finished_batch = Signal(list)  # başarıyla oluşturulan dosya yolları listesi
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, items: list[BatchExportItem], parent=None) -> None:
        super().__init__(parent)
        self._items = list(items)
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        if not self._items:
            self.finished_batch.emit([])
            return

        ctx: moderngl.Context | None = None
        processor = ImageProcessor()
        saved_paths: list[str] = []
        total_items = len(self._items)

        try:
            self.progress.emit(0, total_items, 0, 1, "Toplu offscreen GPU bağlamı başlatılıyor...")
            ctx = create_offscreen_context()

            for idx, item in enumerate(self._items, start=1):
                if self._cancel_event.is_set():
                    break

                cfg = item.config
                out_path = Path(cfg.output_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                self.progress.emit(idx, total_items, 0, 1, f"[{idx}/{total_items}] Hazırlanıyor: {item.label}")

                img_obj = item.image
                if img_obj is None and item.image_path:
                    img_obj = processor.process(
                        item.image_path,
                        bg_mode=item.bg_mode,
                        brightness_threshold=item.brightness_threshold,
                        point_count=item.point_count,
                    )

                effect = create_effect_by_id(cfg.effect_id)
                effect.import_params(cfg.effect_params)
                renderer = BloomRenderer(ctx, effects={effect.effect_id: effect})
                out_tex: moderngl.Texture | None = None
                out_fbo: moderngl.Framebuffer | None = None

                try:
                    renderer.camera = cfg.camera.copy()
                    if cfg.typo_overlay is not None:
                        renderer.typo_overlay = cfg.typo_overlay.copy()
                    if img_obj is not None:
                        renderer.upload_image(img_obj)

                    if isinstance(effect, MultiImageMorphEffect) and cfg.morph_images:
                        effect.upload_morph_images(ctx, cfg.morph_images)
                    elif isinstance(effect, SeamlessZoomTunnelEffect):
                        effect.set_interactive_preview(False)
                        if cfg.tunnel_images:
                            effect.upload_tunnel_images(
                                ctx,
                                cfg.tunnel_images,
                                manual_portals=cfg.tunnel_manual_portals,
                            )

                    w = max(16, int(cfg.width))
                    h = max(16, int(cfg.height))
                    if cfg.fmt == ExportFormat.MP4:
                        w = max(16, w & ~1)
                        h = max(16, h & ~1)

                    out_tex = ctx.texture((w, h), 3)
                    out_fbo = ctx.framebuffer(color_attachments=[out_tex])

                    # Tekil ExportWorker yardımcı metodlarını aynı bağlamda güvenle yeniden kullan
                    helper = ExportWorker(image=img_obj, config=cfg)
                    helper._cancel_event = self._cancel_event
                    helper.progress.connect(
                        lambda done, tot, msg, i=idx, lbl=item.label: self.progress.emit(
                            i, total_items, done, tot, f"[{i}/{total_items}] {lbl} — {msg}"
                        )
                    )

                    if cfg.fmt == ExportFormat.PNG:
                        helper._export_png(renderer, out_fbo, w, h, out_path)
                    elif cfg.fmt == ExportFormat.MP4:
                        helper._export_mp4(renderer, out_fbo, w, h, out_path)
                    elif cfg.fmt == ExportFormat.GIF:
                        helper._export_gif(renderer, out_fbo, w, h, out_path)
                    elif cfg.fmt == ExportFormat.WEBP:
                        helper._export_webp(renderer, out_fbo, w, h, out_path)

                    if self._cancel_event.is_set():
                        if out_path.exists():
                            out_path.unlink(missing_ok=True)
                        break
                    saved_paths.append(str(out_path))
                finally:
                    renderer.release()
                    if out_fbo is not None:
                        out_fbo.release()
                    if out_tex is not None:
                        out_tex.release()

            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.finished_batch.emit(saved_paths)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
        finally:
            if ctx is not None:
                ctx.release()
