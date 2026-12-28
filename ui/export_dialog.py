"""Yüksek çözünürlüklü PNG / MP4 / GIF dışa aktarım ayar ve ilerleme diyaloğu."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.audio_analyzer import AudioTrackData
from core.exporter import ExportConfig, ExportFormat, ExportWorker
from core.image_processor import ProcessedImage
from core.renderer import CameraState, TypographyOverlayConfig
from effects.base_effect import DEFAULT_INTRO_MODE

RESOLUTION_PRESETS: dict[str, list[tuple[str, int, int]]] = {
    "9:16 Reels": [
        ("1080 × 1920 (Full HD Reels)", 1080, 1920),
        ("720 × 1280 (HD Reels)", 720, 1280),
        ("1440 × 2560 (2K Dikey)", 1440, 2560),
    ],
    "1:1 Kare": [
        ("1080 × 1080 (Kare HD)", 1080, 1080),
        ("1440 × 1440 (Kare 2K)", 1440, 1440),
        ("2048 × 2048 (Yüksek Detay)", 2048, 2048),
    ],
    "16:9 Yatay": [
        ("1920 × 1080 (Full HD)", 1920, 1080),
        ("1280 × 720 (HD)", 1280, 720),
        ("2560 × 1440 (2K QHD)", 2560, 1440),
        ("3840 × 2160 (4K UHD)", 3840, 2160),
    ],
    "Serbest": [
        ("1080 × 1920 (9:16)", 1080, 1920),
        ("1080 × 1080 (1:1)", 1080, 1080),
        ("1920 × 1080 (16:9)", 1920, 1080),
    ],
}

GIF_RESOLUTION_PRESETS: dict[str, list[tuple[str, int, int]]] = {
    "9:16 Reels": [
        ("480 × 854 (Paylaşım HD — Önerilen)", 480, 854),
        ("540 × 960 (Yüksek Kalite GIF)", 540, 960),
        ("360 × 640 (Kompakt / Hızlı)", 360, 640),
        ("720 × 1280 (Büyük Boyut)", 720, 1280),
    ],
    "1:1 Kare": [
        ("540 × 540 (Paylaşım HD — Önerilen)", 540, 540),
        ("720 × 720 (Yüksek Kalite GIF)", 720, 720),
        ("400 × 400 (Kompakt / Hızlı)", 400, 400),
    ],
    "16:9 Yatay": [
        ("800 × 450 (Paylaşım HD — Önerilen)", 800, 450),
        ("960 × 540 (Yüksek Kalite GIF)", 960, 540),
        ("640 × 360 (Kompakt / Hızlı)", 640, 360),
    ],
    "Serbest": [
        ("480 × 854 (9:16 Paylaşım)", 480, 854),
        ("540 × 540 (1:1 Paylaşım)", 540, 540),
        ("800 × 450 (16:9 Paylaşım)", 800, 450),
    ],
}


class ExportDialog(QDialog):
    """PNG / MP4 / GIF dışa aktarım ayarlarını alır ve QThread üzerinde render eder."""

    def __init__(
        self,
        image: Optional[ProcessedImage],
        effect_id: str,
        effect_params: dict,
        camera: CameraState,
        aspect_preset: str,
        current_time: float,
        current_intro: float,
        intro_mode: int = DEFAULT_INTRO_MODE,
        code_overlay: bool = False,
        morph_images: Optional[list[ProcessedImage]] = None,
        tunnel_images: Optional[list[ProcessedImage]] = None,
        tunnel_manual_portals: Optional[dict[int, tuple[float, float]]] = None,
        recommended_duration: Optional[float] = None,
        audio_track: Optional[AudioTrackData] = None,
        audio_sensitivity: float = 1.2,
        typo_overlay: Optional[TypographyOverlayConfig] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("MKC's PixelBloom Studio — Dışa Aktar")
        self.setMinimumWidth(470)
        self.setModal(True)

        self._image = image
        self._effect_id = effect_id
        self._effect_params = dict(effect_params)
        self._camera = camera.copy()
        self._aspect_preset = aspect_preset
        self._current_time = current_time
        self._current_intro = current_intro
        self._intro_mode = int(intro_mode)
        self._code_overlay = bool(code_overlay)
        self._morph_images = list(morph_images) if morph_images else None
        self._tunnel_images = list(tunnel_images) if tunnel_images else None
        self._tunnel_manual_portals = dict(tunnel_manual_portals) if tunnel_manual_portals else None
        self._audio_track = audio_track
        self._audio_sensitivity = float(audio_sensitivity)
        self._typo_overlay = typo_overlay.copy() if typo_overlay is not None else None
        self._worker: Optional[ExportWorker] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("Yüksek Çözünürlüklü Çıktı (Offscreen GPU Render)")
        title.setObjectName("AppTitle")
        layout.addWidget(title)

        self._form_container = QWidget()
        form = QFormLayout(self._form_container)
        form.setContentsMargins(0, 4, 0, 4)
        form.setSpacing(10)

        # Format seçimi
        self._fmt_combo = QComboBox()
        self._fmt_combo.addItem("MP4 Video (H.264 — En İyi Kalite / Küçük Boyut)", ExportFormat.MP4.value)
        self._fmt_combo.addItem("GIF Animasyon (Optimize Döngü)", ExportFormat.GIF.value)
        self._fmt_combo.addItem("WebP Animasyon (Tam Renkli Küçük Döngü)", ExportFormat.WEBP.value)
        self._fmt_combo.addItem("PNG Görsel (Kayıpsız Yüksek Çözünürlük)", ExportFormat.PNG.value)
        self._fmt_combo.currentIndexChanged.connect(self._on_format_changed)
        form.addRow("Çıktı Formatı:", self._fmt_combo)

        # Çözünürlük ön ayarları (formata göre otomatik güncellenir)
        self._res_combo = QComboBox()
        self._res_combo.currentIndexChanged.connect(self._on_res_preset_changed)
        form.addRow("Çözünürlük:", self._res_combo)

        # Manuel W x H
        wh_row = QHBoxLayout()
        self._w_spin = QSpinBox()
        self._w_spin.setRange(256, 4096)
        self._w_spin.setSingleStep(16)
        self._h_spin = QSpinBox()
        self._h_spin.setRange(256, 4096)
        self._h_spin.setSingleStep(16)
        wh_row.addWidget(self._w_spin)
        wh_row.addWidget(QLabel("×"))
        wh_row.addWidget(self._h_spin)
        form.addRow("Piksel Boyutu:", wh_row)

        # Video/GIF seçenekleri
        self._anim_widget = QWidget()
        anim_form = QFormLayout(self._anim_widget)
        anim_form.setContentsMargins(0, 0, 0, 0)
        anim_form.setSpacing(10)

        self._dur_spin = QDoubleSpinBox()
        self._dur_spin.setRange(1.0, 120.0)
        self._dur_spin.setSingleStep(0.5)
        self._dur_spin.setDecimals(1)
        self._dur_spin.setSuffix(" sn")
        default_dur = (
            max(1.0, min(120.0, float(recommended_duration)))
            if recommended_duration is not None
            else 6.0
        )
        self._dur_spin.setValue(default_dur)
        anim_form.addRow("Süre:", self._dur_spin)

        self._fps_combo = QComboBox()
        anim_form.addRow("Kare Hızı (FPS):", self._fps_combo)

        self._gif_profile_lbl = QLabel("GIF Sıkıştırma:")
        self._gif_profile_combo = QComboBox()
        self._gif_profile_combo.addItem("Dengeli (Önerilen — 64 Renk + TransDiff)", "balanced")
        self._gif_profile_combo.addItem("Ultra Kompakt (WhatsApp/Discord — 48 Renk)", "ultra_compact")
        self._gif_profile_combo.addItem("Yüksek Kalite (96 Renk)", "high_quality")
        anim_form.addRow(self._gif_profile_lbl, self._gif_profile_combo)

        self._intro_chk = QCheckBox("Intro toplanma animasyonu ile başlat (t = 0)")
        self._intro_chk.setChecked(effect_id != "multi_morph")
        anim_form.addRow("", self._intro_chk)

        self._audio_mux_chk = QCheckBox(
            f"Ses dosyasını MP4'e senkron ekle ({audio_track.filename})"
            if audio_track is not None
            else "Ses dosyasını MP4'e senkron ekle"
        )
        self._audio_mux_chk.setChecked(audio_track is not None)
        self._audio_mux_chk.setVisible(audio_track is not None)
        anim_form.addRow("", self._audio_mux_chk)

        self._code_overlay_chk = QCheckBox("Viral Kod / Terminal Çerçevesini çıktıya ekle")
        self._code_overlay_chk.setChecked(self._code_overlay)
        form.addRow("", self._code_overlay_chk)

        self._typo_overlay_chk = QCheckBox("Üst Metin / SVG Logo Katmanını çıktıya dahil et")
        has_typo_ov = bool(
            self._typo_overlay is not None
            and self._typo_overlay.enabled
            and self._effect_id != "typography_fx"
        )
        self._typo_overlay_chk.setChecked(has_typo_ov)
        self._typo_overlay_chk.setVisible(has_typo_ov)
        form.addRow("", self._typo_overlay_chk)

        form.addRow(self._anim_widget)

        # Hedef dosya yolu
        path_row = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._browse_btn = QPushButton("Gözat...")
        self._browse_btn.clicked.connect(self._browse_output)
        path_row.addWidget(self._path_edit, 1)
        path_row.addWidget(self._browse_btn)
        form.addRow("Kayıt Yolu:", path_row)

        layout.addWidget(self._form_container)

        # İlerleme bölümü
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_lbl = QLabel("")
        self._status_lbl.setObjectName("MutedHint")
        self._status_lbl.setWordWrap(True)
        layout.addWidget(self._status_lbl)

        # Butonlar
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("Kapat")
        self._cancel_btn.clicked.connect(self._on_cancel_or_close)
        self._export_btn = QPushButton("Dışa Aktar")
        self._export_btn.setObjectName("PrimaryButton")
        self._export_btn.clicked.connect(self._start_export)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._export_btn)
        layout.addLayout(btn_row)

        # İlk değerleri doldur
        self._on_format_changed()

    def _populate_resolution_presets(self, fmt: ExportFormat) -> None:
        table = GIF_RESOLUTION_PRESETS if fmt in (ExportFormat.GIF, ExportFormat.WEBP) else RESOLUTION_PRESETS
        presets = table.get(self._aspect_preset, table["9:16 Reels"])
        self._res_combo.blockSignals(True)
        self._res_combo.clear()
        for label, w, h in presets:
            self._res_combo.addItem(label, (w, h))
        self._res_combo.addItem("Özel Boyut...", None)
        self._res_combo.setCurrentIndex(0)
        self._res_combo.blockSignals(False)
        self._on_res_preset_changed()

    def _current_format(self) -> ExportFormat:
        raw = self._fmt_combo.currentData()
        return raw if isinstance(raw, ExportFormat) else ExportFormat(str(raw))

    def _default_output_path(self, fmt: ExportFormat) -> str:
        stem = Path(self._image.source_path).stem if self._image is not None else "pixelbloom"
        out_dir = Path.home() / "Downloads"
        if not out_dir.exists():
            out_dir = Path(self._image.source_path).parent if self._image is not None else Path.home()
        return str(out_dir / f"{stem}_{self._effect_id}.{fmt.value}")

    def _on_res_preset_changed(self) -> None:
        data = self._res_combo.currentData()
        is_custom = data is None
        self._w_spin.setEnabled(is_custom)
        self._h_spin.setEnabled(is_custom)
        if data is not None:
            w, h = data
            self._w_spin.setValue(w)
            self._h_spin.setValue(h)

    def _on_format_changed(self) -> None:
        fmt = self._current_format()
        self._populate_resolution_presets(fmt)
        is_anim = fmt in (ExportFormat.MP4, ExportFormat.GIF, ExportFormat.WEBP)
        self._anim_widget.setVisible(is_anim)
        is_gif = fmt == ExportFormat.GIF
        self._gif_profile_lbl.setVisible(is_gif)
        self._gif_profile_combo.setVisible(is_gif)
        self._audio_mux_chk.setVisible(fmt == ExportFormat.MP4 and self._audio_track is not None)

        self._fps_combo.clear()
        if fmt == ExportFormat.MP4:
            self._fps_combo.addItem("30 FPS (Standart)", 30)
            self._fps_combo.addItem("60 FPS (Akıcı)", 60)
            self._status_lbl.setText("")
        elif fmt == ExportFormat.GIF:
            self._fps_combo.addItem("12 FPS (Paylaşım — En Küçük Boyut)", 12)
            self._fps_combo.addItem("15 FPS (Dengeli)", 15)
            self._fps_combo.addItem("20 FPS (Akıcı)", 20)
            self._status_lbl.setText("Algısal zamansal sabitleme + 2 geçişli FFmpeg transdiff sıkıştırma aktif.")
        elif fmt == ExportFormat.WEBP:
            self._fps_combo.addItem("15 FPS (Önerilen)", 15)
            self._fps_combo.addItem("20 FPS (Akıcı)", 20)
            self._fps_combo.addItem("24 FPS (Sinematik)", 24)
            self._status_lbl.setText("Animasyonlu WebP: GIF gibi sonsuz döngü, 16M renk ve ~2–4 MB boyut.")
        else:
            if self._effect_params.get("bg_mode") == "transparent":
                self._status_lbl.setText(
                    "Şeffaf Alpha (RGBA) aktif: Video editörleri için şeffaf arka planlı PNG kaydedilecek."
                )
            else:
                self._status_lbl.setText("")

        current_text = self._path_edit.text().strip()
        if not current_text:
            self._path_edit.setText(self._default_output_path(fmt))
        else:
            p = Path(current_text)
            self._path_edit.setText(str(p.with_suffix(f".{fmt.value}")))

    def _browse_output(self) -> None:
        fmt = self._current_format()
        filters = {
            ExportFormat.MP4: "MP4 Video (*.mp4)",
            ExportFormat.PNG: "PNG Görsel (*.png)",
            ExportFormat.GIF: "GIF Animasyon (*.gif)",
            ExportFormat.WEBP: "WebP Animasyon (*.webp)",
        }
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Çıktı Dosyasını Kaydet",
            self._path_edit.text() or self._default_output_path(fmt),
            filters[fmt],
        )
        if chosen:
            p = Path(chosen)
            if p.suffix.lower() != f".{fmt.value}":
                p = p.with_suffix(f".{fmt.value}")
            self._path_edit.setText(str(p))

    def _set_running_state(self, running: bool) -> None:
        self._form_container.setEnabled(not running)
        self._export_btn.setEnabled(not running)
        self._progress_bar.setVisible(running)
        self._cancel_btn.setText("İptal Et" if running else "Kapat")

    def _start_export(self) -> None:
        out_path = self._path_edit.text().strip()
        if not out_path:
            QMessageBox.warning(self, "Eksik Yol", "Lütfen geçerli bir kayıt yolu seçin.")
            return

        fmt = self._current_format()
        fps = int(self._fps_combo.currentData() or 30)
        cfg = ExportConfig(
            output_path=out_path,
            fmt=fmt,
            width=int(self._w_spin.value()),
            height=int(self._h_spin.value()),
            fps=fps,
            duration=float(self._dur_spin.value()),
            start_with_intro=self._intro_chk.isChecked() if fmt != ExportFormat.PNG else False,
            current_time=self._current_time,
            current_intro=self._current_intro,
            effect_id=self._effect_id,
            effect_params=self._effect_params,
            camera=self._camera,
            intro_mode=self._intro_mode,
            code_overlay=bool(self._code_overlay_chk.isChecked()),
            gif_profile=str(self._gif_profile_combo.currentData() or "balanced"),
            morph_images=self._morph_images,
            tunnel_images=self._tunnel_images,
            tunnel_manual_portals=self._tunnel_manual_portals,
            audio_track=self._audio_track,
            audio_sensitivity=self._audio_sensitivity,
            include_audio_in_mp4=bool(self._audio_mux_chk.isChecked() and self._audio_track is not None),
            typo_overlay=(
                self._typo_overlay.copy()
                if (self._typo_overlay is not None and self._typo_overlay_chk.isChecked())
                else None
            ),
        )

        self._set_running_state(True)
        self._progress_bar.setValue(0)
        self._status_lbl.setText("Dışa aktarım başlatılıyor...")

        self._worker = ExportWorker(self._image, cfg, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_export.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, done: int, total: int, text: str) -> None:
        pct = int(round((done / float(max(total, 1))) * 100.0))
        self._progress_bar.setValue(max(0, min(100, pct)))
        self._status_lbl.setText(text)

    def _on_finished(self, output_path: str) -> None:
        self._set_running_state(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(100)
        size_mb = Path(output_path).stat().st_size / (1024.0 * 1024.0) if Path(output_path).exists() else 0.0
        self._status_lbl.setText(f"Tamamlandı: {output_path} ({size_mb:.2f} MB)")
        QMessageBox.information(
            self,
            "Dışa Aktarım Tamamlandı",
            f"Dosya başarıyla kaydedildi:\n{output_path}\nBoyut: {size_mb:.2f} MB",
        )
        self._worker = None

    def _on_cancelled(self) -> None:
        self._set_running_state(False)
        self._status_lbl.setText("Dışa aktarım iptal edildi.")
        self._worker = None

    def _on_failed(self, err: str) -> None:
        self._set_running_state(False)
        self._status_lbl.setText(f"Hata: {err}")
        QMessageBox.critical(self, "Dışa Aktarım Hatası", f"Dışa aktarım sırasında hata oluştu:\n{err}")
        self._worker = None

    def _on_cancel_or_close(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._status_lbl.setText("İptal ediliyor, lütfen bekleyin...")
            self._worker.request_cancel()
            return
        self.close()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(5000)
        super().closeEvent(event)
