"""Toplu (Batch) Dışa Aktarım Diyaloğu: Çoklu Preset, Çoklu Görsel ve Çoklu Metin Satırı PNG/MP4/GIF/WebP."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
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
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.audio_analyzer import AudioTrackData
from core.exporter import BatchExportItem, BatchExportWorker, ExportConfig, ExportFormat
from core.image_processor import BackgroundMode, ImageProcessor, ProcessedImage
from core.preset_manager import PresetManager
from core.renderer import CameraState, TypographyOverlayConfig
from core.text_processor import parse_text_scenes
from effects.base_effect import DEFAULT_INTRO_MODE
from ui.export_dialog import RESOLUTION_PRESETS


def _safe_filename(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", text.strip(), flags=re.UNICODE).strip("_")
    return (cleaned[:48] or fallback)


class BatchExportDialog(QDialog):
    """Birden fazla Preset, Görsel veya Metin satırını sırayla tek GPU bağlamıyla dışa aktarır."""

    def __init__(
        self,
        preset_manager: PresetManager,
        current_image: Optional[ProcessedImage],
        active_effect_id: str,
        active_effect_params: dict,
        camera: CameraState,
        aspect_preset: str,
        bg_mode: BackgroundMode,
        brightness_threshold: float,
        point_count: int,
        intro_mode: int = DEFAULT_INTRO_MODE,
        code_overlay: bool = False,
        typo_overlay: Optional[TypographyOverlayConfig] = None,
        audio_track: Optional[AudioTrackData] = None,
        audio_sensitivity: float = 1.2,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("MKC's PixelBloom Studio — Toplu (Batch) Dışa Aktar")
        self.setMinimumSize(560, 620)
        self.setModal(True)

        self._preset_manager = preset_manager
        self._current_image = current_image
        self._active_effect_id = active_effect_id
        self._active_effect_params = dict(active_effect_params)
        self._camera = camera.copy()
        self._aspect_preset = aspect_preset
        self._bg_mode = bg_mode
        self._brightness_threshold = float(brightness_threshold)
        self._point_count = int(point_count)
        self._intro_mode = int(intro_mode)
        self._code_overlay = bool(code_overlay)
        self._typo_overlay = typo_overlay.copy() if typo_overlay is not None else TypographyOverlayConfig()
        self._audio_track = audio_track
        self._audio_sensitivity = float(audio_sensitivity)
        self._worker: Optional[BatchExportWorker] = None
        self._batch_image_paths: list[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        title = QLabel("Toplu (Batch) GPU Dışa Aktarım Motoru")
        title.setObjectName("AppTitle")
        layout.addWidget(title)

        hint = QLabel(
            "Tek seferde birden fazla Preset, Fotoğraf veya Metin satırını sırayla yüksek çözünürlüklü PNG / MP4 olarak kaydedin."
        )
        hint.setObjectName("MutedHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # --- 3 TOPLU MOD SEKMESİ ---
        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_presets_tab(), "1. Preset Paketi")
        self._tabs.addTab(self._build_images_tab(), "2. Çoklu Görsel")
        self._tabs.addTab(self._build_text_lines_tab(), "3. Çoklu Metin / Overlay")
        layout.addWidget(self._tabs, 1)

        # --- ORTAK ÇIKTI AYARLARI ---
        self._settings_box = QWidget()
        form = QFormLayout(self._settings_box)
        form.setContentsMargins(0, 4, 0, 4)
        form.setSpacing(8)

        self._fmt_combo = QComboBox()
        self._fmt_combo.addItem("PNG Görsel (Hızlı / Kayıpsız / Şeffaf Destekli)", ExportFormat.PNG.value)
        self._fmt_combo.addItem("MP4 Video (H.264 — Deterministik)", ExportFormat.MP4.value)
        self._fmt_combo.addItem("WebP Animasyon (Küçük Döngü)", ExportFormat.WEBP.value)
        self._fmt_combo.addItem("GIF Animasyon (Optimize)", ExportFormat.GIF.value)
        self._fmt_combo.currentIndexChanged.connect(self._on_format_changed)
        form.addRow("Çıktı Formatı:", self._fmt_combo)

        wh_row = QHBoxLayout()
        presets = RESOLUTION_PRESETS.get(self._aspect_preset, RESOLUTION_PRESETS["9:16 Reels"])
        def_w, def_h = presets[0][1], presets[0][2]
        self._w_spin = QSpinBox()
        self._w_spin.setRange(256, 4096)
        self._w_spin.setSingleStep(16)
        self._w_spin.setValue(def_w)
        self._h_spin = QSpinBox()
        self._h_spin.setRange(256, 4096)
        self._h_spin.setSingleStep(16)
        self._h_spin.setValue(def_h)
        wh_row.addWidget(self._w_spin)
        wh_row.addWidget(QLabel("×"))
        wh_row.addWidget(self._h_spin)
        form.addRow("Çözünürlük:", wh_row)

        anim_row = QHBoxLayout()
        self._dur_spin = QDoubleSpinBox()
        self._dur_spin.setRange(1.0, 60.0)
        self._dur_spin.setSingleStep(0.5)
        self._dur_spin.setDecimals(1)
        self._dur_spin.setSuffix(" sn")
        self._dur_spin.setValue(4.0)
        self._fps_combo = QComboBox()
        self._fps_combo.addItem("30 FPS", 30)
        self._fps_combo.addItem("60 FPS", 60)
        anim_row.addWidget(self._dur_spin, 1)
        anim_row.addWidget(self._fps_combo)
        self._anim_row_widget = QWidget()
        self._anim_row_widget.setLayout(anim_row)
        form.addRow("Video Süre / FPS:", self._anim_row_widget)

        dir_row = QHBoxLayout()
        default_dir = Path.home() / "Downloads" / "PixelBloom_Batch"
        if not (Path.home() / "Downloads").exists():
            default_dir = Path.home() / "PixelBloom_Batch"
        self._out_dir_edit = QLineEdit(str(default_dir))
        browse_btn = QPushButton("Klasör Seç...")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(self._out_dir_edit, 1)
        dir_row.addWidget(browse_btn)
        form.addRow("Hedef Klasör:", dir_row)

        layout.addWidget(self._settings_box)

        # İlerleme çubukları
        self._overall_bar = QProgressBar()
        self._overall_bar.setRange(0, 100)
        self._overall_bar.setVisible(False)
        layout.addWidget(self._overall_bar)

        self._status_lbl = QLabel("")
        self._status_lbl.setObjectName("MutedHint")
        self._status_lbl.setWordWrap(True)
        layout.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("Kapat")
        self._cancel_btn.clicked.connect(self._on_cancel_or_close)
        self._start_btn = QPushButton("Toplu Dışa Aktarımı Başlat")
        self._start_btn.setObjectName("PrimaryButton")
        self._start_btn.clicked.connect(self._start_batch)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._start_btn)
        layout.addLayout(btn_row)

        self._on_format_changed()

    def _build_presets_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        info = QLabel("İşaretlediğiniz tüm Preset'ler mevcut görsel/metin üzerine sırayla render edilip kaydedilir:")
        info.setObjectName("MutedHint")
        info.setWordWrap(True)
        lay.addWidget(info)

        self._preset_list = QListWidget()
        for display_name, path in self._preset_manager.list_presets():
            item = QListWidgetItem(display_name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self._preset_list.addItem(item)
        lay.addWidget(self._preset_list, 1)

        row = QHBoxLayout()
        all_btn = QPushButton("Tümünü Seç")
        all_btn.setObjectName("GhostButton")
        all_btn.clicked.connect(lambda: self._set_all_presets_checked(True))
        none_btn = QPushButton("Hiçbiri")
        none_btn.setObjectName("GhostButton")
        none_btn.clicked.connect(lambda: self._set_all_presets_checked(False))
        row.addWidget(all_btn)
        row.addWidget(none_btn)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def _build_images_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        info = QLabel("Seçilen tüm fotoğraflar aktif efekt ve ayarlarla (üst Metin Katmanı dahil) topluca işlenir:")
        info.setObjectName("MutedHint")
        info.setWordWrap(True)
        lay.addWidget(info)

        self._img_list = QListWidget()
        lay.addWidget(self._img_list, 1)

        row = QHBoxLayout()
        add_btn = QPushButton("+ Fotoğraflar Ekle...")
        add_btn.setObjectName("PrimaryButton")
        add_btn.clicked.connect(self._add_batch_images)
        clr_btn = QPushButton("Listeyi Temizle")
        clr_btn.setObjectName("GhostButton")
        clr_btn.clicked.connect(self._clear_batch_images)
        row.addWidget(add_btn)
        row.addWidget(clr_btn)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def _build_text_lines_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        info = QLabel(
            "Her satır ayrı bir dosya olarak render edilir (video editörleri için toplu başlık / şeffaf PNG paketi):"
        )
        info.setObjectName("MutedHint")
        info.setWordWrap(True)
        lay.addWidget(info)

        default_lines = str(
            self._active_effect_params.get("text_content", "10 ZONE\nstay\nSHINE\nHAZE\nGECENİN IŞIĞI")
        )
        self._lines_edit = QPlainTextEdit(default_lines)
        lay.addWidget(self._lines_edit, 1)

        self._transparent_lines_chk = QCheckBox("Şeffaf Alpha (RGBA) PNG olarak kaydet (Video Overlay)")
        self._transparent_lines_chk.setChecked(True)
        lay.addWidget(self._transparent_lines_chk)
        return w

    def _set_all_presets_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self._preset_list.count()):
            item = self._preset_list.item(i)
            if item is not None:
                item.setCheckState(state)

    def _add_batch_images(self) -> None:
        chosen, _ = QFileDialog.getOpenFileNames(
            self,
            "Toplu İşlenecek Görselleri Seç",
            str(Path.home()),
            "Görseller (*.jpg *.jpeg *.png *.webp);;Tüm Dosyalar (*)",
        )
        for p in chosen:
            if ImageProcessor.is_supported_file(p) and p not in self._batch_image_paths:
                self._batch_image_paths.append(p)
                self._img_list.addItem(Path(p).name)

    def _clear_batch_images(self) -> None:
        self._batch_image_paths.clear()
        self._img_list.clear()

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Toplu Çıktı Klasörünü Seç", self._out_dir_edit.text() or str(Path.home())
        )
        if chosen:
            self._out_dir_edit.setText(chosen)

    def _current_format(self) -> ExportFormat:
        raw = self._fmt_combo.currentData()
        return raw if isinstance(raw, ExportFormat) else ExportFormat(str(raw))

    def _on_format_changed(self) -> None:
        is_anim = self._current_format() != ExportFormat.PNG
        self._anim_row_widget.setVisible(is_anim)

    def _build_jobs(self) -> list[BatchExportItem]:
        out_dir = Path(self._out_dir_edit.text().strip() or (Path.home() / "PixelBloom_Batch"))
        fmt = self._current_format()
        w = int(self._w_spin.value())
        h = int(self._h_spin.value())
        fps = int(self._fps_combo.currentData() or 30)
        dur = float(self._dur_spin.value())
        tab_idx = self._tabs.currentIndex()
        jobs: list[BatchExportItem] = []

        if tab_idx == 0:
            # Çoklu Preset Paketi
            for i in range(self._preset_list.count()):
                item = self._preset_list.item(i)
                if item is None or item.checkState() != Qt.CheckState.Checked:
                    continue
                p_path = str(item.data(Qt.ItemDataRole.UserRole) or "")
                if not p_path:
                    continue
                preset = self._preset_manager.load_preset(p_path)
                cam = self._camera.copy()
                cam.auto_sway = bool(preset.auto_sway)
                ov_cfg = TypographyOverlayConfig.from_dict(preset.typo_overlay) if preset.typo_overlay else None
                fname = f"{len(jobs) + 1:02d}_{_safe_filename(preset.name, 'preset')}.{fmt.value}"
                cfg = ExportConfig(
                    output_path=str(out_dir / fname),
                    fmt=fmt,
                    width=w,
                    height=h,
                    fps=fps,
                    duration=dur,
                    start_with_intro=(fmt != ExportFormat.PNG),
                    current_time=1.8,
                    current_intro=1.0,
                    effect_id=preset.effect_id,
                    effect_params=dict(preset.effect_params),
                    camera=cam,
                    intro_mode=preset.intro_mode,
                    code_overlay=bool(preset.code_overlay),
                    audio_track=self._audio_track,
                    audio_sensitivity=self._audio_sensitivity,
                    include_audio_in_mp4=(self._audio_track is not None),
                    typo_overlay=ov_cfg,
                )
                jobs.append(BatchExportItem(label=preset.name, config=cfg, image=self._current_image))

        elif tab_idx == 1:
            # Çoklu Görsel
            for idx, img_path in enumerate(self._batch_image_paths, start=1):
                stem = _safe_filename(Path(img_path).stem, f"img_{idx}")
                fname = f"{idx:02d}_{stem}_{self._active_effect_id}.{fmt.value}"
                cfg = ExportConfig(
                    output_path=str(out_dir / fname),
                    fmt=fmt,
                    width=w,
                    height=h,
                    fps=fps,
                    duration=dur,
                    start_with_intro=(fmt != ExportFormat.PNG),
                    current_time=1.8,
                    current_intro=1.0,
                    effect_id=self._active_effect_id,
                    effect_params=dict(self._active_effect_params),
                    camera=self._camera.copy(),
                    intro_mode=self._intro_mode,
                    code_overlay=self._code_overlay,
                    audio_track=self._audio_track,
                    audio_sensitivity=self._audio_sensitivity,
                    include_audio_in_mp4=(self._audio_track is not None),
                    typo_overlay=self._typo_overlay.copy() if self._typo_overlay.enabled else None,
                )
                jobs.append(
                    BatchExportItem(
                        label=Path(img_path).name,
                        config=cfg,
                        image=None,
                        image_path=img_path,
                        bg_mode=self._bg_mode,
                        brightness_threshold=self._brightness_threshold,
                        point_count=self._point_count,
                    )
                )

        else:
            # Çoklu Metin Satırı / Overlay Paketi (Typography FX)
            scenes = parse_text_scenes(self._lines_edit.toPlainText())
            base_params = dict(self._active_effect_params) if self._active_effect_id == "typography_fx" else {}
            if "sub_mode" not in base_params:
                base_params["sub_mode"] = self._typo_overlay.sub_mode or "glass_chrome"
            for idx, txt in enumerate(scenes, start=1):
                params = dict(base_params)
                params["text_content"] = txt
                params["source_mode"] = "text"
                if fmt == ExportFormat.PNG and self._transparent_lines_chk.isChecked():
                    params["bg_mode"] = "transparent"
                fname = f"{idx:02d}_{_safe_filename(txt, f'text_{idx}')}.{fmt.value}"
                cfg = ExportConfig(
                    output_path=str(out_dir / fname),
                    fmt=fmt,
                    width=w,
                    height=h,
                    fps=fps,
                    duration=dur,
                    start_with_intro=(fmt != ExportFormat.PNG),
                    current_time=1.6,
                    current_intro=1.0,
                    effect_id="typography_fx",
                    effect_params=params,
                    camera=CameraState(),
                    intro_mode=self._intro_mode,
                    code_overlay=False,
                    audio_track=self._audio_track,
                    audio_sensitivity=self._audio_sensitivity,
                    include_audio_in_mp4=(self._audio_track is not None),
                )
                jobs.append(BatchExportItem(label=txt[:32], config=cfg, image=self._current_image))

        return jobs

    def _set_running_state(self, running: bool) -> None:
        self._tabs.setEnabled(not running)
        self._settings_box.setEnabled(not running)
        self._start_btn.setEnabled(not running)
        self._overall_bar.setVisible(running)
        self._cancel_btn.setText("İptal Et" if running else "Kapat")

    def _start_batch(self) -> None:
        jobs = self._build_jobs()
        if not jobs:
            QMessageBox.warning(self, "Boş Kuyruk", "Dışa aktarılacak en az 1 öğe seçin veya ekleyin.")
            return

        self._set_running_state(True)
        self._overall_bar.setValue(0)
        self._status_lbl.setText(f"{len(jobs)} öğe için toplu render başlatılıyor...")

        self._worker = BatchExportWorker(jobs, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_batch.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(
        self, item_idx: int, total_items: int, frame_done: int, frame_total: int, text: str
    ) -> None:
        item_frac = float(frame_done) / float(max(frame_total, 1))
        overall = ((max(0, item_idx - 1) + item_frac) / float(max(total_items, 1))) * 100.0
        self._overall_bar.setValue(max(0, min(100, int(round(overall)))))
        self._status_lbl.setText(text)

    def _on_finished(self, saved_paths: list[str]) -> None:
        self._set_running_state(False)
        self._overall_bar.setVisible(True)
        self._overall_bar.setValue(100)
        out_dir = self._out_dir_edit.text().strip()
        self._status_lbl.setText(f"Tamamlandı: {len(saved_paths)} dosya → {out_dir}")
        QMessageBox.information(
            self,
            "Toplu Dışa Aktarım Tamamlandı",
            f"Toplam {len(saved_paths)} dosya başarıyla kaydedildi:\n{out_dir}",
        )
        self._worker = None

    def _on_cancelled(self) -> None:
        self._set_running_state(False)
        self._status_lbl.setText("Toplu dışa aktarım iptal edildi.")
        self._worker = None

    def _on_failed(self, err: str) -> None:
        self._set_running_state(False)
        self._status_lbl.setText(f"Hata: {err}")
        QMessageBox.critical(self, "Toplu Dışa Aktarım Hatası", err)
        self._worker = None

    def _on_cancel_or_close(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._status_lbl.setText("İptal ediliyor...")
            self._worker.request_cancel()
            return
        self.close()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(5000)
        super().closeEvent(event)
