"""PixelBloom Studio ana penceresi: sürükle-bırak, üst bar, canlı GL önizleme ve kontrol paneli."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedLayout,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from core.audio_analyzer import AudioAnalyzer, AudioAnalyzeWorker, AudioTrackData
from core.image_processor import (
    BackgroundMode,
    ImageProcessor,
    ImageProcessWorker,
    MultiImageProcessWorker,
    ProcessedImage,
)
from core.live_audio import LiveAudioEngine, LiveAudioSourceEntry, discover_live_audio_sources
from core.preset_manager import PresetData, PresetManager
from core.renderer import ASPECT_PRESETS, TypographyOverlayConfig
from effects import EFFECT_CLASSES, MultiImageMorphEffect, SeamlessZoomTunnelEffect, TypographyFXEffect
from effects.base_effect import INTRO_MODES
from effects.seamless_zoom import MAX_TUNNEL_IMAGES, auto_sort_images_by_cielab
from ui.batch_export_dialog import BatchExportDialog
from ui.control_panel import ControlPanel
from ui.export_dialog import ExportDialog
from ui.gl_viewport import GLViewport


class MainWindow(QMainWindow):
    """PixelBloom Studio ana masaüstü penceresi."""

    def __init__(self, initial_image: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("MKC's PixelBloom Studio — Generative Particle Art")
        self._logo_path = Path(__file__).resolve().parent.parent / "MKCsPixelBloomStudiosLogo.jpeg"
        if self._logo_path.is_file():
            self.setWindowIcon(QIcon(str(self._logo_path)))
        self.resize(1460, 880)
        self.setMinimumSize(1120, 680)
        self.setAcceptDrops(True)

        self._processor = ImageProcessor()
        self._preset_manager = PresetManager()
        self._current_image_path: Optional[str] = None
        self._processed_image: Optional[ProcessedImage] = None
        self._request_counter: int = 0
        self._active_workers: list = []
        self._pending_initial_image: Optional[str] = initial_image

        # Faz 3: Çoklu Geçiş (Morph) görsel listesi (2-5 görsel)
        self._morph_paths: list[str] = []
        self._morph_images: list[ProcessedImage] = []
        self._morph_request_counter: int = 0

        # Faz 3 & 9: Ses Tepkisi (AudioReactive FFT + QMediaPlayer + Canlı Mikrofon/Sistem Sesi)
        self._audio_track: Optional[AudioTrackData] = None
        self._media_player = None
        self._audio_output = None
        self._live_audio = LiveAudioEngine(self)
        self._live_audio_sources: list[LiveAudioSourceEntry] = []
        self._typo_overlay_cfg = TypographyOverlayConfig()
        self._init_audio_player()

        self._build_ui()
        self._connect_signals()
        self._setup_shortcuts()
        self._refresh_presets()
        self._refresh_live_audio_sources()

    def _init_audio_player(self) -> None:
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self._audio_output = QAudioOutput(self)
            self._audio_output.setVolume(0.85)
            self._media_player = QMediaPlayer(self)
            self._media_player.setAudioOutput(self._audio_output)
            self._media_player.setLoops(QMediaPlayer.Loops.Infinite)
        except Exception:  # noqa: BLE001
            self._media_player = None
            self._audio_output = None

    # ------------------------------------------------------------------
    # Arayüz Kurulumu
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # --- ÜST ARAÇ ÇUBUĞU ---
        top_bar = QWidget()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(54)
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(12, 8, 12, 8)
        top_lay.setSpacing(7)

        if self._logo_path.is_file():
            logo_lbl = QLabel()
            pix = QPixmap(str(self._logo_path)).scaled(
                34,
                34,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo_lbl.setPixmap(pix)
            logo_lbl.setFixedSize(34, 34)
            logo_lbl.setStyleSheet("border-radius: 6px; border: 1px solid #2A2E3B;")
            top_lay.addWidget(logo_lbl)

        brand = QLabel("MKC's PixelBloom Studio")
        brand.setObjectName("AppTitle")
        top_lay.addWidget(brand)

        self._load_btn = QPushButton("Görsel Yükle")
        self._load_btn.setToolTip("Bilgisayardan .jpg, .png veya .webp görseli seç (veya sürükleyip bırak).")
        top_lay.addWidget(self._load_btn)

        self._effect_combo = QComboBox()
        self._effect_combo.setMinimumWidth(168)
        for cls in EFFECT_CLASSES:
            self._effect_combo.addItem(cls.display_name, cls.effect_id)
        top_lay.addWidget(self._effect_combo)

        self._aspect_combo = QComboBox()
        self._aspect_combo.setMinimumWidth(104)
        for name in ASPECT_PRESETS:
            self._aspect_combo.addItem(name, name)
        top_lay.addWidget(self._aspect_combo)

        # Intro Stili Seçici
        self._intro_mode_combo = QComboBox()
        self._intro_mode_combo.setMinimumWidth(156)
        for mode_id, mode_label in INTRO_MODES:
            self._intro_mode_combo.addItem(mode_label, mode_id)
        self._intro_mode_combo.setToolTip("Açılış (Intro) animasyon stilini seç — 5 mod")
        top_lay.addWidget(self._intro_mode_combo)

        self._intro_btn = QPushButton("↺")
        self._intro_btn.setFixedWidth(32)
        self._intro_btn.setToolTip("Seçili açılış (Intro) animasyonunu baştan oynat (R)")
        top_lay.addWidget(self._intro_btn)

        # Oynat / Duraklat
        self._play_btn = QPushButton("Duraklat")
        self._play_btn.setCheckable(True)
        self._play_btn.setChecked(True)
        self._play_btn.setMinimumWidth(74)
        self._play_btn.setToolTip("Animasyonu oynat / duraklat (Boşluk)")
        top_lay.addWidget(self._play_btn)

        # Otomatik Kamera Salınımı (Kokina tarzı)
        self._sway_btn = QPushButton("Salınım")
        self._sway_btn.setCheckable(True)
        self._sway_btn.setChecked(False)
        self._sway_btn.setToolTip("Otomatik yumuşak 2.5D kamera salınımı / sarkaç dönüşü (Export'a dahil)")
        top_lay.addWidget(self._sway_btn)

        # Viral Kod / Terminal Çerçevesi
        self._code_overlay_btn = QPushButton("Kod Çerçevesi")
        self._code_overlay_btn.setCheckable(True)
        self._code_overlay_btn.setChecked(False)
        self._code_overlay_btn.setToolTip("Üst terminal + alt canlı yazılan GLSL kod panelini aç/kapat (Export'a dahil)")
        top_lay.addWidget(self._code_overlay_btn)

        # Katman Kompozitörü: Üst Metin / SVG Logo Katmanı
        self._typo_overlay_btn = QPushButton("Metin Katmanı")
        self._typo_overlay_btn.setCheckable(True)
        self._typo_overlay_btn.setChecked(False)
        self._typo_overlay_btn.setToolTip(
            "Aktif arka plan efektinin üstüne canlı GPU Tipografi veya SVG Logo katmanı bindir (Export'a dahil)"
        )
        top_lay.addWidget(self._typo_overlay_btn)

        # Kamera Sıfırla
        self._cam_reset_btn = QPushButton("Sıfırla")
        self._cam_reset_btn.setObjectName("GhostButton")
        self._cam_reset_btn.setToolTip("2.5D orbit ve zoom açısını sıfırla (veya tuvale çift tıkla)")
        top_lay.addWidget(self._cam_reset_btn)

        top_lay.addStretch(1)

        # Toplu (Batch) Dışa Aktar Butonu
        self._batch_btn = QPushButton("Toplu")
        self._batch_btn.setToolTip("Toplu (Batch) Dışa Aktar: Çoklu Preset, Çoklu Görsel veya Çoklu Metin Satırı")
        top_lay.addWidget(self._batch_btn)

        # Export Butonu
        self._export_btn = QPushButton("Export")
        self._export_btn.setObjectName("PrimaryButton")
        self._export_btn.setMinimumWidth(88)
        self._export_btn.setEnabled(False)
        self._export_btn.setToolTip("Yüksek çözünürlüklü PNG / MP4 / GIF çıktısı al")
        top_lay.addWidget(self._export_btn)

        root_layout.addWidget(top_bar)

        # --- ORTA ÇALIŞMA ALANI (GL VIEWPORT + SAĞ KONTROL PANELİ) ---
        workspace = QHBoxLayout()
        workspace.setContentsMargins(0, 0, 0, 0)
        workspace.setSpacing(0)

        viewport_container = QWidget()
        viewport_container.setObjectName("ViewportFrame")
        self._viewport_stack = QStackedLayout(viewport_container)
        self._viewport_stack.setStackingMode(QStackedLayout.StackingMode.StackAll)

        self._viewport = GLViewport()
        self._viewport_stack.addWidget(self._viewport)

        # Boş durum sürükle-bırak kaplaması
        self._empty_overlay = QWidget()
        self._empty_overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._empty_overlay.setStyleSheet("background: transparent;")
        ov_lay = QVBoxLayout(self._empty_overlay)
        ov_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ov_card = QLabel(
            "✦  Görseli buraya sürükleyip bırakın\n"
            ".jpg  •  .png  •  .webp\n\n"
            "veya üst menüden Görsel Yükle'ye tıklayın"
        )
        ov_card.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ov_card.setStyleSheet(
            """
            background-color: rgba(18, 20, 26, 225);
            border: 1px dashed #CC5500;
            border-radius: 14px;
            padding: 28px 38px;
            color: #F2EDE4;
            font-size: 13.5px;
            line-height: 1.5;
            """
        )
        ov_lay.addWidget(ov_card)
        self._viewport_stack.addWidget(self._empty_overlay)
        self._viewport_stack.setCurrentWidget(self._empty_overlay)

        self._control_panel = ControlPanel()

        workspace.addWidget(viewport_container, 1)
        workspace.addWidget(self._control_panel)
        root_layout.addLayout(workspace, 1)

        # --- DURUM ÇUBUĞU ---
        status = QStatusBar()
        self.setStatusBar(status)
        self._status_msg = QLabel("Hazır — Başlamak için bir görsel sürükleyip bırakın.")
        status.addWidget(self._status_msg, 1)

        self._hint_lbl = QLabel("Sürükle: 2.5D Orbit  •  Tekerlek: Zoom  •  İmleç: Parçacık İtme")
        self._hint_lbl.setObjectName("MutedHint")
        status.addPermanentWidget(self._hint_lbl)

        self._fps_lbl = QLabel("  -- FPS  ")
        self._fps_lbl.setObjectName("ParamValue")
        status.addPermanentWidget(self._fps_lbl)

    def _connect_signals(self) -> None:
        self._load_btn.clicked.connect(self._open_file_dialog)
        self._effect_combo.currentIndexChanged.connect(self._on_effect_changed)
        self._aspect_combo.currentIndexChanged.connect(self._on_aspect_changed)
        self._intro_mode_combo.currentIndexChanged.connect(self._on_intro_mode_changed)
        self._play_btn.toggled.connect(self._on_play_toggled)
        self._intro_btn.clicked.connect(self._on_replay_intro)
        self._sway_btn.toggled.connect(self._viewport.set_auto_sway)
        self._code_overlay_btn.toggled.connect(self._viewport.set_code_overlay)
        self._typo_overlay_btn.toggled.connect(self._on_typo_overlay_toggled)
        self._cam_reset_btn.clicked.connect(self._viewport.reset_camera)
        self._batch_btn.clicked.connect(self._open_batch_export_dialog)
        self._export_btn.clicked.connect(self._open_export_dialog)

        self._viewport.renderer_ready.connect(self._on_renderer_ready)
        self._viewport.file_dropped.connect(self.load_image_file)
        self._viewport.files_dropped.connect(self.load_morph_files)
        self._viewport.audio_file_dropped.connect(self.load_audio_file)
        self._viewport.svg_file_dropped.connect(self.load_svg_logo)
        self._viewport.fps_updated.connect(lambda fps: self._fps_lbl.setText(f"  {fps:.0f} FPS  "))
        self._viewport.audio_levels_updated.connect(self._control_panel.update_audio_meters)
        self._viewport.morph_timeline_updated.connect(self._control_panel.update_morph_timeline)
        self._viewport.tunnel_portal_picked.connect(self._on_tunnel_portal_picked)
        self._viewport.tunnel_portal_info_updated.connect(self._control_panel.update_tunnel_portal_info)
        self._viewport.gl_error.connect(self._on_gl_error)

        self._control_panel.image_settings_changed.connect(self._on_image_settings_changed)
        self._control_panel.effect_param_changed.connect(self._viewport.set_effect_param)
        self._control_panel.reset_effect_requested.connect(self._on_reset_effect)
        self._control_panel.preset_save_requested.connect(self._on_save_preset)
        self._control_panel.preset_load_requested.connect(self._on_load_preset)
        self._control_panel.preset_delete_requested.connect(self._on_delete_preset)

        self._control_panel.morph_add_requested.connect(self._open_morph_add_dialog)
        self._control_panel.morph_remove_requested.connect(self._on_morph_remove)
        self._control_panel.morph_move_requested.connect(self._on_morph_move)
        self._control_panel.morph_scrub_started.connect(self._on_morph_scrub_start)
        self._control_panel.morph_scrub_changed.connect(self._viewport.set_morph_manual_progress)
        self._control_panel.morph_scrub_finished.connect(self._on_morph_scrub_end)
        self._control_panel.morph_item_selected.connect(self._viewport.jump_to_stage)
        self._control_panel.tunnel_auto_sort_requested.connect(self._on_tunnel_auto_sort)
        self._control_panel.tunnel_reset_portals_requested.connect(self._on_tunnel_reset_portals)

        self._control_panel.audio_load_requested.connect(self._open_audio_dialog)
        self._control_panel.audio_clear_requested.connect(self._clear_audio)
        self._control_panel.audio_mute_toggled.connect(self._on_audio_mute_toggled)
        self._control_panel.audio_sensitivity_changed.connect(self._viewport.set_audio_sensitivity)
        self._control_panel.live_audio_toggled.connect(self._on_live_audio_toggled)
        self._control_panel.live_audio_refresh_requested.connect(self._refresh_live_audio_sources)
        self._control_panel.typo_overlay_changed.connect(self._on_typo_overlay_changed)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._play_btn.toggle)
        QShortcut(QKeySequence("R"), self, activated=self._on_replay_intro)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._open_file_dialog)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=self._open_export_dialog)

    # ------------------------------------------------------------------
    # Olaylar ve İş Akışı
    # ------------------------------------------------------------------
    def _on_renderer_ready(self) -> None:
        if self._viewport.renderer is not None:
            self._control_panel.bind_effect(self._viewport.renderer.active_effect)
        if self._pending_initial_image:
            path = self._pending_initial_image
            self._pending_initial_image = None
            self.load_image_file(path)

    def _on_gl_error(self, message: str) -> None:
        self._status_msg.setText(message)
        QMessageBox.critical(self, "OpenGL Hatası", message)

    def _open_file_dialog(self) -> None:
        start_dir = (
            str(Path(self._current_image_path).parent)
            if self._current_image_path
            else str(Path.home())
        )
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Görsel Seç — MKC's PixelBloom Studio",
            start_dir,
            "Görseller (*.jpg *.jpeg *.png *.webp);;Tüm Dosyalar (*)",
        )
        if chosen:
            self.load_image_file(chosen)

    def load_image_file(self, path: str) -> None:
        if not ImageProcessor.is_supported_file(path):
            QMessageBox.warning(
                self,
                "Desteklenmeyen Dosya",
                "Lütfen .jpg, .jpeg, .png veya .webp formatında bir görsel seçin.",
            )
            return
        resolved = str(Path(path).resolve())
        self._current_image_path = resolved
        if not self._morph_paths:
            self._morph_paths = [resolved]
            self._control_panel.set_morph_items(
                [Path(p).name for p in self._morph_paths], 0, max_items=self._active_multi_limit()
            )
        self._trigger_image_processing(replay_intro=True)

    def _on_image_settings_changed(
        self, _mode: BackgroundMode, _threshold: float, _count: int
    ) -> None:
        if self._current_image_path is not None:
            self._trigger_image_processing(replay_intro=False)
        if len(self._morph_paths) >= 2:
            self._trigger_morph_processing(replay_intro=False)

    def _trigger_image_processing(self, replay_intro: bool) -> None:
        if not self._current_image_path:
            return

        self._request_counter += 1
        req_id = self._request_counter
        mode = self._control_panel.current_bg_mode()
        threshold = self._control_panel.current_brightness_threshold()
        count = self._control_panel.current_point_count()

        if mode == BackgroundMode.AI_REMBG and not self._processor.has_cached_rembg(
            self._current_image_path
        ):
            self._control_panel.set_status_text("AI (rembg) arka planı temizliyor...")
        else:
            self._control_panel.set_status_text("Görsel işleniyor...")

        worker = ImageProcessWorker(
            processor=self._processor,
            path=self._current_image_path,
            bg_mode=mode,
            brightness_threshold=threshold,
            point_count=count,
            request_id=req_id,
            parent=self,
        )
        worker.status_changed.connect(
            lambda txt, rid=req_id: self._on_worker_status(txt, rid)
        )
        worker.completed.connect(
            lambda img, rid, r_intro=replay_intro: self._on_image_processed(img, rid, r_intro)
        )
        worker.failed.connect(self._on_image_process_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._active_workers.append(worker)
        worker.start()

    def _cleanup_worker(self, worker: ImageProcessWorker) -> None:
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()

    def _on_worker_status(self, text: str, req_id: int) -> None:
        if req_id == self._request_counter:
            self._control_panel.set_status_text(text)
            self._status_msg.setText(text)

    def _on_image_processed(
        self, image: ProcessedImage, req_id: int, replay_intro: bool
    ) -> None:
        # Daha yeni bir istek başlatıldıysa eski sonucu yok say
        if req_id != self._request_counter:
            return

        self._processed_image = image
        self._empty_overlay.setVisible(False)
        self._export_btn.setEnabled(True)
        self._viewport.set_processed_image(image, replay_intro=replay_intro)

        filename = Path(image.source_path).name
        ow, oh = image.original_size
        if image.bg_mode == BackgroundMode.AI_REMBG:
            mode_str = "AI (rembg)"
        elif image.bg_mode == BackgroundMode.SMART_SUBJECT:
            mode_str = "Akıllı Özne"
        else:
            mode_str = f"Parlaklık ({image.brightness_threshold:.2f})"
        pts_str = f"{image.point_count:,}".replace(",", ".")

        self._control_panel.set_status_text(f"{filename} • {mode_str} • {pts_str} nokta")
        self._status_msg.setText(
            f"Yüklendi: {filename} ({ow}×{oh}) — {pts_str} parçacık — Mod: {mode_str}"
        )

    def _on_image_process_failed(self, err: str, req_id: int) -> None:
        if req_id != self._request_counter:
            return
        self._control_panel.set_status_text(f"Hata: {err}")
        self._status_msg.setText(f"Görsel işleme hatası: {err}")
        QMessageBox.critical(self, "Görsel İşleme Hatası", err)

    def _on_effect_changed(self) -> None:
        effect_id = self._effect_combo.currentData()
        effect = self._viewport.set_active_effect(effect_id)
        if effect is not None:
            self._control_panel.bind_effect(effect)
            if effect_id in ("multi_morph", "seamless_zoom"):
                self._control_panel.set_morph_items(
                    [Path(p).name for p in self._morph_paths],
                    max_items=self._active_multi_limit(),
                )
            can_render = (
                (self._processed_image is not None)
                or (not effect.requires_image())
                or self._typo_overlay_cfg.enabled
            )
            self._empty_overlay.setVisible(not can_render)
            self._export_btn.setEnabled(can_render)
            self._control_panel.set_typo_overlay_config(
                self._typo_overlay_cfg, active_effect_id=effect.effect_id
            )

    def _on_aspect_changed(self) -> None:
        preset = self._aspect_combo.currentData()
        self._viewport.set_aspect_preset(preset)

    def _on_intro_mode_changed(self) -> None:
        mode_id = int(self._intro_mode_combo.currentData())
        self._viewport.set_intro_mode(mode_id, replay=self._processed_image is not None)
        if self._media_player is not None and self._audio_track is not None and self._processed_image is not None:
            self._media_player.setPosition(0)
            if self._viewport.is_playing():
                self._media_player.play()

    def _on_play_toggled(self, playing: bool) -> None:
        self._viewport.set_playing(playing)
        self._play_btn.setText("Duraklat" if playing else "Oynat")
        if self._media_player is not None and self._audio_track is not None:
            if playing:
                self._media_player.play()
            else:
                self._media_player.pause()

    def _on_replay_intro(self) -> None:
        self._viewport.replay_intro()
        if self._media_player is not None and self._audio_track is not None:
            self._media_player.setPosition(0)
            if self._viewport.is_playing():
                self._media_player.play()

    def _on_reset_effect(self) -> None:
        effect = self._viewport.reset_active_effect_params()
        if effect is not None:
            self._control_panel.bind_effect(effect)

    # ------------------------------------------------------------------
    # JSON Preset Yönetimi
    # ------------------------------------------------------------------
    def _refresh_presets(self, select_path: str | None = None) -> None:
        items = [(name, str(path)) for name, path in self._preset_manager.list_presets()]
        self._control_panel.set_preset_list(items, select_path=select_path)

    def _on_save_preset(self) -> None:
        if self._viewport.renderer is None:
            return
        effect = self._viewport.renderer.active_effect
        default_name = f"{effect.display_name} Preset"
        name, ok = QInputDialog.getText(
            self,
            "Preset Kaydet",
            "Preset adı:",
            text=default_name,
        )
        if not ok or not name.strip():
            return

        preset = PresetData(
            name=name.strip(),
            effect_id=effect.effect_id,
            effect_params=effect.export_params(),
            bg_mode=self._control_panel.current_bg_mode().value,
            brightness_threshold=self._control_panel.current_brightness_threshold(),
            point_count=self._control_panel.current_point_count(),
            aspect_preset=self._viewport.aspect_preset,
            intro_mode=self._viewport.intro_mode,
            auto_sway=self._viewport.auto_sway,
            code_overlay=self._viewport.code_overlay,
            typo_overlay=(
                self._typo_overlay_cfg.to_dict() if self._typo_overlay_cfg.enabled else None
            ),
        )
        saved_path = self._preset_manager.save_preset(preset)
        self._refresh_presets(select_path=str(saved_path))
        self._status_msg.setText(f"Preset kaydedildi: {preset.name} ({saved_path.name})")

    def _on_load_preset(self, path_str: str) -> None:
        if self._viewport.renderer is None:
            return
        try:
            preset = self._preset_manager.load_preset(path_str)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Preset Yükleme Hatası", str(exc))
            return

        # 1. Kadraj oranını ve Intro modunu uygula
        aspect_idx = self._aspect_combo.findData(preset.aspect_preset)
        if aspect_idx >= 0:
            self._aspect_combo.setCurrentIndex(aspect_idx)
        intro_idx = self._intro_mode_combo.findData(preset.intro_mode)
        if intro_idx >= 0:
            self._intro_mode_combo.blockSignals(True)
            self._intro_mode_combo.setCurrentIndex(intro_idx)
            self._intro_mode_combo.blockSignals(False)
            self._viewport.set_intro_mode(preset.intro_mode, replay=False)
        self._sway_btn.setChecked(preset.auto_sway)
        self._code_overlay_btn.setChecked(preset.code_overlay)
        ov_cfg = TypographyOverlayConfig.from_dict(preset.typo_overlay)
        self._typo_overlay_cfg = ov_cfg
        self._typo_overlay_btn.blockSignals(True)
        self._typo_overlay_btn.setChecked(ov_cfg.enabled)
        self._typo_overlay_btn.blockSignals(False)
        self._viewport.set_typo_overlay(ov_cfg)

        # 2. Efekti seç ve parametreleri yükle
        fx_idx = self._effect_combo.findData(preset.effect_id)
        if fx_idx >= 0:
            self._effect_combo.blockSignals(True)
            self._effect_combo.setCurrentIndex(fx_idx)
            self._effect_combo.blockSignals(False)
            effect = self._viewport.set_active_effect(preset.effect_id)
            if effect is not None:
                effect.import_params(preset.effect_params)
                self._control_panel.bind_effect(effect)
                self._control_panel.set_typo_overlay_config(ov_cfg, active_effect_id=effect.effect_id)
                can_render = (
                    (self._processed_image is not None)
                    or (not effect.requires_image())
                    or ov_cfg.enabled
                )
                self._empty_overlay.setVisible(not can_render)
                self._export_btn.setEnabled(can_render)
                self._viewport.update()

        # 3. Arka plan ve örnekleme ayarlarını uygula
        try:
            bg_mode = BackgroundMode(preset.bg_mode)
        except ValueError:
            bg_mode = BackgroundMode.SMART_SUBJECT
        self._control_panel.set_image_controls(
            bg_mode, preset.brightness_threshold, preset.point_count
        )
        if self._current_image_path is not None:
            self._trigger_image_processing(replay_intro=False)

        self._status_msg.setText(f"Preset yüklendi: {preset.name}")

    def _on_delete_preset(self, path_str: str) -> None:
        if self._preset_manager.delete_preset(path_str):
            self._refresh_presets()
            self._status_msg.setText("Preset silindi.")

    def _open_export_dialog(self) -> None:
        if self._viewport.renderer is None:
            return
        effect = self._viewport.renderer.active_effect
        if self._processed_image is None and effect.requires_image():
            return
        rec_dur: Optional[float] = None
        morph_imgs: Optional[list[ProcessedImage]] = None
        tunnel_imgs: Optional[list[ProcessedImage]] = None
        tunnel_portals: Optional[dict[int, tuple[float, float]]] = None
        if isinstance(effect, MultiImageMorphEffect) and len(self._morph_images) >= 2:
            morph_imgs = self._morph_images[:5]
            rec_dur = effect.total_cycle_duration()
        elif isinstance(effect, SeamlessZoomTunnelEffect):
            tunnel_imgs = (
                self._morph_images[:MAX_TUNNEL_IMAGES]
                if len(self._morph_images) >= 2
                else ([self._processed_image] if self._processed_image is not None else None)
            )
            tunnel_portals = effect.export_manual_portals()
            rec_dur = effect.total_cycle_duration()
        elif isinstance(effect, TypographyFXEffect):
            rec_dur = effect.total_cycle_duration()
        elif self._audio_track is not None:
            rec_dur = min(15.0, max(4.0, self._audio_track.duration))

        dlg = ExportDialog(
            image=self._processed_image,
            effect_id=effect.effect_id,
            effect_params=effect.export_params(),
            camera=self._viewport.get_camera_copy(),
            aspect_preset=self._viewport.aspect_preset,
            current_time=self._viewport.current_time,
            current_intro=self._viewport.current_intro,
            intro_mode=self._viewport.intro_mode,
            code_overlay=self._viewport.code_overlay,
            morph_images=morph_imgs,
            tunnel_images=tunnel_imgs,
            tunnel_manual_portals=tunnel_portals,
            recommended_duration=rec_dur,
            audio_track=self._audio_track,
            audio_sensitivity=self._control_panel.current_audio_sensitivity(),
            typo_overlay=self._typo_overlay_cfg.copy() if self._typo_overlay_cfg.enabled else None,
            parent=self,
        )
        dlg.exec()

    def _open_batch_export_dialog(self) -> None:
        if self._viewport.renderer is None:
            return
        effect = self._viewport.renderer.active_effect
        dlg = BatchExportDialog(
            preset_manager=self._preset_manager,
            current_image=self._processed_image,
            active_effect_id=effect.effect_id,
            active_effect_params=effect.export_params(),
            camera=self._viewport.get_camera_copy(),
            aspect_preset=self._viewport.aspect_preset,
            bg_mode=self._control_panel.current_bg_mode(),
            brightness_threshold=self._control_panel.current_brightness_threshold(),
            point_count=self._control_panel.current_point_count(),
            intro_mode=self._viewport.intro_mode,
            code_overlay=self._viewport.code_overlay,
            typo_overlay=self._typo_overlay_cfg.copy(),
            audio_track=self._audio_track,
            audio_sensitivity=self._control_panel.current_audio_sensitivity(),
            parent=self,
        )
        dlg.exec()

    # ------------------------------------------------------------------
    # Katman Kompozitörü (Üst Tipografi/Logo) & SVG Sürükle-Bırak
    # ------------------------------------------------------------------
    def _on_typo_overlay_toggled(self, enabled: bool) -> None:
        self._typo_overlay_cfg.enabled = bool(enabled)
        active_id = str(self._effect_combo.currentData() or "")
        self._control_panel.set_typo_overlay_config(
            self._typo_overlay_cfg, active_effect_id=active_id
        )
        self._viewport.set_typo_overlay(self._typo_overlay_cfg)
        if enabled:
            self._empty_overlay.setVisible(False)
            self._export_btn.setEnabled(True)
            if active_id == "typography_fx":
                self._status_msg.setText(
                    "Katman Kompozitörü hazır — başka bir arka plan efektine geçince üst metin/logo katmanı görünür."
                )
            else:
                self._status_msg.setText("Üst Metin / Logo katmanı aktif edildi (Export'a dahil).")
        else:
            self._status_msg.setText("Üst Metin / Logo katmanı kapatıldı.")

    def _on_typo_overlay_changed(self, cfg: TypographyOverlayConfig) -> None:
        self._typo_overlay_cfg = cfg.copy()
        self._typo_overlay_cfg.enabled = self._typo_overlay_btn.isChecked()
        self._viewport.set_typo_overlay(self._typo_overlay_cfg)

    def load_svg_logo(self, path: str) -> None:
        """Sürüklenip bırakılan .svg vektör logosunu doğrudan Typography FX içinde açar."""
        resolved = str(Path(path).resolve())
        if not Path(resolved).is_file():
            return
        fx_idx = self._effect_combo.findData("typography_fx")
        if fx_idx >= 0:
            self._effect_combo.setCurrentIndex(fx_idx)
        if self._viewport.renderer is not None:
            effect = self._viewport.renderer.active_effect
            if isinstance(effect, TypographyFXEffect):
                effect.set_param("logo_path", resolved)
                effect.set_param("source_mode", "logo")
                if str(effect.get_param("sub_mode", "")) == "text_morph":
                    effect.set_param("sub_mode", "glass_chrome")
                self._control_panel.bind_effect(effect)
                self._empty_overlay.setVisible(False)
                self._export_btn.setEnabled(True)
                self._viewport.update()
                self._status_msg.setText(
                    f"SVG logo yüklendi: {Path(resolved).name} — 12 GPU stilini doğrudan uygulayabilirsiniz."
                )

    # ------------------------------------------------------------------
    # Çoklu Görsel Yönetimi (Morph: 2–5, Seamless Zoom Tunnel: 2–10)
    # ------------------------------------------------------------------
    def _is_tunnel_active(self) -> bool:
        return self._effect_combo.currentData() == "seamless_zoom"

    def _active_multi_limit(self) -> int:
        return MAX_TUNNEL_IMAGES if self._is_tunnel_active() else 5

    def _open_morph_add_dialog(self) -> None:
        max_items = self._active_multi_limit()
        remaining = max(0, max_items - len(self._morph_paths))
        if remaining == 0:
            QMessageBox.information(
                self, "Sınır", f"Bu efekte en fazla {max_items} görsel eklenebilir."
            )
            return
        start_dir = (
            str(Path(self._current_image_path).parent)
            if self._current_image_path
            else str(Path.home())
        )
        title = (
            f"Zoom Tunnel İçin Fotoğraflar Seç (En fazla {max_items})"
            if self._is_tunnel_active()
            else "Morph İçin Görseller Seç (En fazla 5)"
        )
        chosen, _ = QFileDialog.getOpenFileNames(
            self,
            title,
            start_dir,
            "Görseller (*.jpg *.jpeg *.png *.webp);;Tüm Dosyalar (*)",
        )
        if not chosen:
            return
        valid = [str(Path(p).resolve()) for p in chosen if ImageProcessor.is_supported_file(p)]
        if not valid:
            return
        self._morph_paths = (self._morph_paths + valid)[:max_items]
        self._sync_morph_ui_and_process(replay_intro=True)

    def load_morph_files(self, paths: list[str]) -> None:
        valid = [str(Path(p).resolve()) for p in paths if ImageProcessor.is_supported_file(p)]
        if not valid:
            return
        if self._is_tunnel_active():
            self._morph_paths = valid[:MAX_TUNNEL_IMAGES]
        else:
            self._morph_paths = valid[:5]
            # Otomatik Çoklu Geçiş (Morphing) efektine geç
            fx_idx = self._effect_combo.findData("multi_morph")
            if fx_idx >= 0:
                self._effect_combo.setCurrentIndex(fx_idx)
        self._current_image_path = self._morph_paths[0]
        self._sync_morph_ui_and_process(replay_intro=True)

    def _on_morph_remove(self, row: int) -> None:
        if 0 <= row < len(self._morph_paths):
            self._morph_paths.pop(row)
            self._sync_morph_ui_and_process(replay_intro=False)

    def _on_morph_move(self, row: int, delta: int) -> None:
        target = row + delta
        if 0 <= row < len(self._morph_paths) and 0 <= target < len(self._morph_paths):
            self._morph_paths[row], self._morph_paths[target] = (
                self._morph_paths[target],
                self._morph_paths[row],
            )
            self._sync_morph_ui_and_process(replay_intro=False, select_row=target)

    def _sync_morph_ui_and_process(
        self, replay_intro: bool, select_row: int = -1
    ) -> None:
        self._control_panel.set_morph_items(
            [Path(p).name for p in self._morph_paths],
            selected_row=select_row,
            max_items=self._active_multi_limit(),
        )
        if not self._morph_paths:
            self._morph_images.clear()
            return
        self._current_image_path = self._morph_paths[0]
        self._trigger_morph_processing(replay_intro=replay_intro)

    def _trigger_morph_processing(self, replay_intro: bool) -> None:
        if not self._morph_paths:
            return
        self._morph_request_counter += 1
        req_id = self._morph_request_counter
        worker = MultiImageProcessWorker(
            processor=self._processor,
            paths=self._morph_paths,
            bg_mode=self._control_panel.current_bg_mode(),
            brightness_threshold=self._control_panel.current_brightness_threshold(),
            point_count=self._control_panel.current_point_count(),
            request_id=req_id,
            label="Tünel görseli" if self._is_tunnel_active() else "Morph görseli",
            parent=self,
        )
        worker.status_changed.connect(
            lambda txt, rid=req_id: self._on_morph_worker_status(txt, rid)
        )
        worker.completed.connect(
            lambda imgs, rid, r_intro=replay_intro: self._on_morph_processed(imgs, rid, r_intro)
        )
        worker.failed.connect(self._on_morph_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._active_workers.append(worker)
        worker.start()

    def _on_morph_worker_status(self, text: str, req_id: int) -> None:
        if req_id == self._morph_request_counter:
            self._control_panel.set_status_text(text)
            self._status_msg.setText(text)

    def _on_morph_processed(
        self, images: list[ProcessedImage], req_id: int, replay_intro: bool
    ) -> None:
        if req_id != self._morph_request_counter or not images:
            return
        self._morph_images = images
        self._processed_image = images[0]
        self._empty_overlay.setVisible(False)
        self._export_btn.setEnabled(True)
        self._viewport.set_processed_image(images[0], replay_intro=False)
        self._viewport.set_morph_images(images[:5], replay_intro=replay_intro and not self._is_tunnel_active())
        self._viewport.set_tunnel_images(
            images[:MAX_TUNNEL_IMAGES], replay_intro=replay_intro and self._is_tunnel_active()
        )

        pts_str = f"{images[0].point_count:,}".replace(",", ".")
        if self._is_tunnel_active():
            self._control_panel.set_status_text(
                f"Zoom Tunnel hazır • {len(images)} fotoğraf • CIELAB portalları hesaplandı"
            )
            self._status_msg.setText(
                f"Seamless Zoom Tunnel hazır: {len(images)} fotoğraf yüklendi ve akıllı portallar bulundu."
            )
        else:
            self._control_panel.set_status_text(
                f"Morph hazır • {len(images)} görsel • {pts_str} sabit parçacık"
            )
            self._status_msg.setText(
                f"Çoklu Geçiş hazır: {len(images)} görsel yüklendi ({pts_str} parçacık)."
            )

    def _on_tunnel_auto_sort(self) -> None:
        """Görselleri CIELAB renk uyumuna göre en yumuşak geçiş sırasına dizer."""
        if len(self._morph_images) < 2 or len(self._morph_images) != len(self._morph_paths):
            return
        loop = True
        old_portals: dict[int, tuple[float, float]] = {}
        if self._viewport.renderer is not None:
            tfx = self._viewport.renderer.effects.get("seamless_zoom")
            if isinstance(tfx, SeamlessZoomTunnelEffect):
                loop = bool(tfx.get_param("loop_tunnel", True))
                old_portals = tfx.export_manual_portals()

        order = auto_sort_images_by_cielab(self._morph_images, loop=loop)
        self._morph_paths = [self._morph_paths[i] for i in order]
        self._morph_images = [self._morph_images[i] for i in order]
        self._current_image_path = self._morph_paths[0]
        self._processed_image = self._morph_images[0]

        # Manuel portal noktalarını yeni sıraya taşı
        remapped_portals: dict[int, tuple[float, float]] = {}
        for new_idx, old_idx in enumerate(order):
            if old_idx in old_portals:
                remapped_portals[new_idx] = old_portals[old_idx]

        self._control_panel.set_morph_items(
            [Path(p).name for p in self._morph_paths],
            selected_row=0,
            max_items=self._active_multi_limit(),
        )
        self._viewport.set_processed_image(self._morph_images[0], replay_intro=False)
        self._viewport.set_morph_images(self._morph_images[:5], replay_intro=False)
        self._viewport.set_tunnel_images(
            self._morph_images[:MAX_TUNNEL_IMAGES],
            replay_intro=True,
            manual_portals=remapped_portals,
        )
        self._control_panel.set_status_text(
            f"CIELAB Auto-Sort tamamlandı • {len(self._morph_images)} fotoğraf sıralandı"
        )
        self._status_msg.setText(
            "Renk Uyumuna Göre Sırala (Auto-Sort): CIELAB uzayında en akıcı geçiş sırası uygulandı."
        )

    def _on_tunnel_reset_portals(self) -> None:
        self._viewport.reset_tunnel_manual_portals()
        self._status_msg.setText("Tüm portal noktaları akıllı otomatik (CIELAB) konuma sıfırlandı.")

    def _on_tunnel_portal_picked(self, stage_idx: int, u_img: float, v_img: float) -> None:
        px = int(round(u_img * 100.0))
        py = int(round((1.0 - v_img) * 100.0))
        self._status_msg.setText(
            f"Fotoğraf #{stage_idx + 1} manuel portal noktası ayarlandı: ({px}%, {py}%)"
        )

    def _on_morph_failed(self, err: str, req_id: int) -> None:
        if req_id != self._morph_request_counter:
            return
        self._status_msg.setText(f"Morph işleme hatası: {err}")
        QMessageBox.critical(self, "Morph Hatası", err)

    def _on_morph_scrub_start(self) -> None:
        self._viewport.set_morph_manual_progress(
            self._control_panel._morph_timeline_slider.value() / 1000.0
        )

    def _on_morph_scrub_end(self) -> None:
        self._viewport.set_morph_manual_progress(None)

    # ------------------------------------------------------------------
    # Faz 3: Ses Tepkisi (AudioReactive FFT + QMediaPlayer)
    # ------------------------------------------------------------------
    def _open_audio_dialog(self) -> None:
        start_dir = (
            str(Path(self._audio_track.source_path).parent)
            if self._audio_track
            else str(Path.home())
        )
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Ses Dosyası Seç (MP3 / WAV)",
            start_dir,
            "Ses Dosyaları (*.mp3 *.wav *.ogg *.flac *.m4a *.aac);;Tüm Dosyalar (*)",
        )
        if chosen:
            self.load_audio_file(chosen)

    def load_audio_file(self, path: str) -> None:
        if not AudioAnalyzer.is_supported_audio(path):
            QMessageBox.warning(
                self,
                "Desteklenmeyen Ses",
                "Lütfen .mp3, .wav, .ogg, .flac veya .m4a ses dosyası seçin.",
            )
            return
        self._control_panel.set_audio_info("Ses FFT analizi yapılıyor...", loaded=False)
        self._status_msg.setText(f"Ses analiz ediliyor: {Path(path).name}...")
        worker = AudioAnalyzeWorker(path, parent=self)
        worker.completed.connect(self._on_audio_analyzed)
        worker.failed.connect(self._on_audio_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._active_workers.append(worker)
        worker.start()

    def _audio_player_time_sec(self) -> Optional[float]:
        if self._media_player is None:
            return None
        from PySide6.QtMultimedia import QMediaPlayer

        if self._media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            return float(self._media_player.position()) / 1000.0
        return None

    def _on_audio_analyzed(self, track: AudioTrackData) -> None:
        self._audio_track = track
        mins = int(track.duration // 60)
        secs = int(track.duration % 60)
        self._control_panel.set_audio_info(
            f"{track.filename} • {mins:02d}:{secs:02d} (FFT hazır)", loaded=True
        )
        self._status_msg.setText(
            f"Ses yüklendi: {track.filename} ({mins:02d}:{secs:02d}) — Bas/Mid/Tiz aktif."
        )
        self._viewport.set_audio_track(track, time_provider=self._audio_player_time_sec)
        self._viewport.set_audio_sensitivity(self._control_panel.current_audio_sensitivity())

        if self._media_player is not None:
            self._media_player.setSource(QUrl.fromLocalFile(track.source_path))
            if self._viewport.is_playing():
                self._media_player.play()

    def _on_audio_failed(self, err: str) -> None:
        self._control_panel.set_audio_info("Ses yüklenemedi", loaded=False)
        self._status_msg.setText(f"Ses hatası: {err}")
        QMessageBox.critical(self, "Ses Analiz Hatası", err)

    def _on_audio_mute_toggled(self, muted: bool) -> None:
        if self._audio_output is not None:
            self._audio_output.setMuted(muted)

    def _clear_audio(self) -> None:
        self._audio_track = None
        if self._media_player is not None:
            self._media_player.stop()
            self._media_player.setSource(QUrl())
        self._viewport.set_audio_track(None)
        self._control_panel.set_audio_info("Ses yüklü değil (sürükleyip bırakabilirsiniz)", loaded=False)
        self._status_msg.setText("Ses parçası kaldırıldı.")

    # ------------------------------------------------------------------
    # Canlı Mikrofon / Sistem Sesi Reaktifliği
    # ------------------------------------------------------------------
    def _refresh_live_audio_sources(self) -> None:
        self._live_audio_sources = discover_live_audio_sources()
        self._control_panel.set_live_audio_sources(self._live_audio_sources)

    def _on_live_audio_toggled(self, enabled: bool, source_id: str) -> None:
        if not enabled:
            self._live_audio.stop()
            self._viewport.set_live_audio_provider(None)
            self._control_panel.set_live_audio_active(False)
            if self._audio_track is None:
                self._control_panel.set_audio_info("Canlı ses durduruldu", loaded=False)
            self._status_msg.setText("Canlı mikrofon / sistem sesi dinleme durduruldu.")
            return

        selected: Optional[LiveAudioSourceEntry] = None
        for entry in self._live_audio_sources:
            if entry.source_id == source_id:
                selected = entry
                break
        if selected is None and self._live_audio_sources:
            selected = self._live_audio_sources[0]
        if selected is None:
            self._control_panel.set_live_audio_active(False)
            self._status_msg.setText("Canlı ses yakalamak için giriş cihazı bulunamadı.")
            return

        # Dosya çalınıyorsa çakışmaması için duraklat
        if self._media_player is not None:
            self._media_player.pause()

        ok, msg = self._live_audio.start(selected)
        if ok:
            self._viewport.set_audio_sensitivity(self._control_panel.current_audio_sensitivity())
            self._viewport.set_live_audio_provider(self._live_audio.sample_levels)
            self._control_panel.set_live_audio_active(True)
            self._control_panel.set_audio_info(msg, loaded=False)
            self._status_msg.setText(f"{msg} — Tüm efektler canlı sese tepki veriyor.")
        else:
            self._viewport.set_live_audio_provider(None)
            self._control_panel.set_live_audio_active(False)
            self._control_panel.set_audio_info(msg, loaded=False)
            self._status_msg.setText(msg)

    # ------------------------------------------------------------------
    # Pencere Seviyesinde Sürükle-Bırak ve Güvenli Kapanış
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    if (
                        ImageProcessor.is_supported_file(local)
                        or AudioAnalyzer.is_supported_audio(local)
                        or local.lower().endswith(".svg")
                    ):
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            images: list[str] = []
            audios: list[str] = []
            svgs: list[str] = []
            for url in event.mimeData().urls():
                if not url.isLocalFile():
                    continue
                local = url.toLocalFile()
                if local.lower().endswith(".svg"):
                    svgs.append(local)
                elif ImageProcessor.is_supported_file(local):
                    images.append(local)
                elif AudioAnalyzer.is_supported_audio(local):
                    audios.append(local)
            if svgs:
                self.load_svg_logo(svgs[0])
            if audios:
                self.load_audio_file(audios[0])
            if len(images) > 1:
                self.load_morph_files(images)
            elif len(images) == 1:
                self.load_image_file(images[0])
            if images or audios or svgs:
                event.acceptProposedAction()
                return
        event.ignore()

    def closeEvent(self, event) -> None:
        self._live_audio.stop()
        if self._media_player is not None:
            self._media_player.stop()
        for worker in list(self._active_workers):
            if worker.isRunning():
                worker.wait(3000)
        self._viewport.cleanup_gl()
        super().closeEvent(event)
