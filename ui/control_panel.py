"""Sağ kontrol paneli: Arka plan temizleme kontrolleri ve efekt parametrelerinden otomatik slider üretici."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.image_processor import (
    DEFAULT_POINT_COUNT,
    MAX_POINT_COUNT,
    MIN_POINT_COUNT,
    BackgroundMode,
)
from core.live_audio import LiveAudioSourceEntry
from core.renderer import TypographyOverlayConfig
from core.text_processor import discover_system_fonts
from effects.base_effect import BaseEffect, ParamSpec
from effects.typography_fx import SUB_MODES as TYPO_SUB_MODES


class LabeledSlider(QWidget):
    """Başlık, canlı sayısal değer ve modern slider birleşimi."""

    value_changed = Signal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        step: float,
        default: float,
        decimals: int = 2,
        unit: str = "",
        tooltip: str = "",
        thousands_sep: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = max(1e-6, float(step))
        self._decimals = int(decimals)
        self._unit = unit
        self._thousands_sep = thousands_sep

        self._steps_count = max(1, int(round((self._max - self._min) / self._step)))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)

        self._title_lbl = QLabel(label)
        self._title_lbl.setObjectName("ParamLabel")
        self._value_lbl = QLabel("")
        self._value_lbl.setObjectName("ParamValue")
        self._value_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        header.addWidget(self._title_lbl)
        header.addStretch(1)
        header.addWidget(self._value_lbl)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, self._steps_count)
        self._slider.setSingleStep(1)
        self._slider.valueChanged.connect(self._on_slider_changed)

        layout.addLayout(header)
        layout.addWidget(self._slider)

        if tooltip:
            self.setToolTip(tooltip)

        self.set_value(default, emit=False)

    def _format_value(self, val: float) -> str:
        if self._decimals == 0:
            ival = int(round(val))
            txt = f"{ival:,}".replace(",", ".") if self._thousands_sep else f"{ival}"
        else:
            txt = f"{val:.{self._decimals}f}"
        return f"{txt} {self._unit}".strip()

    def _on_slider_changed(self, idx: int) -> None:
        val = self._min + idx * self._step
        val = max(self._min, min(self._max, val))
        self._value_lbl.setText(self._format_value(val))
        self.value_changed.emit(val)

    def value(self) -> float:
        idx = self._slider.value()
        return max(self._min, min(self._max, self._min + idx * self._step))

    def set_value(self, val: float, emit: bool = False) -> None:
        clamped = max(self._min, min(self._max, float(val)))
        idx = int(round((clamped - self._min) / self._step))
        self._slider.blockSignals(True)
        self._slider.setValue(idx)
        self._slider.blockSignals(False)
        self._value_lbl.setText(self._format_value(clamped))
        if emit:
            self.value_changed.emit(clamped)


class ControlPanel(QWidget):
    """Arka plan ayarları + aktif efektin dinamik parametre arayüzü."""

    image_settings_changed = Signal(object, float, int)  # (BackgroundMode, brightness_threshold, point_count)
    effect_param_changed = Signal(str, object)
    reset_effect_requested = Signal()
    preset_save_requested = Signal()
    preset_load_requested = Signal(str)
    preset_delete_requested = Signal(str)
    # Faz 3: Çoklu Geçiş (Morph) ve Ses Tepkisi (AudioReactive) sinyalleri
    morph_add_requested = Signal()
    morph_remove_requested = Signal(int)
    morph_move_requested = Signal(int, int)  # (from_index, delta)
    morph_scrub_started = Signal()
    morph_scrub_changed = Signal(float)
    morph_scrub_finished = Signal()
    morph_item_selected = Signal(int)
    tunnel_auto_sort_requested = Signal()
    tunnel_reset_portals_requested = Signal()
    audio_load_requested = Signal()
    audio_clear_requested = Signal()
    audio_mute_toggled = Signal(bool)
    audio_sensitivity_changed = Signal(float)
    live_audio_toggled = Signal(bool, str)       # (enabled, source_id)
    live_audio_refresh_requested = Signal()
    typo_overlay_changed = Signal(object)        # TypographyOverlayConfig

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ControlPanelContainer")
        self.setFixedWidth(320)

        self._param_widgets: dict[str, QWidget] = {}

        # CPU'yu yormamak için görsel yeniden işleme slider'larında hafif gecikme
        self._reprocess_timer = QTimer(self)
        self._reprocess_timer.setSingleShot(True)
        self._reprocess_timer.setInterval(120)
        self._reprocess_timer.timeout.connect(self._emit_image_settings)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)

        self._root_layout = QVBoxLayout(content)
        self._root_layout.setContentsMargins(16, 14, 16, 18)
        self._root_layout.setSpacing(10)

        # --- BÖLÜM 0: PRESETLER (JSON) ---
        preset_title = QLabel("PRESETLER")
        preset_title.setObjectName("SectionTitle")
        self._root_layout.addWidget(preset_title)

        self._preset_combo = QComboBox()
        self._preset_combo.setToolTip("Kaydedilmiş JSON preset'leri seçin.")
        self._root_layout.addWidget(self._preset_combo)

        preset_btn_row = QHBoxLayout()
        preset_btn_row.setContentsMargins(0, 0, 0, 2)
        preset_btn_row.setSpacing(6)

        self._preset_load_btn = QPushButton("Yükle")
        self._preset_load_btn.setToolTip("Seçili preset ayarlarını mevcut görsele uygula")
        self._preset_load_btn.clicked.connect(self._on_preset_load_clicked)

        self._preset_save_btn = QPushButton("Kaydet")
        self._preset_save_btn.setObjectName("PrimaryButton")
        self._preset_save_btn.setToolTip("Aktif efekt ve tüm slider ayarlarını JSON preset olarak kaydet")
        self._preset_save_btn.clicked.connect(self.preset_save_requested.emit)

        self._preset_del_btn = QPushButton("Sil")
        self._preset_del_btn.setObjectName("GhostButton")
        self._preset_del_btn.setToolTip("Seçili preset dosyasını sil")
        self._preset_del_btn.clicked.connect(self._on_preset_delete_clicked)

        preset_btn_row.addWidget(self._preset_load_btn, 1)
        preset_btn_row.addWidget(self._preset_save_btn, 1)
        preset_btn_row.addWidget(self._preset_del_btn)
        self._root_layout.addLayout(preset_btn_row)

        preset_div = QFrame()
        preset_div.setObjectName("Divider")
        self._root_layout.addWidget(preset_div)

        # --- BÖLÜM 1: ARKA PLAN & ÖRNEKLEME ---
        bg_title = QLabel("ARKA PLAN & ÖRNEKLEME")
        bg_title.setObjectName("SectionTitle")
        self._root_layout.addWidget(bg_title)

        mode_lbl = QLabel("Arka Plan Temizleme Modu")
        mode_lbl.setObjectName("ParamLabel")
        self._root_layout.addWidget(mode_lbl)

        self._bg_mode_combo = QComboBox()
        self._bg_mode_combo.addItem("Akıllı Özne Ayırma (Önerilen)", BackgroundMode.SMART_SUBJECT.value)
        self._bg_mode_combo.addItem("Parlaklık Eşiği (Manuel)", BackgroundMode.BRIGHTNESS.value)
        self._bg_mode_combo.addItem("Otomatik (AI - rembg)", BackgroundMode.AI_REMBG.value)
        self._bg_mode_combo.currentIndexChanged.connect(self._on_bg_mode_changed)
        self._root_layout.addWidget(self._bg_mode_combo)

        self._threshold_slider = LabeledSlider(
            label="Parlaklık Eşiği",
            min_val=0.0,
            max_val=0.75,
            step=0.01,
            default=0.14,
            decimals=2,
            tooltip="Bu parlaklık değerinin altındaki koyu arka plan pikselleri filtrelenir.",
        )
        self._threshold_slider.value_changed.connect(self._schedule_reprocess)
        self._threshold_slider.setVisible(False)
        self._root_layout.addWidget(self._threshold_slider)

        self._density_slider = LabeledSlider(
            label="Parçacık Yoğunluğu",
            min_val=MIN_POINT_COUNT,
            max_val=MAX_POINT_COUNT,
            step=5_000,
            default=DEFAULT_POINT_COUNT,
            decimals=0,
            thousands_sep=True,
            tooltip="Görselden örneklenen 2.5D parçacık sayısı (20.000 - 120.000).",
        )
        self._density_slider.value_changed.connect(self._schedule_reprocess)
        self._root_layout.addWidget(self._density_slider)

        self._bg_status_pill = QLabel("Görsel bekleniyor...")
        self._bg_status_pill.setObjectName("StatusPill")
        self._bg_status_pill.setWordWrap(True)
        self._root_layout.addWidget(self._bg_status_pill)

        divider = QFrame()
        divider.setObjectName("Divider")
        self._root_layout.addWidget(divider)

        # --- BÖLÜM 2A: ÇOKLU GÖRSEL LİSTESİ & ZAMAN ÇİZELGESİ (Morph & Seamless Zoom Tunnel) ---
        self._morph_section = QWidget()
        m_lay = QVBoxLayout(self._morph_section)
        m_lay.setContentsMargins(0, 2, 0, 4)
        m_lay.setSpacing(7)

        self._morph_title_lbl = QLabel("ÇOKLU GEÇİŞ (MORPH) & ZAMAN ÇİZELGESİ")
        self._morph_title_lbl.setObjectName("SectionTitle")
        m_lay.addWidget(self._morph_title_lbl)

        self._morph_hint_lbl = QLabel("2–5 görsel ekleyin; aralarında 3B Curl Noise ile akıcı geçiş yapılır.")
        self._morph_hint_lbl.setObjectName("MutedHint")
        self._morph_hint_lbl.setWordWrap(True)
        m_lay.addWidget(self._morph_hint_lbl)

        self._morph_list = QListWidget()
        self._morph_list.setFixedHeight(104)
        self._morph_list.setStyleSheet(
            "QListWidget { background-color: #161921; border: 1px solid #2A2F3D; border-radius: 6px; padding: 3px; }"
            "QListWidget::item { padding: 3px 6px; border-radius: 4px; }"
            "QListWidget::item:selected { background-color: #3A2010; color: #F2EDE4; }"
        )
        self._morph_list.itemDoubleClicked.connect(
            lambda _item: self.morph_item_selected.emit(self._morph_list.currentRow())
        )
        m_lay.addWidget(self._morph_list)

        m_btns = QHBoxLayout()
        m_btns.setContentsMargins(0, 0, 0, 0)
        m_btns.setSpacing(5)
        self._morph_add_btn = QPushButton("+ Ekle")
        self._morph_add_btn.setObjectName("PrimaryButton")
        self._morph_add_btn.clicked.connect(self.morph_add_requested.emit)

        self._morph_up_btn = QPushButton("↑")
        self._morph_up_btn.setObjectName("GhostButton")
        self._morph_up_btn.setFixedWidth(30)
        self._morph_up_btn.clicked.connect(self._on_morph_move_up)

        self._morph_down_btn = QPushButton("↓")
        self._morph_down_btn.setObjectName("GhostButton")
        self._morph_down_btn.setFixedWidth(30)
        self._morph_down_btn.clicked.connect(self._on_morph_move_down)

        self._morph_del_btn = QPushButton("Sil")
        self._morph_del_btn.setObjectName("GhostButton")
        self._morph_del_btn.clicked.connect(self._on_morph_remove)

        m_btns.addWidget(self._morph_add_btn, 1)
        m_btns.addWidget(self._morph_up_btn)
        m_btns.addWidget(self._morph_down_btn)
        m_btns.addWidget(self._morph_del_btn)
        m_lay.addLayout(m_btns)

        # Seamless Zoom Tunnel özel araçları (Auto-Sort + Portal bilgisi & sıfırlama)
        self._tunnel_tools = QWidget()
        tt_lay = QVBoxLayout(self._tunnel_tools)
        tt_lay.setContentsMargins(0, 2, 0, 2)
        tt_lay.setSpacing(6)

        self._auto_sort_btn = QPushButton("Renk Uyumuna Göre Sırala (Auto-Sort)")
        self._auto_sort_btn.setObjectName("PrimaryButton")
        self._auto_sort_btn.setToolTip(
            "Görsellerin baskın renk paletlerini CIELAB uzayında analiz edip en yumuşak geçiş sırasını otomatik hesaplar."
        )
        self._auto_sort_btn.clicked.connect(self.tunnel_auto_sort_requested.emit)
        tt_lay.addWidget(self._auto_sort_btn)

        portal_row = QHBoxLayout()
        portal_row.setContentsMargins(0, 0, 0, 0)
        portal_row.setSpacing(6)
        self._portal_info_pill = QLabel("Portal: Otomatik (CIELAB)")
        self._portal_info_pill.setObjectName("StatusPill")
        self._portal_info_pill.setWordWrap(True)
        self._reset_portals_btn = QPushButton("Sıfırla")
        self._reset_portals_btn.setObjectName("GhostButton")
        self._reset_portals_btn.setToolTip("Manuel seçilen tüm portal noktalarını akıllı otomatik moda sıfırla")
        self._reset_portals_btn.clicked.connect(self.tunnel_reset_portals_requested.emit)
        portal_row.addWidget(self._portal_info_pill, 1)
        portal_row.addWidget(self._reset_portals_btn)
        tt_lay.addLayout(portal_row)

        self._tunnel_tools.setVisible(False)
        m_lay.addWidget(self._tunnel_tools)

        tl_head = QHBoxLayout()
        tl_head.setContentsMargins(0, 2, 0, 0)
        tl_lbl = QLabel("Zaman Çizelgesi")
        tl_lbl.setObjectName("ParamLabel")
        self._morph_tl_val = QLabel("0.0 / 0.0 sn")
        self._morph_tl_val.setObjectName("ParamValue")
        tl_head.addWidget(tl_lbl)
        tl_head.addStretch(1)
        tl_head.addWidget(self._morph_tl_val)
        m_lay.addLayout(tl_head)

        self._morph_scrubbing = False
        self._morph_timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self._morph_timeline_slider.setRange(0, 1000)
        self._morph_timeline_slider.sliderPressed.connect(self._on_morph_scrub_start)
        self._morph_timeline_slider.sliderMoved.connect(
            lambda v: self.morph_scrub_changed.emit(float(v) / 1000.0)
        )
        self._morph_timeline_slider.sliderReleased.connect(self._on_morph_scrub_end)
        m_lay.addWidget(self._morph_timeline_slider)

        m_div = QFrame()
        m_div.setObjectName("Divider")
        m_lay.addWidget(m_div)

        self._morph_section.setVisible(False)
        self._root_layout.addWidget(self._morph_section)

        # --- BÖLÜM 2: DİNAMİK EFEKT PARAMETRELERİ ---
        fx_header = QHBoxLayout()
        fx_header.setContentsMargins(0, 2, 0, 0)
        self._fx_title_lbl = QLabel("EFEKT PARAMETRELERİ")
        self._fx_title_lbl.setObjectName("SectionTitle")

        self._reset_fx_btn = QPushButton("Sıfırla")
        self._reset_fx_btn.setObjectName("GhostButton")
        self._reset_fx_btn.clicked.connect(self.reset_effect_requested.emit)

        fx_header.addWidget(self._fx_title_lbl)
        fx_header.addStretch(1)
        fx_header.addWidget(self._reset_fx_btn)
        self._root_layout.addLayout(fx_header)

        self._fx_desc_lbl = QLabel("")
        self._fx_desc_lbl.setObjectName("MutedHint")
        self._fx_desc_lbl.setWordWrap(True)
        self._root_layout.addWidget(self._fx_desc_lbl)

        self._params_container = QWidget()
        self._params_layout = QVBoxLayout(self._params_container)
        self._params_layout.setContentsMargins(0, 2, 0, 0)
        self._params_layout.setSpacing(8)
        self._root_layout.addWidget(self._params_container)

        # --- BÖLÜM 3: KATMAN KOMPOZİTÖRÜ (ÜST METİN / SVG LOGO KATMANI) ---
        self._typo_overlay_cfg = TypographyOverlayConfig()
        self._typo_ov_section = QWidget()
        ov_lay = QVBoxLayout(self._typo_ov_section)
        ov_lay.setContentsMargins(0, 4, 0, 4)
        ov_lay.setSpacing(6)

        ov_div = QFrame()
        ov_div.setObjectName("Divider")
        ov_lay.addWidget(ov_div)

        ov_title = QLabel("KATMAN KOMPOZİTÖRÜ (ÜST METİN / LOGO)")
        ov_title.setObjectName("SectionTitle")
        ov_lay.addWidget(ov_title)

        ov_hint = QLabel("Aktif arka plan efektinin üstüne canlı GPU tipografi veya SVG/PNG logo bindirir.")
        ov_hint.setObjectName("MutedHint")
        ov_hint.setWordWrap(True)
        ov_lay.addWidget(ov_hint)

        self._ov_style_combo = QComboBox()
        for s_key, s_lbl in TYPO_SUB_MODES:
            self._ov_style_combo.addItem(s_lbl, s_key)
        idx_stay = self._ov_style_combo.findData(self._typo_overlay_cfg.sub_mode)
        if idx_stay >= 0:
            self._ov_style_combo.setCurrentIndex(idx_stay)
        self._ov_style_combo.currentIndexChanged.connect(self._emit_typo_overlay_changed)
        ov_lay.addWidget(self._ov_style_combo)

        self._ov_text_edit = QLineEdit(self._typo_overlay_cfg.text_content)
        self._ov_text_edit.setPlaceholderText("Üst katman yazısı (örn. PIXELBLOOM)")
        self._ov_text_timer = QTimer(self)
        self._ov_text_timer.setSingleShot(True)
        self._ov_text_timer.setInterval(180)
        self._ov_text_timer.timeout.connect(self._emit_typo_overlay_changed)
        self._ov_text_edit.textChanged.connect(self._ov_text_timer.start)
        ov_lay.addWidget(self._ov_text_edit)

        ov_logo_row = QHBoxLayout()
        ov_logo_row.setContentsMargins(0, 0, 0, 0)
        ov_logo_row.setSpacing(5)
        self._ov_logo_btn = QPushButton("Üst Katman SVG / PNG Logo...")
        self._ov_logo_btn.clicked.connect(self._pick_overlay_logo)
        self._ov_logo_clear_btn = QPushButton("×")
        self._ov_logo_clear_btn.setObjectName("GhostButton")
        self._ov_logo_clear_btn.setFixedWidth(28)
        self._ov_logo_clear_btn.setVisible(False)
        self._ov_logo_clear_btn.clicked.connect(self._clear_overlay_logo)
        ov_logo_row.addWidget(self._ov_logo_btn, 1)
        ov_logo_row.addWidget(self._ov_logo_clear_btn)
        ov_lay.addLayout(ov_logo_row)

        self._ov_scale_slider = LabeledSlider(
            label="Katman Ölçeği",
            min_val=0.25,
            max_val=1.40,
            step=0.02,
            default=self._typo_overlay_cfg.scale,
            decimals=2,
        )
        self._ov_scale_slider.value_changed.connect(lambda _v: self._emit_typo_overlay_changed())
        ov_lay.addWidget(self._ov_scale_slider)

        self._ov_y_slider = LabeledSlider(
            label="Dikey Konum (Y)",
            min_val=-0.75,
            max_val=0.75,
            step=0.02,
            default=self._typo_overlay_cfg.offset_y,
            decimals=2,
        )
        self._ov_y_slider.value_changed.connect(lambda _v: self._emit_typo_overlay_changed())
        ov_lay.addWidget(self._ov_y_slider)

        self._ov_opacity_slider = LabeledSlider(
            label="Opaklık / Parlaklık",
            min_val=0.20,
            max_val=1.35,
            step=0.05,
            default=self._typo_overlay_cfg.opacity,
            decimals=2,
        )
        self._ov_opacity_slider.value_changed.connect(lambda _v: self._emit_typo_overlay_changed())
        ov_lay.addWidget(self._ov_opacity_slider)

        self._ov_blend_combo = QComboBox()
        self._ov_blend_combo.addItem("Harmanlama: Net Ön Katman", "normal")
        self._ov_blend_combo.addItem("Harmanlama: Işıltılı Ekleme (Add)", "add")
        self._ov_blend_combo.currentIndexChanged.connect(self._emit_typo_overlay_changed)
        ov_lay.addWidget(self._ov_blend_combo)

        self._typo_ov_section.setVisible(False)
        self._root_layout.addWidget(self._typo_ov_section)

        # --- BÖLÜM 4: SES TEPKİSİ (AUDIO REACTIVE FFT & CANLI MİKROFON / SİSTEM SESİ) ---
        audio_div = QFrame()
        audio_div.setObjectName("Divider")
        self._root_layout.addWidget(audio_div)

        audio_title = QLabel("SES TEPKİSİ (AUDIO FFT)")
        audio_title.setObjectName("SectionTitle")
        self._root_layout.addWidget(audio_title)

        audio_btns = QHBoxLayout()
        audio_btns.setContentsMargins(0, 0, 0, 0)
        audio_btns.setSpacing(6)
        self._audio_load_btn = QPushButton("Ses Yükle (MP3/WAV)")
        self._audio_load_btn.clicked.connect(self.audio_load_requested.emit)
        self._audio_mute_btn = QPushButton("Ses")
        self._audio_mute_btn.setCheckable(True)
        self._audio_mute_btn.setChecked(True)
        self._audio_mute_btn.setFixedWidth(48)
        self._audio_mute_btn.setEnabled(False)
        self._audio_mute_btn.toggled.connect(lambda on: self.audio_mute_toggled.emit(not on))
        self._audio_clear_btn = QPushButton("×")
        self._audio_clear_btn.setObjectName("GhostButton")
        self._audio_clear_btn.setFixedWidth(28)
        self._audio_clear_btn.setEnabled(False)
        self._audio_clear_btn.clicked.connect(self.audio_clear_requested.emit)
        audio_btns.addWidget(self._audio_load_btn, 1)
        audio_btns.addWidget(self._audio_mute_btn)
        audio_btns.addWidget(self._audio_clear_btn)
        self._root_layout.addLayout(audio_btns)

        # Canlı Mikrofon / Sistem Sesi yakalama satırı
        live_src_row = QHBoxLayout()
        live_src_row.setContentsMargins(0, 2, 0, 0)
        live_src_row.setSpacing(5)
        self._live_audio_combo = QComboBox()
        self._live_audio_combo.setToolTip("Canlı ses tepkisi için Sistem Sesi (Monitor) veya Mikrofon seçin.")
        self._live_audio_refresh_btn = QPushButton("↻")
        self._live_audio_refresh_btn.setObjectName("GhostButton")
        self._live_audio_refresh_btn.setFixedWidth(28)
        self._live_audio_refresh_btn.setToolTip("Ses giriş cihazlarını yeniden tara")
        self._live_audio_refresh_btn.clicked.connect(self.live_audio_refresh_requested.emit)
        live_src_row.addWidget(self._live_audio_combo, 1)
        live_src_row.addWidget(self._live_audio_refresh_btn)
        self._root_layout.addLayout(live_src_row)

        self._live_audio_btn = QPushButton("Canlı Mikrofon / Sistem Sesi Dinle")
        self._live_audio_btn.setCheckable(True)
        self._live_audio_btn.setChecked(False)
        self._live_audio_btn.setToolTip(
            "Dosya yüklemeden bilgisayarınızda çalan müziğe veya mikrofona gerçek zamanlı 60 FPS tepki verin."
        )
        self._live_audio_btn.toggled.connect(self._on_live_audio_btn_toggled)
        self._root_layout.addWidget(self._live_audio_btn)

        self._audio_status_pill = QLabel("Ses yüklü değil (sürükleyip bırakabilirsiniz)")
        self._audio_status_pill.setObjectName("StatusPill")
        self._audio_status_pill.setWordWrap(True)
        self._root_layout.addWidget(self._audio_status_pill)

        self._audio_sens_slider = LabeledSlider(
            label="Ses Duyarlılığı",
            min_val=0.0,
            max_val=2.5,
            step=0.05,
            default=1.20,
            decimals=2,
            tooltip="FFT Bas/Mid/Tiz enerjilerinin shader tepki çarpanı.",
        )
        self._audio_sens_slider.value_changed.connect(self.audio_sensitivity_changed.emit)
        self._root_layout.addWidget(self._audio_sens_slider)

        # Mini canlı BAS / MİD / TİZ FFT çubukları
        self._bass_bar = self._make_meter_row("BAS", self._root_layout)
        self._mid_bar = self._make_meter_row("MİD", self._root_layout)
        self._treble_bar = self._make_meter_row("TİZ", self._root_layout)

        self._root_layout.addStretch(1)

    # ------------------------------------------------------------------
    # Arka Plan Kontrolleri
    # ------------------------------------------------------------------
    def current_bg_mode(self) -> BackgroundMode:
        raw = self._bg_mode_combo.currentData()
        return raw if isinstance(raw, BackgroundMode) else BackgroundMode(str(raw))

    def current_brightness_threshold(self) -> float:
        return float(self._threshold_slider.value())

    def current_point_count(self) -> int:
        return int(round(self._density_slider.value()))

    def set_status_text(self, text: str) -> None:
        self._bg_status_pill.setText(text)

    def set_image_controls(
        self, bg_mode: BackgroundMode, brightness_threshold: float, point_count: int
    ) -> None:
        """Preset yüklendiğinde arka plan ve yoğunluk kontrollerini sinyal döngüsü olmadan günceller."""
        idx = self._bg_mode_combo.findData(bg_mode.value)
        if idx >= 0:
            self._bg_mode_combo.blockSignals(True)
            self._bg_mode_combo.setCurrentIndex(idx)
            self._bg_mode_combo.blockSignals(False)
        self._threshold_slider.setVisible(bg_mode == BackgroundMode.BRIGHTNESS)
        self._threshold_slider.set_value(brightness_threshold, emit=False)
        self._density_slider.set_value(point_count, emit=False)

    def set_preset_list(self, presets: list[tuple[str, str]], select_path: str | None = None) -> None:
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        if not presets:
            self._preset_combo.addItem("Kayıtlı preset yok", None)
            self._preset_load_btn.setEnabled(False)
            self._preset_del_btn.setEnabled(False)
        else:
            for name, path_str in presets:
                self._preset_combo.addItem(name, path_str)
            self._preset_load_btn.setEnabled(True)
            self._preset_del_btn.setEnabled(True)
            if select_path:
                idx = self._preset_combo.findData(select_path)
                if idx >= 0:
                    self._preset_combo.setCurrentIndex(idx)
        self._preset_combo.blockSignals(False)

    def _on_preset_load_clicked(self) -> None:
        path = self._preset_combo.currentData()
        if path:
            self.preset_load_requested.emit(str(path))

    def _on_preset_delete_clicked(self) -> None:
        path = self._preset_combo.currentData()
        if path:
            self.preset_delete_requested.emit(str(path))

    def _on_bg_mode_changed(self) -> None:
        is_brightness = self.current_bg_mode() == BackgroundMode.BRIGHTNESS
        self._threshold_slider.setVisible(is_brightness)
        self._emit_image_settings()

    def _schedule_reprocess(self, _value: float) -> None:
        self._reprocess_timer.start()

    def _emit_image_settings(self) -> None:
        self.image_settings_changed.emit(
            self.current_bg_mode(),
            self.current_brightness_threshold(),
            self.current_point_count(),
        )

    # ------------------------------------------------------------------
    # Dinamik Efekt Parametre Oluşturucu
    # ------------------------------------------------------------------
    def bind_effect(self, effect: BaseEffect) -> None:
        """Seçili efektin ParamSpec listesinden tüm arayüz kontrollerini otomatik üretir."""
        self._fx_title_lbl.setText(f"EFEKT: {effect.display_name.upper()}")
        self._fx_desc_lbl.setText(effect.description)
        is_morph = effect.effect_id == "multi_morph"
        is_tunnel = effect.effect_id == "seamless_zoom"
        self._morph_section.setVisible(is_morph or is_tunnel)
        self._tunnel_tools.setVisible(is_tunnel)
        if is_tunnel:
            self._morph_title_lbl.setText("SEAMLESS ZOOM TUNNEL (2–10 FOTOĞRAF)")
            self._morph_hint_lbl.setText(
                "2–10 fotoğraf ekleyin; çift tıklayarak fotoğrafa atlayıp Manuel modda ekrana tıklayarak portalı seçebilirsiniz."
            )
            self._morph_add_btn.setEnabled(self._morph_list.count() < 10)
            self._auto_sort_btn.setEnabled(self._morph_list.count() >= 2)
        elif is_morph:
            self._morph_title_lbl.setText("ÇOKLU GEÇİŞ (MORPH) & ZAMAN ÇİZELGESİ")
            self._morph_hint_lbl.setText(
                "2–5 görsel ekleyin; aralarında 3B Curl Noise ile akıcı geçiş yapılır."
            )
            self._morph_add_btn.setEnabled(self._morph_list.count() < 5)

        # Mevcut widget'ları temizle
        while self._params_layout.count():
            item = self._params_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._param_widgets.clear()

        for spec in effect.param_specs:
            widget = self._create_widget_for_spec(
                spec, effect.get_param(spec.key, spec.default), effect_id=effect.effect_id
            )
            self._params_layout.addWidget(widget)
            self._param_widgets[spec.key] = widget

        if effect.effect_id == "typography_fx":
            self._update_typography_visibility(
                sub_mode=str(effect.get_param("sub_mode", "text_morph")),
                color_mode=str(effect.get_param("color_mode", "gradient_2")),
                source_mode=str(effect.get_param("source_mode", "text")),
            )
        self._typo_ov_section.setVisible(
            self._typo_overlay_cfg.enabled and effect.effect_id != "typography_fx"
        )

    def _update_typography_visibility(
        self, sub_mode: str, color_mode: str, source_mode: str = "text"
    ) -> None:
        """Typography FX alt moduna, kaynak moduna (Metin/Logo) ve renk moduna göre kontrolleri dinamik gösterir."""
        styled_modes = {
            "plasma_aura",
            "glass_chrome",
            "holo_foil",
            "haze_rays",
            "halftone_inky",
            "silver_chrome",
            "acid_melt",
        }
        chrome_modes = {"glass_chrome", "holo_foil", "silver_chrome"}
        mode_specific: dict[str, set[str]] = {
            "particle_count": {"text_morph", "image_to_text"},
            "particle_size": {"text_morph", "image_to_text"},
            "image_morph_pattern": {"image_to_text"},
            "turbulence": {"text_morph", "image_to_text", "liquid_smoke", "plasma_aura"},
            "streak_length": {"kinetic_streaks"},
            "streak_angle": {"kinetic_streaks"},
            "glitch_strength": {"kinetic_streaks"},
            "flow_dir": {"liquid_smoke"},
            "dissolve_thresh": {"liquid_smoke"},
            "decode_dir": {"scramble_decode"},
            "crt_scanlines": {"scramble_decode"},
            "bevel_depth": chrome_modes,
            "ray_length": {"haze_rays", "halftone_inky"},
            "ray_angle": {"haze_rays"},
            "halftone_density": {"halftone_inky"},
            "melt_amount": {"acid_melt"},
            "light_speed": styled_modes,
            "grain_dust": {"plasma_aura", "glass_chrome", "holo_foil", "silver_chrome", "acid_melt"},
        }
        for key, allowed in mode_specific.items():
            w = self._param_widgets.get(key)
            if w is not None:
                w.setVisible(sub_mode in allowed)

        # Logo-only modda harf aralığı / satır aralığı / hizalama / font seçici gizlenir (font_size logo ölçeğini kontrol eder)
        show_text_controls = source_mode != "logo"
        for tkey in ("text_content", "font_path", "tracking", "line_spacing", "text_align"):
            tw = self._param_widgets.get(tkey)
            if tw is not None:
                tw.setVisible(show_text_controls)

        uses_custom_colors = sub_mode not in styled_modes
        w_cm = self._param_widgets.get("color_mode")
        w_c1 = self._param_widgets.get("color_primary")
        w_c2 = self._param_widgets.get("color_secondary")
        if w_cm is not None:
            w_cm.setVisible(uses_custom_colors)
        if w_c1 is not None:
            w_c1.setVisible(uses_custom_colors and color_mode != "image")
        if w_c2 is not None:
            w_c2.setVisible(uses_custom_colors and color_mode in ("gradient_2", "gradient_3"))

    def _create_widget_for_spec(
        self, spec: ParamSpec, current_value: Any, effect_id: str = ""
    ) -> QWidget:
        # Typography FX özel zengin kontrolleri: SVG/PNG logo yükleyici, çok satırlı metin, font seçici + yükle, renk seçici
        if effect_id == "typography_fx" and spec.key == "logo_path":
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 2, 0, 4)
            lay.setSpacing(4)
            lbl = QLabel("Vektör SVG / PNG Logo (Opsiyonel)")
            lbl.setObjectName("ParamLabel")
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(5)
            cur_p = str(current_value or "")
            pick_btn = QPushButton(
                f"Logo: {Path(cur_p).name[:22]}" if (cur_p and Path(cur_p).is_file()) else "SVG / PNG Logo Yükle..."
            )
            pick_btn.setToolTip("Vektör .svg veya şeffaf .png/.webp logo yükleyip tüm 12 GPU stilini uygulayın.")
            clr_btn = QPushButton("×")
            clr_btn.setObjectName("GhostButton")
            clr_btn.setFixedWidth(28)
            clr_btn.setVisible(bool(cur_p and Path(cur_p).is_file()))

            def _pick_logo(_checked=False, b=pick_btn, cb=clr_btn, k=spec.key) -> None:
                chosen, _ = QFileDialog.getOpenFileName(
                    self,
                    "SVG veya PNG Logo Seç",
                    str(Path.home()),
                    "Logolar (*.svg *.png *.webp *.jpg *.jpeg);;Tüm Dosyalar (*)",
                )
                if not chosen or not Path(chosen).is_file():
                    return
                b.setText(f"Logo: {Path(chosen).name[:22]}")
                cb.setVisible(True)
                self.effect_param_changed.emit(k, chosen)
                # Kaynak modu "text" ise kullanıcı logoyu hemen görsün diye otomatik "logo" yap
                sm_w = self._param_widgets.get("source_mode")
                sm_c = sm_w.findChild(QComboBox) if sm_w else None
                if sm_c is not None and str(sm_c.currentData()) == "text":
                    idx_l = sm_c.findData("logo")
                    if idx_l >= 0:
                        sm_c.setCurrentIndex(idx_l)

            def _clear_logo(_checked=False, b=pick_btn, cb=clr_btn, k=spec.key) -> None:
                b.setText("SVG / PNG Logo Yükle...")
                cb.setVisible(False)
                self.effect_param_changed.emit(k, "")
                sm_w = self._param_widgets.get("source_mode")
                sm_c = sm_w.findChild(QComboBox) if sm_w else None
                if sm_c is not None:
                    idx_t = sm_c.findData("text")
                    if idx_t >= 0:
                        sm_c.setCurrentIndex(idx_t)

            pick_btn.clicked.connect(_pick_logo)
            clr_btn.clicked.connect(_clear_logo)
            row.addWidget(pick_btn, 1)
            row.addWidget(clr_btn)
            lay.addWidget(lbl)
            lay.addLayout(row)
            return box

        if effect_id == "typography_fx" and spec.key == "text_content":
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 2, 0, 4)
            lay.setSpacing(4)
            lbl = QLabel("Metin Sahneleri (Her satır yeni cümle / blok için ---)")
            lbl.setObjectName("ParamLabel")
            lbl.setWordWrap(True)
            edit = QPlainTextEdit(str(current_value))
            edit.setFixedHeight(92)
            edit.setStyleSheet(
                "QPlainTextEdit { background-color: #161921; border: 1px solid #2A2F3D; "
                "border-radius: 6px; padding: 6px; color: #F2EDE4; font-size: 12px; }"
            )
            debounce = QTimer(edit)
            debounce.setSingleShot(True)
            debounce.setInterval(220)
            debounce.timeout.connect(
                lambda e=edit, k=spec.key: self.effect_param_changed.emit(k, e.toPlainText())
            )
            edit.textChanged.connect(debounce.start)
            lay.addWidget(lbl)
            lay.addWidget(edit)
            return box

        if effect_id == "typography_fx" and spec.key == "font_path":
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 2, 0, 4)
            lay.setSpacing(4)
            lbl = QLabel("Font Seçimi (UTF-8 / Türkçe)")
            lbl.setObjectName("ParamLabel")
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            combo = QComboBox()
            cur_path = str(current_value or "")
            fonts = discover_system_fonts()
            found_cur = False
            for fe in fonts:
                combo.addItem(fe.name, fe.path)
                if cur_path and fe.path == cur_path:
                    found_cur = True
            if cur_path and not found_cur and Path(cur_path).is_file():
                combo.insertItem(0, f"Özel: {Path(cur_path).stem}", cur_path)
            idx = combo.findData(cur_path)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(
                lambda _i, c=combo, k=spec.key: self.effect_param_changed.emit(k, str(c.currentData() or ""))
            )

            load_btn = QPushButton("Font Yükle")
            load_btn.setToolTip("Dışarıdan özel .ttf veya .otf font dosyası seç")

            def _pick_font(_checked=False, c=combo, k=spec.key) -> None:
                chosen, _ = QFileDialog.getOpenFileName(
                    self,
                    "Font Dosyası Seç (.ttf / .otf)",
                    str(Path.home()),
                    "Font Dosyaları (*.ttf *.otf *.TTF *.OTF);;Tüm Dosyalar (*)",
                )
                if not chosen or not Path(chosen).is_file():
                    return
                existing = c.findData(chosen)
                if existing < 0:
                    c.insertItem(0, f"Özel: {Path(chosen).stem}", chosen)
                    c.setCurrentIndex(0)
                else:
                    c.setCurrentIndex(existing)
                self.effect_param_changed.emit(k, chosen)

            load_btn.clicked.connect(_pick_font)
            row.addWidget(combo, 1)
            row.addWidget(load_btn)
            lay.addWidget(lbl)
            lay.addLayout(row)
            return box

        if effect_id == "typography_fx" and spec.key in ("color_primary", "color_secondary"):
            box = QWidget()
            lay = QHBoxLayout(box)
            lay.setContentsMargins(0, 2, 0, 4)
            lay.setSpacing(8)
            lbl = QLabel(spec.label)
            lbl.setObjectName("ParamLabel")
            btn = QPushButton(str(current_value).upper())
            btn.setFixedWidth(104)
            state_hex = [str(current_value).upper()]

            def _style_swatch(hx: str, b=btn) -> None:
                col = QColor(hx)
                lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue() if col.isValid() else 128
                fg = "#0B0C10" if lum > 140 else "#F2EDE4"
                b.setText(hx.upper())
                b.setStyleSheet(
                    f"QPushButton {{ background-color: {hx}; color: {fg}; border: 1px solid #3A4052; "
                    f"border-radius: 6px; padding: 4px 8px; font-weight: 600; }}"
                )

            _style_swatch(state_hex[0])

            def _pick_color(_checked=False, k=spec.key) -> None:
                chosen = QColorDialog.getColor(QColor(state_hex[0]), self, f"{spec.label} Seç")
                if chosen.isValid():
                    hx = chosen.name().upper()
                    state_hex[0] = hx
                    _style_swatch(hx)
                    self.effect_param_changed.emit(k, hx)

            btn.clicked.connect(_pick_color)
            lay.addWidget(lbl, 1)
            lay.addWidget(btn)
            return box

        if spec.param_type in ("float", "int"):
            slider = LabeledSlider(
                label=spec.label,
                min_val=spec.min_val,
                max_val=spec.max_val,
                step=spec.step,
                default=float(current_value),
                decimals=0 if spec.param_type == "int" else spec.decimals,
                unit=spec.unit,
                tooltip=spec.tooltip,
                thousands_sep=(spec.max_val >= 10_000),
            )
            if spec.param_type == "int":
                slider.value_changed.connect(
                    lambda v, k=spec.key: self.effect_param_changed.emit(k, int(round(v)))
                )
            else:
                slider.value_changed.connect(
                    lambda v, k=spec.key: self.effect_param_changed.emit(k, float(v))
                )
            return slider

        if spec.param_type == "bool":
            chk = QCheckBox(spec.label)
            chk.setChecked(bool(current_value))
            if spec.tooltip:
                chk.setToolTip(spec.tooltip)
            chk.toggled.connect(lambda v, k=spec.key: self.effect_param_changed.emit(k, bool(v)))
            return chk

        if spec.param_type == "choice":
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 2, 0, 4)
            lay.setSpacing(4)
            lbl = QLabel(spec.label)
            lbl.setObjectName("ParamLabel")
            combo = QComboBox()
            for val, display in spec.choices:
                combo.addItem(display, val)
            idx = combo.findData(current_value)
            if idx >= 0:
                combo.setCurrentIndex(idx)

            def _on_choice_changed(_i: int, c=combo, k=spec.key, eid=effect_id) -> None:
                val = c.currentData()
                self.effect_param_changed.emit(k, val)
                if eid == "typography_fx" and k in ("sub_mode", "color_mode", "source_mode"):
                    sub_w = self._param_widgets.get("sub_mode")
                    col_w = self._param_widgets.get("color_mode")
                    src_w = self._param_widgets.get("source_mode")
                    sub_c = sub_w.findChild(QComboBox) if sub_w else None
                    col_c = col_w.findChild(QComboBox) if col_w else None
                    src_c = src_w.findChild(QComboBox) if src_w else None
                    self._update_typography_visibility(
                        sub_mode=str(sub_c.currentData() if sub_c else "text_morph"),
                        color_mode=str(col_c.currentData() if col_c else "gradient_2"),
                        source_mode=str(src_c.currentData() if src_c else "text"),
                    )

            combo.currentIndexChanged.connect(_on_choice_changed)
            lay.addWidget(lbl)
            lay.addWidget(combo)
            return box

        # text (Faz 2 TextCloud vb. için hazır)
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 2, 0, 4)
        lay.setSpacing(4)
        lbl = QLabel(spec.label)
        lbl.setObjectName("ParamLabel")
        edit = QLineEdit(str(current_value))
        edit.textChanged.connect(lambda txt, k=spec.key: self.effect_param_changed.emit(k, txt))
        lay.addWidget(lbl)
        lay.addWidget(edit)
        return box

    # ------------------------------------------------------------------
    # Çoklu Geçiş (Morph) ve Ses Tepkisi Yardımcıları
    # ------------------------------------------------------------------
    @staticmethod
    def _make_meter_row(name: str, parent_layout: QVBoxLayout) -> QProgressBar:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        lbl = QLabel(name)
        lbl.setObjectName("MutedHint")
        lbl.setFixedWidth(28)
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(7)
        row.addWidget(lbl)
        row.addWidget(bar, 1)
        parent_layout.addLayout(row)
        return bar

    def set_morph_items(
        self, names: list[str], selected_row: int = -1, max_items: int = 5
    ) -> None:
        self._morph_list.clear()
        for idx, name in enumerate(names, start=1):
            self._morph_list.addItem(f"{idx}. {name}")
        if 0 <= selected_row < len(names):
            self._morph_list.setCurrentRow(selected_row)
        self._morph_add_btn.setEnabled(len(names) < max_items)
        self._auto_sort_btn.setEnabled(len(names) >= 2)

    def update_tunnel_portal_info(
        self, stage_idx: int, u: float, v: float, is_manual: bool, manual_mode: bool
    ) -> None:
        px = int(round(u * 100.0))
        py = int(round((1.0 - v) * 100.0))
        if manual_mode:
            tag = "Manuel" if is_manual else "Tıklayarak seç"
        else:
            tag = "Otomatik CIELAB"
        self._portal_info_pill.setText(f"Portal #{stage_idx + 1}: ({px}%, {py}%) • {tag}")

    def update_morph_timeline(
        self, idx_a: int, idx_b: int, morph_t: float, norm: float, total_dur: float
    ) -> None:
        cur_s = norm * total_dur
        if idx_a == idx_b:
            stage_txt = f"#{idx_a + 1}"
        elif morph_t > 0.01:
            stage_txt = f"#{idx_a + 1}→#{idx_b + 1}"
        else:
            stage_txt = f"#{idx_a + 1}"
        self._morph_tl_val.setText(f"{stage_txt} • {cur_s:.1f}/{total_dur:.1f} sn")
        if not self._morph_scrubbing:
            self._morph_timeline_slider.blockSignals(True)
            self._morph_timeline_slider.setValue(int(round(max(0.0, min(1.0, norm)) * 1000)))
            self._morph_timeline_slider.blockSignals(False)

    def _on_morph_remove(self) -> None:
        row = self._morph_list.currentRow()
        if row >= 0:
            self.morph_remove_requested.emit(row)

    def _on_morph_move_up(self) -> None:
        row = self._morph_list.currentRow()
        if row > 0:
            self.morph_move_requested.emit(row, -1)

    def _on_morph_move_down(self) -> None:
        row = self._morph_list.currentRow()
        if 0 <= row < self._morph_list.count() - 1:
            self.morph_move_requested.emit(row, 1)

    def _on_morph_scrub_start(self) -> None:
        self._morph_scrubbing = True
        self.morph_scrub_started.emit()

    def _on_morph_scrub_end(self) -> None:
        self._morph_scrubbing = False
        self.morph_scrub_finished.emit()

    def set_audio_info(self, text: str, loaded: bool) -> None:
        self._audio_status_pill.setText(text)
        self._audio_mute_btn.setEnabled(loaded)
        self._audio_clear_btn.setEnabled(loaded)
        if not loaded:
            self.update_audio_meters(0.0, 0.0, 0.0)

    def current_audio_sensitivity(self) -> float:
        return float(self._audio_sens_slider.value())

    def update_audio_meters(self, bass: float, mid: float, treble: float) -> None:
        self._bass_bar.setValue(int(max(0.0, min(1.0, bass)) * 100))
        self._mid_bar.setValue(int(max(0.0, min(1.0, mid)) * 100))
        self._treble_bar.setValue(int(max(0.0, min(1.0, treble)) * 100))

    # ------------------------------------------------------------------
    # Canlı Mikrofon / Sistem Sesi & Katman Kompozitörü Yardımcıları
    # ------------------------------------------------------------------
    def set_live_audio_sources(self, sources: list[LiveAudioSourceEntry]) -> None:
        prev_id = str(self._live_audio_combo.currentData() or "")
        self._live_audio_combo.blockSignals(True)
        self._live_audio_combo.clear()
        if not sources:
            self._live_audio_combo.addItem("Canlı ses cihazı bulunamadı", "")
            self._live_audio_btn.setEnabled(False)
        else:
            for src in sources:
                self._live_audio_combo.addItem(src.label, src.source_id)
            self._live_audio_btn.setEnabled(True)
            idx = self._live_audio_combo.findData(prev_id)
            if idx >= 0:
                self._live_audio_combo.setCurrentIndex(idx)
        self._live_audio_combo.blockSignals(False)

    def set_live_audio_active(self, active: bool) -> None:
        self._live_audio_btn.blockSignals(True)
        self._live_audio_btn.setChecked(active)
        self._live_audio_btn.setText(
            "● Canlı Ses Aktif (Durdur)" if active else "Canlı Mikrofon / Sistem Sesi Dinle"
        )
        self._live_audio_btn.blockSignals(False)

    def _on_live_audio_btn_toggled(self, checked: bool) -> None:
        src_id = str(self._live_audio_combo.currentData() or "")
        self._live_audio_btn.setText(
            "● Canlı Ses Aktif (Durdur)" if checked else "Canlı Mikrofon / Sistem Sesi Dinle"
        )
        self.live_audio_toggled.emit(bool(checked), src_id)

    def set_typo_overlay_config(
        self, cfg: TypographyOverlayConfig, active_effect_id: str = ""
    ) -> None:
        """Katman Kompozitörü arayüzünü verilen yapılandırmayla senkronlar."""
        self._typo_overlay_cfg = cfg.copy()
        self._typo_ov_section.setVisible(
            bool(cfg.enabled) and active_effect_id != "typography_fx"
        )
        self._ov_style_combo.blockSignals(True)
        idx = self._ov_style_combo.findData(cfg.sub_mode)
        if idx >= 0:
            self._ov_style_combo.setCurrentIndex(idx)
        self._ov_style_combo.blockSignals(False)

        self._ov_text_edit.blockSignals(True)
        self._ov_text_edit.setText(cfg.text_content)
        self._ov_text_edit.blockSignals(False)

        has_logo = bool(cfg.logo_path and Path(cfg.logo_path).is_file())
        self._ov_logo_btn.setText(
            f"Logo: {Path(cfg.logo_path).name[:22]}" if has_logo else "Üst Katman SVG / PNG Logo..."
        )
        self._ov_logo_clear_btn.setVisible(has_logo)

        self._ov_scale_slider.set_value(cfg.scale, emit=False)
        self._ov_y_slider.set_value(cfg.offset_y, emit=False)
        self._ov_opacity_slider.set_value(cfg.opacity, emit=False)

        self._ov_blend_combo.blockSignals(True)
        b_idx = self._ov_blend_combo.findData(cfg.blend_mode)
        if b_idx >= 0:
            self._ov_blend_combo.setCurrentIndex(b_idx)
        self._ov_blend_combo.blockSignals(False)

    def _pick_overlay_logo(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Üst Katman İçin SVG / PNG Logo Seç",
            str(Path.home()),
            "Logolar (*.svg *.png *.webp *.jpg *.jpeg);;Tüm Dosyalar (*)",
        )
        if not chosen or not Path(chosen).is_file():
            return
        self._typo_overlay_cfg.logo_path = chosen
        self._typo_overlay_cfg.source_mode = "logo"
        self._ov_logo_btn.setText(f"Logo: {Path(chosen).name[:22]}")
        self._ov_logo_clear_btn.setVisible(True)
        self._emit_typo_overlay_changed()

    def _clear_overlay_logo(self) -> None:
        self._typo_overlay_cfg.logo_path = ""
        self._typo_overlay_cfg.source_mode = "text"
        self._ov_logo_btn.setText("Üst Katman SVG / PNG Logo...")
        self._ov_logo_clear_btn.setVisible(False)
        self._emit_typo_overlay_changed()

    def _emit_typo_overlay_changed(self) -> None:
        self._typo_overlay_cfg.sub_mode = str(self._ov_style_combo.currentData() or "glass_chrome")
        self._typo_overlay_cfg.text_content = self._ov_text_edit.text().strip() or "PIXELBLOOM"
        self._typo_overlay_cfg.scale = float(self._ov_scale_slider.value())
        self._typo_overlay_cfg.offset_y = float(self._ov_y_slider.value())
        self._typo_overlay_cfg.opacity = float(self._ov_opacity_slider.value())
        self._typo_overlay_cfg.blend_mode = str(self._ov_blend_combo.currentData() or "normal")
        self.typo_overlay_changed.emit(self._typo_overlay_cfg.copy())
