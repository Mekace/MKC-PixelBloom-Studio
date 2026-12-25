"""Sağ kontrol paneli: Arka plan temizleme kontrolleri ve efekt parametrelerinden otomatik slider üretici."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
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
from effects.base_effect import BaseEffect, ParamSpec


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
    audio_load_requested = Signal()
    audio_clear_requested = Signal()
    audio_mute_toggled = Signal(bool)
    audio_sensitivity_changed = Signal(float)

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

        # --- BÖLÜM 2A: ÇOKLU GEÇİŞ (MORPH) GÖRSELLERİ & ZAMAN ÇİZELGESİ (Morph seçiliyken üstte görünür) ---
        self._morph_section = QWidget()
        m_lay = QVBoxLayout(self._morph_section)
        m_lay.setContentsMargins(0, 2, 0, 4)
        m_lay.setSpacing(7)

        m_title = QLabel("ÇOKLU GEÇİŞ (MORPH) & ZAMAN ÇİZELGESİ")
        m_title.setObjectName("SectionTitle")
        m_lay.addWidget(m_title)

        m_hint = QLabel("2–5 görsel ekleyin; aralarında 3B Curl Noise ile akıcı geçiş yapılır.")
        m_hint.setObjectName("MutedHint")
        m_hint.setWordWrap(True)
        m_lay.addWidget(m_hint)

        self._morph_list = QListWidget()
        self._morph_list.setFixedHeight(92)
        self._morph_list.setStyleSheet(
            "QListWidget { background-color: #161921; border: 1px solid #2A2F3D; border-radius: 6px; padding: 3px; }"
            "QListWidget::item { padding: 3px 6px; border-radius: 4px; }"
            "QListWidget::item:selected { background-color: #3A2010; color: #F2EDE4; }"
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

        # --- BÖLÜM 4: SES TEPKİSİ (AUDIO REACTIVE FFT) ---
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
        self._morph_section.setVisible(effect.effect_id == "multi_morph")

        # Mevcut widget'ları temizle
        while self._params_layout.count():
            item = self._params_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._param_widgets.clear()

        for spec in effect.param_specs:
            widget = self._create_widget_for_spec(spec, effect.get_param(spec.key, spec.default))
            self._params_layout.addWidget(widget)
            self._param_widgets[spec.key] = widget

    def _create_widget_for_spec(self, spec: ParamSpec, current_value: Any) -> QWidget:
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
            combo.currentIndexChanged.connect(
                lambda _i, c=combo, k=spec.key: self.effect_param_changed.emit(k, c.currentData())
            )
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

    def set_morph_items(self, names: list[str], selected_row: int = -1) -> None:
        self._morph_list.clear()
        for idx, name in enumerate(names, start=1):
            self._morph_list.addItem(f"{idx}. {name}")
        if 0 <= selected_row < len(names):
            self._morph_list.setCurrentRow(selected_row)
        self._morph_add_btn.setEnabled(len(names) < 5)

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
