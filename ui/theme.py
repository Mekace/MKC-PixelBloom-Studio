"""PixelBloom Studio teması — Space Black (#0B0C10), Burnt Orange (#CC5500 / #E06214), Mellow White (#F2EDE4)."""

from pathlib import Path

_CHEVRON_PATH = (Path(__file__).resolve().parent / "chevron_down.svg").as_posix()

DARK_STYLESHEET = (
    """
* {
    font-family: "Inter", "Cantarell", "Noto Sans", "Segoe UI", sans-serif;
    font-size: 12.5px;
    color: #F2EDE4;
}

QMainWindow, QDialog {
    background-color: #0B0C10;
}

QWidget#TopBar {
    background-color: #12141A;
    border-bottom: 1px solid #222631;
}

QWidget#ControlPanelContainer {
    background-color: #12141A;
    border-left: 1px solid #222631;
}

QWidget#ViewportFrame {
    background-color: #0B0C10;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: transparent;
}

QLabel#AppTitle {
    font-size: 14px;
    font-weight: 700;
    color: #F2EDE4;
    letter-spacing: 0.4px;
}

QLabel#SectionTitle {
    font-size: 11px;
    font-weight: 700;
    color: #E06214;
    letter-spacing: 0.9px;
    padding-top: 4px;
    padding-bottom: 2px;
}

QLabel#ParamLabel {
    color: #E6DFD3;
    font-size: 12px;
}

QLabel#ParamValue {
    color: #F27A2E;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11.5px;
    font-weight: 600;
}

QLabel#MutedHint {
    color: #ACA69A;
    font-size: 11px;
}

QLabel#StatusPill {
    background-color: #181B23;
    border: 1px solid #2A2F3D;
    border-radius: 6px;
    padding: 5px 9px;
    color: #E6DFD3;
    font-size: 11.5px;
}

QFrame#Divider {
    background-color: #222631;
    max-height: 1px;
    min-height: 1px;
}

QPushButton {
    background-color: #181B23;
    border: 1px solid #2A2F3D;
    border-radius: 6px;
    padding: 6px 12px;
    color: #F2EDE4;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #202430;
    border-color: #CC5500;
}

QPushButton:pressed {
    background-color: #14171F;
}

QPushButton:checked {
    background-color: #2B1A10;
    border-color: #E06214;
    color: #F7C7A3;
}

QPushButton:disabled {
    background-color: #14161D;
    border-color: #20232D;
    color: #635F58;
}

QPushButton#PrimaryButton {
    background-color: #CC5500;
    border: 1px solid #E06214;
    color: #F2EDE4;
    font-weight: 600;
}

QPushButton#PrimaryButton:hover {
    background-color: #DF610C;
    border-color: #F27A2E;
}

QPushButton#PrimaryButton:pressed {
    background-color: #B24900;
}

QPushButton#GhostButton {
    background-color: transparent;
    border: 1px solid #282D3A;
    color: #ACA69A;
    padding: 4px 9px;
    font-size: 11.5px;
}

QPushButton#GhostButton:hover {
    background-color: #1B1F29;
    border-color: #CC5500;
    color: #F2EDE4;
}

QComboBox {
    background-color: #181B23;
    border: 1px solid #2A2F3D;
    border-radius: 6px;
    padding: 5px 10px;
    min-height: 20px;
    color: #F2EDE4;
}

QComboBox:hover {
    border-color: #CC5500;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid #262A36;
}

QComboBox::down-arrow {
    image: url("__CHEVRON_PATH__");
    width: 11px;
    height: 11px;
}

QComboBox QAbstractItemView {
    background-color: #14171F;
    border: 1px solid #2E3342;
    selection-background-color: #3A2010;
    selection-color: #F2EDE4;
    outline: none;
    padding: 3px;
}

QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #161921;
    border: 1px solid #2A2F3D;
    border-radius: 6px;
    padding: 5px 8px;
    color: #F2EDE4;
}

QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #E06214;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #252935;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #9E3F00, stop:1 #F27A2E);
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #F2EDE4;
    border: 2px solid #E06214;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #F58C45;
}

QSlider::handle:horizontal:disabled {
    background: #5C5852;
    border-color: #363A47;
}

QCheckBox {
    spacing: 8px;
    color: #E6DFD3;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #383E4F;
    background-color: #161921;
}

QCheckBox::indicator:checked {
    background-color: #CC5500;
    border-color: #F27A2E;
}

QProgressBar {
    background-color: #161921;
    border: 1px solid #2A2F3D;
    border-radius: 5px;
    text-align: center;
    height: 18px;
    color: #F2EDE4;
    font-size: 11px;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #9E3F00, stop:1 #F27A2E);
    border-radius: 4px;
}

QStatusBar {
    background-color: #0E1015;
    border-top: 1px solid #222631;
    color: #ACA69A;
    font-size: 11.5px;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #2A2F3D;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: #CC5500;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
""".replace("__CHEVRON_PATH__", _CHEVRON_PATH)
)
