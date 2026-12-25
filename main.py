"""PixelBloom Studio giriş noktası — OpenGL 3.3 Core Profile güvenli başlatıcı."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow
from ui.theme import DARK_STYLESHEET


def configure_opengl_format() -> None:
    """QApplication öncesi OpenGL 3.3 Core Profile yapılandırması (Wayland/X11 uyumlu)."""
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    configure_opengl_format()

    app = QApplication(args)
    app.setApplicationName("MKC's PixelBloom Studio")
    app.setOrganizationName("MKC")
    logo_path = Path(__file__).resolve().parent / "MKCsPixelBloomStudiosLogo.jpeg"
    if logo_path.is_file():
        app.setWindowIcon(QIcon(str(logo_path)))
    app.setStyleSheet(DARK_STYLESHEET)

    initial_image: str | None = None
    if len(args) > 1 and Path(args[1]).is_file():
        initial_image = args[1]

    window = MainWindow(initial_image=initial_image)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
