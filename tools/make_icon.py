"""Application icon: hermes/gui/icons/hermes.ico built from the SVG files next to it.

Sizes 16-32 px come from hermes_small.svg (no orbits, thicker lines - the full icon is illegible
at those sizes), 48-256 px from hermes.svg. Used for the .exe icon (build/hermes.spec) and the
window (hermes/__main__.py).

Usage:  python tools/make_icon.py
"""

import io
import sys
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QBuffer, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ICONS = Path(__file__).resolve().parents[1] / "hermes" / "gui" / "icons"
SMALL, LARGE = (16, 24, 32), (48, 64, 128, 256)


def render(svg, size):
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(str(svg)).render(p)
    p.end()
    buf = QBuffer()
    buf.open(QBuffer.ReadWrite)
    img.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data())))


def main():
    QGuiApplication(sys.argv)
    images = [render(ICONS / "hermes_small.svg", s) for s in SMALL] + [render(ICONS / "hermes.svg", s) for s in LARGE]
    images[-1].save(ICONS / "hermes.ico", sizes=[(s, s) for s in SMALL + LARGE], append_images=images[:-1])
    print(f"Zapisano {ICONS / 'hermes.ico'}")


if __name__ == "__main__":
    main()
