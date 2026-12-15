"""
Test-only helpers (never imported by the app).

The image factories always create real, decodable files (the app's load and
pHash paths decode them), and the "distinct" images use random pixels: the
database is keyed by content hash, so byte-identical images from different
tests (or from a prior run) would silently share a record and no-op.

The resize-grip helpers simulate drags on the Auto-Captioner's
drag-to-resize grip strips — the prompt box and the console share the one
grip class (`TextResizeGrip`).
"""
import os
from pathlib import Path

from PIL import Image as PilImage
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QPoint, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QPlainTextEdit

from widgets.auto_captioner import TextResizeGrip, set_text_edit_height


def make_image(path: Path, *, random: bool = True, size=(64, 48),
               color=(200, 30, 60), image_format: str = 'PNG') -> Path:
    """Create a real image file at `path`.

    `random` (the default) fills the pixels with `os.urandom` bytes so every
    file has unique content; otherwise a solid color.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if random:
        image = PilImage.frombytes('RGB', size,
                                   os.urandom(size[0] * size[1] * 3))
    else:
        image = PilImage.new('RGB', size, color)
    image.save(path, format=image_format)
    return path


def make_duplicate(source: Path, destination: Path) -> Path:
    """A byte-identical copy of `source` at `destination`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())
    return destination


def _reference_height(line_count: int) -> int:
    """The fixed height `set_text_edit_height` gives a fresh box of
    `line_count` lines — the same formula the grip boxes use, so the
    expected heights stay correct if that formula changes. A fixed height
    reads back as the widget's minimum height (there is no `fixedHeight()`
    getter)."""
    sample = QPlainTextEdit()
    set_text_edit_height(sample, line_count)
    return sample.minimumHeight()


def _drag_grip(grip: TextResizeGrip, dy: int):
    """Simulate a left-button drag on the grip: press at its center, move
    the cursor by `dy` pixels in global Y (in 1-px steps), release.

    The events are sent straight to the grip instead of being routed
    through a window's hit test, so the drag logic is exercised
    deterministically offscreen (the grip's `grabMouse` keeps the grip
    receiving the moves in real use).
    """
    local = QPointF(grip.width() / 2, grip.height() / 2)
    # Keep the running position as a QPointF: this PySide6 build has no
    # `QPoint + QPointF` operator.
    global_pos = QPointF(
        grip.mapToGlobal(QPoint(int(local.x()), int(local.y()))))
    press = QMouseEvent(QEvent.Type.MouseButtonPress, local, global_pos,
                        Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, press)
    step = 1 if dy >= 0 else -1
    for i in range(1, abs(dy) + 1):
        position = global_pos + QPointF(0, step * i)
        move = QMouseEvent(QEvent.Type.MouseMove, local, position,
                           Qt.MouseButton.NoButton,
                           Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier)
        QCoreApplication.sendEvent(grip, move)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, local,
                          global_pos + QPointF(0, dy),
                          Qt.MouseButton.LeftButton,
                          Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, release)


def _press_and_release(grip: TextResizeGrip):
    """A plain click on the grip (press + release, no move)."""
    local = QPointF(grip.width() / 2, grip.height() / 2)
    global_pos = grip.mapToGlobal(QPoint(int(local.x()), int(local.y())))
    press = QMouseEvent(QEvent.Type.MouseButtonPress, local, global_pos,
                        Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, press)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, local, global_pos,
                          Qt.MouseButton.LeftButton,
                          Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, release)
