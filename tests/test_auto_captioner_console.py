"""
The Auto-Captioner's user-resizable console.

The console (the captioning run's output window) is a short (4-line)
read-only text edit by default; the thin grip strip under it is dragged
up/down to resize it to whatever height the user wants (never shorter than
2 lines), and the height is remembered in the `console_box_height` setting —
the same grip mechanism as the prompt box. The console and its grip share
one container that starts hidden; the first console output reveals both
together (the grip never dangles under nothing).
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QImage

from widgets.auto_captioner import (CONSOLE_DEFAULT_LINES, CONSOLE_MIN_LINES,
                                    AutoCaptioner)

from tests.helpers import (_drag_grip, _press_and_release,
                           _reference_height)


@pytest.fixture
def make_captioner_dock(qapp):
    """Build real `AutoCaptioner` docks (standalone — `None` for the image
    model/list, which the dock only stores).

    Teardown destroys each dock on the GUI thread via `deleteLater` plus an
    *explicit* delivery of the deferred-delete event (`processEvents()`
    never dispatches it in this PySide6 build) — the dock's slot connections
    form Python reference cycles (the same hazard the `make_captioner_form`
    fixture in `test_auto_captioner_prompt.py` documents). No worker
    subprocess is ever started (no captioning run is started), so nothing
    else to clean up.
    """
    created = []

    def _dock() -> AutoCaptioner:
        dock = AutoCaptioner(None, None)
        created.append(dock)
        return dock

    yield _dock
    for dock in created:
        dock.close()
        dock.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dock, QEvent.Type.DeferredDelete)


# --- Default state -----------------------------------------------------------

def test_console_starts_hidden(make_captioner_dock, settings):
    dock = make_captioner_dock()
    # The console and its grip share one hidden container until the first
    # console output.
    assert dock.console_box.isHidden()
    assert dock.console_text_edit.minimumHeight() == \
        _reference_height(CONSOLE_DEFAULT_LINES)
    # (Read without a type hint: `type=int` yields 0, not None, for a
    # missing key.)
    assert settings.value('console_box_height') is None


def test_first_output_reveals_the_console_and_its_grip(make_captioner_dock):
    dock = make_captioner_dock()
    dock.update_console_text_edit('Model loaded.')
    assert not dock.console_box.isHidden()
    # The grip comes with the console (it is never explicitly hidden itself;
    # before the reveal, its hidden container is what keeps it out of
    # sight).
    assert dock.console_resize_grip.isVisibleTo(dock.console_box)


def test_clear_console_resets_a_stale_replace_last_block_flag(make_captioner_dock):
    # Regression (B-W5): a run's last console message may be a bare
    # cursor-up ('\x1b[A'), which leaves the replace-last-block flag set;
    # a cleared console has no last block to replace, so clearing resets the
    # flag — a stale one cannot eat into the new run's output.
    dock = make_captioner_dock()
    dock.update_console_text_edit('Previous run output.')
    dock.update_console_text_edit('\x1b[A')
    assert dock.replace_last_console_text_edit_block is True
    dock._clear_console_text_edit()
    assert dock.console_text_edit.toPlainText() == ''
    assert dock.replace_last_console_text_edit_block is False
    # The next run's first message appends (it does not delete a block).
    dock.update_console_text_edit('New run output.')
    assert dock.console_text_edit.toPlainText() == 'New run output.'


# --- Dragging ----------------------------------------------------------------

def test_drag_down_grows_the_console_and_persists(make_captioner_dock, settings):
    dock = make_captioner_dock()
    start = dock.console_text_edit.minimumHeight()
    _drag_grip(dock.console_resize_grip, 40)
    assert dock.console_text_edit.minimumHeight() == start + 40
    assert settings.value('console_box_height', type=int) == start + 40


def test_drag_up_shrinks_the_console(make_captioner_dock, settings):
    dock = make_captioner_dock()
    start = dock.console_text_edit.minimumHeight()
    _drag_grip(dock.console_resize_grip, -20)
    assert dock.console_text_edit.minimumHeight() == start - 20
    assert settings.value('console_box_height', type=int) == start - 20


def test_drag_up_is_clamped_to_the_minimum(make_captioner_dock, settings):
    dock = make_captioner_dock()
    _drag_grip(dock.console_resize_grip, -10_000)
    assert dock.console_text_edit.minimumHeight() == \
        _reference_height(CONSOLE_MIN_LINES)
    assert settings.value('console_box_height', type=int) == \
        _reference_height(CONSOLE_MIN_LINES)


def test_a_plain_click_on_the_grip_is_harmless(make_captioner_dock, settings):
    dock = make_captioner_dock()
    start = dock.console_text_edit.minimumHeight()
    _press_and_release(dock.console_resize_grip)
    assert dock.console_text_edit.minimumHeight() == start
    assert settings.value('console_box_height', type=int) == start


# --- Persistence -------------------------------------------------------------

def test_saved_height_is_applied(make_captioner_dock, settings):
    saved = _reference_height(CONSOLE_DEFAULT_LINES) + 123
    settings.setValue('console_box_height', saved)
    dock = make_captioner_dock()
    assert dock.console_text_edit.minimumHeight() == saved


def test_saved_height_below_the_minimum_is_clamped(make_captioner_dock, settings):
    settings.setValue('console_box_height', 1)
    dock = make_captioner_dock()
    assert dock.console_text_edit.minimumHeight() == \
        _reference_height(CONSOLE_MIN_LINES)


def test_grip_paints_its_lines(make_captioner_dock):
    # The strip must be visible (the three centered grip lines), not an
    # empty 8-px sliver.
    dock = make_captioner_dock()
    grip = dock.console_resize_grip
    grip.resize(100, 8)
    blank = QImage(100, 8, QImage.Format.Format_ARGB32_Premultiplied)
    blank.fill(0)
    drawn = QImage(100, 8, QImage.Format.Format_ARGB32_Premultiplied)
    drawn.fill(0)
    grip.render(drawn)
    assert drawn != blank
