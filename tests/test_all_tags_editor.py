"""
The All Tags dock widget and its wiring to the main window:

- the tag count label (`'filtered / total Tags'`) and the proxy filter
  (case-insensitive substring, `\\?`/`\\*` wildcard escaping)
- the sort combo boxes driving `sort_tags` (frequency / name / length,
  ascending / descending)
- the "Tag click action" modes: FILTER_IMAGES (the default: extended
  selection, `image_list_filter_requested` on selection change, the
  window's `tag:"..."` filter-text construction and escaping) and
  ADD_TO_SELECTED (single selection, `tag_addition_requested` on mouse
  press, the window's `add_tags` on the selected images)
- Delete/Backspace: the confirmation question wording (the <10 and >=10
  branches) and the end-to-end `delete_tags` path (in-memory tags, the
  counter recount, the image-list filter clear and the disk save)
- `copy_selected_tags_to_clipboard` (separator-joined, row-ordered)
- the deferred-view-reset flush wiring: every interaction with the All
  Tags pane applies the captioning run's deferred reset
- the inline-rename wiring: `TagCounterModel.setData` ->
  `tags_renaming_requested` -> `rename_tags` + the image-list filter clear
- the "Clear Image List Filter" button

The model-level counter behavior (`count_tags`, `apply_tag_delta`, the
defer/flush mechanics, `setData`'s own dialog) is covered by
`test_tag_counter.py`; this file uses the real window and focuses on the
widget and signal wiring around it.
"""
from pathlib import Path

from PySide6.QtCore import (QEvent, QItemSelectionModel, QPoint, QPointF,
                            Qt)
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QAbstractItemView, QMessageBox

import models.tag_counter_model as tag_counter_model_module
import widgets.all_tags_editor as all_tags_editor_module
from tests.helpers import make_image

FILTER_IMAGES = 'Filter images for tag'
ADD_TO_SELECTED = 'Add tag to selected images'


# --- Helpers ------------------------------------------------------------------

def _seed_tags(directory: Path, name: str, tags: list[str]):
    """Write an image and its `.txt` caption file (tags, no description)."""
    make_image(directory / f'{name}.png')
    (directory / f'{name}.txt').write_text(
        ', '.join(tags) + '\n\n', encoding='utf-8')


def _load_standard_window(load_window_images):
    """Three images giving the tag counts zeta:3, alpha:2, mid:1 — all
    frequency, name and length orders are unambiguous with this set."""
    return load_window_images(
        lambda d: [
            _seed_tags(d, n, tags)
            for n, tags in [('a', ['zeta']),
                            ('b', ['alpha', 'zeta']),
                            ('c', ['alpha', 'zeta', 'mid'])]
        ])


def _tag_rows(window) -> list[str]:
    proxy = window.all_tags_editor.all_tags_list.model()
    return [proxy.index(row, 0).data(Qt.ItemDataRole.EditRole)
            for row in range(proxy.rowCount())]


def _select_tag_rows(window, rows: list[int]):
    view = window.all_tags_editor.all_tags_list
    proxy = view.model()
    for row in rows:
        view.selectionModel().select(
            proxy.index(row, 0), QItemSelectionModel.SelectionFlag.Select)


def _select_image_rows(window, rows: list[int]):
    view = window.image_list.list_view
    proxy = window.proxy_image_list_model
    view.set_current_image_index(proxy.index(rows[0], 0))
    for row in rows[1:]:
        view.selectionModel().select(
            proxy.index(row, 0), QItemSelectionModel.SelectionFlag.Select)


def _disk_tags(window, name: str, tmp_path: Path):
    """Wait for the batch save and read the image's tags back from the
    storage backend (`load_window_images` loads `tmp_path/'images'`)."""
    window.image_list_model.save_thread_pool.waitForDone(30_000)
    tags, _description, _hash = (
        window.image_list_model.storage.load_image(
            tmp_path / 'images' / f'{name}.png'))
    return tags


def _record_confirmations(module, monkeypatch,
                          reply=QMessageBox.StandardButton.Yes):
    """Replace the confirmation wrapper in `module` (the one the widget
    actually calls) with a recording stub."""
    calls = []

    def _confirm(title, question):
        calls.append((title, question))
        return reply

    monkeypatch.setattr(module, 'get_confirmation_dialog_reply', _confirm)
    return calls


# --- Count label and filter -----------------------------------------------------

def test_tag_count_label_empty(main_window):
    # The label is updated by the counter's model resets; an empty counter
    # (no directory loaded) shows '0 / 0 Tags'.
    main_window.tag_counter_model.count_tags([])
    assert main_window.all_tags_editor.tag_count_label.text() == '0 / 0 Tags'


def test_tag_count_label_after_load(load_window_images):
    window = _load_standard_window(load_window_images)
    assert window.all_tags_editor.tag_count_label.text() == '3 / 3 Tags'


def test_filter_substring_case_sensitive(load_window_images):
    window = _load_standard_window(load_window_images)
    filter_edit = window.all_tags_editor.filter_line_edit
    label = window.all_tags_editor.tag_count_label

    filter_edit.setText('a')  # 'zeta' and 'alpha' contain 'a'
    assert _tag_rows(window) == ['zeta', 'alpha']
    assert label.text() == '2 / 3 Tags'

    # The match is case-sensitive: the uppercase query matches nothing.
    filter_edit.setText('A')
    assert _tag_rows(window) == []
    assert label.text() == '0 / 3 Tags'

    filter_edit.setText('')
    assert label.text() == '3 / 3 Tags'


def test_filter_escaped_wildcards(load_window_images):
    window = load_window_images(
        lambda d: [_seed_tags(d, 'a', ['cat']),
                   _seed_tags(d, 'b', ['cat*'])])
    editor = window.all_tags_editor
    proxy = editor.proxy_tag_counter_model

    # An unescaped `*` is a wildcard: it matches both tags.
    editor.filter_line_edit.setText('cat*')
    assert proxy.filter == 'cat*'
    assert _tag_rows(window) == ['cat', 'cat*']

    # An escaped `\\*` is a literal asterisk: only the `cat*` tag matches.
    editor.filter_line_edit.setText('cat\\*')
    assert proxy.filter == 'cat[*]'
    assert _tag_rows(window) == ['cat*']
    assert editor.tag_count_label.text() == '1 / 2 Tags'


# --- Sorting --------------------------------------------------------------------

def test_sort_combos_drive_sorting(load_window_images):
    window = _load_standard_window(load_window_images)
    editor = window.all_tags_editor
    sort_by = editor.sort_by_combo_box
    order = editor.sort_order_combo_box

    # The defaults: Frequency, Descending — zeta:3, alpha:2, mid:1.
    assert _tag_rows(window) == ['zeta', 'alpha', 'mid']

    order.setCurrentText('Ascending')
    assert _tag_rows(window) == ['mid', 'alpha', 'zeta']

    sort_by.setCurrentText('Name')
    assert _tag_rows(window) == ['alpha', 'mid', 'zeta']

    order.setCurrentText('Descending')
    assert _tag_rows(window) == ['zeta', 'mid', 'alpha']

    sort_by.setCurrentText('Length')  # zeta:4, alpha:5, mid:3
    assert _tag_rows(window) == ['alpha', 'zeta', 'mid']

    order.setCurrentText('Ascending')
    assert _tag_rows(window) == ['mid', 'zeta', 'alpha']


# --- Tag click action modes -------------------------------------------------------

def test_click_action_default_is_filter_images(load_window_images):
    window = _load_standard_window(load_window_images)
    editor = window.all_tags_editor
    assert editor.click_action_combo_box.currentText() == FILTER_IMAGES
    assert (editor.all_tags_list.selectionMode()
            == QAbstractItemView.SelectionMode.ExtendedSelection)

    emitted = []
    editor.all_tags_list.image_list_filter_requested.connect(
        lambda tag: emitted.append(tag))
    _select_tag_rows(window, [1])  # 'alpha'

    assert emitted == ['alpha']
    # The window builds a quoted tag filter for the Images pane.
    assert window.image_list.filter_line_edit.text() == 'tag:"alpha"'


def test_filter_action_escaping_special_tags(load_window_images):
    window = load_window_images(lambda d: [_seed_tags(d, 'a', ['a"b'])])
    emitted = []
    window.all_tags_editor.all_tags_list.image_list_filter_requested.connect(
        lambda tag: emitted.append(tag))
    _select_tag_rows(window, [0])

    assert emitted == ['a"b']
    assert window.image_list.filter_line_edit.text() == 'tag:"a\\"b"'


def test_add_to_selected_mode_and_click(load_window_images, qtbot):
    window = _load_standard_window(load_window_images)
    editor = window.all_tags_editor
    tag_view = editor.all_tags_list
    model = window.image_list_model

    _select_image_rows(window, [0])  # image 'a': ['zeta']
    emitted = []
    tag_view.tag_addition_requested.connect(lambda tag: emitted.append(tag))

    editor.click_action_combo_box.setCurrentText(ADD_TO_SELECTED)
    assert (tag_view.selectionMode()
            == QAbstractItemView.SelectionMode.SingleSelection)

    # In this mode a selection change must not touch the image filter.
    _select_tag_rows(window, [2])
    assert emitted == []
    assert window.image_list.filter_line_edit.text() == ''

    # A mouse press on a tag row adds it to the selected image(s).
    qtbot.mouseClick(tag_view.viewport(), Qt.MouseButton.LeftButton,
                     pos=tag_view.visualRect(tag_view.model().index(1, 0))
                     .center())  # 'alpha'
    assert emitted == ['alpha']
    assert model.images[0].tags == ['zeta', 'alpha']
    assert window.image_list.filter_line_edit.text() == ''


def test_add_to_selected_skips_existing_tags(load_window_images, qtbot):
    window = _load_standard_window(load_window_images)
    editor = window.all_tags_editor
    tag_view = editor.all_tags_list
    model = window.image_list_model

    _select_image_rows(window, [2])  # image 'c' already has 'mid'
    emitted = []
    tag_view.tag_addition_requested.connect(lambda tag: emitted.append(tag))
    editor.click_action_combo_box.setCurrentText(ADD_TO_SELECTED)

    qtbot.mouseClick(tag_view.viewport(), Qt.MouseButton.LeftButton,
                     pos=tag_view.visualRect(tag_view.model().index(2, 0))
                     .center())  # 'mid'
    assert emitted == ['mid']
    assert model.images[2].tags == ['alpha', 'zeta', 'mid']


def test_add_to_selected_click_below_the_last_row_is_ignored(
        load_window_images, qtbot):
    # A click below the last row (an invalid index — e.g. the filtered
    # list is shorter than the viewport) has no tag to add: emitting None
    # would crash the add path downstream.
    window = _load_standard_window(load_window_images)
    editor = window.all_tags_editor
    tag_view = editor.all_tags_list
    model = window.image_list_model

    _select_image_rows(window, [0])  # image 'a': ['zeta']
    editor.click_action_combo_box.setCurrentText(ADD_TO_SELECTED)
    # Filter the list down to one row ('mid'), then press below it.
    editor.filter_line_edit.setText('mid')
    QApplication.processEvents()
    proxy = tag_view.model()
    assert proxy.rowCount() == 1
    last_rect = tag_view.visualRect(proxy.index(0, 0))
    pos = QPoint(last_rect.x() + 5, last_rect.bottom() + 20)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(pos),
                        QPointF(tag_view.mapToGlobal(pos)),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    tag_view.mousePressEvent(event)

    assert model.images[0].tags == ['zeta']


# --- Delete key -------------------------------------------------------------------

def test_delete_key_end_to_end(load_window_images, qtbot, monkeypatch,
                               tmp_path):
    window = _load_standard_window(load_window_images)
    model = window.image_list_model
    tag_view = window.all_tags_editor.all_tags_list
    questions = _record_confirmations(all_tags_editor_module, monkeypatch)

    emitted = []
    tag_view.tags_deletion_requested.connect(lambda tags: emitted.append(tags))
    _select_tag_rows(window, [0, 1])  # zeta (3) + alpha (2); the FILTER
    # mode's selection handler set the image filter to the last tag.
    assert window.image_list.filter_line_edit.text() == 'tag:"alpha"'

    qtbot.keyClick(tag_view, Qt.Key.Key_Delete)

    # The title never carries a count (the question does).
    assert questions == [
        ('Delete Tags',
         'Delete 5 instances of tags "zeta" and "alpha"?')]
    assert emitted == [['zeta', 'alpha']]
    # All instances are gone in memory (a: [], b: [], c: ['mid']).
    assert [list(image.tags) for image in model.images] == [[], [], ['mid']]
    # The window wiring also clears the image list filter.
    assert window.image_list.filter_line_edit.text() == ''
    # The counter recounted: one tag left.
    assert _tag_rows(window) == ['mid']
    assert window.all_tags_editor.tag_count_label.text() == '1 / 1 Tags'
    # And the batch save reached the database.
    assert _disk_tags(window, 'a', tmp_path) == []
    assert _disk_tags(window, 'c', tmp_path) == ['mid']


def test_delete_key_no_reply(load_window_images, qtbot, monkeypatch):
    window = _load_standard_window(load_window_images)
    model = window.image_list_model
    tag_view = window.all_tags_editor.all_tags_list
    questions = _record_confirmations(
        all_tags_editor_module, monkeypatch,
        reply=QMessageBox.StandardButton.No)

    emitted = []
    tag_view.tags_deletion_requested.connect(lambda tags: emitted.append(tags))
    _select_tag_rows(window, [0, 1])
    qtbot.keyClick(tag_view, Qt.Key.Key_Delete)

    # The dialog was shown, but a No answer deletes nothing.
    assert len(questions) == 1
    assert emitted == []
    assert [list(image.tags) for image in model.images] == [
        ['zeta'], ['alpha', 'zeta'], ['alpha', 'zeta', 'mid']]
    assert _tag_rows(window) == ['zeta', 'alpha', 'mid']


def test_delete_key_10_plus_tags_abbreviated_question(load_window_images,
                                                       qtbot, monkeypatch):
    tags = [f't{i:02d}' for i in range(1, 11)]
    window = load_window_images(lambda d: [_seed_tags(d, 'a', tags)])
    tag_view = window.all_tags_editor.all_tags_list
    questions = _record_confirmations(all_tags_editor_module, monkeypatch)

    emitted = []
    tag_view.tags_deletion_requested.connect(lambda t: emitted.append(t))
    _select_tag_rows(window, list(range(10)))
    qtbot.keyClick(tag_view, Qt.Key.Key_Delete)

    # Ten or more tags: the question abbreviates the list.
    assert questions == [('Delete Tags',
                          'Delete 10 instances of 10 tags?')]
    assert emitted == [list(tags)]
    assert window.image_list_model.images[0].tags == []


# --- Copy to clipboard ---------------------------------------------------------------

def test_copy_selected_tags_to_clipboard(load_window_images):
    window = _load_standard_window(load_window_images)
    tag_view = window.all_tags_editor.all_tags_list
    proxy = tag_view.model()
    clipboard = QApplication.clipboard()

    # Select rows out of order: the copy is still row-ordered.
    _select_tag_rows(window, [2, 0])  # 'mid' then 'zeta'
    assert tag_view.copy_selected_tags_to_clipboard() is True
    assert clipboard.text() == 'zeta, mid'

    # Nothing selected: no copy, the clipboard is untouched.
    tag_view.clearSelection()
    assert tag_view.copy_selected_tags_to_clipboard() is False
    assert clipboard.text() == 'zeta, mid'


# --- Deferred view reset flush wiring -------------------------------------------------

def test_flush_counter_view_on_every_interaction(load_window_images,
                                                 qtbot, monkeypatch):
    window = _load_standard_window(load_window_images)
    counter = window.tag_counter_model
    tag_view = window.all_tags_editor.all_tags_list
    proxy = tag_view.model()

    flushes = []
    resets = []
    original_flush = counter.flush_view_reset

    def _flush():
        flushes.append(1)
        return original_flush()

    original_begin = counter.beginResetModel

    def _begin():
        resets.append(1)
        return original_begin()

    monkeypatch.setattr(counter, 'flush_view_reset', _flush)
    monkeypatch.setattr(counter, 'beginResetModel', _begin)

    # Idle: an update resets the model immediately.
    counter.count_tags(window.image_list_model.images)
    assert len(resets) == 1

    # Simulate a captioning run: updates are deferred (no reset).
    counter.defer_view_reset = True
    for old, new in ([['zeta'], []],
                     [['alpha', 'zeta'], ['alpha']],
                     [['alpha', 'zeta', 'mid'], ['alpha', 'mid']]):
        counter.apply_tag_delta(old, new)
    assert counter._view_reset_pending is True
    assert len(resets) == 1

    # A mouse press applies the pending reset (exactly one model reset).
    # The click flushes twice: on the press itself, and again from the
    # selection change it triggers in FILTER mode.
    before = len(resets)
    qtbot.mouseClick(tag_view.viewport(), Qt.MouseButton.LeftButton,
                     pos=tag_view.visualRect(proxy.index(0, 0)).center())
    assert len(flushes) == 2
    assert len(resets) == before + 1
    assert counter._view_reset_pending is False
    # The list now shows the current tags (zeta is gone).
    assert _tag_rows(window) == ['alpha', 'mid']

    # The remaining interactions all flush too (each is a no-op reset-wise
    # now that nothing is pending, but the wiring must be there).
    tag_view.clearSelection()  # the click above selected a row
    qtbot.keyClick(tag_view, Qt.Key.Key_Delete)  # no selection: flush, stop
    assert len(flushes) == 3
    assert len(resets) == before + 1

    # No selection: the copy flushes, then reports nothing copied.
    assert tag_view.copy_selected_tags_to_clipboard() is False
    assert len(flushes) == 4

    tag_view.doubleClicked.emit(proxy.index(0, 0))
    assert len(flushes) == 5

    _select_tag_rows(window, [0])  # FILTER mode: selection change flushes
    assert len(flushes) == 6
    assert len(resets) == before + 1


def test_filter_selection_change_with_pending_deferred_reset(load_window_images,
                                                             qtbot):
    # Regression (C1): a keyboard-style selection change while a deferred
    # view reset is pending used to flush FIRST (resetting the model, which
    # invalidates the selection's indexes — a pre-reset index still passes
    # `isValid()` but `data()` on it segfaults) and only then read the tag
    # from the stale index. The tag must be captured before the flush: it
    # is the one the user actually had selected (the reset rebuilds the
    # same rows, so the string stays valid).
    window = _load_standard_window(load_window_images)
    counter = window.tag_counter_model
    tag_view = window.all_tags_editor.all_tags_list

    # Simulate a captioning run: the next counter reset is deferred and
    # pending (the view still shows zeta, alpha, mid).
    counter.defer_view_reset = True
    try:
        counter.apply_tag_delta(['zeta'], [])
        assert counter._view_reset_pending is True
        assert _tag_rows(window) == ['zeta', 'alpha', 'mid']

        emitted = []
        tag_view.image_list_filter_requested.connect(
            lambda tag: emitted.append(tag))

        # The selection model's signal — what an arrow-key move delivers —
        # with a pending reset: pre-fix this segfaulted the process.
        _select_tag_rows(window, [1])  # 'alpha' in the pre-reset view

        assert emitted == ['alpha']
        assert counter._view_reset_pending is False
        # The window wiring built the image filter from the captured tag.
        assert window.image_list.filter_line_edit.text() == 'tag:"alpha"'
    finally:
        counter.defer_view_reset = False


def test_delete_key_with_pending_deferred_reset(load_window_images, qtbot,
                                                 monkeypatch):
    # Regression (m1): a Delete press while a deferred view reset is
    # pending used to flush FIRST — the reset cleared the view's
    # selection, so `selectedIndices()` came back empty and the press was
    # silently swallowed. The selection's data is the one the user actually
    # had selected (the reset rebuilds the same rows, so the string stays
    # valid), and the pre-reset indexes are invalidated by the reset
    # anyway, so it is captured before the flush.
    window = _load_standard_window(load_window_images)
    counter = window.tag_counter_model
    tag_view = window.all_tags_editor.all_tags_list
    questions = _record_confirmations(all_tags_editor_module, monkeypatch)

    flushes = []
    original_flush = counter.flush_view_reset

    def _flush():
        flushes.append(1)
        return original_flush()

    monkeypatch.setattr(counter, 'flush_view_reset', _flush)

    emitted = []
    tag_view.tags_deletion_requested.connect(
        lambda tags: emitted.append(tags))
    _select_tag_rows(window, [0])  # 'zeta'; the FILTER handler flushed
    # (nothing was pending then) and set the image filter.

    # A captioning run starts and its first update is deferred: the view
    # still shows the pre-reset rows, the selection still refers to them.
    counter.defer_view_reset = True
    try:
        counter.apply_tag_delta(['zeta'], [])
        assert counter._view_reset_pending is True
        flushes_before = len(flushes)

        qtbot.keyClick(tag_view, Qt.Key.Key_Delete)

        # The press is not swallowed: the selected tag is captured from
        # the pre-reset selection (the count is the live one — the counter
        # already holds the deferred delta), the press's own flush applied
        # the pending reset, the dialog was asked, and the deletion went
        # through (the window handler's recount defers a new reset, so the
        # pending flag is checked through the flush count instead).
        assert len(flushes) == flushes_before + 1
        assert questions == [('Delete Tag',
                              'Delete 2 instances of tag "zeta"?')]
        assert emitted == [['zeta']]
    finally:
        counter.defer_view_reset = False


def test_copy_selected_tags_with_pending_deferred_reset(load_window_images):
    # Regression (m2): "Copy selected tags" while a deferred view reset is
    # pending used to flush FIRST — the reset cleared the selection, so
    # nothing was "copied" and the method returned False, making the
    # caller fall back to copying the selected IMAGES' tags (the wrong
    # payload, with no warning). The tags are captured before the flush.
    window = _load_standard_window(load_window_images)
    counter = window.tag_counter_model
    tag_view = window.all_tags_editor.all_tags_list
    clipboard = QApplication.clipboard()

    _select_tag_rows(window, [0])  # 'zeta'
    counter.defer_view_reset = True
    try:
        counter.apply_tag_delta(['zeta'], [])
        assert counter._view_reset_pending is True

        assert tag_view.copy_selected_tags_to_clipboard() is True
        # The selected TAG, not the selected images' tags (the fallback's
        # payload) — and the pending reset is applied.
        assert clipboard.text() == 'zeta'
        assert counter._view_reset_pending is False
    finally:
        counter.defer_view_reset = False


# --- Clear image list filter button -----------------------------------------------------

def test_clear_filter_button(load_window_images):
    window = _load_standard_window(load_window_images)
    window.image_list.filter_line_edit.setText('zeta')
    window.all_tags_editor.clear_filter_button.click()
    assert window.image_list.filter_line_edit.text() == ''


# --- Inline rename wiring -----------------------------------------------------------------

def test_rename_end_to_end(load_window_images, monkeypatch, tmp_path):
    window = _load_standard_window(load_window_images)
    model = window.image_list_model
    tag_view = window.all_tags_editor.all_tags_list
    questions = _record_confirmations(tag_counter_model_module, monkeypatch)

    window.image_list.filter_line_edit.setText('zeta')
    _select_tag_rows(window, [0])  # 'zeta', count 3

    # The delegate's commit goes through the view's (proxy) model.
    assert tag_view.model().setData(tag_view.model().index(0, 0), 'omega',
                                    Qt.ItemDataRole.EditRole) is True
    assert questions == [
        ('Rename Tag', 'Rename 3 instances of tag "zeta" to "omega"?')]
    # The rename landed on every image in memory.
    assert [list(image.tags) for image in model.images] == [
        ['omega'], ['alpha', 'omega'], ['alpha', 'omega', 'mid']]
    # The window wiring also clears the image list filter.
    assert window.image_list.filter_line_edit.text() == ''
    # The counter recounted (omega now leads).
    assert _tag_rows(window) == ['omega', 'alpha', 'mid']
    assert _disk_tags(window, 'a', tmp_path) == ['omega']


def test_rename_no_reply(load_window_images, monkeypatch):
    window = _load_standard_window(load_window_images)
    model = window.image_list_model
    tag_view = window.all_tags_editor.all_tags_list
    questions = _record_confirmations(
        tag_counter_model_module, monkeypatch,
        reply=QMessageBox.StandardButton.No)

    _select_tag_rows(window, [0])
    assert tag_view.model().setData(tag_view.model().index(0, 0), 'omega',
                                    Qt.ItemDataRole.EditRole) is False
    assert len(questions) == 1
    assert model.images[0].tags == ['zeta']
    assert _tag_rows(window) == ['zeta', 'alpha', 'mid']


# --- Selection mode switching ---------------------------------------------------------------

def test_set_selection_mode_switches(load_window_images):
    window = _load_standard_window(load_window_images)
    editor = window.all_tags_editor
    tag_view = editor.all_tags_list
    proxy = tag_view.model()

    assert (tag_view.selectionMode()
            == QAbstractItemView.SelectionMode.ExtendedSelection)

    # Switching to ADD_TO_SELECTED collapses the selection to the current
    # row (ClearAndSelect).
    tag_view.setCurrentIndex(proxy.index(1, 0))
    _select_tag_rows(window, [0, 2])
    editor.click_action_combo_box.setCurrentText(ADD_TO_SELECTED)
    assert (tag_view.selectionMode()
            == QAbstractItemView.SelectionMode.SingleSelection)
    assert [index.row() for index in tag_view.selectedIndexes()] == [1]

    editor.click_action_combo_box.setCurrentText(FILTER_IMAGES)
    assert (tag_view.selectionMode()
            == QAbstractItemView.SelectionMode.ExtendedSelection)
