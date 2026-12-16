"""
The Settings dialog's construction and the llama-server path row: the
grid rows are numbered by hand, so the layout is guarded directly — no
cell holds two items (`QGridLayout` silently overlaps them, so a
misnumbered row would otherwise construct fine) and the new row lands in
its cell — plus the row's persistence. The dialog is parentless, so it is
destroyed on the GUI thread via the deferred delete, delivered explicitly
(the convention the captioner-form fixtures document).
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QLabel, QGridLayout

from dialogs.settings_dialog import SettingsDialog


def _grid_layout(dialog: SettingsDialog) -> QGridLayout:
    """The dialog's settings grid (its main layout holds it as a
    sublayout)."""
    main_layout = dialog.layout()
    for index in range(main_layout.count()):
        sublayout = main_layout.itemAt(index).layout()
        if isinstance(sublayout, QGridLayout):
            return sublayout
    raise AssertionError('The dialog has no grid layout.')


@pytest.fixture
def make_dialog(qapp):
    created = []

    def _make() -> SettingsDialog:
        dialog = SettingsDialog(None)
        created.append(dialog)
        return dialog

    yield _make
    for dialog in created:
        dialog.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dialog, QEvent.Type.DeferredDelete)


def test_the_dialog_constructs_and_keeps_its_rows(make_dialog):
    # Construction alone does not guard the layout (`QGridLayout` allows
    # two widgets in one cell, silently overlapping them), so the tests
    # below do the real placement checking; this one keeps the known
    # widgets wired.
    dialog = make_dialog()
    assert dialog.llama_server_path_line_edit is not None
    assert dialog.models_directory_line_edit is not None
    assert dialog.storage_backend_combo is not None
    assert dialog.database_location_line_edit is not None


def test_the_grid_cells_hold_at_most_one_item(make_dialog):
    # The hand-numbered grid: two rows with the same number would
    # double-book a cell (QGridLayout permits it — the widgets overlap
    # and the dialog still constructs), so a misnumbered row needs a
    # direct guard. `itemAtPosition` returns only one item per cell, so
    # any double-booked cell makes the collected count fall short of the
    # layout's item count.
    dialog = make_dialog()
    grid = _grid_layout(dialog)
    occupied = 0
    for row in range(grid.rowCount()):
        for col in range(grid.columnCount()):
            if grid.itemAtPosition(row, col) is not None:
                occupied += 1
    assert occupied == grid.count()


def test_the_llama_server_row_lands_in_its_cell(make_dialog):
    dialog = make_dialog()
    grid = _grid_layout(dialog)
    label_item = grid.itemAtPosition(11, 0)
    assert label_item is not None
    assert isinstance(label_item.widget(), QLabel)
    assert label_item.widget().text() == 'llama-server binary path'
    assert grid.itemAtPosition(11, 1).widget() \
        is dialog.llama_server_path_line_edit
    # The row above the insertion is untouched by it.
    assert grid.itemAtPosition(9, 1).widget() \
        is dialog.models_directory_line_edit


def test_the_llama_server_path_row_persists(make_dialog, settings):
    dialog = make_dialog()
    # Empty by default (the binary is looked up on the PATH).
    assert dialog.llama_server_path_line_edit.text() == ''
    dialog.llama_server_path_line_edit.setText('/opt/llama-server')
    assert settings.value('llama_server_path', type=str) == '/opt/llama-server'
    # The setting is read when a model is loaded — no restart warning is
    # connected to the row (the label stays hidden; `isVisibleTo` because
    # the dialog is not shown).
    assert not dialog.warning_label.isVisibleTo(dialog)


def test_the_llama_server_path_row_reloads_its_stored_value(
        make_dialog, settings):
    settings.setValue('llama_server_path', '/stored/path')
    dialog = make_dialog()
    assert dialog.llama_server_path_line_edit.text() == '/stored/path'


def test_the_insert_space_checkbox_stays_checked_when_disabled(
        make_dialog, settings):
    # Regression (D-B8): with a '\n' separator the insert-space checkbox
    # is disabled but NOT unchecked — a programmatic `setChecked(False)`
    # persists the change (SettingsBigCheckBox persists on stateChanged),
    # so merely opening the dialog with a '\n' separator must not rewrite
    # the user's stored setting (the setting still applies to a '\n'
    # separator: `get_tag_separator` appends the space to any separator).
    settings.setValue('tag_separator', '\n')
    settings.setValue('insert_space_after_tag_separator', True)
    dialog = make_dialog()
    checkbox = dialog.insert_space_after_tag_separator_check_box
    assert not checkbox.isEnabled()
    assert checkbox.isChecked()
    assert settings.value('insert_space_after_tag_separator',
                          type=bool) is True
