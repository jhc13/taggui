import sqlite3
from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QVBoxLayout)

from models.image_storage import (clear_database, get_database_path,
                                  get_default_database_path, migrate_database)
from utils.settings import DEFAULT_SETTINGS, get_settings
from utils.settings_widgets import (SettingsBigCheckBox, SettingsLineEdit,
                                    SettingsSpinBox)
from utils.thumbnail_cache import clear_cache, has_cache_files
from utils.utils import get_confirmation_dialog_reply, pluralize


class SettingsDialog(QDialog):
    # Emitted when the grid page/count overlay appearance settings change so
    # an open grid preview can re-render immediately.
    variant_grid_overlay_settings_changed = Signal()
    # Emitted when the Images pane resolution-badge settings change so the
    # image list can repaint immediately.
    image_list_resolution_badge_settings_changed = Signal()
    # Emitted when the tags/descriptions storage backend changes. Carries the
    # new backend ('sqlite' or 'text'). The change is not persisted until the
    # main window has confirmed (or migrated) it, so the combo is plain and
    # the main window may revert it with `revert_storage_backend`.
    storage_backend_change_requested = Signal(str)
    # Emitted after the active database has changed in a way that makes the
    # currently loaded images' data stale: the database was cleared, or a
    # database at a new location was adopted (moved to, or already present
    # there) instead of the one that was in use. The main window re-points its
    # active storage to the new database and reloads the directory.
    database_changed_requested = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.settings = get_settings()
        self.setWindowTitle('Settings')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # Kept as variables (unlike the other row labels) so that the
        # resolution-badge appearance controls and their labels can be
        # greyed out together when the badge is switched off.
        resolution_badge_font_size_label = QLabel(
            'Resolution badge text size (pt)')
        resolution_badge_transparency_label = QLabel(
            'Resolution badge background transparency (%)')

        grid_layout = QGridLayout()
        grid_layout.addWidget(QLabel('Font size (pt)'), 0, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('File types to show in image list'), 1, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Image width in image list (px)'), 2, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Show resolution badge'), 3, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(resolution_badge_font_size_label, 4, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(resolution_badge_transparency_label, 5, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Tag separator (\\n for newline)'), 6, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Insert space after tag separator'), 7, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Show tag autocomplete suggestions'),
                              8, 0, Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Auto-captioning models directory'), 9, 0,
                              Qt.AlignmentFlag.AlignRight)

        font_size_spin_box = SettingsSpinBox(
            key='font_size', default=DEFAULT_SETTINGS['font_size'],
            minimum=1, maximum=99)
        font_size_spin_box.valueChanged.connect(self.show_restart_warning)
        # Images that are too small cause lag, so set a minimum width.
        image_list_image_width_spin_box = SettingsSpinBox(
            key='image_list_image_width',
            default=DEFAULT_SETTINGS['image_list_image_width'],
            minimum=16, maximum=9999)
        image_list_image_width_spin_box.valueChanged.connect(
            self.show_restart_warning)
        # The resolution badge is applied live (no restart), so its controls
        # emit the change signal instead of the restart warning.
        show_resolution_badge_check_box = SettingsBigCheckBox(
            key='image_list_show_resolution_badge',
            default=DEFAULT_SETTINGS['image_list_show_resolution_badge'])
        resolution_badge_font_size_spin_box = SettingsSpinBox(
            key='image_list_resolution_badge_font_size',
            default=DEFAULT_SETTINGS['image_list_resolution_badge_font_size'],
            minimum=1, maximum=99)
        resolution_badge_transparency_spin_box = SettingsSpinBox(
            key='image_list_resolution_badge_transparency',
            default=DEFAULT_SETTINGS[
                'image_list_resolution_badge_transparency'],
            minimum=0, maximum=100)
        resolution_badge_font_size_spin_box.valueChanged.connect(
            lambda _:
            self.image_list_resolution_badge_settings_changed.emit())
        resolution_badge_transparency_spin_box.valueChanged.connect(
            lambda _:
            self.image_list_resolution_badge_settings_changed.emit())

        def update_badge_sub_settings_enabled(checked: bool):
            # Grey out the badge appearance controls when the badge is off.
            resolution_badge_font_size_spin_box.setEnabled(checked)
            resolution_badge_transparency_spin_box.setEnabled(checked)
            resolution_badge_font_size_label.setEnabled(checked)
            resolution_badge_transparency_label.setEnabled(checked)

        update_badge_sub_settings_enabled(
            show_resolution_badge_check_box.isChecked())
        show_resolution_badge_check_box.stateChanged.connect(
            lambda _: (
                update_badge_sub_settings_enabled(
                    show_resolution_badge_check_box.isChecked()),
                self.image_list_resolution_badge_settings_changed.emit()))
        self.insert_space_after_tag_separator_check_box = SettingsBigCheckBox(
            key='insert_space_after_tag_separator',
            default=DEFAULT_SETTINGS['insert_space_after_tag_separator'])
        self.insert_space_after_tag_separator_check_box.stateChanged.connect(
            self.show_restart_warning)
        tag_separator_line_edit = QLineEdit()
        tag_separator = self.settings.value(
            'tag_separator', defaultValue=DEFAULT_SETTINGS['tag_separator'],
            type=str)
        if tag_separator == '\n':
            tag_separator = r'\n'
            self.disable_insert_space_after_tag_separator_check_box()
        tag_separator_line_edit.setMaximumWidth(50)
        tag_separator_line_edit.setText(tag_separator)
        tag_separator_line_edit.textChanged.connect(
            self.handle_tag_separator_change)
        autocomplete_tags_check_box = SettingsBigCheckBox(
            key='autocomplete_tags',
            default=DEFAULT_SETTINGS['autocomplete_tags'])
        autocomplete_tags_check_box.stateChanged.connect(
            self.show_restart_warning)
        self.models_directory_line_edit = SettingsLineEdit(
            key='models_directory_path',
            default=DEFAULT_SETTINGS['models_directory_path'])
        self.models_directory_line_edit.setMinimumWidth(400)
        self.models_directory_line_edit.setClearButtonEnabled(True)
        self.models_directory_line_edit.textChanged.connect(
            self.show_restart_warning)
        models_directory_button = QPushButton('Select Directory...')
        models_directory_button.setFixedWidth(
            int(models_directory_button.sizeHint().width() * 1.3))
        models_directory_button.clicked.connect(self.set_models_directory_path)
        # The llama-server executable the llama.cpp captioning models run
        # through. Read when a model is loaded, so no restart is needed.
        self.llama_server_path_line_edit = SettingsLineEdit(
            key='llama_server_path',
            default=DEFAULT_SETTINGS['llama_server_path'])
        self.llama_server_path_line_edit.setMinimumWidth(400)
        self.llama_server_path_line_edit.setClearButtonEnabled(True)
        self.llama_server_path_line_edit.setToolTip(
            'Path to the llama-server executable the llama.cpp captioning '
            'models run through. Empty means "llama-server" on your '
            'PATH. Needs a llama.cpp build from December 2026 or newer.')
        file_types_line_edit = SettingsLineEdit(
            key='image_list_file_formats',
            default=DEFAULT_SETTINGS['image_list_file_formats'])
        file_types_line_edit.setMinimumWidth(400)
        file_types_line_edit.textChanged.connect(self.show_restart_warning)
        max_image_preview_zoom_spin_box = SettingsSpinBox(
            key='max_image_preview_zoom',
            default=DEFAULT_SETTINGS['max_image_preview_zoom'],
            minimum=1, maximum=100)
        type_to_add_tag_check_box = SettingsBigCheckBox(
            key='image_list_auto_focus_add_tag_box',
            default=DEFAULT_SETTINGS['image_list_auto_focus_add_tag_box'])
        variant_grid_view_check_box = SettingsBigCheckBox(
            key='variant_grid_view_enabled',
            default=DEFAULT_SETTINGS['variant_grid_view_enabled'])
        variant_grid_cell_cap_spin_box = SettingsSpinBox(
            key='variant_grid_cell_cap',
            default=DEFAULT_SETTINGS['variant_grid_cell_cap'],
            minimum=4, maximum=64)
        grid_overlay_font_size_spin_box = SettingsSpinBox(
            key='variant_grid_overlay_font_size',
            default=DEFAULT_SETTINGS['variant_grid_overlay_font_size'],
            minimum=1, maximum=99)
        grid_overlay_font_size_spin_box.valueChanged.connect(
            lambda _: self.variant_grid_overlay_settings_changed.emit())
        grid_overlay_transparency_spin_box = SettingsSpinBox(
            key='variant_grid_overlay_transparency',
            default=DEFAULT_SETTINGS['variant_grid_overlay_transparency'],
            minimum=0, maximum=100)
        grid_overlay_transparency_spin_box.valueChanged.connect(
            lambda _: self.variant_grid_overlay_settings_changed.emit())
        show_grid_overlay_check_box = SettingsBigCheckBox(
            key='variant_grid_overlay_show',
            default=DEFAULT_SETTINGS['variant_grid_overlay_show'])
        grid_overlay_font_size_label = QLabel(
            'Grid page/count overlay text size (pt)')
        grid_overlay_transparency_label = QLabel(
            'Grid page/count overlay background transparency (%)')

        def update_grid_overlay_sub_settings_enabled(checked: bool):
            # Grey out the overlay appearance controls when the overlay is off.
            grid_overlay_font_size_spin_box.setEnabled(checked)
            grid_overlay_transparency_spin_box.setEnabled(checked)
            grid_overlay_font_size_label.setEnabled(checked)
            grid_overlay_transparency_label.setEnabled(checked)

        update_grid_overlay_sub_settings_enabled(
            show_grid_overlay_check_box.isChecked())
        show_grid_overlay_check_box.stateChanged.connect(
            lambda _: (
                update_grid_overlay_sub_settings_enabled(
                    show_grid_overlay_check_box.isChecked()),
                self.variant_grid_overlay_settings_changed.emit()))
        # In text-file mode the tags and descriptions stay in the caption
        # files, but the same database is still used for the content hashes
        # that key the thumbnail cache and drive the duplicate detection
        # (see `TextFileStorage`).
        self.storage_backend_combo = QComboBox()
        self.storage_backend_combo.addItem('SQLite database', 'sqlite')
        self.storage_backend_combo.addItem('Text files next to images', 'text')
        storage_backend = self.settings.value(
            'storage_backend',
            defaultValue=DEFAULT_SETTINGS['storage_backend'], type=str)
        # Set the initial value before connecting, so that it does not emit
        # the change signal.
        storage_backend_index = self.storage_backend_combo.findData(
            storage_backend)
        if storage_backend_index != -1:
            self.storage_backend_combo.setCurrentIndex(
                storage_backend_index)
        self.storage_backend_combo.currentIndexChanged.connect(
            self.handle_storage_backend_change)
        database_location = self.settings.value(
            'database_path',
            defaultValue=DEFAULT_SETTINGS['database_path'], type=str)
        self.database_location_line_edit = QLineEdit()
        # The line edit shows the active location: the setting, or the
        # platform default when it is empty.
        self.database_location_line_edit.setText(
            database_location if database_location
            else str(get_default_database_path()))
        self.database_location_line_edit.setMinimumWidth(400)
        self.database_location_line_edit.setClearButtonEnabled(True)
        self.database_location_line_edit.editingFinished.connect(
            self.handle_database_location_commit)
        self.database_location_button = QPushButton('Select...')
        self.database_location_button.setFixedWidth(
            int(self.database_location_button.sizeHint().width() * 1.3))
        self.database_location_button.clicked.connect(
            self.set_database_location_path)
        # Restores the platform-default database location (the same
        # migrate/overwrite/use-existing rules apply).
        self.database_default_button = QPushButton('Default')
        self.database_default_button.setFixedWidth(
            int(self.database_default_button.sizeHint().width() * 1.3))
        self.database_default_button.clicked.connect(
            self.reset_database_location_to_default)
        clear_database_button = QPushButton('Clear Database...')
        clear_database_button.setFixedWidth(
            int(clear_database_button.sizeHint().width() * 1.3))
        clear_database_button.clicked.connect(self.handle_clear_database)
        thumbnail_cache_max_size_spin_box = SettingsSpinBox(
            key='thumbnail_cache_max_size_mb',
            default=DEFAULT_SETTINGS['thumbnail_cache_max_size_mb'],
            minimum=64, maximum=1024 * 1024)
        clear_thumbnail_cache_button = QPushButton('Clear Thumbnail Cache...')
        clear_thumbnail_cache_button.setFixedWidth(
            int(clear_thumbnail_cache_button.sizeHint().width() * 1.3))
        clear_thumbnail_cache_button.clicked.connect(
            self.handle_clear_thumbnail_cache)
        self._update_storage_rows_enabled()
        # The database location that is currently active. Used so that the
        # same location is not migrated again on repeated commits.
        self._last_database_location = self._effective_database_location()

        grid_layout.addWidget(font_size_spin_box, 0, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(file_types_line_edit, 1, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(image_list_image_width_spin_box, 2, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(show_resolution_badge_check_box, 3, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(resolution_badge_font_size_spin_box, 4, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(resolution_badge_transparency_spin_box, 5, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(tag_separator_line_edit, 6, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(self.insert_space_after_tag_separator_check_box,
                              7, 1, Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(autocomplete_tags_check_box, 8, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(self.models_directory_line_edit, 9, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(models_directory_button, 10, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(QLabel('llama-server binary path'), 11, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(self.llama_server_path_line_edit, 11, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(QLabel('Max image preview zoom (x)'), 12, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(max_image_preview_zoom_spin_box, 12, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(
            QLabel('Auto-focus Add Tag box when typing in Images pane'), 13, 0,
            Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(type_to_add_tag_check_box, 13, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(
            QLabel('Group tags & show grid when multiple images are selected'),
            14, 0, Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(variant_grid_view_check_box, 14, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(
            QLabel('Max grid cells for multi-image preview'), 15, 0,
            Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(variant_grid_cell_cap_spin_box, 15, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(QLabel('Show grid page/count overlay'), 16, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(show_grid_overlay_check_box, 16, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(grid_overlay_font_size_label, 17, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(grid_overlay_font_size_spin_box, 17, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(grid_overlay_transparency_label, 18, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(grid_overlay_transparency_spin_box, 18, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(
            QLabel('Tags and descriptions storage'), 19, 0,
            Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(self.storage_backend_combo, 19, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(QLabel('Database location'), 20, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(self.database_location_line_edit, 20, 1,
                              Qt.AlignmentFlag.AlignLeft)
        location_buttons = QHBoxLayout()
        location_buttons.setSpacing(8)
        location_buttons.addWidget(self.database_location_button)
        location_buttons.addWidget(self.database_default_button)
        location_buttons.addStretch()
        grid_layout.addLayout(location_buttons, 21, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(clear_database_button, 22, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(
            QLabel('Thumbnail cache max size (MB)'), 23, 0,
            Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(thumbnail_cache_max_size_spin_box, 23, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(clear_thumbnail_cache_button, 24, 1,
                              Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(grid_layout)

        # Prevent the grid layout from moving to the center when the warning
        # label is hidden.
        layout.addStretch()
        self.restart_warning = ('Restart the application to apply the new '
                                'settings.')
        self.warning_label = QLabel(self.restart_warning)
        self.warning_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.warning_label.setStyleSheet('color: red;')
        layout.addWidget(self.warning_label)
        # Fix the size of the dialog to its size when the warning label is
        # shown.
        self.setFixedSize(self.sizeHint())
        self.warning_label.hide()

    @Slot()
    def show_restart_warning(self):
        self.warning_label.setText(self.restart_warning)
        self.warning_label.show()

    def disable_insert_space_after_tag_separator_check_box(self):
        # Only disabled, not unchecked: the setting still applies to a '\n'
        # separator (`get_tag_separator` appends the space to any
        # separator), and a programmatic `setChecked` would persist the
        # change — merely opening the dialog with a '\n' separator must not
        # rewrite the user's stored setting.
        self.insert_space_after_tag_separator_check_box.setEnabled(False)

    @Slot(str)
    def handle_tag_separator_change(self, tag_separator: str):
        if not tag_separator:
            self.warning_label.setText('The tag separator cannot be empty.')
            self.warning_label.show()
            return
        if tag_separator == r'\n':
            tag_separator = '\n'
            self.disable_insert_space_after_tag_separator_check_box()
        else:
            self.insert_space_after_tag_separator_check_box.setEnabled(True)
        self.settings.setValue('tag_separator', tag_separator)
        self.show_restart_warning()

    @Slot()
    def set_models_directory_path(self):
        models_directory_path = self.settings.value(
            'models_directory_path',
            defaultValue=DEFAULT_SETTINGS['models_directory_path'], type=str)
        if models_directory_path:
            initial_directory_path = models_directory_path
        elif self.settings.contains('directory_path'):
            initial_directory_path = self.settings.value('directory_path')
        else:
            initial_directory_path = ''
        models_directory_path = QFileDialog.getExistingDirectory(
            parent=self, caption='Select directory containing auto-captioning '
                                 'models',
            dir=initial_directory_path)
        if models_directory_path:
            self.models_directory_line_edit.setText(models_directory_path)

    def _update_storage_rows_enabled(self):
        """
        Enable the database location row only while SQLite storage is
        selected.
        """
        is_sqlite = self.storage_backend_combo.currentData() == 'sqlite'
        self.database_location_line_edit.setEnabled(is_sqlite)
        self.database_location_button.setEnabled(is_sqlite)
        self.database_default_button.setEnabled(is_sqlite)

    @Slot(int)
    def handle_storage_backend_change(self, index: int):
        self._update_storage_rows_enabled()
        self.storage_backend_change_requested.emit(
            self.storage_backend_combo.currentData())

    def revert_storage_backend(self, value: str):
        """
        Restore the storage backend combo to `value` without re-emitting
        the change signal (used when a switch is canceled or fails).
        """
        index = self.storage_backend_combo.findData(value)
        if index == -1:
            return
        self.storage_backend_combo.blockSignals(True)
        self.storage_backend_combo.setCurrentIndex(index)
        self.storage_backend_combo.blockSignals(False)
        self._update_storage_rows_enabled()

    def _effective_database_location(self) -> Path:
        """
        The database location the line edit currently represents (the text,
        or the platform default when it is empty).
        """
        text = self.database_location_line_edit.text().strip()
        if text:
            return Path(text)
        return get_default_database_path()

    @Slot()
    def set_database_location_path(self):
        """
        Choose a database location with a file dialog. The save dialog is
        asked not to confirm overwriting an existing file so that selecting a
        location that already has a database simply returns the path; the
        "use the existing database / overwrite it with the current one"
        choice is then handled by `handle_database_location_commit`, exactly
        like the typed location and the Default button.
        """
        database_location = self.settings.value(
            'database_path',
            defaultValue=DEFAULT_SETTINGS['database_path'], type=str)
        initial_path = (Path(database_location).parent
                        if database_location
                        else get_default_database_path().parent)
        database_location = QFileDialog.getSaveFileName(
            parent=self, caption='Select location of the TagGUI database',
            dir=str(initial_path),
            filter='SQLite database (*.sqlite3)',
            options=QFileDialog.Option.DontConfirmOverwrite)[0]
        if database_location:
            self.database_location_line_edit.setText(database_location)
            self.handle_database_location_commit()

    @Slot()
    def reset_database_location_to_default(self):
        """
        Restore the platform-default database location. The same rules as a
        typed location apply: a database at the current location is moved to
        the default location, or — if a database already exists there and the
        user declines to overwrite it — that existing one is used.
        """
        self.database_location_line_edit.setText(
            str(get_default_database_path()))
        self.handle_database_location_commit()

    @Slot()
    def handle_database_location_commit(self):
        """
        Persist the committed database location. When it has changed and a
        database exists at the old location, move it to the new location.
        When a database already exists at the new location, ask whether to
        overwrite it; if the user declines, the existing database at the new
        location is used instead (the old one is left in place). After the
        active database has changed (moved, adopted, or newly selected), emit
        `database_changed_requested` so the main window re-points its storage
        and reloads the directory.
        """
        new_location = self._effective_database_location()
        old_location = self._last_database_location
        if new_location == old_location:
            return
        self._last_database_location = new_location
        # Store the platform default as an empty string (so the setting reads
        # as "default"); otherwise store the explicit path.
        self.settings.setValue(
            'database_path',
            '' if new_location == get_default_database_path()
            else str(new_location))
        if old_location.is_file():
            try:
                if new_location.is_file():
                    message_box = QMessageBox()
                    message_box.setWindowTitle('Move Database')
                    message_box.setIcon(QMessageBox.Icon.Warning)
                    message_box.setText(f'A database already exists at '
                                        f'{new_location}.')
                    message_box.setInformativeText(
                        f'Overwrite it with the database at {old_location}? '
                        'If you decline, the existing database at the new '
                        'location is used instead.')
                    message_box.setStandardButtons(
                        QMessageBox.StandardButton.Yes
                        | QMessageBox.StandardButton.No)
                    # Overwriting is destructive, so the safe button (No) is
                    # the default.
                    message_box.setDefaultButton(
                        QMessageBox.StandardButton.No)
                    if message_box.exec() != QMessageBox.StandardButton.Yes:
                        # Use the existing database at the new location. It
                        # is already the active one (adopted and persisted
                        # above), and the database at the old location is
                        # left in place.
                        QMessageBox.information(
                            self, 'Move Database',
                            f'Using the existing database at '
                            f'{new_location}.')
                        self.database_changed_requested.emit()
                        return
                migrate_database(old_location, new_location)
            except OSError:
                # The move failed; the database at the old location is
                # intact, so restore it.
                self._revert_database_location(old_location)
                QMessageBox.critical(self, 'Error',
                                     f'Failed to move the database to '
                                     f'{new_location}.')
                return
            QMessageBox.information(self, 'Move Database',
                                    f'The database has been moved to '
                                    f'{new_location}.')
        # The active database is now `new_location`: the old one was moved
        # there, an existing one was adopted, or it was newly selected with
        # nothing to move. Re-point the live storage to it and reload the
        # directory so the in-memory tags and descriptions come from it
        # rather than from the database that was in use before.
        self.database_changed_requested.emit()

    def _revert_database_location(self, previous_location: Path):
        """
        Restore the database location line edit and setting to
        `previous_location`.
        """
        default_location = get_default_database_path()
        self.settings.setValue(
            'database_path',
            '' if previous_location == default_location
            else str(previous_location))
        self.database_location_line_edit.setText(str(previous_location))
        self._last_database_location = previous_location

    @Slot()
    def handle_clear_database(self):
        """
        Delete all records from the database (the database file itself stays
        usable, and nothing outside it is touched).
        """
        database_path = get_database_path()
        if not database_path.is_file():
            QMessageBox.information(self, 'Clear Database',
                                    f'There is no database at '
                                    f'{database_path}.')
            return
        message_box = QMessageBox()
        message_box.setWindowTitle('Clear Database')
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setText(
            f'Permanently delete all tags and descriptions stored in the '
            f'TagGUI database at {database_path}?')
        message_box.setInformativeText(
            'This cannot be undone. Image files and .txt caption files are '
            'not affected.')
        message_box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        # A destructive action, so the safe button is the default.
        message_box.setDefaultButton(QMessageBox.StandardButton.No)
        if message_box.exec() != QMessageBox.StandardButton.Yes:
            return
        try:
            cleared_count = clear_database(database_path)
        except sqlite3.Error:
            QMessageBox.critical(self, 'Error',
                                 f'Failed to clear the database at '
                                 f'{database_path}.')
            return
        QMessageBox.information(
            self, 'Clear Database',
            f'Cleared {cleared_count} '
            f'{pluralize("image record", cleared_count)} from the database.')
        # The database is now empty, but the loaded images still show their
        # (now deleted) tags and descriptions. Ask the main window to reload
        # the directory so they are cleared from the display too.
        self.database_changed_requested.emit()

    @Slot()
    def handle_clear_thumbnail_cache(self):
        """
        Delete all cached thumbnails. The cache is derived data — every
        entry is regenerated from its image when next shown — so only the
        cache files are touched, and the running image list keeps the
        thumbnails it has already displayed.
        """
        # `has_cache_files`, not the total size: the size sweep stats every
        # cache file on the GUI thread (tens of ms on a large cache), and
        # the confirmation only needs to know whether there is anything.
        if not has_cache_files():
            QMessageBox.information(
                self, 'Clear Thumbnail Cache', 'The thumbnail cache is empty.')
            return
        reply = get_confirmation_dialog_reply(
            'Clear Thumbnail Cache',
            'Delete all cached thumbnails? They will be regenerated as '
            'needed the next time their images are shown.')
        if reply == QMessageBox.StandardButton.Yes:
            cleared_count = clear_cache()
            QMessageBox.information(
                self, 'Clear Thumbnail Cache',
                f'Deleted {cleared_count} '
                f'{pluralize("thumbnail", cleared_count)} from the cache.')
