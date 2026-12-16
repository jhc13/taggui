from enum import Enum

from PySide6.QtCore import (QItemSelection, QItemSelectionModel, Qt, Signal,
                            Slot)
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDockWidget,
                               QHBoxLayout, QLabel, QLineEdit, QListView,
                               QMessageBox, QVBoxLayout, QWidget)

from models.proxy_tag_counter_model import ProxyTagCounterModel
from models.tag_counter_model import TagCounterModel
from utils.big_widgets import TallPushButton
from utils.enums import AllTagsSortBy, SortOrder
from utils.settings import get_tag_separator
from utils.settings_widgets import SettingsComboBox
from utils.text_edit_item_delegate import TextEditItemDelegate
from utils.utils import get_confirmation_dialog_reply, list_with_and, pluralize


class FilterLineEdit(QLineEdit):
    def __init__(self):
        super().__init__()
        self.setPlaceholderText('Search Tags')
        self.setStyleSheet('padding: 8px;')
        self.setClearButtonEnabled(True)


class ClickAction(str, Enum):
    FILTER_IMAGES = 'Filter images for tag'
    ADD_TO_SELECTED = 'Add tag to selected images'


class AllTagsList(QListView):
    image_list_filter_requested = Signal(str)
    tag_addition_requested = Signal(str)
    tags_deletion_requested = Signal(list)

    def __init__(self, proxy_tag_counter_model: ProxyTagCounterModel,
                 all_tags_editor: 'AllTagsEditor'):
        super().__init__()
        self.setModel(proxy_tag_counter_model)
        self.all_tags_editor = all_tags_editor
        self.setItemDelegate(TextEditItemDelegate(self))
        self.setWordWrap(True)
        # `selectionChanged` must be used and not `currentChanged` because
        # `currentChanged` is not emitted when the same tag is deselected and
        # selected again.
        self.selectionModel().selectionChanged.connect(
            self.handle_selection_change)

    def mousePressEvent(self, event: QMouseEvent):
        # A captioning run defers the tag counter's view reset (see
        # `TagCounterModel.defer_view_reset`): apply it first so the rows
        # below map to the current tags, and so the selection this click
        # changes still refers to the tags being displayed.
        self.all_tags_editor.flush_counter_view()
        click_action = (self.all_tags_editor.click_action_combo_box
                        .currentText())
        if click_action == ClickAction.ADD_TO_SELECTED:
            index = self.indexAt(event.pos())
            # A click below the last row (an invalid index — e.g. the
            # filtered list is shorter than the viewport) has no tag to add;
            # emitting None would crash the add path downstream.
            if index.isValid():
                tag = index.data(Qt.ItemDataRole.EditRole)
                self.tag_addition_requested.emit(tag)
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent):
        """
        Delete all instances of the selected tag when the delete key or
        backspace key is pressed.
        """
        if event.key() not in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            super().keyPressEvent(event)
            return
        # Capture the selection BEFORE applying the deferred view reset
        # (see `mousePressEvent`): the reset clears the selection, so
        # reading it after the flush would see nothing and swallow the
        # press — and the pre-reset indexes are invalidated by the reset
        # anyway (a pre-reset index still passes `isValid()` but
        # `data()` on it crashes), so the data is captured first too.
        # The flush still runs for an empty selection: every interaction
        # with the pane applies the pending reset.
        selected_indices = self.selectedIndexes()
        selected_pairs = [index.data(Qt.ItemDataRole.UserRole)
                          for index in selected_indices]
        self.all_tags_editor.flush_counter_view()
        if not selected_indices:
            return
        tags = [pair[0] for pair in selected_pairs]
        tags_count = sum(pair[1] for pair in selected_pairs)
        question = (f'Delete {tags_count} {pluralize("instance", tags_count)} '
                    f'of ')
        if len(tags) < 10:
            quoted_tags = [f'"{tag}"' for tag in tags]
            question += (f'{pluralize("tag", len(tags))} '
                         f'{list_with_and(quoted_tags)}?')
        else:
            question += f'{len(tags)} tags?'
        reply = get_confirmation_dialog_reply(
            title=f'Delete {pluralize("Tag", len(tags))}', question=question)
        if reply == QMessageBox.StandardButton.Yes:
            self.tags_deletion_requested.emit(tags)

    def handle_selection_change(self, selected: QItemSelection, _):
        click_action = (self.all_tags_editor.click_action_combo_box
                        .currentText())
        if click_action != ClickAction.FILTER_IMAGES:
            return
        if not selected.indexes():
            return
        # Capture the tag BEFORE applying the deferred view reset: the
        # reset invalidates the selection's indexes (a pre-reset index
        # still passes `isValid()` but `data()` on it crashes), and the
        # value is the tag the user actually had selected (the reset
        # rebuilds the same rows, so the string stays valid). Keyboard
        # selection changes have no preceding mouse press, so the reset
        # is applied here (see `mousePressEvent`).
        selected_tag = selected.indexes()[0].data(Qt.ItemDataRole.EditRole)
        self.all_tags_editor.flush_counter_view()
        self.image_list_filter_requested.emit(selected_tag)

    def copy_selected_tags_to_clipboard(self) -> bool:
        """Copy the selected tags to the clipboard as separator-joined text.

        Returns True if at least one tag was copied, so the caller knows the
        copy was handled here instead of falling back to copying every tag of
        the selected image(s).
        """
        # Capture the selection BEFORE applying the deferred view reset
        # (see `mousePressEvent`): the reset clears the selection, so
        # reading it after the flush would see nothing and make this fall
        # back to the wrong payload — and the pre-reset indexes are
        # invalidated by the reset anyway (a pre-reset index still passes
        # `isValid()` but `data()` on it crashes), so the tags are
        # captured first too. The flush still runs for an empty selection:
        # every interaction with the pane applies the pending reset.
        ordered_indices = sorted(self.selectedIndexes(),
                                 key=lambda index: index.row())
        selected_tags = [str(index.data(Qt.ItemDataRole.EditRole))
                         for index in ordered_indices
                         if index.data(Qt.ItemDataRole.EditRole)]
        self.all_tags_editor.flush_counter_view()
        if not selected_tags:
            return False
        QApplication.clipboard().setText(
            get_tag_separator().join(selected_tags))
        return True


class AllTagsEditor(QDockWidget):
    def __init__(self, tag_counter_model: TagCounterModel):
        super().__init__()
        self.tag_counter_model = tag_counter_model

        # Each `QDockWidget` needs a unique object name for saving its state.
        self.setObjectName('all_tags_editor')
        self.setWindowTitle('All Tags')
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)
        self.proxy_tag_counter_model = ProxyTagCounterModel(
            self.tag_counter_model)
        self.proxy_tag_counter_model.setFilterRole(Qt.ItemDataRole.EditRole)
        self.filter_line_edit = FilterLineEdit()
        click_action_layout = QHBoxLayout()
        click_action_label = QLabel('Tag click action')
        self.click_action_combo_box = SettingsComboBox(
            key='all_tags_click_action')
        self.click_action_combo_box.addItems(list(ClickAction))
        click_action_layout.addWidget(click_action_label)
        click_action_layout.addWidget(self.click_action_combo_box, stretch=1)
        sort_layout = QHBoxLayout()
        sort_label = QLabel('Sort by')
        self.sort_by_combo_box = SettingsComboBox(key='all_tags_sort_by',
                                                  default='Frequency')
        self.sort_by_combo_box.addItems(list(AllTagsSortBy))
        self.sort_by_combo_box.currentTextChanged.connect(self.sort_tags)
        self.sort_order_combo_box = SettingsComboBox(key='all_tags_sort_order',
                                                     default='Descending')
        self.sort_order_combo_box.addItems(list(SortOrder))
        self.sort_order_combo_box.currentTextChanged.connect(self.sort_tags)
        sort_layout.addWidget(sort_label)
        sort_layout.addWidget(self.sort_by_combo_box, stretch=1)
        sort_layout.addWidget(self.sort_order_combo_box, stretch=1)
        self.clear_filter_button = TallPushButton('Clear Image List Filter')
        self.clear_filter_button.setFixedHeight(
            int(self.clear_filter_button.sizeHint().height() * 1.5))
        self.all_tags_list = AllTagsList(self.proxy_tag_counter_model,
                                         all_tags_editor=self)
        self.tag_count_label = QLabel()
        # A container widget is required to use a layout with a `QDockWidget`.
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(self.filter_line_edit)
        layout.addLayout(click_action_layout)
        layout.addLayout(sort_layout)
        layout.addWidget(self.clear_filter_button)
        layout.addWidget(self.all_tags_list)
        layout.addWidget(self.tag_count_label)
        self.setWidget(container)

        self.proxy_tag_counter_model.modelReset.connect(
            self.update_tag_count_label)
        self.proxy_tag_counter_model.rowsInserted.connect(
            self.update_tag_count_label)
        self.proxy_tag_counter_model.rowsRemoved.connect(
            self.update_tag_count_label)
        self.filter_line_edit.textChanged.connect(self.set_filter)
        self.filter_line_edit.textChanged.connect(self.update_tag_count_label)
        self.click_action_combo_box.currentTextChanged.connect(
            self.set_selection_mode)
        self.set_selection_mode(self.click_action_combo_box.currentText())
        self.sort_tags()
        # A double-click opens the inline tag editor, whose delegate reads
        # the row's data: apply the deferred view reset first so the editor
        # is pre-filled with the tag the row currently shows.
        self.all_tags_list.doubleClicked.connect(self.flush_counter_view)

    @Slot()
    def flush_counter_view(self):
        # Apply the tag counter's view reset if a captioning run deferred
        # it, so the list and its selection map to the current tags (see
        # `TagCounterModel.flush_view_reset`).
        self.tag_counter_model.flush_view_reset()

    @Slot()
    def sort_tags(self):
        self.proxy_tag_counter_model.sort_by = (self.sort_by_combo_box
                                                .currentText())
        if self.sort_order_combo_box.currentText() == SortOrder.ASCENDING:
            sort_order = Qt.SortOrder.AscendingOrder
        else:
            sort_order = Qt.SortOrder.DescendingOrder
        # `invalidate()` must be called to force the proxy model to re-sort.
        self.proxy_tag_counter_model.invalidate()
        self.proxy_tag_counter_model.sort(0, sort_order)

    @Slot(str)
    def set_filter(self, filter_):
        # Replace escaped wildcard characters to make them compatible with
        # the `fnmatch` module.
        filter_ = filter_.replace(r'\?', '[?]').replace(r'\*', '[*]')
        self.proxy_tag_counter_model.filter = filter_
        # `invalidate()` must be called to force the proxy model to re-filter.
        self.proxy_tag_counter_model.invalidate()

    @Slot()
    def update_tag_count_label(self):
        total_tag_count = self.tag_counter_model.rowCount()
        filtered_tag_count = self.proxy_tag_counter_model.rowCount()
        self.tag_count_label.setText(f'{filtered_tag_count} / '
                                     f'{total_tag_count} Tags')

    @Slot(str)
    def set_selection_mode(self, click_action: str):
        if click_action == ClickAction.FILTER_IMAGES:
            self.all_tags_list.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection)
        elif click_action == ClickAction.ADD_TO_SELECTED:
            self.all_tags_list.setSelectionMode(
                QAbstractItemView.SelectionMode.SingleSelection)
            self.all_tags_list.selectionModel().select(
                self.all_tags_list.selectionModel().currentIndex(),
                QItemSelectionModel.SelectionFlag.ClearAndSelect)
