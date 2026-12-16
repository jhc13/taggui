"""
Tier 6, item 2 — the Image Tags pane (`ImageTagsEditor` / `TagInputBox` /
`ImageTagsList`; see `dev_local/testing_plan.md`).

The tests drive the real `MainWindow` offscreen and exercise the actual
widgets: the Add Tag box's paths (single-image fast path, duplicate
rejection, separator splitting, multi-image confirmation, grouped scope),
the token counter, the debounced description save, the grouped mode
enter/exit/refresh, and the tag-list keyboard paths (type-to-add, Delete,
edge cycling, copy to clipboard).
"""
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

import widgets.image_tags_editor as editor_module
from tests.helpers import make_image
from utils.settings import get_settings


def _select_images(main_window, rows: list[int]):
    """Select the given rows in the Images pane, first row current.

    `set_current_image_index` replaces the selection (extended selection
    mode), so it is used for the first row; the rest are added with `Select`
    (Qt's add-to-selection command — there is no `Add` flag).
    """
    view = main_window.image_list.list_view
    proxy = main_window.proxy_image_list_model
    view.set_current_image_index(proxy.index(rows[0], 0))
    for row in rows[1:]:
        view.selectionModel().select(proxy.index(row, 0),
                                     QItemSelectionModel.SelectionFlag.Select)


def _recorder(main_window) -> list:
    """Record `TagInputBox.tags_addition_requested` as (tags, source rows)."""
    box = main_window.image_tags_editor.tag_input_box
    emitted = []
    box.tags_addition_requested.connect(
        lambda tags, indices:
        emitted.append((list(tags), [index.row() for index in indices])))
    return emitted


def _load_two_images(load_window_images):
    return load_window_images(
        lambda d: [make_image(d / 'a.png'), make_image(d / 'b.png')])


# --- TagInputBox: no selection -------------------------------------------------

def test_add_tag_empty_is_noop(main_window):
    box = main_window.image_tags_editor.tag_input_box
    emitted = _recorder(main_window)
    box.setText('   ')
    box.add_tag('   ')
    # Whitespace only: nothing is emitted, nothing is cleared.
    assert emitted == []
    assert box.text() == '   '


def test_add_tag_without_images_flashes_and_keeps_text(main_window):
    box = main_window.image_tags_editor.tag_input_box
    emitted = _recorder(main_window)
    box.setText('ghost')
    box.add_tag('ghost')
    # No image to add to: nothing is emitted, the typed text is kept (the
    # no-selection path does not clear it, unlike the duplicate path) and
    # the "rejected" red border is flashed.
    assert emitted == []
    assert box.text() == 'ghost'
    assert '#e03c3c' in box.styleSheet()


# --- TagInputBox: single-image fast path ---------------------------------------

def test_add_tag_single_image_fast_path_persists(load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    image = model.images[0]
    emitted = _recorder(window)
    box.add_tag('cat')
    # The fast path writes straight into the tag list model (no
    # `tags_addition_requested`); the window's `dataChanged` slot picks it
    # up and persists it (a single-image save is synchronous)...
    assert emitted == []
    assert editor.image_tag_list_model.stringList() == ['cat']
    assert image.tags == ['cat']
    tags, description, _ = model.storage.load_image(image.path)
    assert tags == ['cat']
    assert description == ''
    # ...and the undo entry is named by the MainWindow slot.
    assert model.undo_stack[-1].action_name == 'Add Tag'


def test_add_tag_duplicate_case_insensitive_rejected(load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    box = window.image_tags_editor.tag_input_box
    emitted = _recorder(window)
    box.add_tag('Cat')
    box.add_tag('cat')
    # A tag that only differs in letter case is rejected with the flash;
    # the box is cleared and nothing is added or emitted.
    assert emitted == []
    assert model.images[0].tags == ['Cat']
    assert box.text() == ''
    assert '#e03c3c' in box.styleSheet()


def test_add_tag_separator_split_emits_all_tags(load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    box = window.image_tags_editor.tag_input_box
    emitted = _recorder(window)
    box.add_tag('cat, dog')
    # Two tags: not the single-tag fast path, but with one target image
    # there is nothing to confirm, so the box emits and the model adds
    # both.
    assert emitted == [(['cat', 'dog'], [0])]
    assert model.images[0].tags == ['cat', 'dog']


# --- TagInputBox: multi-image selection -----------------------------------------

def _disable_variant_grid():
    # With the variant grid view enabled (the default), selecting 2+ images
    # automatically puts the pane into grouped mode, which suppresses the
    # per-add confirmation. Disable it to test the plain multi-image path.
    get_settings().setValue('variant_grid_view_enabled', False)


def test_add_tag_multi_image_single_tag_confirms(load_window_images,
                                                 monkeypatch):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    box = window.image_tags_editor.tag_input_box
    _disable_variant_grid()
    _select_images(window, [0, 1])
    assert not window.image_tags_editor.is_group_mode()
    questions = []

    def _confirm(title, question):
        questions.append((title, question))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(editor_module, 'get_confirmation_dialog_reply',
                        _confirm)
    emitted = _recorder(window)
    box.add_tag('dog')
    assert questions == [('Add Tag', 'Add tag "dog" to 2 selected images?')]
    assert emitted == [(['dog'], [0, 1])]
    assert model.images[0].tags == ['dog']
    assert model.images[1].tags == ['dog']
    assert model.undo_stack[-1].action_name == 'Add Tag'
    # The batch save is asynchronous (save pool); wait for it, then check
    # the disk.
    model.save_thread_pool.waitForDone(30_000)
    for image in model.images:
        tags, _, _ = model.storage.load_image(image.path)
        assert tags == ['dog']


def test_add_tag_multi_image_multiple_tags_question(load_window_images,
                                                    monkeypatch):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    box = window.image_tags_editor.tag_input_box
    _disable_variant_grid()
    _select_images(window, [0, 1])
    questions = []

    def _confirm(title, question):
        questions.append((title, question))
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(editor_module, 'get_confirmation_dialog_reply',
                        _confirm)
    emitted = _recorder(window)
    box.setText('cat, dog')
    box.add_tag('cat, dog')
    assert questions == [('Add Tag', 'Add tags to 2 selected images?')]
    # A No answer adds nothing and keeps the typed text (the Enter handler
    # would clear it; a direct `add_tag` does not).
    assert emitted == []
    assert model.images[0].tags == []
    assert model.images[1].tags == []
    assert box.text() == 'cat, dog'


def test_add_tag_multi_image_noop_rejected(load_window_images, monkeypatch):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    box = window.image_tags_editor.tag_input_box
    _disable_variant_grid()
    _select_images(window, [0, 1])
    box.add_tag('dog')  # seeds both images (confirmation stubbed to Yes)
    assert model.images[0].tags == ['dog']
    assert model.images[1].tags == ['dog']
    # Every target already has the tag: rejected with the flash, without
    # a confirmation and without an emission.
    questions = []
    monkeypatch.setattr(
        editor_module, 'get_confirmation_dialog_reply',
        lambda title, question: questions.append((title, question)))
    emitted = _recorder(window)
    box.add_tag('dog')
    assert questions == []
    assert emitted == []
    assert model.images[0].tags == ['dog']
    assert model.images[1].tags == ['dog']
    assert box.text() == ''
    assert '#e03c3c' in box.styleSheet()


# --- TagInputBox: grouped (multi-image) mode ------------------------------------

def test_enter_group_mode_switches_visibility(main_window, load_window_images):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    peeks = []
    editor.grid_peek_changed.connect(peeks.append)
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    assert editor.is_group_mode()
    assert not editor.image_tags_list.isVisible()
    assert editor.group_tags_panel.isVisible()
    assert editor.scope_button.isVisible()
    # The grouped session starts with the scope off ("add to all")...
    assert not editor.scope_button.isChecked()
    assert editor.scope_button.text() == 'All images'
    assert not editor.tag_input_box.pending_scope_current
    # ...and the plain prompt as the Add Tag placeholder.
    assert editor.tag_input_box.group_mode_active
    assert editor.tag_input_box.placeholderText() == 'Add Tag'
    # Exiting restores the single-image view and reports the peek release.
    editor.exit_group_mode()
    assert not editor.is_group_mode()
    assert editor.image_tags_list.isVisible()
    assert not editor.group_tags_panel.isVisible()
    assert not editor.tag_input_box.group_mode_active
    assert editor.tag_input_box.placeholderText() == 'Add Tag'
    assert peeks == [False]


def test_group_mode_add_goes_to_all_selected_without_confirm(
        load_window_images, monkeypatch):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    confirm_calls = []
    monkeypatch.setattr(
        editor_module, 'get_confirmation_dialog_reply',
        lambda title, question: confirm_calls.append((title, question)))
    emitted = _recorder(window)
    box.add_tag('zoo')
    # Group mode suppresses the per-add confirmation and targets every
    # selected image (scope off)...
    assert confirm_calls == []
    assert emitted == [(['zoo'], [0, 1])]
    assert model.images[0].tags == ['zoo']
    assert model.images[1].tags == ['zoo']
    # ...and confirms the scope in the placeholder.
    assert box.placeholderText() == '\u2713 Added to all 2 images'


def test_group_mode_scope_current_targets_only_current(load_window_images):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    editor.scope_button.setChecked(True)
    assert box.pending_scope_current
    assert editor.scope_button.text() == 'Current image only'
    emitted = _recorder(window)
    box.add_tag('y')
    assert emitted == [(['y'], [0])]
    assert model.images[0].tags == ['y']
    assert model.images[1].tags == []
    assert box.placeholderText() == '\u2713 Added to current image'


def test_group_mode_noop_add_rejected(load_window_images):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    _select_images(window, [0, 1])
    box.add_tag('dog')  # seeds both images (confirmation stubbed to Yes)
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    emitted = _recorder(window)
    box.add_tag('dog')
    # Both group members already have the tag: rejected, nothing changes.
    assert emitted == []
    assert model.images[0].tags == ['dog']
    assert model.images[1].tags == ['dog']
    assert box.text() == ''
    assert '#e03c3c' in box.styleSheet()


def test_update_group_selection_same_selection_keeps_panel(load_window_images,
                                                           monkeypatch):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    calls = []
    monkeypatch.setattr(editor.group_tags_panel, 'set_images',
                        lambda *args, **kwargs: calls.append(args))
    # Moving only the current image (arrowing within the selection) leaves
    # the panel untouched, so its tag selection is not reset...
    editor.update_group_selection([model.index(0), model.index(1)],
                                  model.index(1))
    assert calls == []
    assert editor.current_group_image_index().row() == 1
    # ...but a changed selection refreshes it.
    editor.update_group_selection([model.index(1)], model.index(1))
    assert len(calls) == 1


def test_load_image_tags_in_group_mode_only_remaps_current(load_window_images):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    proxy = window.proxy_image_list_model
    editor.load_image_tags(proxy.index(1, 0))
    # The grouped view is kept: only the "current" (scope) image moved, and
    # the per-image tag list model is not reloaded.
    assert editor.image_index.row() == 1
    assert editor.current_group_image_index().row() == 1
    assert editor.image is model.images[0]
    assert editor.image_tag_list_model.stringList() == []


def test_an_invalid_current_index_empties_the_pane(load_window_images):
    # Regression (B4): when the current index is invalid (the model reset
    # while a directory is loading, or the filter hiding everything on a
    # group-mode exit), the pane must be emptied: the previous image's tags
    # and description must not linger — edits there would be misdirected
    # (no image to write them to) or silently dropped.
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    proxy = window.proxy_image_list_model

    tags = ['cat', 'dog']
    model.update_image_tags(model.index(0, 0), tags)
    model.update_image_description(model.index(0, 0), 'a description')
    editor.load_image_tags(proxy.index(0, 0))
    assert editor.image_tag_list_model.stringList() == tags
    assert editor.description_editor.toPlainText() == 'a description'

    # An out-of-range proxy row maps to an invalid source index: the image
    # is None, the stale index is dropped, and the pane is emptied.
    editor.load_image_tags(proxy.index(99, 0))
    assert editor.image is None
    assert editor.image_index is None
    assert editor.image_tag_list_model.stringList() == []
    assert editor.description_editor.toPlainText() == ''


def test_filter_mode_auto_sets_scope_button(main_window):
    editor = main_window.image_tags_editor
    editor._on_filter_mode_changed('differences')
    assert editor.scope_button.isChecked()
    assert editor.tag_input_box.pending_scope_current
    editor._on_filter_mode_changed('common')
    assert not editor.scope_button.isChecked()
    assert not editor.tag_input_box.pending_scope_current
    # 'all' leaves the toggle as the user last set it.
    editor.scope_button.setChecked(True)
    editor._on_filter_mode_changed('all')
    assert editor.scope_button.isChecked()


# --- Token counter --------------------------------------------------------------

def test_count_tokens_label(main_window, clip_tokenizer):
    editor = main_window.image_tags_editor
    editor.image_tag_list_model.setStringList(['cat'])
    # `setStringList` resets the model, which the editor hooks into.
    expected = len(clip_tokenizer('cat').input_ids) - 2
    assert editor.token_count_label.text() == f'{expected} / 75 Tokens'
    assert editor.token_count_label.styleSheet() == ''


def test_count_tokens_red_above_threshold(main_window, clip_tokenizer):
    editor = main_window.image_tags_editor
    tags = [f'tok{i:03d}' for i in range(100)]
    editor.image_tag_list_model.setStringList(tags)
    caption = editor.tag_separator.join(tags)
    expected = len(clip_tokenizer(caption).input_ids) - 2
    assert expected > 75
    assert editor.token_count_label.text() == f'{expected} / 75 Tokens'
    assert editor.token_count_label.styleSheet() == 'color: red;'


# --- Description editor ---------------------------------------------------------

def test_description_edit_debounces_to_save(load_window_images, qtbot):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    image = model.images[0]
    saved = []
    editor.image_data_save_requested.connect(saved.append)
    # `waitSignal` only builds the blocker; `.wait()` does the waiting.
    blocker = qtbot.waitSignal(editor.image_data_save_requested,
                               timeout=5_000)
    editor.description_editor.setPlainText('hello world')
    # The edit lands on the image immediately, but the save is debounced
    # (600 ms of silence).
    assert image.description == 'hello world'
    assert editor.description_save_timer.isActive()
    blocker.wait()
    assert saved == [image]
    assert image.description == 'hello world'
    _, description, _ = model.storage.load_image(image.path)
    assert description == 'hello world'


def test_description_programmatic_set_is_not_an_edit(load_window_images,
                                                     qtbot):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    image = model.images[0]
    saved = []
    editor.image_data_save_requested.connect(saved.append)
    # Setting the editor to exactly the image's current description (what
    # `set_image_description` does on load) is not an edit: no save is
    # scheduled, and none happens past the debounce either.
    image.description = 'same'
    editor.description_editor.setPlainText('same')
    assert not editor.description_save_timer.isActive()
    qtbot.wait(700)
    assert saved == []


# --- Tag list keyboard paths -----------------------------------------------------

def test_delete_key_removes_selected_tag(load_window_images, qtbot):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    box.add_tag('cat')
    box.add_tag('dog')
    tag_list = editor.image_tags_list
    tag_list.select_tag(0)
    qtbot.keyClick(tag_list, Qt.Key.Key_Delete)
    assert editor.image_tag_list_model.stringList() == ['dog']
    assert model.images[0].tags == ['dog']
    assert model.undo_stack[-1].action_name == 'Delete Tag'
    # The tag below the removed one is selected next.
    assert [index.row() for index in tag_list.selectedIndexes()] == [0]


def test_typing_in_tag_list_redirects_to_box(load_window_images, qtbot):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    tag_list = editor.image_tags_list
    tag_list.selectionModel().clearSelection()
    tag_list.setFocus()
    qtbot.keyClick(tag_list, 'x')
    # The character was redirected to the Add Tag box, which now has focus
    # (with a promise to give it back after the add)...
    assert box.hasFocus()
    assert box.text() == 'x'
    # ...and Enter adds it through the fast path and returns the focus.
    qtbot.keyClick(box, Qt.Key.Key_Return)
    assert model.images[0].tags == ['x']
    assert box.text() == ''
    assert tag_list.hasFocus()


# --- Grouped tag list keyboard paths -----------------------------------------------

def _load_two_tagged_images(load_window_images):
    """Two images with distinct tags (assigned directly, no save: the grouped
    panel reads the tags straight off the Image objects).

    Grouped rows: alpha 1/2, bravo 2/2, charlie 1/2.
    """
    window = _load_two_images(load_window_images)
    window.image_list_model.images[0].tags = ['alpha', 'bravo']
    window.image_list_model.images[1].tags = ['bravo', 'charlie']
    return window


def test_group_mode_typing_with_selection_type_aheads(load_window_images,
                                                      qtbot):
    window = _load_two_tagged_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    tag_list = editor.group_tags_panel.tag_list
    tag_list.setFocus()
    # "bravo" (row 1) is selected; typing "c" must NOT start a new tag in the
    # Add Tag box: it is a type-ahead that selects "charlie", matching the
    # single-image tag list.
    tag_list.selectionModel().select(
        editor.group_tags_panel._model.index(1, 0),
        QItemSelectionModel.SelectionFlag.ClearAndSelect)
    qtbot.keyClick(tag_list, 'c')
    assert not box.hasFocus()
    assert box.text() == ''
    assert [index.data(Qt.ItemDataRole.DisplayRole)
            for index in tag_list.selectedIndexes()] == ['charlie']


def test_group_mode_typing_without_selection_redirects_to_box(load_window_images,
                                                              qtbot):
    window = _load_two_tagged_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    tag_list = editor.group_tags_panel.tag_list
    tag_list.setFocus()
    tag_list.selectionModel().clearSelection()
    # Nothing is selected: typing still starts a new tag in the Add Tag box
    # (the pre-existing behavior, kept for parity with the single-image list,
    # which also redirects only when no tag is selected).
    qtbot.keyClick(tag_list, 'x')
    assert box.hasFocus()
    assert box.text() == 'x'


def test_group_mode_typing_on_scope_button_redirects_to_box(load_window_images,
                                                            qtbot):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    editor.enter_group_mode([model.index(0), model.index(1)], model.index(0))
    # The other grouped controls have no type-ahead: typing there still starts
    # a new tag in the Add Tag box.
    editor.scope_button.setFocus()
    qtbot.keyClick(editor.scope_button, 'x')
    assert box.hasFocus()
    assert box.text() == 'x'


def test_down_at_edge_cycles_selected_images(load_window_images, qtbot):
    window = _load_two_images(load_window_images)
    model = window.image_list_model
    editor = window.image_tags_editor
    # Keep the classic single-image view (the grouped view hides this list).
    _disable_variant_grid()
    _select_images(window, [0, 1])
    tag_list = editor.image_tags_list
    tag_list.setFocus()
    # The current image (row 0) is the first of the two selected and the
    # tag list is empty, so every direction is "at an edge": Down moves
    # the current image to the next selected one, keeping the selection.
    qtbot.keyClick(tag_list, Qt.Key.Key_Down)
    view = window.image_list.list_view
    assert [index.row() for index in view.selectedIndexes()] == [0, 1]
    assert view.selectionModel().currentIndex().row() == 1
    assert editor.image_index.row() == 1


# --- Tag list selection helpers --------------------------------------------------

def test_selected_tags_single_mode(load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    box.add_tag('cat')
    box.add_tag('dog')
    editor.image_tags_list.select_tag(1)
    assert editor.selected_tags() == ['dog']
    # Out of group mode the grouped selection is always empty.
    assert editor.selected_group_tags() == []


def test_copy_selected_tags_to_clipboard(load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    editor = window.image_tags_editor
    box = editor.tag_input_box
    box.add_tag('cat')
    box.add_tag('dog')
    tag_list = editor.image_tags_list
    tag_list.selectionModel().clearSelection()
    assert tag_list.copy_selected_tags_to_clipboard() is False
    tag_list.select_tag(0)
    tag_list.selectionModel().select(
        editor.image_tag_list_model.index(1, 0),
        QItemSelectionModel.SelectionFlag.Select)
    assert tag_list.copy_selected_tags_to_clipboard() is True
    assert QApplication.clipboard().text() == 'cat, dog'
