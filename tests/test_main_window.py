"""
Tier 6, item 1 — the `MainWindow` glue (see `dev_local/testing_plan.md`).

`MainWindow` is where the model's pending-delta flags are consumed (`
on_image_data_changed` is the single `dataChanged` handler), where the
database tag-name cache lives, and where the captioning run's deferred All
Tags view reset is switched on and off. The tests construct a real
`MainWindow` offscreen and drive the slots directly with the model's flags
set — exactly the states `ImageListModel` produces around a save.
"""
from collections import Counter
from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from tests.helpers import make_image

# The `main_window` fixture (a fully constructed window plus pool draining
# on teardown) lives in `tests/conftest.py`; the Tier-6 widget test files
# share it.


def _index(main_window, row: int = 0):
    """A (possibly invalid, for an empty model) index from the source model."""
    return main_window.image_list_model.index(row, 0)


def _process_until(condition, timeout: float = 5.0):
    """Spin the event loop until `condition()` holds.

    Worker-thread signals are delivered to the GUI thread asynchronously
    (queued connections), so a `qtbot.waitSignal` on such a signal can
    return before the connected slot has run.
    """
    import time
    from PySide6.QtCore import QCoreApplication
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QCoreApplication.processEvents()
    assert condition(), 'condition not met within timeout'


# --- Construction -------------------------------------------------------------

def test_constructs_and_wires_back_references(main_window):
    model = main_window.image_list_model
    # The circular wiring `MainWindow.__init__` performs: the model needs the
    # proxy (filter scopes) and the selection model (scope checks).
    assert model.proxy_image_list_model is main_window.proxy_image_list_model
    assert model.image_list_selection_model is not None
    # The default storage backend is the database.
    from models.image_storage import SqliteStorage
    assert isinstance(model.storage, SqliteStorage)
    # Nothing is loaded yet.
    assert main_window.directory_path is None
    assert model.rowCount() == 0
    assert main_window.tag_counter_model.tag_counter == Counter()
    assert main_window.tag_suggestion_model.suggestions == []
    assert main_window._cached_database_tag_names is None
    assert main_window._tag_names_generation == 0
    assert main_window.tag_counter_model.defer_view_reset is False


# --- `on_image_data_changed` (the single `dataChanged` handler) ---------------

def test_thumbnail_only_change_is_ignored(main_window, monkeypatch):
    counter = main_window.tag_counter_model
    calls = {'count_tags': 0, 'apply_tag_delta': 0, 'suggestions': 0}
    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: calls.__setitem__('count_tags',
                                                          calls['count_tags'] + 1))
    monkeypatch.setattr(counter, 'apply_tag_delta',
                        lambda old, new: calls.__setitem__('apply_tag_delta',
                                                           calls['apply_tag_delta'] + 1))
    monkeypatch.setattr(main_window.tag_suggestion_model, 'update_suggestions',
                        lambda s: calls.__setitem__('suggestions',
                                                    calls['suggestions'] + 1))
    first, last = _index(main_window), _index(main_window, 1)
    main_window.on_image_data_changed(first, last,
                                      [Qt.ItemDataRole.DecorationRole])
    assert calls == {'count_tags': 0, 'apply_tag_delta': 0, 'suggestions': 0}


def test_tag_delta_is_applied_incrementally(main_window, monkeypatch):
    """`_pending_tag_delta`: one `apply_tag_delta`, no full recount."""
    model = main_window.image_list_model
    model._pending_tag_delta = (['cat'], ['cat', 'dog'])
    counter = main_window.tag_counter_model
    # The counter already holds the image's old tags (a full recount ran at
    # directory load; every delta is consistent with it).
    counter.tag_counter = Counter({'cat': 1})
    real_apply = counter.apply_tag_delta
    deltas, recounts = [], []

    def spy_apply(old, new):
        deltas.append((old, new))
        real_apply(old, new)

    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: recounts.append(images))
    monkeypatch.setattr(counter, 'apply_tag_delta', spy_apply)
    # A cache hit keeps the path free of any database access.
    main_window._cached_database_tag_names = ['cat']
    main_window.on_image_data_changed(_index(main_window), _index(main_window),
                                      [Qt.ItemDataRole.DisplayRole])
    assert deltas == [(['cat'], ['cat', 'dog'])]
    assert recounts == []
    # The flag is consumed by exactly this emission.
    assert model._pending_tag_delta is None
    # The counter really holds the adjusted counts.
    assert counter.tag_counter == Counter({'cat': 1, 'dog': 1})


def test_sync_deltas_are_applied_per_pair(main_window, monkeypatch):
    """`_pending_sync_deltas`: one `apply_tag_delta` per synced copy."""
    model = main_window.image_list_model
    model._pending_sync_deltas = [[['a'], ['b']], [['c'], ['d', 'e']]]
    counter = main_window.tag_counter_model
    counter.tag_counter = Counter({'a': 1, 'c': 1})
    real_apply = counter.apply_tag_delta
    deltas, recounts = [], []

    def spy_apply(old, new):
        deltas.append((old, new))
        real_apply(old, new)

    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: recounts.append(images))
    monkeypatch.setattr(counter, 'apply_tag_delta', spy_apply)
    main_window._cached_database_tag_names = []
    main_window.on_image_data_changed(_index(main_window), _index(main_window),
                                      [Qt.ItemDataRole.DisplayRole])
    assert deltas == [(['a'], ['b']), (['c'], ['d', 'e'])]
    assert recounts == []
    assert model._pending_sync_deltas is None
    assert counter.tag_counter == Counter({'b': 1, 'd': 1, 'e': 1})


def test_tag_delta_and_sync_deltas_together(main_window, monkeypatch):
    """A single-image save that refreshed duplicate copies sets both flags for
    the same emission; every image gets its own delta."""
    model = main_window.image_list_model
    model._pending_tag_delta = (['cat'], ['cat', 'dog'])
    model._pending_sync_deltas = [[['cat'], ['cat', 'dog']]]
    counter = main_window.tag_counter_model
    # The image plus one duplicate copy, each with the old tags.
    counter.tag_counter = Counter({'cat': 2})
    real_apply = counter.apply_tag_delta
    deltas = []

    def spy_apply(old, new):
        deltas.append((old, new))
        real_apply(old, new)

    monkeypatch.setattr(counter, 'apply_tag_delta', spy_apply)
    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: pytest.fail('unexpected full recount'))
    main_window._cached_database_tag_names = ['cat']
    main_window.on_image_data_changed(_index(main_window), _index(main_window),
                                      [Qt.ItemDataRole.DisplayRole])
    assert deltas == [(['cat'], ['cat', 'dog']), (['cat'], ['cat', 'dog'])]
    assert model._pending_tag_delta is None
    assert model._pending_sync_deltas is None
    assert counter.tag_counter == Counter({'cat': 2, 'dog': 2})


def test_description_only_change_skips_the_counter(main_window, monkeypatch):
    """`_pending_description_only`: no recount, no delta, no suggestion
    refresh — the tag set is unchanged."""
    model = main_window.image_list_model
    model._pending_description_only = True
    counter = main_window.tag_counter_model
    calls = {'count_tags': 0, 'apply_tag_delta': 0, 'suggestions': 0}
    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: calls.__setitem__('count_tags', 1))
    monkeypatch.setattr(counter, 'apply_tag_delta',
                        lambda old, new: calls.__setitem__('apply_tag_delta', 1))
    monkeypatch.setattr(main_window.tag_suggestion_model, 'update_suggestions',
                        lambda s: calls.__setitem__('suggestions', 1))
    main_window.on_image_data_changed(_index(main_window), _index(main_window),
                                      [Qt.ItemDataRole.DisplayRole])
    assert calls == {'count_tags': 0, 'apply_tag_delta': 0, 'suggestions': 0}
    assert model._pending_description_only is False


def test_no_flags_recounts_and_invalidates_the_cache(main_window, monkeypatch):
    """A batch operation / undo-Redo (no known deltas): one full recount and
    a cache invalidation (the refresh below re-queries the names)."""
    model = main_window.image_list_model
    counter = main_window.tag_counter_model
    real_invalidate = main_window.invalidate_database_tag_names
    recounted, invalidated = [], []

    def spy_invalidate():
        invalidated.append(1)
        real_invalidate()

    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: recounted.append(images))
    monkeypatch.setattr(main_window, 'invalidate_database_tag_names',
                        spy_invalidate)
    # Keep the refresh inside the invalidation free of any real database
    # query (the cache was just dropped, so a miss would start a worker).
    monkeypatch.setattr(main_window, '_database_tag_names',
                        lambda: None)
    generation_before = main_window._tag_names_generation
    main_window._cached_database_tag_names = ['stale']
    main_window.on_image_data_changed(_index(main_window), _index(main_window),
                                      [Qt.ItemDataRole.DisplayRole])
    assert len(recounted) == 1
    assert recounted[0] is model.images
    assert invalidated == [1]
    assert main_window._cached_database_tag_names is None
    assert main_window._tag_names_generation == generation_before + 1


def test_directory_load_chunk_merge_leaves_the_counter_untouched(main_window,
                                                                 monkeypatch):
    """While a directory load is in flight, the chunk merges must not touch the
    counter (the one full recount happens in `on_directory_loaded`), but the
    tag editor is still reloaded."""
    model = main_window.image_list_model
    model.directory_load_worker = object()
    counter = main_window.tag_counter_model
    calls = {'count_tags': 0, 'apply_tag_delta': 0}
    monkeypatch.setattr(counter, 'count_tags',
                        lambda images: calls.__setitem__('count_tags', 1))
    monkeypatch.setattr(counter, 'apply_tag_delta',
                        lambda old, new: calls.__setitem__('apply_tag_delta', 1))
    reloaded = []
    monkeypatch.setattr(main_window.image_tags_editor,
                        'reload_image_tags_if_changed',
                        lambda first, last: reloaded.append((first, last)))
    first, last = _index(main_window), _index(main_window, 1)
    main_window.on_image_data_changed(first, last,
                                      [Qt.ItemDataRole.DisplayRole])
    assert calls == {'count_tags': 0, 'apply_tag_delta': 0}
    assert reloaded == [(first, last)]


# --- Tag suggestions and the database tag-name cache ---------------------------

def test_update_tag_suggestions_merges_database_names(main_window):
    """Database mode: the loaded images' tags with their counts, plus every
    database-only tag with a zero count, most used first (ties alphabetical)."""
    counter = main_window.tag_counter_model
    counter.tag_counter = Counter({'cat': 3, 'dog': 1})
    counter.most_common_tags = counter.tag_counter.most_common()
    main_window._cached_database_tag_names = ['zebra', 'alpha']
    main_window.update_tag_suggestions()
    assert main_window.tag_suggestion_model.suggestions == [
        ('cat', 3), ('dog', 1), ('alpha', 0), ('zebra', 0)]


def test_update_tag_suggestions_local_only_for_text_backend(main_window):
    """Text-file mode: no database exists, so the suggestions are the loaded
    images' tags only, and no tag-name query is started."""
    from utils.settings import get_settings
    get_settings().setValue('storage_backend', 'text')
    counter = main_window.tag_counter_model
    counter.tag_counter = Counter({'cat': 3, 'dog': 1})
    counter.most_common_tags = counter.tag_counter.most_common()
    main_window.update_tag_suggestions()
    assert main_window.tag_suggestion_model.suggestions == [
        ('cat', 3), ('dog', 1)]
    assert main_window._tag_names_inflight_generation is None


def test_update_tag_suggestions_starts_one_task_on_cache_miss(
        main_window, monkeypatch):
    """Database mode, cache empty: the names are filled by a worker thread
    (a second query for the same generation is not started), the loaded
    images' tags are offered in the meantime, and the result is merged when
    the task reports it. The task's database lookup is patched (the module
    resolves it at run time exactly so tests can do this)."""
    import widgets.main_window as main_window_module
    counter = main_window.tag_counter_model
    counter.tag_counter = Counter({'cat': 3})
    counter.most_common_tags = counter.tag_counter.most_common()
    monkeypatch.setattr(main_window_module, 'get_database_tag_names',
                        lambda path: ['alpha', 'beta'])
    # Capture the task at construction (the worker may register and
    # self-discard it before the GUI thread runs again).
    created = []
    real_task = main_window_module.DatabaseTagNamesTask

    class RecordingTask(real_task):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(main_window_module, 'DatabaseTagNamesTask',
                        RecordingTask)

    main_window.update_tag_suggestions()
    # A cache miss starts exactly one query...
    assert len(created) == 1
    assert main_window._tag_names_inflight_generation == 0
    # ...and offers the loaded images' tags in the meantime.
    assert main_window.tag_suggestion_model.suggestions == [('cat', 3)]
    # A second refresh while the query is in flight starts nothing.
    main_window.update_tag_suggestions()
    assert len(created) == 1
    assert main_window._cached_database_tag_names is None

    # The worker reports the names; they are cached and merged in. The
    # worker may have already emitted (the patched lookup is instant and no
    # event loop has run since the task started), so wait on the effect,
    # not on the signal: a `waitSignal` connected after the emission would
    # time out, and a discarded blocker leaves its `_quit_loop_by_signal`
    # slot queued behind the test -> segfault in a later test once the
    # sender (and the blocker with it) is collected.
    task = created[0]
    # The slot that caches the names runs on the GUI thread, queued after
    # the worker's emission: let it run before asserting.
    _process_until(
        lambda: main_window._cached_database_tag_names is not None,
        timeout=30.0)
    assert main_window._cached_database_tag_names == ['alpha', 'beta']
    assert main_window._tag_names_inflight_generation is None
    assert main_window.tag_suggestion_model.suggestions == [
        ('cat', 3), ('alpha', 0), ('beta', 0)]
    # The task removes itself from the registry right after reporting (the
    # discard and the queued delivery have no ordering between them).
    _process_until(lambda: task not in main_window._tag_name_tasks)


def test_database_tag_names_ready_applies_and_merges(main_window):
    counter = main_window.tag_counter_model
    counter.tag_counter = Counter({'cat': 3})
    counter.most_common_tags = counter.tag_counter.most_common()
    main_window._tag_names_inflight_generation = 0
    main_window.on_database_tag_names_ready(0, ['alpha', 'beta'])
    assert main_window._cached_database_tag_names == ['alpha', 'beta']
    assert main_window._tag_names_inflight_generation is None
    assert main_window.tag_suggestion_model.suggestions == [
        ('cat', 3), ('alpha', 0), ('beta', 0)]


def test_database_tag_names_ready_discards_stale_generation(main_window):
    """A newer invalidation bumped the generation while the query was in
    flight: the stale result must not clear the newer query's marker."""
    main_window._tag_names_generation = 5
    main_window._tag_names_inflight_generation = 5
    main_window.on_database_tag_names_ready(4, ['stale'])
    assert main_window._cached_database_tag_names is None
    assert main_window._tag_names_inflight_generation == 5


def test_database_tag_names_failed_clears_inflight_marker(main_window):
    """A failed query clears the marker so the next refresh retries."""
    main_window._tag_names_inflight_generation = 0
    main_window.on_database_tag_names_failed(0)
    assert main_window._tag_names_inflight_generation is None


def test_database_tag_names_failed_discards_stale_generation(main_window):
    main_window._tag_names_generation = 5
    main_window._tag_names_inflight_generation = 5
    main_window.on_database_tag_names_failed(4)
    assert main_window._tag_names_inflight_generation == 5


# --- Storage backend / database switches ---------------------------------------

def test_apply_storage_backend_switches_storage_and_invalidates_cache(
        main_window, monkeypatch):
    from models.image_storage import TextFileStorage
    messages = []
    monkeypatch.setattr(QMessageBox, 'information',
                        staticmethod(lambda *args: messages.append(args)))
    main_window._cached_database_tag_names = ['stale']
    main_window._tag_names_generation = 3
    main_window._apply_storage_backend('text')
    from utils.settings import get_settings
    assert get_settings().value('storage_backend', type=str) == 'text'
    assert isinstance(main_window.image_list_model.storage, TextFileStorage)
    # The switch invalidates the cache and bumps the generation (discarding
    # any in-flight query for the old backend's names).
    assert main_window._cached_database_tag_names is None
    assert main_window._tag_names_generation == 4
    assert len(messages) == 1
    assert 'Switched to text-file storage. No data was moved.' in \
        messages[0][2]


def test_apply_storage_backend_reports_migrated_count(main_window, monkeypatch):
    from models.image_storage import SqliteStorage
    import widgets.main_window as main_window_module
    messages = []
    monkeypatch.setattr(QMessageBox, 'information',
                        staticmethod(lambda *args: messages.append(args)))
    # The switch invalidates the tag-name cache; the miss starts the real
    # worker, which would otherwise query the real database.
    monkeypatch.setattr(main_window_module, 'get_database_tag_names',
                        lambda path: [])
    from utils.settings import get_settings
    get_settings().setValue('storage_backend', 'text')
    main_window._apply_storage_backend('sqlite', migrated_count=3)
    assert get_settings().value('storage_backend', type=str) == 'sqlite'
    assert isinstance(main_window.image_list_model.storage, SqliteStorage)
    assert len(messages) == 1
    assert ('Switched to database storage — imported 3 images into the '
            'database.') in messages[0][2]


def test_on_database_changed_repoints_storage_and_invalidates_cache(
        main_window, isolated_env, monkeypatch):
    from models.image_storage import SqliteStorage
    import widgets.main_window as main_window_module
    new_db = isolated_env.parent / 'other' / 'new.sqlite3'
    # The invalidation's refresh would otherwise start a real worker that
    # queries the (brand new) database.
    monkeypatch.setattr(main_window_module, 'get_database_tag_names',
                        lambda path: [])
    from utils.settings import get_settings
    get_settings().setValue('database_path', str(new_db))
    main_window._cached_database_tag_names = ['stale']
    main_window._tag_names_generation = 1
    main_window.on_database_changed()
    storage = main_window.image_list_model.storage
    assert isinstance(storage, SqliteStorage)
    assert Path(storage.db_path) == new_db
    assert main_window._cached_database_tag_names is None
    assert main_window._tag_names_generation == 2


# --- Captioning run: the deferred All Tags view reset ---------------------------

def test_on_is_captioning_changed_defers_and_flushes(main_window):
    counter = main_window.tag_counter_model
    flushes = []
    real_flush = counter.flush_view_reset

    def spy():
        flushes.append(1)
        real_flush()

    counter.flush_view_reset = spy
    assert counter.defer_view_reset is False
    main_window.on_is_captioning_changed(True)
    assert counter.defer_view_reset is True
    assert flushes == []
    main_window.on_is_captioning_changed(False)
    assert counter.defer_view_reset is False
    assert flushes == [1]


def test_deferred_updates_flush_at_run_end(main_window):
    """Updates during a captioning run accumulate (the view keeps the last
    reset), and `on_is_captioning_changed(False)` applies exactly one reset
    with the final counts."""
    counter = main_window.tag_counter_model
    counter.tag_counter = Counter({'a': 1})
    counter.most_common_tags = [('a', 1)]
    main_window.on_is_captioning_changed(True)
    counter.apply_tag_delta(['a'], ['a', 'b'])
    counter.apply_tag_delta(['b'], ['b', 'c'])
    # The run deferred the view reset: the counts moved, the view did not.
    assert counter.defer_view_reset is True
    assert counter.tag_counter == Counter({'a': 1, 'b': 1, 'c': 1})
    assert counter.most_common_tags == [('a', 1), ('b', 1), ('c', 1)]
    assert counter._view_reset_pending is True
    resets = []
    real_begin = counter.beginResetModel
    counter.beginResetModel = lambda: (resets.append(1), real_begin())[-1]
    main_window.on_is_captioning_changed(False)
    assert counter.defer_view_reset is False
    assert counter._view_reset_pending is False
    assert resets == [1]


# --- `on_caption_generated` (the caption is applied by path) ---------------------


def test_caption_generated_applies_the_tags_by_path(load_window_images):
    """The signal carries the image's path, and the slot re-resolves the
    row at the moment of the write: the image receives the caption's tags,
    and the counter moves through the per-caption delta path (the model's
    `dataChanged`, not a second handler)."""
    window = load_window_images(
        lambda d: [make_image(d / 'a.png'), make_image(d / 'b.png')])
    model = window.image_list_model
    window.auto_captioner.caption_generated.emit(
        str(model.images[0].path), '', ['caption tag'])
    assert model.images[0].tags == ['caption tag']
    assert model.images[1].tags == []
    assert window.tag_counter_model.tag_counter == \
        Counter({'caption tag': 1})


def test_caption_generated_applies_the_description_by_path(
        load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    window.auto_captioner.caption_generated.emit(
        str(model.images[0].path), 'the caption', ['ignored'])
    assert model.images[0].description == 'the caption'
    assert model.images[0].tags == []
    # A description-only caption neither recounts nor refreshes the
    # suggestions.
    assert window.tag_counter_model.tag_counter == Counter()


def test_caption_generated_for_a_missing_image_changes_nothing(main_window):
    """A path that left the list between the caption and the slot (the
    signal is queued, so the list may have shifted) is skipped without an
    error — writing through its stale index would have landed on the
    wrong image."""
    main_window.auto_captioner.caption_generated.emit(
        '/no/such/image.png', '', ['tag'])
    assert main_window.image_list_model.rowCount() == 0
    assert main_window.tag_counter_model.tag_counter == Counter()


# --- `update_image_tags` (the tag list commit path) ------------------------------

@pytest.mark.parametrize('file_tags, new_list, action', [
    (['cat'], ['cat', 'dog'], 'Add Tag'),
    (['cat'], [], 'Delete Tag'),
    (['cat'], ['dog'], 'Rename Tag'),
    (['cat', 'dog'], ['dog', 'cat'], 'Reorder Tags'),
])
def test_update_image_tags_undo_action_names(main_window, tmp_path, qtbot,
                                             monkeypatch,
                                             file_tags, new_list, action):
    """Editing the tag list saves through `ImageListModel.update_image_tags`
    and records an undo entry named after the kind of change."""
    import widgets.main_window as main_window_module
    monkeypatch.setattr(main_window_module, 'get_database_tag_names',
                        lambda path: [])
    directory = tmp_path / 'images'
    directory.mkdir()
    make_image(directory / 'a.png')
    (directory / 'a.txt').write_text(', '.join(file_tags))
    model = main_window.image_list_model
    blocker = qtbot.waitSignal(model.directory_loaded, timeout=120_000)
    # The window's own path: it sets `_pending_select_index` and the other
    # load-time state `on_directory_loaded` relies on.
    main_window.load_directory(directory)
    blocker.wait()
    image = model.data(model.index(0, 0), Qt.ItemDataRole.UserRole)
    assert image.tags == file_tags
    # The editor edits the current image (a source-model index).
    main_window.image_tags_editor.image_index = model.index(0, 0)
    calls = []
    model.update_image_tags = lambda index, tags: calls.append((index, tags))
    undo_stack_before = len(model.undo_stack)
    # Seed the list with the image's current tags (as loading the image
    # into the editor would), so the commit below is a real change.
    main_window.image_tag_list_model.setStringList(list(file_tags))
    main_window.image_tag_list_model.setStringList(list(new_list))
    assert calls and calls[0][1] == new_list
    assert calls[0][0] == model.index(0, 0)
    assert len(model.undo_stack) == undo_stack_before + 1
    assert model.undo_stack[-1].action_name == action
    # The undo entry captured the pre-change state.
    assert model.undo_stack[-1].tags == [list(file_tags)]


# --- Paste Tags (clipboard sanitization) ------------------------------------------

def test_paste_tags_sanitizes_the_clipboard(load_window_images):
    """Paste sanitizes the clipboard like the manual tag-add box does:
    strip, drop empties (an empty clipboard must not add an empty tag),
    and split on newlines as well ("Copy Tags" writes one caption per
    line, so pasting it back must yield the tags it was copied from)."""
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    view = window.image_list.list_view
    # Select the one image (a multi-selection would ask for confirmation).
    view.selectionModel().select(
        window.proxy_image_list_model.index(0, 0),
        QItemSelectionModel.SelectionFlag.Select)

    clipboard = QApplication.clipboard()
    clipboard.setText(' cat, dog, \n\n bird ')
    view.paste_tags()
    assert model.images[0].tags == ['cat', 'dog', 'bird']
    assert len(model.undo_stack) == 1
    assert model.undo_stack[-1].action_name == 'Add Tags'

    # An empty clipboard adds nothing (no empty tag, no undo entry).
    clipboard.setText('')
    view.paste_tags()
    assert model.images[0].tags == ['cat', 'dog', 'bird']
    assert len(model.undo_stack) == 1


# --- Delete Tags / Delete Description (context-menu actions + hotkeys) ----------

def _select_view_rows(window, rows):
    """Select the given source-model rows in the image list's view (the
    selection lives on the proxy model; the freshly loaded temp directory
    keeps the rows in creation order)."""
    view = window.image_list.list_view
    selection_model = view.selectionModel()
    for row in rows:
        selection_model.select(window.proxy_image_list_model.index(row, 0),
                               QItemSelectionModel.SelectionFlag.Select)


def test_delete_tags_action_clears_selected_images(load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png'),
                                           make_image(d / 'b.png'),
                                           make_image(d / 'c.png')])
    model = window.image_list_model
    view = window.image_list.list_view
    # Seed tags in memory (the images load without captions).
    for image in model.images:
        image.tags = ['seed']
    model.images[0].tags = ['alpha', 'beta']
    model.images[1].tags = ['gamma']
    # The load selects the first image; select a.png and b.png.
    _select_view_rows(window, [0, 1])
    # The stubbed confirmation dialog always answers Yes.
    view.delete_tags_from_selected_images()
    assert model.images[0].tags == []
    assert model.images[1].tags == []
    # The unselected image is untouched.
    assert model.images[2].tags == ['seed']
    assert len(model.undo_stack) == 1
    assert model.undo_stack[-1].action_name == 'Delete Tags'
    # Two images selected: undo asks for confirmation.
    assert model.undo_stack[-1].should_ask_for_confirmation is True


def test_delete_description_action_clears_selected_descriptions(
        load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png'),
                                           make_image(d / 'b.png')])
    model = window.image_list_model
    view = window.image_list.list_view
    model.images[0].description = 'desc a'
    model.images[1].description = 'desc b'
    _select_view_rows(window, [0])
    view.delete_description_from_selected_images()
    assert model.images[0].description == ''
    # The unselected image is untouched.
    assert model.images[1].description == 'desc b'
    assert len(model.undo_stack) == 1
    assert model.undo_stack[-1].action_name == 'Delete Description'
    # One image: undo restores immediately (no confirmation).
    assert model.undo_stack[-1].should_ask_for_confirmation is False
    # The description-only flag tells the dataChanged handler to skip the
    # tag-counter recount (consumed by `on_image_data_changed`).
    assert model._pending_description_only is False
    assert model._pending_tag_delta is None


def test_delete_actions_abort_when_the_confirmation_is_declined(
        load_window_images, monkeypatch):
    import widgets.image_list as image_list_module
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    view = window.image_list.list_view
    model.images[0].tags = ['alpha']
    model.images[0].description = 'desc a'
    _select_view_rows(window, [0])
    calls = []

    def refuse(title, question):
        calls.append((title, question))
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(image_list_module, 'get_confirmation_dialog_reply',
                        refuse)
    view.delete_tags_from_selected_images()
    view.delete_description_from_selected_images()
    assert [title for title, _ in calls] == ['Delete Tags',
                                             'Delete Description']
    # The popup mentions the undo path.
    assert 'Ctrl+Z' in calls[0][1]
    assert 'Ctrl+Z' in calls[1][1]
    # Aborted: nothing changed, no undo entries.
    assert model.images[0].tags == ['alpha']
    assert model.images[0].description == 'desc a'
    assert not model.undo_stack


def test_delete_actions_do_nothing_on_empty_selection(load_window_images,
                                                      monkeypatch):
    import widgets.image_list as image_list_module
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    view = window.image_list.list_view
    model.images[0].tags = ['alpha']
    calls = []
    monkeypatch.setattr(
        image_list_module, 'get_confirmation_dialog_reply',
        lambda title, question: calls.append((title, question))
        or QMessageBox.StandardButton.Yes)
    # The load selects the first image; clear the selection first.
    view.selectionModel().clearSelection()
    view.delete_tags_from_selected_images()
    view.delete_description_from_selected_images()
    # No popup at all, nothing changed.
    assert calls == []
    assert model.images[0].tags == ['alpha']
    assert not model.undo_stack


def test_delete_actions_menu_placement_shortcuts_and_load_guard(
        load_window_images):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    view = window.image_list.list_view
    # Both actions are in the context menu, right after Paste Tags.
    menu_texts = [action.text() for action in view.context_menu.actions()]
    assert (menu_texts.index('Delete Tags')
            == menu_texts.index('Paste Tags') + 1)
    assert (menu_texts.index('Delete Description')
            == menu_texts.index('Delete Tags') + 1)
    # The hotkeys.
    assert view.delete_tags_action.shortcut().toString() == 'Ctrl+Shift+Del'
    assert (view.delete_description_action.shortcut().toString()
            == 'Ctrl+Shift+Backspace')
    # Both are disabled while a directory load is in progress.
    model = window.image_list_model
    model.directory_load_worker = object()
    try:
        view.update_context_menu_actions()
        assert not view.delete_tags_action.isEnabled()
        assert not view.delete_description_action.isEnabled()
    finally:
        model.directory_load_worker = None
        view.update_context_menu_actions()
    assert view.delete_tags_action.isEnabled()
    assert view.delete_description_action.isEnabled()


def test_delete_tags_hotkey_fires_window_wide(load_window_images, qtbot):
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    view = window.image_list.list_view
    model.images[0].tags = ['alpha']
    # Focus another pane: the action shortcut is window-wide (added via
    # `QWidget.addAction`, the same mechanism as Ctrl+I), so the key press
    # triggers the action wherever the focus is — and it consumes the key
    # press before the focused widget sees it.
    filter_box = window.image_list.filter_line_edit
    filter_box.setFocus()
    qtbot.keyClick(filter_box, Qt.Key.Key_Delete,
                   Qt.ControlModifier | Qt.ShiftModifier)
    # The stubbed confirmation answers Yes; the selected image's tags are
    # cleared, one undo entry, and the tag pane reflects the new state.
    assert model.images[0].tags == []
    assert len(model.undo_stack) == 1
    assert model.undo_stack[-1].action_name == 'Delete Tags'
    assert window.image_tag_list_model.stringList() == []


# --- Auto-Captioner run start / finish ------------------------------------------

def test_generate_captions_with_no_selection_starts_nothing(main_window):
    # Regression (B-W1): nothing is selected, so there is nothing to
    # caption — the run is not started (loading the model for an empty run
    # would be wasted work, and the captioning state would describe an
    # operation that does nothing).
    auto = main_window.auto_captioner
    auto.generate_captions()
    assert auto.is_captioning is False
    assert auto.captioning_thread is None


def test_generate_captions_resolves_images_before_the_confirmation_dialog(
        load_window_images, monkeypatch, tmp_path):
    # Regression (B-W2): the selected images are resolved as stable Image
    # objects BEFORE the multi-image confirmation dialog's nested event loop —
    # where an in-flight refresh can shift the rows. The thread captures the
    # selection's paths from those objects, so a row shift while the dialog is
    # open cannot make the run read the wrong image. (Resolving after the
    # shift would read `None` for the out-of-range stale index and crash —
    # the fake thread below mirrors the real one's `[image.path ...]` capture,
    # so it would raise on `None`.)
    import sys

    import widgets.auto_captioner as ac_module
    from models.image_list_model import RefreshResult

    directory = tmp_path / 'images'
    window = load_window_images(
        lambda d: [make_image(d / 'a.png'), make_image(d / 'b.png'),
                   make_image(d / 'c.png')])
    model = window.image_list_model
    auto = window.auto_captioner
    b_path = directory / 'b.png'

    # Select a.png (row 0) and c.png (row 2): two images, so the multi-image
    # confirmation dialog opens.
    selection_model = window.image_list_selection_model
    proxy = model.proxy_image_list_model
    selection_model.select(proxy.index(0, 0),
                           QItemSelectionModel.SelectionFlag.ClearAndSelect)
    selection_model.select(proxy.index(2, 0),
                           QItemSelectionModel.SelectionFlag.Select)

    created = []

    class _FakeSignal:
        def connect(self, slot):
            pass

    class _FakeThread:
        # Mirrors the real thread's capture: paths from the Image objects the
        # caller resolved.
        def __init__(self, parent, image_list_model, selected_images,
                     caption_settings, tag_separator, models_directory_path):
            self.image_paths = [image.path for image in selected_images]
            created.append(self)

        def start(self):
            pass

        text_outputted = _FakeSignal()
        clear_console_text_edit_requested = _FakeSignal()
        caption_generated = _FakeSignal()
        progress_bar_update_requested = _FakeSignal()
        finished = _FakeSignal()

    class _FakeCheckBox:
        def isChecked(self):
            return False

    class _FakeDialog:
        def __init__(self, count):
            self.count = count
            self.show_alert_check_box = _FakeCheckBox()

        def exec(self):
            # An in-flight refresh lands in the nested event loop: b.png is
            # deleted, so the list is [a, c] and the stale row-2 index for
            # c.png is now out of range.
            model.apply_refresh_result(
                RefreshResult(directory, [], {b_path}, {}))
            return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(ac_module, 'CaptioningThread', _FakeThread)
    monkeypatch.setattr(ac_module, 'CaptionMultipleImagesDialog', _FakeDialog)

    saved_stdout, saved_stderr = sys.stdout, sys.stderr
    try:
        auto.generate_captions()
    finally:
        sys.stdout, sys.stderr = saved_stdout, saved_stderr

    # The run's paths are the original selection's (a.png, c.png), despite
    # the row shift during the dialog.
    assert len(created) == 1
    assert created[0].image_paths == [
        model.images[0].path, model.images[1].path]


def test_thread_finished_resets_a_stale_replace_last_block_flag(main_window):
    # Regression (B-W5): a run's last console message may be a bare
    # cursor-up ('\x1b[A'), which leaves the replace-last-block flag set;
    # the thread's finish resets it so a later unrelated message appends
    # instead of deleting the previous run's last block.
    auto = main_window.auto_captioner
    auto.update_console_text_edit('\x1b[A')
    assert auto.replace_last_console_text_edit_block is True
    auto._on_captioning_thread_finished()
    assert auto.replace_last_console_text_edit_block is False


# --- Find Duplicates: "Open in image list" selection ---------------------------

def test_select_image_paths_selects_every_match(load_window_images):
    # The Find Duplicates dialog's "Open in image list" selects the group's
    # images (driving the multi-image grid preview and the grouped tag
    # view). Every match must end up selected — the batch selection must not
    # be collapsed by making the first match the current image.
    window = load_window_images(
        lambda d: [make_image(d / 'a.png'), make_image(d / 'b.png'),
                   make_image(d / 'c.png')])
    model = window.image_list_model
    # The load leaves row 0 current; select rows 0 and 2, so the first match
    # (row 0) IS the current row (the same-current-index case).
    window.select_image_paths([model.images[0].path,
                               model.images[2].path])
    selection_model = window.image_list_selection_model
    assert [index.row() for index in selection_model.selectedRows()] == [0, 2]
    proxy = model.proxy_image_list_model
    assert selection_model.currentIndex() == proxy.index(0, 0)


def test_select_image_paths_makes_the_first_match_current(load_window_images):
    # When the first match is NOT the current image, it becomes the current
    # image (the central view switches to the image viewer) — and the whole
    # selection still survives.
    window = load_window_images(
        lambda d: [make_image(d / 'a.png'), make_image(d / 'b.png'),
                   make_image(d / 'c.png')])
    model = window.image_list_model
    # Current is row 0 (from the load); select rows 1 and 2, so the first
    # match (row 1) is a different row than the current one.
    window.select_image_paths([model.images[1].path,
                               model.images[2].path])
    selection_model = window.image_list_selection_model
    assert [index.row() for index in selection_model.selectedRows()] == [1, 2]
    proxy = model.proxy_image_list_model
    assert selection_model.currentIndex() == proxy.index(1, 0)
