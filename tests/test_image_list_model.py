"""
`models/image_list_model.py`: the core data model.

- directory loading (async scan + chunked metadata load, failed files,
  `data()` roles, thumbnails)
- the content-hash duplicate index and the database-mode duplicate sync
  (a save to one copy refreshes the other in-memory copies; text-file mode
  never syncs; a failed save never syncs)
- single-image edits (`update_image_tags` / `update_image_description` and
  their pending-delta flags)
- the batch tag operations (find and replace, sorts, reverse, shuffle,
  move to front, remove duplicates/empties, add/remove/rename/delete tags)
- undo/redo (snapshot history, the 32-entry cap, `discard_last_undo_entry`,
  history cleared by a reload or a structure/content/caption refresh)
- `apply_refresh_result` (additions, removals, file content and caption
  updates) and `RefreshScanner`'s worker-thread snapshot
- the module-level helpers (`get_image_suffixes`, `get_file_paths`,
  `get_image_dimensions`)

Batch saves run on the model's single-threaded save pool; the tests wait
for them through `_wait_for_saves` before asserting on the database.
"""
import os
import re
import sqlite3
from pathlib import Path

import pytest
from PIL import Image as PilImage
from PySide6.QtCore import QItemSelectionModel, QModelIndex, Qt
from PySide6.QtGui import QIcon

import models.image_list_model as image_list_model_module
from models.image_list_model import (UNDO_STACK_SIZE, ImageListModel,
                                     Location, RefreshResult, RefreshScanner,
                                     Scope, get_file_paths,
                                     get_image_dimensions,
                                     get_image_suffixes)
from models.image_storage import write_caption_file
from utils.image import Image
from utils.settings import DEFAULT_SETTINGS, get_tag_separator

from tests.helpers import make_duplicate, make_image


# --- Local helpers ------------------------------------------------------------

def _seed(directory: Path, name: str, tags=(), description='',
          sub: str | None = None) -> Path:
    """Create an image with a caption file next to it (the caption file is
    what the database-mode load imports into the record)."""
    if sub is None:
        path = directory / name
    else:
        path = directory / sub / name
    make_image(path)
    if tags or description:
        write_caption_file(path, list(tags), description, get_tag_separator())
    return path


def _standard_directory(directory: Path) -> None:
    """a: 3 tags, b: 2 tags, c: 1 tag — all three share 'alpha'."""
    _seed(directory, 'a.png', ['delta', 'alpha', 'charlie'], 'desc a')
    _seed(directory, 'b.png', ['bravo', 'alpha'], 'desc b')
    _seed(directory, 'c.png', ['alpha'], '')


def _record(db_path: Path, content_hash: str):
    """(tags, description) of the content's database record, or None when the
    record does not exist (an image with no data never gets one)."""
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            'SELECT description FROM images WHERE hash = ?',
            (content_hash,)).fetchone()
        if row is None:
            return None
        tags = [name for (name,) in connection.execute(
            'SELECT t.name FROM tags t '
            'JOIN image_tags it ON it.tag_id = t.id '
            'WHERE it.image_hash = ? ORDER BY it.position',
            (content_hash,))]
        return tags, row[0]
    finally:
        connection.close()


def _assert_saved(model: ImageListModel, db_path: Path) -> None:
    """Every loaded image's database record matches its in-memory state."""
    for image in model.images:
        record = _record(db_path, image.content_hash)
        if image.tags or image.description:
            assert record == (image.tags, image.description)
        else:
            # Never touched (or emptied): no record, or an empty one.
            assert record in (None, ([], ''))


def _wait_for_saves(model: ImageListModel, qtbot) -> None:
    """Wait until the batch saves have run AND their results have been
    processed on the GUI thread (`on_batch_save_finished` drops the save
    stamps, so an empty stamp map means the last completion has landed)."""
    qtbot.waitUntil(lambda: not model._save_tasks
                    and not model._image_save_generation, timeout=30_000)


def connect_changes(model: ImageListModel, changes: list) -> None:
    """Record the (first_row, last_row) spans of the non-thumbnail
    `dataChanged` emissions.

    Thumbnails keep arriving from the thumbnail worker thread after the
    load finished, and each arrival emits a `dataChanged` restricted to
    `DecorationRole`; the operations under test emit without a role
    restriction (delivered with `roles=[]`), so only those are recorded.
    """
    def on_data_changed(first, last, roles=None):
        if roles and Qt.ItemDataRole.DecorationRole in roles:
            return
        changes.append((first.row(), last.row()))
    model.dataChanged.connect(on_data_changed)


@pytest.fixture
def load_model(qtbot, tmp_path):
    """Like the conftest `load_images`, but for a model built by the test
    (e.g. a text-file-mode model)."""
    def _load(model: ImageListModel, populate,
              directory: Path | None = None) -> ImageListModel:
        if directory is None:
            directory = tmp_path / 'images'
        directory.mkdir(parents=True, exist_ok=True)
        populate(directory)
        blocker = qtbot.waitSignal(model.directory_loaded, timeout=120_000)
        model.load_directory(directory)
        blocker.wait()
        return model
    return _load


# --- Directory load -----------------------------------------------------------

class TestDirectoryLoad:

    def test_load_populates_rows_sorted_by_path(self, image_list_model,
                                                load_images, db):
        def populate(directory):
            _seed(directory, 'b.png', ['b tag'], 'second')
            _seed(directory, 'a.png', ['a tag'], 'first')
            _seed(directory, 'c.png', ['c tag'], sub='sub')

        model = load_images(populate)
        assert model.rowCount() == 3
        assert [image.path.name for image in model.images] == [
            'a.png', 'b.png', 'c.png']
        a = model.images[0]
        assert a.tags == ['a tag']
        assert a.description == 'first'
        assert a.dimensions == (64, 48)
        assert a.content_hash
        # The record was imported from the caption file on first load.
        assert _record(db, a.content_hash) == (['a tag'], 'first')

    def test_data_roles(self, image_list_model, load_images):
        model = load_images(lambda d: _seed(d, 'a.png', ['one', 'two']))
        index = model.index(0)
        image = model.images[0]
        assert model.data(index, Qt.ItemDataRole.UserRole) is image
        assert model.data(index, Qt.ItemDataRole.DisplayRole) == \
            'a.png\none, two'
        assert model.data(index, Qt.ItemDataRole.ToolTipRole) == \
            'a.png\none, two'
        # No thumbnail yet: the size hint is scaled from the dimensions.
        size_hint = model.data(index, Qt.ItemDataRole.SizeHintRole)
        assert (size_hint.width(), size_hint.height()) == (
            model.image_list_image_width,
            int(model.image_list_image_width * 48 / 64))
        assert model.data(index, Qt.ItemDataRole.DecorationRole) is None

    def test_data_with_bad_index_returns_none(self, image_list_model,
                                              load_images):
        model = load_images(lambda d: make_image(d / 'a.png'))
        assert model.data(QModelIndex(), Qt.ItemDataRole.UserRole) is None
        # A valid index past the end of the list (e.g. held by a view that
        # has not re-synced yet) must not raise.
        assert model.data(model.index(model.rowCount()),
                          Qt.ItemDataRole.UserRole) is None

    def test_load_empty_directory(self, image_list_model, load_images):
        model = load_images(lambda d: None)
        assert model.rowCount() == 0

    def test_load_ignores_non_image_files(self, image_list_model,
                                          load_images):
        def populate(directory):
            _seed(directory, 'a.png')
            (directory / 'notes.md').write_text('not an image')
            (directory / 'data.bin').write_bytes(b'\x00\x01\x02')
            # A caption file next to the image: also not a row.
        model = load_images(populate)
        assert [image.path.name for image in model.images] == ['a.png']

    def test_load_drops_unloadable_image(self, image_list_model, load_images,
                                         monkeypatch):
        model = image_list_model
        original_load = model.storage.load_image

        def failing_load(path):
            if path.name == 'bad.png':
                raise OSError('simulated unreadable file')
            return original_load(path)

        monkeypatch.setattr(model.storage, 'load_image', failing_load)
        load_images(lambda d: (make_image(d / 'bad.png'),
                               make_image(d / 'good.png')))
        assert [image.path.name for image in model.images] == ['good.png']

    def test_load_supersedes_an_older_load(self, image_list_model, qtbot,
                                           tmp_path):
        """Two overlapping loads: only the newest one's images remain."""
        first_dir = tmp_path / 'first'
        second_dir = tmp_path / 'second'
        first_dir.mkdir()
        second_dir.mkdir()
        make_image(first_dir / 'first.png')
        make_image(second_dir / 'second.png')
        model = image_list_model
        blocker = qtbot.waitSignal(model.directory_loaded, timeout=120_000)
        model.load_directory(first_dir)
        model.load_directory(second_dir)  # supersedes the first
        blocker.wait()
        assert [image.path.name for image in model.images] == ['second.png']

    def test_thumbnails_are_generated(self, image_list_model, load_images,
                                      qtbot):
        model = load_images(lambda d: make_image(d / 'a.png'))
        qtbot.waitUntil(lambda: all(image.thumbnail is not None
                                     for image in model.images),
                        timeout=30_000)
        icon = model.data(model.index(0), Qt.ItemDataRole.DecorationRole)
        assert isinstance(icon, QIcon) and not icon.isNull()


# --- Duplicates ----------------------------------------------------------------

class TestDuplicates:

    def _populate_two_duplicates(self, directory):
        source = make_image(directory / 'a.png')
        make_duplicate(source, directory / 'b.png')
        make_image(directory / 'c.png')

    def test_duplicate_index_flags_groups(self, image_list_model, load_images):
        model = load_images(self._populate_two_duplicates)
        a, b, c = model.images
        assert (a.duplicate_count, a.duplicate_position) == (2, 1)
        assert (b.duplicate_count, b.duplicate_position) == (2, 2)
        assert (c.duplicate_count, c.duplicate_position) == (0, 0)
        assert a.content_hash == b.content_hash
        tooltip = model.data(model.index(0), Qt.ItemDataRole.ToolTipRole)
        assert 'Duplicate: 1 of 2 files have identical content' in tooltip

    def test_single_save_syncs_copies_in_database_mode(self, image_list_model,
                                                       load_images, qtbot,
                                                       db):
        def populate(directory):
            source = make_image(directory / 'a.png')
            make_duplicate(source, directory / 'b.png')

        model = load_images(populate)
        a, b = model.images
        changes = []
        connect_changes(model, changes)
        model.update_image_tags(model.index(0), ['fresh'])
        # The save is synchronous, and one combined dataChanged covers the
        # edited image and its refreshed copy.
        assert a.tags == ['fresh']
        assert b.tags == ['fresh']
        assert changes == [(0, 1)]
        assert model._pending_sync_deltas == [([], ['fresh'])]
        assert _record(db, a.content_hash) == (['fresh'], '')
        # update_image_tags does not push an undo entry (single-image path).
        assert not model.undo_stack

    def test_clear_tags_syncs_copies_in_database_mode(self, image_list_model,
                                                      load_images, qtbot,
                                                      db):
        def populate(directory):
            source = _seed(directory, 'a.png', ['alpha'])
            make_duplicate(source, directory / 'b.png')

        model = load_images(populate)
        a, b = model.images
        changes = []
        connect_changes(model, changes)
        model.clear_tags([model.index(0)])
        # The edited copy is cleared immediately; its own row is refreshed...
        assert a.tags == []
        assert changes == [(0, 0)]
        _wait_for_saves(model, qtbot)
        # ...and the save's completion syncs the other copy (one combined
        # dataChanged for it) and the shared record; the pair is handed to
        # the dataChanged handler via `_pending_sync_deltas`.
        assert b.tags == []
        assert changes == [(0, 0), (1, 1)]
        assert model._pending_sync_deltas == [(['alpha'], [])]
        assert _record(db, a.content_hash) == ([], '')
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].action_name == 'Delete Tags'
        # One image: undo restores immediately (no confirmation).
        assert model.undo_stack[-1].should_ask_for_confirmation is False

    def test_single_save_does_not_sync_copies_in_text_mode(
            self, make_image_list_model, load_model, db):
        model = make_image_list_model(backend='text')

        def populate(directory):
            source = make_image(directory / 'a.png')
            make_duplicate(source, directory / 'b.png')
            _seed(directory, 'c.png', ['c tag'])

        model = load_model(model, populate)
        a, b, c = model.images
        model.update_image_tags(model.index(0), ['fresh'])
        assert a.tags == ['fresh']
        assert b.tags == []  # each copy keeps its own caption file
        assert not (a.path.parent / 'b.txt').exists()
        assert (a.path.parent / 'a.txt').read_text() == 'fresh\n\n'
        # The text backend never writes record rows (D1).
        assert _record(db, a.content_hash) is None

    def test_failed_single_save_does_not_sync_copies(self, image_list_model,
                                                     load_images,
                                                     stubbed_dialogs):
        model = image_list_model

        def populate(directory):
            source = make_image(directory / 'a.png')
            make_duplicate(source, directory / 'b.png')

        def failing_save(image):
            raise OSError('disk full')

        model.storage.save_image = failing_save
        load_images(populate)
        a, b = model.images
        changes = []
        connect_changes(model, changes)
        model.update_image_tags(model.index(0), ['fresh'])
        # The in-memory value of the edited image changed, so its own row is
        # refreshed; the copies must not be synced to the unsaved value, so
        # no dataChanged may go out for them (row 1).
        assert a.tags == ['fresh']
        assert b.tags == []
        assert changes == [(0, 0)]
        assert model._pending_sync_deltas is None
        assert len(stubbed_dialogs) == 1
        assert 'Failed to save tags' in stubbed_dialogs[0].text()

    def test_failed_batch_save_reports_one_dialog_and_skips_sync(
            self, image_list_model, load_images, qtbot, stubbed_dialogs):
        model = image_list_model

        def populate(directory):
            source = _seed(directory, 'a.png', ['alpha', 'beta'])
            make_duplicate(source, directory / 'b.png')

        def failing_save_images(images):
            raise OSError('disk full')

        model.storage.save_images = failing_save_images
        model = load_images(populate)
        a, b = model.images
        model.rename_tags(['alpha'], 'X', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        # Both copies were changed in memory before the save...
        assert a.tags == ['X', 'beta'] and b.tags == ['X', 'beta']
        # ...and one consolidated error dialog, not one per image.
        assert len(stubbed_dialogs) == 1
        assert 'Failed to save tags for 2 images.' in stubbed_dialogs[0].text()


# --- Single-image edits ---------------------------------------------------------

class TestSingleImageEdits:

    def test_update_image_tags_persists_and_sets_delta(
            self, image_list_model, load_images, db):
        model = load_images(_standard_directory)
        image = model.images[0]
        model.update_image_tags(model.index(0), ['delta', 'alpha', 'NEW'])
        assert model._pending_tag_delta == (
            ['delta', 'alpha', 'charlie'], ['delta', 'alpha', 'NEW'])
        assert model._pending_description_only is False
        assert _record(db, image.content_hash) == (
            ['delta', 'alpha', 'NEW'], 'desc a')

    def test_update_image_tags_noop_when_unchanged(self, image_list_model,
                                                   load_images, monkeypatch):
        model = load_images(_standard_directory)
        calls = []
        original = model.storage.save_image

        def counting(image):
            calls.append(image)
            return original(image)

        monkeypatch.setattr(model.storage, 'save_image', counting)
        changes = []
        connect_changes(model, changes)
        model.update_image_tags(model.index(0),
                                list(model.images[0].tags))
        assert calls == []
        assert changes == []
        assert model._pending_tag_delta is None

    def test_update_image_description_sets_flags_and_persists(
            self, image_list_model, load_images, db):
        model = load_images(_standard_directory)
        model.update_image_description(model.index(1), 'a new description')
        assert model._pending_tag_delta is None
        assert model._pending_description_only is True
        assert model.images[1].description == 'a new description'
        assert model.images[1].tags == ['bravo', 'alpha']
        assert _record(db, model.images[1].content_hash) == (
            ['bravo', 'alpha'], 'a new description')

    def test_write_image_tags_to_disk_is_skipped_while_loading(
            self, image_list_model, load_images, db):
        model = load_images(lambda d: make_image(d / 'a.png'))
        image = model.images[0]
        image.tags = ['in memory only']
        model.directory_load_worker = object()
        try:
            model.write_image_tags_to_disk(image)
        finally:
            model.directory_load_worker = None
        # The save never ran, so the record was never created.
        assert _record(db, image.content_hash) is None
        assert image.tags == ['in memory only']

    def test_batch_save_is_skipped_while_loading(self, image_list_model,
                                                 load_images):
        model = load_images(_standard_directory)
        model.directory_load_worker = object()
        try:
            assert model.write_images_tags_to_disk(model.images) is True
            assert model._save_tasks == set()
        finally:
            model.directory_load_worker = None


# --- Batch operations ------------------------------------------------------------

class TestBatchOperations:

    def test_find_and_replace_captions(self, image_list_model, load_images,
                                       qtbot, db):
        model = load_images(_standard_directory)
        model.find_and_replace('alpha', 'ALPHA', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'ALPHA', 'charlie'], ['bravo', 'ALPHA'], ['ALPHA']]
        _assert_saved(model, db)
        assert model.undo_stack[-1].action_name == 'Find and Replace'
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]

    def test_find_and_replace_across_tag_boundaries(self, image_list_model,
                                                    load_images, qtbot):
        model = load_images(_standard_directory)
        # With the ', ' separator, 'alpha, charlie' spans two tags.
        model.find_and_replace('alpha, charlie', 'zulu', Scope.ALL_IMAGES,
                               False)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'zulu']
        assert model.images[1].tags == ['bravo', 'alpha']

    def test_find_and_replace_with_regex(self, image_list_model, load_images,
                                         qtbot):
        model = load_images(_standard_directory)
        model.find_and_replace(r'alpha|bravo', 'X', Scope.ALL_IMAGES, True)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'X', 'charlie'], ['X', 'X'], ['X']]

    def test_find_and_replace_empty_find_text_is_a_noop(self, image_list_model,
                                                        load_images, qtbot):
        model = load_images(_standard_directory)
        model.find_and_replace('', 'X', Scope.ALL_IMAGES, False)
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_find_and_replace_no_match_pushes_no_undo_entry(
            self, image_list_model, load_images, qtbot):
        # Nothing matches: no undo entry is pushed for the no-op (the
        # same as `rename_tags` / `delete_tags` do).
        model = load_images(_standard_directory)
        model.find_and_replace('zzz-no-match', 'X', Scope.ALL_IMAGES, False)
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_find_and_replace_drops_emptied_tags(self, image_list_model,
                                                 load_images, qtbot, db):
        # A replacement that empties a tag leaves no dangling separator:
        # the in-memory tags round-trip to what the caption file reads
        # back (every other load path strips empty tags).
        model = load_images(_standard_directory)
        model.find_and_replace('alpha', '', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'charlie'], ['bravo'], []]
        _assert_saved(model, db)

    def test_find_and_replace_invalid_regex_replacement_raises_before_any_change(
            self, image_list_model, load_images, qtbot):
        # The replacements are computed before any state changes: an
        # invalid `re.sub` replacement template (a group reference the
        # pattern has no) raises before the undo entry is pushed and the
        # batch sync is entered, so nothing is half-applied and the batch
        # depth is not stuck (a stuck depth defers every later duplicate
        # refresh forever).
        model = load_images(_standard_directory)
        with pytest.raises(re.error):
            model.find_and_replace(r'alpha', r'\2', Scope.ALL_IMAGES, True)
        assert not model.undo_stack
        assert model._batch_depth == 0
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]

    def test_find_and_replace_descriptions(self, image_list_model, load_images,
                                           qtbot, db):
        model = load_images(_standard_directory)
        model.find_and_replace('desc', 'DESC', Scope.ALL_IMAGES, False,
                               Location.DESCRIPTIONS)
        _wait_for_saves(model, qtbot)
        assert [image.description for image in model.images] == [
            'DESC a', 'DESC b', '']
        # The tags are untouched.
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        _assert_saved(model, db)

    def test_sort_tags_alphabetically(self, image_list_model, load_images,
                                      qtbot, db):
        model = load_images(_standard_directory)
        model.sort_tags_alphabetically(False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['alpha', 'charlie', 'delta'], ['alpha', 'bravo'], ['alpha']]
        _assert_saved(model, db)
        # First tag stays put, the rest are sorted.
        model.sort_tags_alphabetically(True)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['alpha', 'charlie', 'delta'], ['alpha', 'bravo'], ['alpha']]

    def test_sort_tags_alphabetically_keeps_first_tag(self, image_list_model,
                                                      load_images, qtbot):
        def populate(directory):
            _seed(directory, 'a.png', ['zeta', 'alpha', 'mid'])
        model = load_images(populate)
        model.sort_tags_alphabetically(True)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['zeta', 'alpha', 'mid']

    def test_sort_tags_alphabetically_no_change_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        # Nothing was sorted (the tags are already in order): the undo
        # entry is discarded — no dead entry for a no-op.
        model = load_images(
            lambda d: _seed(d, 'a.png', ['alpha', 'beta']))
        model.sort_tags_alphabetically(False)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['alpha', 'beta']
        assert not model.undo_stack

    def test_sort_tags_by_frequency(self, image_list_model, load_images,
                                    qtbot):
        from collections import Counter
        model = load_images(_standard_directory)
        counter = Counter(tag for image in model.images
                          for tag in image.tags)
        assert counter == Counter({'alpha': 3, 'delta': 1, 'bravo': 1,
                                   'charlie': 1})
        model.sort_tags_by_frequency(counter, False)
        _wait_for_saves(model, qtbot)
        # 'alpha' (3) comes first; the 1-count tags keep their relative
        # order (stable sort).
        assert model.images[0].tags == ['alpha', 'delta', 'charlie']
        assert model.images[1].tags == ['alpha', 'bravo']

    def test_sort_tags_by_frequency_no_change_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        # All tags share one count: the stable sort changes nothing, so
        # the undo entry is discarded (no dead entry for a no-op).
        from collections import Counter
        model = load_images(
            lambda d: _seed(d, 'a.png', ['alpha', 'beta']))
        counter = Counter({'alpha': 1, 'beta': 1})
        model.sort_tags_by_frequency(counter, False)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['alpha', 'beta']
        assert not model.undo_stack

    def test_reverse_tags_order(self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        model.reverse_tags_order(False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['charlie', 'alpha', 'delta'], ['alpha', 'bravo'], ['alpha']]
        model.reverse_tags_order(True)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['charlie', 'delta', 'alpha'], ['alpha', 'bravo'], ['alpha']]

    def test_reverse_tags_order_palindrome_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        # Reversing palindromic tags changes nothing, so the undo entry
        # is discarded (no dead entry for a no-op).
        model = load_images(lambda d: _seed(d, 'a.png', ['ab', 'ab']))
        model.reverse_tags_order(False)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['ab', 'ab']
        assert not model.undo_stack

    def test_shuffle_tags(self, image_list_model, load_images, qtbot,
                          monkeypatch):
        # A deterministic "shuffle": reverse the list in place.
        monkeypatch.setattr(image_list_model_module.random, 'shuffle',
                            lambda tags: tags.reverse())
        model = load_images(_standard_directory)
        model.shuffle_tags(False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['charlie', 'alpha', 'delta'], ['alpha', 'bravo'], ['alpha']]
        model.shuffle_tags(True)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['charlie', 'delta', 'alpha'], ['alpha', 'bravo'], ['alpha']]

    def test_shuffle_tags_no_change_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot, monkeypatch):
        # A shuffle that changes nothing (here: a no-op shuffle) discards
        # the undo entry — no dead entry for a no-op.
        monkeypatch.setattr(image_list_model_module.random, 'shuffle',
                            lambda tags: None)
        model = load_images(
            lambda d: _seed(d, 'a.png', ['alpha', 'beta']))
        model.shuffle_tags(False)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['alpha', 'beta']
        assert not model.undo_stack

    def test_move_tags_to_front(self, image_list_model, load_images, qtbot,
                                db):
        def populate(directory):
            _standard_directory(directory)
            _seed(directory, 'd.png', ['x', 'alpha', 'y', 'alpha'])

        model = load_images(populate)
        model.move_tags_to_front(['alpha', 'zzz'])
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['alpha', 'delta', 'charlie'],
            ['alpha', 'bravo'],
            ['alpha'],
            ['alpha', 'alpha', 'x', 'y']]
        _assert_saved(model, db)

    def test_move_tags_to_front_no_match_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        # No image has the tag: nothing moved, so the undo entry is
        # discarded (no dead entry for a no-op).
        model = load_images(_standard_directory)
        model.move_tags_to_front(['zzz'])
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        assert not model.undo_stack

    def test_move_tags_to_front_empty_entries_never_move(
            self, image_list_model, load_images, qtbot):
        # Empty entries would duplicate an image's existing empty tag (the
        # Batch Reorder dialog's split keeps them for text like ",,"), so
        # they are filtered out — an all-empty list is a plain no-op with
        # no undo entry.
        model = load_images(lambda d: _seed(d, 'a.png', ['x', 'y']))
        model.move_tags_to_front([''])
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['x', 'y']
        assert not model.undo_stack
        model.move_tags_to_front([])
        assert not model.undo_stack

    def test_remove_duplicate_tags(self, image_list_model, load_images,
                                   qtbot):
        def populate(directory):
            _seed(directory, 'a.png', ['x', 'alpha', 'x', 'y'])
        model = load_images(populate)
        removed = model.remove_duplicate_tags()
        _wait_for_saves(model, qtbot)
        assert removed == 1
        assert model.images[0].tags == ['x', 'alpha', 'y']

    def test_remove_duplicate_tags_no_change_discards_nothing_extra(
            self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        assert model.remove_duplicate_tags() == 0
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_remove_empty_tags(self, image_list_model, load_images, qtbot):
        # Empty tags cannot survive a load (`read_caption_file` strips and
        # drops them); they only exist after an in-memory edit.
        model = load_images(lambda d: _seed(d, 'a.png', ['x', 'y']))
        model.update_image_tags(model.index(0), ['x', '', '   ', 'y'])
        removed = model.remove_empty_tags()
        _wait_for_saves(model, qtbot)
        assert removed == 2
        assert model.images[0].tags == ['x', 'y']

    def test_add_tags(self, image_list_model, load_images, qtbot, db):
        model = load_images(_standard_directory)
        model.add_tags(['alpha', 'new'], [model.index(0)])
        _wait_for_saves(model, qtbot)
        # 'alpha' is already there (case-insensitive), 'new' is appended.
        assert model.images[0].tags == ['delta', 'alpha', 'charlie', 'new']
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].action_name == 'Add Tags'
        _assert_saved(model, db)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_add_tags_case_insensitive_noop_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        model.add_tags(['ALPHA'], [model.index(0)])
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        # The operation changed nothing, so its undo entry was discarded.
        assert len(model.undo_stack) == 0

    def test_add_tags_multiple_images_one_undo_step(self, image_list_model,
                                                    load_images, qtbot):
        model = load_images(_standard_directory)
        model.add_tags(['tag'], [model.index(0), model.index(1)])
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie', 'tag']
        assert model.images[1].tags == ['bravo', 'alpha', 'tag']
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].should_ask_for_confirmation is True
        model.undo()
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        assert model.images[1].tags == ['bravo', 'alpha']

    def test_add_tags_ignores_stale_indices(self, image_list_model,
                                            load_images, qtbot):
        model = load_images(_standard_directory)
        model.add_tags(['x'], [model.index(model.rowCount())])
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_remove_tags_from_images(self, image_list_model, load_images,
                                     qtbot, db):
        model = load_images(_standard_directory)
        model.remove_tags_from_images(['alpha'],
                                      [model.index(0), model.index(1)])
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'charlie'], ['bravo'], ['alpha']]
        assert len(model.undo_stack) == 1
        _assert_saved(model, db)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]

    def test_remove_tags_from_images_noop_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        model.remove_tags_from_images(['zzz'], [model.index(0)])
        _wait_for_saves(model, qtbot)
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_clear_tags_empties_tags_as_one_undo_step(self, image_list_model,
                                                      load_images, qtbot,
                                                      db):
        model = load_images(_standard_directory)
        changes = []
        connect_changes(model, changes)
        model.clear_tags([model.index(0), model.index(1)])
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [[], [], ['alpha']]
        # The descriptions are untouched.
        assert [image.description for image in model.images] == [
            'desc a', 'desc b', '']
        # One combined dataChanged over the edited rows (thumbnails are
        # filtered out by `connect_changes`).
        assert changes == [(0, 1)]
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].action_name == 'Delete Tags'
        # More than one image: undo asks for confirmation (the convention of
        # the index-targeted operations, `remove_tags_from_images`).
        assert model.undo_stack[-1].should_ask_for_confirmation is True
        _assert_saved(model, db)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]

    def test_clear_tags_noop_discards_its_undo_entry(self, image_list_model,
                                                     load_images, qtbot):
        model = load_images(lambda d: _seed(d, 'a.png', [], ''))
        changes = []
        connect_changes(model, changes)
        model.clear_tags([model.index(0)])
        _wait_for_saves(model, qtbot)
        # Nothing to clear: no save, no dataChanged, no undo entry.
        assert not model.undo_stack
        assert model.images[0].tags == []
        assert changes == []

    def test_clear_tags_discarded_while_directory_load_is_in_progress(
            self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        model.directory_load_worker = object()
        try:
            model.clear_tags([model.index(0)])
        finally:
            model.directory_load_worker = None
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        assert not model.undo_stack

    def test_clear_descriptions_empties_descriptions_as_one_undo_step(
            self, image_list_model, load_images, qtbot, db):
        model = load_images(_standard_directory)
        changes = []
        connect_changes(model, changes)
        model.clear_descriptions([model.index(0), model.index(1)])
        # Description-only change: the flag tells the dataChanged handler to
        # skip the tag-counter recount (consumed by
        # `MainWindow.on_image_data_changed`).
        assert model._pending_description_only is True
        assert model._pending_tag_delta is None
        _wait_for_saves(model, qtbot)
        assert [image.description for image in model.images] == ['', '', '']
        # The tags are untouched.
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]
        assert changes == [(0, 1)]
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].action_name == 'Delete Description'
        # More than one image: undo asks for confirmation.
        assert model.undo_stack[-1].should_ask_for_confirmation is True
        _assert_saved(model, db)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.description for image in model.images] == [
            'desc a', 'desc b', '']

    def test_clear_descriptions_noop_discards_its_undo_entry(
            self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        changes = []
        connect_changes(model, changes)
        # c.png has no description: clearing it changes nothing.
        model.clear_descriptions([model.index(2)])
        _wait_for_saves(model, qtbot)
        assert not model.undo_stack
        assert model.images[2].description == ''
        assert changes == []
        # The flag is only set when something changed (never left dangling).
        assert model._pending_description_only is False

    def test_clear_descriptions_discarded_while_directory_load_is_in_progress(
            self, image_list_model, load_images, qtbot):
        model = load_images(_standard_directory)
        model.directory_load_worker = object()
        try:
            model.clear_descriptions([model.index(0)])
        finally:
            model.directory_load_worker = None
        _wait_for_saves(model, qtbot)
        assert model.images[0].description == 'desc a'
        assert not model.undo_stack

    def test_rename_tag_in_images_splits_and_collapses(self, image_list_model,
                                                       load_images, qtbot,
                                                       db):
        def populate(directory):
            _seed(directory, 'a.png', ['delta', 'alpha', 'charlie'])
            _seed(directory, 'b.png', ['alpha', 'beta'])

        model = load_images(populate)
        captured = {}

        def on_data_changed(first, last, roles=None):
            # A thumbnail arriving from the worker thread emits with
            # DecorationRole only; the operation's emission is the one
            # that publishes `tag_renames`.
            if roles and Qt.ItemDataRole.DecorationRole in roles:
                return
            captured['renames'] = model.tag_renames

        model.dataChanged.connect(on_data_changed)
        # The separator in the new name splits it into several tags.
        model.rename_tag_in_images('alpha', 'beta, gamma',
                                   [model.index(0), model.index(1)])
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'beta', 'gamma', 'charlie']
        # The renamed tags take the old tag's position; the pre-existing
        # 'beta' at the end is collapsed into the renamed one (dedupe).
        assert model.images[1].tags == ['beta', 'gamma']
        assert captured['renames'] == {'alpha': ['beta', 'gamma']}
        assert model.tag_renames is None  # only published during emission
        _assert_saved(model, db)

    def test_rename_tag_in_images_noop(self, image_list_model, load_images,
                                       qtbot):
        model = load_images(_standard_directory)
        model.rename_tag_in_images('alpha', 'alpha', [model.index(0)])
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        model.rename_tag_in_images('zzz', 'X', [model.index(0)])
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_rename_tags(self, image_list_model, load_images, qtbot, db):
        model = load_images(_standard_directory)
        captured = {}

        def on_data_changed(first, last, roles=None):
            # A thumbnail arriving from the worker thread emits with
            # DecorationRole only; the operation's emission is the one
            # that publishes `tag_renames`.
            if roles and Qt.ItemDataRole.DecorationRole in roles:
                return
            captured['renames'] = model.tag_renames

        model.dataChanged.connect(on_data_changed)
        model.rename_tags(['alpha'], 'ALPHA', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'ALPHA', 'charlie'], ['bravo', 'ALPHA'], ['ALPHA']]
        assert captured['renames'] == {'alpha': ['ALPHA']}
        _assert_saved(model, db)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]

    def test_rename_tags_with_regex(self, image_list_model, load_images,
                                    qtbot):
        model = load_images(_standard_directory)
        model.rename_tags([r'alpha|bravo'], 'X', Scope.ALL_IMAGES, True)
        _wait_for_saves(model, qtbot)
        # Both tags become 'X'; the duplicates collapse into one (an image
        # never stores the same tag twice — see `rename_tag_in_images`).
        assert [image.tags for image in model.images] == [
            ['delta', 'X', 'charlie'], ['X'], ['X']]

    def test_rename_tags_collapses_the_rename_target(self, image_list_model,
                                                    load_images, qtbot, db):
        # Renaming a tag the image already has must not duplicate it: the
        # image ends up with the tag once, not twice (a duplicate inflates
        # the token count and the tag counter, and persists to the caption
        # file verbatim).
        model = load_images(_standard_directory)
        model.rename_tags(['bravo'], 'alpha', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['alpha'], ['alpha']]
        _assert_saved(model, db)

    def test_rename_tags_noop_discards_its_undo_entry(self, image_list_model,
                                                      load_images, qtbot):
        model = load_images(_standard_directory)
        model.rename_tags(['zzz'], 'X', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert not model.undo_stack
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_delete_tags(self, image_list_model, load_images, qtbot, db):
        model = load_images(_standard_directory)
        model.delete_tags(['alpha'], Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'charlie'], ['bravo'], []]
        assert model.undo_stack[-1].action_name == 'Delete Tag'
        _assert_saved(model, db)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]

    def test_delete_tags_with_regex(self, image_list_model, load_images,
                                    qtbot):
        model = load_images(_standard_directory)
        model.delete_tags([r'^b.*$'], Scope.ALL_IMAGES, True)
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['alpha'], ['alpha']]

    def test_delete_tags_noop_discards_its_undo_entry(self, image_list_model,
                                                      load_images, qtbot):
        model = load_images(_standard_directory)
        model.delete_tags(['zzz'], Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert not model.undo_stack

    def test_batch_operation_emits_one_data_changed(self, image_list_model,
                                                    load_images, qtbot):
        model = load_images(_standard_directory)
        changes = []
        connect_changes(model, changes)
        model.delete_tags(['alpha'], Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert changes == [(0, 2)]

    def test_operations_are_discarded_while_a_load_runs(self, image_list_model,
                                                        load_images, qtbot):
        model = load_images(_standard_directory)
        model.directory_load_worker = object()
        try:
            model.find_and_replace('alpha', 'X', Scope.ALL_IMAGES, False)
            model.sort_tags_alphabetically(False)
            model.reverse_tags_order(False)
            model.shuffle_tags(False)
            model.move_tags_to_front(['alpha'])
            model.remove_duplicate_tags()
            model.remove_empty_tags()
            model.add_tags(['x'], [model.index(0)])
            model.rename_tags(['alpha'], 'X', Scope.ALL_IMAGES, False)
            model.delete_tags(['alpha'], Scope.ALL_IMAGES, False)
        finally:
            model.directory_load_worker = None
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']
        assert not model.undo_stack
        assert model._save_tasks == set()


# --- Undo / redo -----------------------------------------------------------------

class TestUndoRedo:

    def test_undo_redo_roundtrip(self, image_list_model, load_images, qtbot,
                                 db):
        model = load_images(_standard_directory)
        model.find_and_replace('alpha', 'X', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'X', 'charlie']
        model.undo()
        _wait_for_saves(model, qtbot)
        assert [image.tags for image in model.images] == [
            ['delta', 'alpha', 'charlie'], ['bravo', 'alpha'], ['alpha']]
        _assert_saved(model, db)
        model.redo()
        _wait_for_saves(model, qtbot)
        assert model.images[0].tags == ['delta', 'X', 'charlie']
        _assert_saved(model, db)

    def test_undo_with_empty_stack_is_a_noop(self, image_list_model,
                                             load_images, qtbot):
        model = load_images(_standard_directory)
        model.undo()
        model.redo()
        assert model.images[0].tags == ['delta', 'alpha', 'charlie']

    def test_undo_stack_is_capped(self, image_list_model, load_images):
        model = load_images(lambda d: make_image(d / 'a.png'))
        for i in range(UNDO_STACK_SIZE + 5):
            model.add_to_undo_stack(f'Action {i}', False)
        assert len(model.undo_stack) == UNDO_STACK_SIZE
        # The five oldest entries were dropped by the size limit.
        assert model.undo_stack[0].action_name == 'Action 5'
        assert model.undo_stack[-1].action_name == f'Action {UNDO_STACK_SIZE + 4}'

    def test_discard_restores_the_redo_stack(self, image_list_model,
                                             load_images, qtbot):
        model = load_images(_standard_directory)
        model.add_tags(['one'], [model.index(0)])
        _wait_for_saves(model, qtbot)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert len(model.redo_stack) == 1
        assert 'one' not in model.images[0].tags
        # A no-op operation must restore the history exactly as it was:
        # its own entry is dropped and the redo stack is restored.
        model.rename_tags(['zzz'], 'X', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert len(model.undo_stack) == 0
        assert len(model.redo_stack) == 1
        assert 'one' not in model.images[0].tags

    def test_directory_load_clears_the_history(self, image_list_model,
                                               load_images, qtbot):
        model = load_images(_standard_directory)
        model.add_tags(['x'], [model.index(0)])
        _wait_for_saves(model, qtbot)
        assert model.undo_stack
        load_images(_standard_directory)
        assert not model.undo_stack
        assert not model.redo_stack

    def test_restore_is_suppressed_from_the_duplicate_sync(self,
                                                           image_list_model,
                                                           load_images,
                                                           qtbot, db):
        def populate(directory):
            source = _seed(directory, 'a.png', ['alpha', 'beta'])
            make_duplicate(source, directory / 'b.png')

        model = load_images(populate)
        a, b = model.images
        model.rename_tags(['alpha'], 'X', Scope.ALL_IMAGES, False)
        _wait_for_saves(model, qtbot)
        assert a.tags == ['X', 'beta'] and b.tags == ['X', 'beta']
        changes = []
        connect_changes(model, changes)
        model.undo()
        _wait_for_saves(model, qtbot)
        assert a.tags == ['alpha', 'beta'] and b.tags == ['alpha', 'beta']
        # One combined dataChanged for the restore (both copies were set by
        # the restore itself, so the duplicate sync emitted nothing extra).
        assert changes == [(0, 1)]
        _assert_saved(model, db)


# --- Scopes -----------------------------------------------------------------------

class TestScopes:

    def test_get_images_in_scope_all(self, image_list_model, load_images):
        model = load_images(_standard_directory)
        assert len(model.get_images_in_scope(Scope.ALL_IMAGES)) == 3

    def test_get_images_in_scope_filtered(self, image_list_model, load_images,
                                          clip_tokenizer):
        from models.proxy_image_list_model import ProxyImageListModel
        model = load_images(_standard_directory)
        proxy = ProxyImageListModel(model, clip_tokenizer,
                                    model.tag_separator)
        model.proxy_image_list_model = proxy
        proxy.filter = ['tag', 'bravo']
        in_scope = model.get_images_in_scope(Scope.FILTERED_IMAGES)
        assert [image.path.name for image in in_scope] == ['b.png']

    def test_get_images_in_scope_selected(self, image_list_model, load_images,
                                          clip_tokenizer):
        from models.proxy_image_list_model import ProxyImageListModel
        model = load_images(_standard_directory)
        proxy = ProxyImageListModel(model, clip_tokenizer,
                                    model.tag_separator)
        model.proxy_image_list_model = proxy
        selection = QItemSelectionModel(proxy)
        model.image_list_selection_model = selection
        selection.select(proxy.index(0, 0),
                         QItemSelectionModel.SelectionFlag.Select)
        selection.select(proxy.index(2, 0),
                         QItemSelectionModel.SelectionFlag.Select)
        in_scope = model.get_images_in_scope(Scope.SELECTED_IMAGES)
        assert [image.path.name for image in in_scope] == ['a.png', 'c.png']


# --- get_text_match_count -----------------------------------------------------------

class TestTextMatchCount:

    def test_count_in_captions(self, image_list_model, load_images):
        model = load_images(_standard_directory)
        # Substring match over the joined captions (', ' separator).
        assert model.get_text_match_count('alpha', Scope.ALL_IMAGES, False,
                                          False) == 3
        # Whole tags only: 'alp' is not a whole tag.
        assert model.get_text_match_count('alp', Scope.ALL_IMAGES, True,
                                          False) == 0
        assert model.get_text_match_count('alpha', Scope.ALL_IMAGES, True,
                                          False) == 3
        # Regex over the joined caption: the count is the number of
        # occurrences (re.findall), not of images — 'alpha$' matches at the
        # end of both b's and c's captions.
        assert model.get_text_match_count(r'alpha$', Scope.ALL_IMAGES, False,
                                          True) == 2
        assert model.get_text_match_count(r'^alpha$', Scope.ALL_IMAGES,
                                          False, True) == 1
        # Description location.
        assert model.get_text_match_count(
            'desc', Scope.ALL_IMAGES, False, False,
            Location.DESCRIPTIONS) == 2
        assert model.get_text_match_count(
            r'desc \w', Scope.ALL_IMAGES, False, True,
            Location.DESCRIPTIONS) == 2


# --- Refresh (apply_refresh_result / the scanner's snapshot) ------------------------

class TestRefresh:

    def test_apply_refresh_result_adds_and_removes(self, image_list_model,
                                                   load_images, tmp_path):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        (directory / 'b.png').unlink()
        new_path = make_image(directory / 'd.png')
        new_image = Image(new_path, (64, 48), ['d tag'], 'd desc')
        result = RefreshResult(directory, [new_image],
                               {directory / 'b.png'}, {})
        structure_changed, changed_rows = model.apply_refresh_result(result)
        assert structure_changed
        assert [image.path.name for image in model.images] == [
            'a.png', 'c.png', 'd.png']
        assert model.images[2].tags == ['d tag']
        # The duplicate index was rebuilt (a and c were unique already).
        assert all(image.duplicate_count == 0 for image in model.images)
        # A structural change clears the position-based history.
        model.add_tags(['x'], [model.index(0)])
        assert model.undo_stack
        model.apply_refresh_result(RefreshResult(directory, [], set(), {}))
        # No structural change this time: the history survives.
        assert model.undo_stack

    def test_apply_refresh_result_file_content_update(self, image_list_model,
                                                      load_images, tmp_path):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'
        b = model.images[1]
        old_hash = b.content_hash
        # Give the caption file new content, so the record the new file
        # content imports differs from the old in-memory values (otherwise
        # "adopted the storage read" and "kept the old values" are
        # indistinguishable).
        write_caption_file(b_path, ['brand-new'], 'new desc',
                           model.tag_separator)
        # Replace the file's content with something else.
        b_path.write_bytes(os.urandom(128))
        tags, description, new_hash = model.storage.load_image(b_path)
        assert new_hash != old_hash
        assert (tags, description) == (['brand-new'], 'new desc')
        stat = b_path.stat()
        result = RefreshResult(
            directory, [], {},
            {b_path: {'file': (None, stat.st_mtime_ns, (64, 48), new_hash,
                              tags, description)}})
        structure_changed, changed_rows = model.apply_refresh_result(result)
        # A content replacement counts as a structure change (the documented
        # contract of the returned flag).
        assert structure_changed
        assert changed_rows == [1]
        assert model.images[1].content_hash == new_hash
        # The in-memory tags belonged to the old content: the storage's read
        # for the new content (its imported caption file) is adopted.
        assert model.images[1].tags == ['brand-new']
        assert model.images[1].description == 'new desc'

    def test_apply_refresh_result_same_hash_keeps_the_values(
            self, image_list_model, load_images, tmp_path):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'
        b = model.images[1]
        # Rewrite the exact same bytes: only the mtime changes.
        content = b_path.read_bytes()
        b_path.write_bytes(content)
        stat = b_path.stat()
        tags, description, same_hash = model.storage.load_image(b_path)
        assert same_hash == b.content_hash
        result = RefreshResult(
            directory, [], {},
            {b_path: {'file': (None, stat.st_mtime_ns, (64, 48), same_hash,
                              tags, description)}})
        structure_changed, changed_rows = model.apply_refresh_result(result)
        assert not structure_changed
        # The hash is unchanged, so the (fresh) in-memory values are kept
        # instead of being replaced by the storage read.
        assert model.images[1].tags == ['bravo', 'alpha']
        assert model.images[1].description == 'desc b'

    def test_apply_refresh_result_caption_update_text_mode(
            self, make_image_list_model, load_model, tmp_path):
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'
        caption = b_path.with_suffix('.txt')
        caption.write_text('gamma, delta\n\nnew desc')
        stat = caption.stat()
        result = RefreshResult(
            directory, [], {},
            {b_path: {'caption': (None, stat.st_mtime_ns,
                                  ['gamma', 'delta'], 'new desc')}})
        structure_changed, changed_rows = model.apply_refresh_result(result)
        assert not structure_changed
        assert changed_rows == [1]
        assert model.images[1].tags == ['gamma', 'delta']
        assert model.images[1].description == 'new desc'

    def test_the_path_to_row_map_is_rebuilt_only_on_structure_change(
            self, make_image_list_model, load_model, tmp_path):
        # Regression (M-O2): updates alone do not shift rows, so the
        # path -> row map is only rebuilt when rows were added or removed —
        # rebuilding it on every refresh was an O(n) pass over the whole
        # list (the F5 refresh runs this constantly on big directories).
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        directory = tmp_path / 'images'
        map_before = model._path_to_row

        # A caption-only refresh: no rows added or removed.
        b_path = directory / 'b.png'
        caption = b_path.with_suffix('.txt')
        caption.write_text('gamma, delta\n\nnew desc')
        stat = caption.stat()
        model.apply_refresh_result(RefreshResult(
            directory, [], {},
            {b_path: {'caption': (None, stat.st_mtime_ns,
                                  ['gamma', 'delta'], 'new desc')}}))
        # The map is kept as it is (the same object) and still correct.
        assert model._path_to_row is map_before
        assert model._path_to_row[b_path] == 1

        # An addition rebuilds it (a new object) with the new row.
        new_path = make_image(directory / 'd.png')
        new_image = Image(new_path, (64, 48))
        model.apply_refresh_result(
            RefreshResult(directory, [new_image], set(), {}))
        assert model._path_to_row is not map_before
        assert model._path_to_row[new_path] == 3

    def test_apply_refresh_result_caption_update_clears_history(
            self, make_image_list_model, load_model, tmp_path):
        # Regression (m6): a caption-only refresh (text-file mode) replaced
        # the in-memory tags/description but did not clear the position-
        # based undo/redo history — a later Ctrl+Z restored the pre-edit
        # values and PERSISTED them, silently overwriting the user's
        # external edit on disk. The history is cleared now, exactly as a
        # structure or content change does.
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'

        # An in-app edit: the undo stack is non-empty and the caption file
        # holds the edited tags.
        model.add_tags(['edited'], [model.index(1)])
        model.save_thread_pool.waitForDone()
        assert model.undo_stack
        assert 'edited' in model.images[1].tags

        # An external caption edit (different tags, a new mtime), reported
        # by the scanner as a `'caption'`-only entry.
        caption = b_path.with_suffix('.txt')
        caption.write_text('gamma, delta\n\nnew desc')
        stat = caption.stat()
        undo_actions = []
        model.update_undo_and_redo_actions_requested.connect(
            lambda: undo_actions.append(1))
        result = RefreshResult(
            directory, [], {},
            {b_path: {'caption': (None, stat.st_mtime_ns,
                                  ['gamma', 'delta'], 'new desc')}})
        structure_changed, changed_rows = model.apply_refresh_result(result)

        # The image values are still updated (the existing behavior)...
        assert not structure_changed
        assert changed_rows == [1]
        assert model.images[1].tags == ['gamma', 'delta']
        assert model.images[1].description == 'new desc'
        # ...and the stale history is cleared with the action update.
        assert not model.undo_stack
        assert not model.redo_stack
        assert model.newest_history_item is None
        assert undo_actions

    def test_apply_refresh_result_unchanged_caption_keeps_history(
            self, make_image_list_model, load_model, tmp_path):
        # Regression (R4): the scanner reports a `'caption'` entry whenever
        # the caption file's mtime changed, and `apply_refresh_result`
        # treated every such entry as a content change (clearing the
        # position-based undo/redo history and emitting `dataChanged`) —
        # even when the re-read content equals the in-memory values (a
        # touch without any content change). Only a real content change
        # invalidates the history.
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'

        # An in-app edit: the undo stack is non-empty and the caption file
        # holds the edited values (the save wrote them).
        model.add_tags(['edited'], [model.index(1)])
        model.save_thread_pool.waitForDone()
        assert model.undo_stack
        assert model.newest_history_item is not None
        assert 'edited' in model.images[1].tags

        # Touch the caption: exact same content, new mtime. The scanner
        # would report a `'caption'` entry with the unchanged content.
        caption = b_path.with_suffix('.txt')
        caption.write_text(caption.read_text())
        stat = caption.stat()
        result = RefreshResult(
            directory, [], {},
            {b_path: {'caption': (None, stat.st_mtime_ns,
                                  list(model.images[1].tags),
                                  model.images[1].description)}})
        structure_changed, changed_rows = model.apply_refresh_result(result)
        assert not structure_changed
        assert changed_rows == []  # pre-fix: [1]
        # Nothing on disk differs from the in-memory values: the history
        # survives, and the image values are untouched.
        assert model.undo_stack
        assert model.newest_history_item is not None
        assert 'edited' in model.images[1].tags
        assert model.images[1].description == 'desc b'

    def test_apply_refresh_result_empty_caption_read_does_not_wipe_content(
            self, make_image_list_model, load_model, tmp_path):
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'
        caption = b_path.with_suffix('.txt')
        stat = caption.stat()
        # The scanner read the caption as empty (e.g. mid-rewrite), but the
        # file has content now: the empty read must not wipe it.
        result = RefreshResult(
            directory, [], {},
            {b_path: {'caption': (None, stat.st_mtime_ns, [], '')}})
        model.apply_refresh_result(result)
        assert model.images[1].tags == ['bravo', 'alpha']
        assert model.images[1].description == 'desc b'

    def test_apply_refresh_result_deleted_caption_clears_the_content(
            self, make_image_list_model, load_model, tmp_path):
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        directory = tmp_path / 'images'
        b_path = directory / 'b.png'
        (b_path.with_suffix('.txt')).unlink()
        result = RefreshResult(
            directory, [], {},
            {b_path: {'caption': (None, None, [], '')}})
        model.apply_refresh_result(result)
        assert model.images[1].tags == []
        assert model.images[1].description == ''

    def test_refresh_scanner_snapshot_database_mode(self, image_list_model,
                                                    load_images, tmp_path):
        # Regression (m7): the snapshot baseline used to be stat'ed on the
        # GUI thread (`snapshot_file_times`, ~2 stats per text-mode image);
        # the scanner now takes it in its worker thread, before the scan.
        model = load_images(_standard_directory)
        results = []
        scanner = RefreshScanner(tmp_path / 'images', get_image_suffixes(),
                                 model.storage, list(model.images), set())
        scanner.refresh_complete.connect(lambda result: results.append(result))
        assert scanner.snapshot == {}
        scanner.run()
        for image in model.images:
            image_mtime, caption_mtime = scanner.snapshot[image.path]
            assert image_mtime == image.path.stat().st_mtime_ns
            assert caption_mtime is None  # the database is the source of truth
        # The snapshot ran before the scan: nothing changed, so the diff is
        # empty.
        assert len(results) == 1
        result = results[0]
        assert not result.added_images
        assert not result.removed_paths
        assert not result.updates
        assert scanner not in scanner.registry

    def test_refresh_scanner_snapshot_text_mode(self, make_image_list_model,
                                                load_model, tmp_path):
        def populate(directory):
            _standard_directory(directory)
            make_image(directory / 'e.png')  # no caption file

        model = make_image_list_model(backend='text')
        model = load_model(model, populate)
        results = []
        scanner = RefreshScanner(tmp_path / 'images', get_image_suffixes(),
                                 model.storage, list(model.images), set())
        scanner.refresh_complete.connect(lambda result: results.append(result))
        scanner.run()
        for image in model.images:
            image_mtime, caption_mtime = scanner.snapshot[image.path]
            assert image_mtime == image.path.stat().st_mtime_ns
            if image.path.name == 'e.png':
                assert caption_mtime is None
            else:
                assert caption_mtime == \
                    image.path.with_suffix('.txt').stat().st_mtime_ns
        assert len(results) == 1
        assert not results[0].updates

    def test_refresh_scanner_snapshot_failure_still_reports(
            self, image_list_model, load_images, tmp_path, monkeypatch):
        # Regression (R3): `_take_snapshot` ran outside `run()`'s error
        # guard: a failure there would never emit `refresh_complete` (and
        # the scanner would stay in its registry), disabling refreshes
        # until the model was rebuilt. The guard now covers both steps.
        model = load_images(_standard_directory)
        results = []
        scanner = RefreshScanner(tmp_path / 'images', get_image_suffixes(),
                                 model.storage, list(model.images), set())
        scanner.refresh_complete.connect(lambda result: results.append(result))

        def _boom(self):
            raise RuntimeError('snapshot failure')

        monkeypatch.setattr(RefreshScanner, '_take_snapshot', _boom)
        scanner.run()
        # The empty no-op diff was reported (the same fallback as a scan
        # failure), and the scanner left its registry.
        assert len(results) == 1
        result = results[0]
        assert not result.added_images
        assert not result.removed_paths
        assert not result.updates
        assert scanner not in scanner.registry


# --- Storage switching helpers --------------------------------------------------------

class TestStorageSwitchingHelpers:

    def test_export_loaded_images_to_text_files(self, image_list_model,
                                                load_images, tmp_path):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        written, failed = model.export_loaded_images_to_text_files()
        assert written == 3
        assert failed == []
        assert (directory / 'a.txt').read_text() == \
            'delta, alpha, charlie\n\ndesc a'
        assert (directory / 'c.txt').read_text() == 'alpha\n\n'

    def test_export_skips_images_without_data(self, image_list_model,
                                              load_images, tmp_path):
        def populate(directory):
            _standard_directory(directory)
            make_image(directory / 'e.png')  # no tags, no description

        model = load_images(populate)
        written, failed = model.export_loaded_images_to_text_files()
        assert written == 3
        assert failed == []
        assert not (tmp_path / 'images' / 'e.txt').exists()

    def test_import_loaded_images_to_database(self, make_image_list_model,
                                              load_model, db):
        model = make_image_list_model(backend='text')
        model = load_model(model, _standard_directory)
        imported = model.import_loaded_images_to_database()
        assert imported == 3
        for image in model.images:
            assert _record(db, image.content_hash) == (
                image.tags, image.description)


# --- Module-level helpers ---------------------------------------------------------------

class TestModuleHelpers:

    def test_get_image_suffixes_default(self, settings):
        assert get_image_suffixes() == ['.bmp', '.gif', '.jpg', '.jpeg',
                                        '.png', '.tif', '.tiff', '.webp']

    def test_get_image_suffixes_custom(self, settings):
        settings.setValue('image_list_file_formats', 'PNG, .Jpg ,WEBP')
        assert get_image_suffixes() == ['.png', '.jpg', '.webp']

    def test_get_file_paths_is_recursive(self, tmp_path):
        (tmp_path / 'sub' / 'deep').mkdir(parents=True)
        (tmp_path / 'a.txt').write_text('a')
        (tmp_path / 'sub' / 'b.txt').write_text('b')
        (tmp_path / 'sub' / 'deep' / 'c.txt').write_text('c')
        paths = get_file_paths(tmp_path)
        assert paths == {tmp_path / 'a.txt', tmp_path / 'sub' / 'b.txt',
                         tmp_path / 'sub' / 'deep' / 'c.txt'}

    def test_get_file_paths_empty(self, tmp_path):
        assert get_file_paths(tmp_path) == set()

    def test_get_file_paths_does_not_recurse_through_a_symlink_cycle(
            self, tmp_path):
        # Regression (M-4): a symlinked directory pointing back at an
        # already-visited directory is not followed again — the old
        # recursive implementation would recurse forever (RecursionError)
        # and the directory load would come up empty. Each real file is
        # still found exactly once.
        (tmp_path / 'sub').mkdir()
        (tmp_path / 'a.txt').write_text('a')
        (tmp_path / 'sub' / 'b.txt').write_text('b')
        (tmp_path / 'sub' / 'loop').symlink_to(tmp_path)
        paths = get_file_paths(tmp_path)
        assert paths == {tmp_path / 'a.txt', tmp_path / 'sub' / 'b.txt'}

    def test_get_file_paths_loads_a_shared_symlink_target_once(
            self, tmp_path):
        # Two symlinks pointing at the same directory: the realpath-visited
        # set follows only one of them, so the shared files are loaded
        # exactly once (the old recursive implementation walked every link
        # and loaded each file once per path — six entries here, not two).
        # Which link the files arrive under depends on the iteration order,
        # so the test pins the count and the real paths, not the literals.
        shared = tmp_path / 'shared'
        shared.mkdir()
        (shared / 'a.txt').write_text('a')
        (shared / 'b.txt').write_text('b')
        (tmp_path / 'link1').symlink_to(shared)
        (tmp_path / 'link2').symlink_to(shared)
        paths = get_file_paths(tmp_path)
        assert len(paths) == 2
        assert {os.path.realpath(path) for path in paths} == {
            os.path.realpath(shared / 'a.txt'),
            os.path.realpath(shared / 'b.txt')}

    def test_get_image_dimensions(self, tmp_path):
        path = make_image(tmp_path / 'a.png', size=(33, 17))
        assert get_image_dimensions(path) == (33, 17)

    def test_get_image_dimensions_applies_exif_orientation_once(
            self, tmp_path):
        # A JPEG stored at 33x17 with Exif orientation 6 (rotate 90 CW to
        # display): the dimensions are the stored ones swapped exactly
        # once. imagesize is asked not to rotate itself (its own rotation
        # would double-apply with the exifread swap below and report the
        # raw stored dimensions); orientation 1 is not swapped.
        exif = PilImage.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 CW
        oriented = tmp_path / 'oriented.jpg'
        PilImage.frombytes('RGB', (33, 17),
                           os.urandom(33 * 17 * 3)).save(
            oriented, format='JPEG', exif=exif.tobytes())
        assert get_image_dimensions(oriented) == (17, 33)

        exif[0x0112] = 1  # Orientation: normal
        plain = tmp_path / 'plain.jpg'
        PilImage.frombytes('RGB', (33, 17),
                           os.urandom(33 * 17 * 3)).save(
            plain, format='JPEG', exif=exif.tobytes())
        assert get_image_dimensions(plain) == (33, 17)

    def test_get_image_dimensions_undecodable_and_missing(self, tmp_path):
        bad = tmp_path / 'not_an_image.png'
        bad.write_text('this is not an image')
        # A readable file whose format cannot be determined comes back as
        # the imagesize library's (-1, -1) sentinel (the image still loads);
        # an unreadable file is None.
        assert get_image_dimensions(bad) == (-1, -1)
        assert get_image_dimensions(tmp_path / 'missing.png') is None
