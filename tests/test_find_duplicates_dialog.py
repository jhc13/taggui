"""
The Find Duplicates dialog (`taggui/dialogs/find_duplicates_dialog.py`):

- the pure helpers (formatting, the keep rules, the relation labels, the
  group-member shape helpers);
- the exact-duplicate scan task (grouping by content hash, sorting,
  skipping unhashed or missing files, cancellation);
- the dialog's Duplicates mode: auto-scan on the first `showEvent`,
  keep-rule seeding, the exclusive "Keep" radio, the persisted
  `'exact:<hash>'` group ignores, the in-place hide with "Show ignored"
  off, the per-group Delete/Move counts, and the destructive actions
  (trashed via the `trash_stub` fixture, moved via a stubbed
  `QFileDialog`);
- the dialog's Near Duplicates mode without file decoding: the synthesized
  in-memory scan state (neighbors, content hashes, rows) grouped by
  `_apply_grouping` (the 1-image-group drop, the threshold filtering, the
  one-way mirror links, the extra copies of the representative), the fast
  in-memory regroup on a "Scan" press, and the remembered keep picks (the
  three-state `similarity_kept_images` persistence).

The real pHash scan (which decodes the images and pulls in `imagehash` /
`scipy`) is marked `slow`: it is part of the default run (its overhead is
too small to be worth deselecting).

The dialog sets `WA_DeleteOnClose`, and its `reload_callback` (recorded in
`dialog._reloads`) closes over the dialog — as do the group cards and
groups — so the wrapper is a reference cycle only the cyclic GC can free.
The `make_dialog` fixture therefore destroys the C++ object on teardown,
via the deferred-delete event delivered *explicitly* on the GUI thread
(`processEvents()` never dispatches that event in this PySide6 build):
left to the GC, the parentless C++ object — and every C++ child of it —
would be destroyed by whichever thread the GC happens to run on, usually a
QThreadPool worker, where `~QObject` takes Qt's connection lock while
shiboken re-ensures the GIL: an ABBA deadlock with the next test's
`QObject::connect` (held GIL, wanting the same lock).
"""
import os
import time
from pathlib import Path

import pytest
from PIL import Image as PilImage
from PySide6.QtCore import (QCoreApplication, QEvent, QPoint, QSize,
                            QThreadPool, Qt)
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QProgressDialog,
                               QRadioButton)

import dialogs.find_duplicates_dialog as fdd
from dialogs.find_duplicates_dialog import (
    KEEP_LARGEST_FILE, KEEP_LARGEST_RESOLUTION, KEEP_MOST_TAGS,
    KEEP_NEWEST_FILE, KEEP_OLDEST_FILE, MODE_DUPLICATES,
    MODE_NEAR_DUPPLICATES, FindDuplicatesDialog, _DuplicateScanTask,
    _SimilarGroup, _elide, _format_modified, _format_size, _group_members,
    _member_image, choose_keeper, describe_relation)
from models.image_list_model import RefreshResult
from models.image_storage import (
    buffer_phash_row, flush_phash_cache, load_ignored_groups, load_phashes,
    load_similarity_kept, store_ignored_group, update_similarity_kept)
from models.similarity import PHASH_VERSION
from utils.image import Image
from utils.settings import get_settings

from tests.helpers import make_duplicate, make_image


@pytest.fixture
def make_dialog():
    """Construct `FindDuplicatesDialog`s around a loaded model.

    `mode` sets the `similarity_mode` setting before construction (the
    combo reads it in `__init__`), so a Near Duplicates dialog never goes
    through the mode-change path. `reload_callback` is recorded in
    `dialog._reloads` so tests can assert the directory reload ran.
    """
    created = []

    def _make(model, mode=None, select_paths_callback=None):
        if mode is not None:
            get_settings().setValue('similarity_mode', mode)
        dialog = FindDuplicatesDialog(
            None, model, lambda: dialog._reloads.append(1),
            select_paths_callback)
        dialog._reloads = []
        created.append(dialog)
        return dialog

    yield _make

    for dialog in created:
        # A scan may still be running (its worker on the global pool):
        # cancel it and wait, so the scanner's C++ object is not destroyed
        # while a pool thread is still inside its `run()`.
        if dialog._scanner is not None:
            dialog._scanner.cancel()
            QThreadPool.globalInstance().waitForDone(30_000)
        # The C++ dialog must die *now*, on this (GUI) thread, via the
        # deferred-delete event (the same path `WA_DeleteOnClose` uses).
        # The wrapper is a reference cycle (the `reload_callback` lambda
        # closes over the dialog, and the group cards/groups do too), so
        # without this the C++ object — and every C++ child of it — would
        # survive the teardown and die in the cyclic GC, which can run on a
        # QThreadPool worker thread: there `~QObject` takes Qt's
        # connection lock while shiboken re-ensures the GIL, an ABBA
        # deadlock with the next test's `QObject::connect` (held GIL,
        # wanting the same lock). On the GIL-holding GUI thread the
        # re-ensure is a no-op. Note that `processEvents()` alone never
        # dispatches the deferred-delete event in this PySide6 build — it
        # has to be delivered explicitly. The wrappers the GC later frees
        # are zombies (their C++ objects are already dead), so their
        # deallocation touches no Qt locks.
        dialog.reload_callback = lambda: None
        # The scanner is a parentless QObject held only by
        # `dialog._scanner` (it left the pool's registry when it
        # finished): destroy it the same way, before the dialog.
        if dialog._scanner is not None:
            dialog._scanner.deleteLater()
            QCoreApplication.instance().sendPostedEvents(
                dialog._scanner, QEvent.Type.DeferredDelete)
            dialog._scanner = None
        dialog.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dialog, QEvent.Type.DeferredDelete)


def _wait_for_scanner(dialog, timeout: float = 120.0):
    """Pump the event loop until the deferred auto-scan has started, then
    until the worker finished and the GUI-thread finish handler ran (the
    finish handler resets ``dialog._scanner`` to None).

    The wait is bounded in wall time, not in event-loop iterations: the
    worker runs in a QThreadPool thread independent of the event loop (a
    pHash scan can take seconds, e.g. importing `imagehash`/`scipy` on
    first use), so a bare `processEvents` loop can spin through all its
    iterations before the worker has had a chance to run. The short
    sleeps yield real time to the worker thread."""
    deadline = time.time() + timeout
    # `start_scan` (the deferred auto-scan or a mode switch) bumps the
    # generation before it sets `_scanner`, so a scan that has already
    # finished (too fast to observe in flight) still ends the wait.
    while dialog._scanner is None and dialog._scan_generation == 0:
        if time.time() > deadline:
            raise AssertionError('no scan started')
        QApplication.processEvents()
        time.sleep(0.01)
    scanner = dialog._scanner
    while dialog._scanner is not None:
        if time.time() > deadline:
            raise AssertionError('scan did not finish')
        QApplication.processEvents()
        time.sleep(0.01)
    return scanner


def _wait_for_thumbnails(model, timeout: float = 120.0):
    """Pump the event loop until every loaded image has its thumbnail (the
    background thumbnail worker delivers them on the GUI thread; the
    `load_images` fixture returns as soon as `directory_loaded` fires,
    which precedes the thumbnail pass)."""
    deadline = time.time() + timeout
    while any(image.thumbnail is None for image in model.images):
        if time.time() > deadline:
            raise AssertionError('thumbnails did not load')
        QApplication.processEvents()
        time.sleep(0.01)


def _wait_for_card_size(dialog, size: int, timeout: float = 120.0):
    """Pump the event loop until the (debounced) `_apply_card_size` has
    re-sized every shown card's thumbnail label to `size` (the debounced
    timer is the only thing that runs it after a slider change)."""
    deadline = time.time() + timeout

    def not_yet():
        return any(label.size() != QSize(size, size)
                   for group_cards in dialog._group_cards
                   for label in group_cards.card_thumbnail_labels)

    while not_yet():
        if time.time() > deadline:
            raise AssertionError('card size did not apply')
        QApplication.processEvents()
        time.sleep(0.01)


def _wait_for_card_decode(dialog, image, timeout: float = 120.0):
    """Pump the event loop until the background decode of `image`'s
    content has landed and been processed: the landing then holds the
    decoded pixmap in `_thumbnails` (it writes it for every landing —
    the byte budget evicts to fit, it never skips one). The caller must
    have already ensured the
    decode was queued (the initial build, or a `_wait_for_card_size`
    after a slider change): until then the pending set is empty and
    `_thumbnails` still holds the previous size's pixmap, so the
    condition would be true for the wrong reason."""
    key = fdd._card_cache_key(image)
    path = str(image.path)
    deadline = time.time() + timeout
    while key in dialog._card_decode_pending or \
            dialog._thumbnails.get(path) is None:
        if time.time() > deadline:
            raise AssertionError('card decode did not finish')
        QApplication.processEvents()
        time.sleep(0.01)


# --- The pure helpers ---------------------------------------------------------

class TestFormatHelpers:
    def test_format_size(self):
        assert _format_size(None) == '? '
        assert _format_size(0) == '0 B'
        assert _format_size(1023) == '1023 B'
        assert _format_size(1024) == '1.0 KB'
        assert _format_size(1234567) == '1.2 MB'
        assert _format_size(5 * 1024 ** 3) == '5.0 GB'

    def test_format_modified(self):
        assert _format_modified(None) == 'Modified ?'
        stamp = time.mktime((2024, 5, 1, 14, 32, 0, 0, 0, -1))
        assert _format_modified(int(stamp * 1e9)) == 'Modified 2024-05-01 14:32'
        # An unrepresentable date degrades to the same placeholder.
        assert _format_modified(10**25) == 'Modified ?'

    def test_elide(self):
        assert _elide('short') == 'short'
        assert _elide('x' * 22) == 'x' * 22
        assert _elide('x' * 23) == 'x' * 21 + '\u2026'
        assert _elide('x' * 30, limit=5) == 'xxxx\u2026'


class TestChooseKeeper:
    @staticmethod
    def _img(name, dims, size, mtime_ns, tags=0):
        return Image(Path(name), dims,
                     tags=[f'tag{i}' for i in range(tags)])

    def test_largest_resolution(self):
        a = self._img('a.png', (100, 100), 50, 5)
        b = self._img('b.png', (200, 200), 10, 5)
        stats = {a.path: (50, 5), b.path: (10, 5)}
        assert choose_keeper([a, b], KEEP_LARGEST_RESOLUTION, {}, stats) is b

    def test_largest_file(self):
        a = self._img('a.png', (10, 10), 50, 5)
        b = self._img('b.png', (200, 200), 10, 5)
        stats = {a.path: (50, 5), b.path: (10, 5)}
        assert choose_keeper([a, b], KEEP_LARGEST_FILE, {}, stats) is a

    def test_newest_and_oldest_file(self):
        a = self._img('a.png', (10, 10), 50, 10)
        b = self._img('b.png', (10, 10), 50, 20)
        stats = {a.path: (50, 10), b.path: (50, 20)}
        assert choose_keeper([a, b], KEEP_NEWEST_FILE, {}, stats) is b
        assert choose_keeper([a, b], KEEP_OLDEST_FILE, {}, stats) is a

    def test_most_tags(self):
        a = self._img('a.png', (10, 10), 50, 10, tags=2)
        b = self._img('b.png', (200, 200), 10, 10, tags=5)
        stats = {a.path: (50, 10), b.path: (10, 10)}
        counts = {a.path: 2, b.path: 5}
        # The tag count (not the resolution) decides.
        assert choose_keeper([a, b], KEEP_MOST_TAGS, counts, stats) is b

    def test_missing_stats_entry_loses_both_date_rules(self):
        # `b` has no `stats` entry (unknown date): the "newest" rule maps
        # it to the oldest possible date and the "oldest" rule to the
        # newest — no file-date rule can pick it.
        a = self._img('a.png', (10, 10), 0, 1_000_000)
        b = self._img('b.png', (10, 10), 0, 0)
        stats = {a.path: (0, 1_000_000)}
        assert choose_keeper([a, b], KEEP_NEWEST_FILE, {}, stats) is a
        assert choose_keeper([a, b], KEEP_OLDEST_FILE, {}, stats) is a

    def test_tie_falls_back_to_resolution_then_order(self):
        a = self._img('a.png', (10, 10), 100, 100)
        b = self._img('b.png', (10, 10), 100, 100)
        c = self._img('c.png', (5, 5), 100, 100)
        stats = {i.path: (100, 100) for i in (a, b, c)}
        # c loses on resolution; a and b tie completely, so the earliest
        # in the member order wins.
        assert choose_keeper([c, a, b], KEEP_LARGEST_FILE, {}, stats) is a


class TestGroupShapes:
    def test_describe_relation(self):
        a = Image(Path('a.png'), (1, 1))
        b = Image(Path('b.png'), (1, 1))
        assert describe_relation(a, a) == 'Kept'
        assert describe_relation(a, b) == 'Identical file'

    def test_member_image_and_group_members_exact(self):
        a = Image(Path('a.png'), (1, 1))
        b = Image(Path('b.png'), (1, 1))
        group = [a, b]
        assert _group_members(group) == [a, b]
        assert _member_image(a) is a

    def test_member_image_and_group_members_near(self):
        a = Image(Path('a.png'), (1, 1))
        b = Image(Path('b.png'), (1, 1))
        member_b = {'image': b, 'row': 1, 'hash': 'h1', 'distance': 3,
                    'mirrored': False}
        group = _SimilarGroup(object(), 'h0', 'phash:6:h0', False,
                              [{'image': a, 'row': 0, 'hash': 'h0',
                                'distance': None, 'mirrored': False},
                               member_b])
        assert _group_members(group) == group.members
        assert _member_image(member_b) is b
        assert group.group_key == 'phash:6:h0'
        assert group.seed_hash == 'h0'
        assert not group.ignored


# --- The exact-duplicate scan task -------------------------------------------


def _scan_task(images):
    """Run a `_DuplicateScanTask` inline and return (task, (groups,
    skipped), registry). Calling `run` directly is safe: the task body is
    plain Python with no thread assumptions."""
    registry: set = set()
    task = _DuplicateScanTask(images, 1, registry)
    assert task in registry  # the registry holds a strong reference
    result = []
    task.finished.connect(lambda groups, skipped: result.append(
        (groups, skipped)))
    task.run()
    assert len(result) == 1
    return task, result[0], registry


def _dup_image(path, hash_value, dimensions=(2, 2)):
    image = Image(path, dimensions)
    image.content_hash = hash_value
    return image


class TestDuplicateScanTask:
    def test_grouping_and_stats(self, tmp_path):
        a1 = make_image(tmp_path / 'a1.png')
        a2 = make_duplicate(a1, tmp_path / 'a2.png')
        b1 = make_image(tmp_path / 'b1.png')
        b2 = make_duplicate(b1, tmp_path / 'b2.png')
        c1 = make_image(tmp_path / 'c1.png')

        images = [
            _dup_image(c1, 'c'),
            _dup_image(b1, 'b'),
            _dup_image(a2, 'a'),
            _dup_image(b2, 'b'),
            _dup_image(a1, 'a'),
        ]
        task, (groups, skipped), registry = _scan_task(images)

        assert skipped == 0
        assert task.images is None  # the input list is dropped after a run
        assert task not in registry  # the task removes itself
        # Two groups of two; the single image 'c' is not a group.
        assert [len(group) for group in groups] == [2, 2]
        a_group = next(g for g in groups
                       if g[0].content_hash == 'a')
        assert {i.path for i in a_group} == {a1, a2}
        b_group = next(g for g in groups
                       if g[0].content_hash == 'b')
        assert {i.path for i in b_group} == {b1, b2}
        # One `os.stat` per grouped file, recorded for the cards.
        st = a1.stat()
        assert task.stats[a1] == (st.st_size, st.st_mtime_ns)
        assert task.stats[b2] == (b2.stat().st_size,
                                  b2.stat().st_mtime_ns)

    def test_members_sorted_by_pixels_then_size(self, tmp_path):
        a1 = make_image(tmp_path / 'a1.png')
        a2 = make_duplicate(a1, tmp_path / 'a2.png')
        big = _dup_image(a1, 'a', (8, 6))
        small = _dup_image(a2, 'a', (4, 3))
        _task, (groups, _skipped), _registry = _scan_task([small, big])
        # Same bytes (same size), so the pixel count decides.
        assert groups[0] == [big, small]

    def test_groups_sorted_largest_first(self, tmp_path):
        base_x = make_image(tmp_path / 'x0.png')
        base_y = make_image(tmp_path / 'y0.png')
        images = [_dup_image(base_y, 'y'),
                  _dup_image(make_duplicate(base_y, tmp_path / 'y1.png'), 'y'),
                  _dup_image(make_duplicate(base_y, tmp_path / 'y2.png'), 'y'),
                  _dup_image(base_x, 'x'),
                  _dup_image(make_duplicate(base_x, tmp_path / 'x1.png'), 'x')]
        _task, (groups, _skipped), _registry = _scan_task(images)
        assert [len(group) for group in groups] == [3, 2]
        assert groups[0][0].content_hash == 'y'

    def test_skips_unhashed_and_missing_files(self, tmp_path):
        a1 = make_image(tmp_path / 'a1.png')
        a2 = make_duplicate(a1, tmp_path / 'a2.png')
        b1 = make_image(tmp_path / 'b1.png')
        b2 = make_duplicate(b1, tmp_path / 'b2.png')
        c1 = make_image(tmp_path / 'c1.png')

        unhashed = Image(c1, (2, 2))  # content_hash stays None
        missing = _dup_image(tmp_path / 'gone.png', 'gone')
        images = [unhashed, missing,
                  _dup_image(a1, 'a'), _dup_image(a2, 'a'),
                  _dup_image(b1, 'b'), _dup_image(b2, 'b')]
        task, (groups, skipped), _registry = _scan_task(images)

        assert skipped == 2
        assert c1 not in task.stats
        assert tmp_path / 'gone.png' not in task.stats
        assert [len(group) for group in groups] == [2, 2]

    def test_cancelled_run_emits_no_groups(self, tmp_path):
        a1 = make_image(tmp_path / 'a1.png')
        a2 = make_duplicate(a1, tmp_path / 'a2.png')
        images = [_dup_image(a1, 'a'), _dup_image(a2, 'a')]
        task = _DuplicateScanTask(images, 1, set())
        task.cancel()
        result = []
        task.finished.connect(lambda groups, skipped: result.append(
            (groups, skipped)))
        task.run()
        assert task.cancelled
        assert result == [([], 0)]  # the loop breaks before any grouping


class TestPhashScanSkippedCounting:
    # Regression (D-B5): the Near Duplicates scan counts skipped *images*,
    # not distinct contents. `count - len(present)` counted one unhashable
    # content once, so N byte-identical copies of a file that cannot be
    # decoded under-reported the skipped count (the status note says
    # "N images were skipped").

    def test_every_copy_of_unhashable_content_is_counted(
            self, tmp_path, monkeypatch):
        u1 = make_image(tmp_path / 'u1.png')
        u2 = make_duplicate(u1, tmp_path / 'u2.png')  # same bytes, same hash
        h1 = make_image(tmp_path / 'h1.png')
        h2 = make_image(tmp_path / 'h2.png')
        images = [_dup_image(u1, 'u'), _dup_image(u2, 'u'),
                  _dup_image(h1, 'h1'), _dup_image(h2, 'h2')]

        # 'u' cannot be decoded; the two distinct contents hash to the
        # same (trivial) pHash, so they link at distance 0.
        unhashable = {u1, u2}
        monkeypatch.setattr(fdd, 'compute_phash',
                            lambda path: None if path in unhashable else 0)

        registry: set = set()
        task = fdd._PhashScanTask(images, 1, registry, [0, 1, 2, 3], 6,
                                  False, tmp_path / 'db.sqlite3')
        results = []
        task.finished.connect(results.append)
        task.run()

        result = results[0]
        # Both copies of 'u' are skipped images (the pre-fix code counted
        # the unhashable *content* once).
        assert result['skipped'] == 2
        # The two hashable contents are present and linked.
        assert result['hashes_keys'] == ['h1', 'h2']
        assert result['neighbors'] == [[(1, 0, False)], [(0, 0, False)]]
        assert task not in registry  # the task removes itself


# --- The dialog: construction and the Duplicates mode -------------------------


def _load_directory(model, populate, qtbot, tmp_path):
    """Load a temp image directory into `model` and wait for the load to
    finish (the same nested event loop `load_images` uses)."""
    directory = tmp_path / 'images'
    directory.mkdir(parents=True, exist_ok=True)
    populate(directory)
    blocker = qtbot.waitSignal(model.directory_loaded, timeout=120_000)
    model.load_directory(directory)
    blocker.wait()
    return model


def _fake_preview_dialog(monkeypatch) -> list:
    """Replace `fdd._PreviewDialog` with a recorder (no viewer, no
    `exec`); return the list of `(keep_widgets, index)` calls it gets."""
    calls = []

    class _FakePreviewDialog:
        def __init__(self, parent, keep_widgets, index, thumbnails=None,
                     stats=None, relations=None):
            calls.append((keep_widgets, index))

        def setAttribute(self, *args):
            pass

        def exec(self):
            return 0

    monkeypatch.setattr(fdd, '_PreviewDialog', _FakePreviewDialog)
    return calls


def _populate_duplicates(directory):
    """Two byte-identical images (one duplicate group) plus one unique
    image. The mtimes are set explicitly: the copy is the newer of the
    two (the member sort keeps the newest first)."""
    base = make_image(directory / 'base.png')
    copy = make_duplicate(base, directory / 'copy.png')
    unique = make_image(directory / 'unique.png')
    now = time.time_ns()
    os.utime(base, ns=(now - 10**9, now - 10**9))
    os.utime(copy, ns=(now, now))
    return base, copy, unique


def _loaded_model(load_images):
    """Load the duplicate group into the shared model; return (model,
    base, copy, unique) as `Image` objects, looked up by file name (the
    load order is not asserted on)."""
    model = load_images(_populate_duplicates)
    by_name = {image.path.name: image for image in model.images}
    assert set(by_name) == {'base.png', 'copy.png', 'unique.png'}
    return (model, by_name['base.png'], by_name['copy.png'],
            by_name['unique.png'])


class TestConstruction:
    def test_duplicates_mode_defaults(self, make_dialog, load_images, db,
                                      tmp_path):
        model, _base, _copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)
        assert dialog.mode == MODE_DUPLICATES
        # The instant exact scan is deferred to the first showEvent.
        assert dialog._auto_scan_pending
        # The Near Duplicates mode's controls are hidden (their own
        # visible flag: `isVisible` is False for every child of a window
        # that is not shown).
        assert not dialog.threshold_slider.isVisibleTo(dialog)
        assert not dialog.match_mirrored_check_box.isVisibleTo(dialog)
        assert not dialog.clear_cache_button.isVisibleTo(dialog)
        # The persisted settings' defaults.
        assert dialog.show_ignored_check_box.isChecked()
        assert dialog.scope_combo_box.currentText() == 'All images'
        assert dialog.keep_rule_combo_box.currentText() == \
            KEEP_LARGEST_RESOLUTION
        assert not dialog.merge_tags_check_box.isChecked()
        assert str(dialog.db_path) == str(db)
        # Database storage: the copies share one tag record, so the tag
        # actions (tag / merge) must stay disabled in Duplicates mode.
        assert dialog._shared_records
        assert not dialog._tag_actions_allowed()
        # No results yet: the actions are disabled.
        assert not dialog.delete_button.isEnabled()
        assert not dialog.move_button.isEnabled()
        assert not dialog.tag_button.isEnabled()
        assert dialog.scan_button.isEnabled()
        assert dialog.status_label.text() == \
            'Click "Scan" to look for duplicates.'

    def test_text_backend_enables_tag_actions(self, make_dialog,
                                              make_image_list_model,
                                              qtbot, tmp_path):
        model = make_image_list_model(backend='text')
        _load_directory(model, _populate_duplicates, qtbot, tmp_path)
        dialog = make_dialog(model)
        assert not dialog._shared_records
        assert dialog._tag_actions_allowed()

    def test_near_mode_construction(self, make_dialog, load_images, tmp_path):
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        assert dialog.mode == MODE_NEAR_DUPPLICATES
        # The near scan decodes files: it always waits for a "Scan" press.
        assert not dialog._auto_scan_pending
        assert dialog.threshold_slider.isVisibleTo(dialog)
        assert dialog.match_mirrored_check_box.isVisibleTo(dialog)
        assert dialog.clear_cache_button.isVisibleTo(dialog)
        assert dialog.status_label.text() == \
            'Click "Scan" to look for similar images.'
        # Near-duplicate images are different content: the tag actions work
        # in both storage modes.
        assert dialog._tag_actions_allowed()
        dialog.show()
        for _ in range(20):
            QApplication.processEvents()
        assert dialog._scanner is None  # no auto-scan

    def test_never_shown_dialog_never_scans(self, make_dialog, load_images,
                                            tmp_path):
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model)
        for _ in range(20):
            QApplication.processEvents()
        assert dialog._auto_scan_pending  # still pending: never shown
        assert dialog._scanner is None
        assert dialog._scanned_groups == []

    def test_open_in_image_list(self, make_dialog, load_images, tmp_path):
        model, _base, _copy, _unique = _loaded_model(load_images)
        selected = []
        dialog = make_dialog(model,
                             select_paths_callback=lambda paths:
                             selected.extend(paths))
        dialog.open_in_image_list(model.images[0])
        assert selected == [model.images[0].path]


class TestCardPixmapTask:
    """The background card decode (`_CardPixmapTask`): a fast scaled
    decode of the file at a size that fits the card, off the UI thread."""

    @staticmethod
    def _run(path, size, key=None):
        registry: set = set()
        task = fdd._CardPixmapTask(key or str(path), path, size, 1, registry)
        assert task in registry  # the registry holds a strong reference
        result = []
        task.finished.connect(lambda k, p, g, s, img: result.append(
            (k, p, g, s, img)))
        task.run()
        assert len(result) == 1
        return task, result[0], registry

    def test_decodes_within_the_card(self, tmp_path):
        # A 1000x750 source decoded at a card size of 300: the fast scaled
        # decode fits the box at the image's aspect ratio (300x225).
        big = make_image(tmp_path / 'big.png', size=(1000, 750), random=False)
        task, (key, path, gen, size, image), registry = self._run(big, 300)
        assert (key, path) == (str(big), str(big))
        assert (gen, size) == (1, 300)
        assert image is not None and not image.isNull()
        assert (image.width(), image.height()) == (300, 225)
        assert task not in registry  # removed when done

    def test_carries_the_content_key(self, tmp_path):
        # The `finished` payload leads with the cache key (the content
        # hash the dialog passed in, not the path): byte-identical copies
        # share one decode through it.
        big = make_image(tmp_path / 'big.png', size=(1000, 750),
                         random=False)
        _task, (key, _path, _gen, _size, _image), _registry = \
            self._run(big, 300, key='the-content-hash')
        assert key == 'the-content-hash'

    def test_tiny_source_fits_the_card(self, tmp_path):
        # A source smaller than the card is scaled to fill the card's box
        # at its aspect ratio (the same convention as the list thumbnails,
        # which also scale a 64x48 image up to the thumbnail width).
        small = make_image(tmp_path / 'small.png', size=(64, 48),
                           random=False)
        _task, (_k, _p, _g, _s, image), _registry = self._run(small, 300)
        assert image is not None and not image.isNull()
        assert (image.width(), image.height()) == (300, 225)

    def test_undecodable_file_yields_none(self, tmp_path):
        bad = tmp_path / 'bad.png'
        bad.write_bytes(b'this is not an image')
        _task, (_k, _p, _g, _s, image), registry = self._run(bad, 300)
        assert image is None  # the card keeps its placeholder
        assert _task not in registry

    def test_missing_file_yields_none(self, tmp_path):
        missing = tmp_path / 'missing.png'
        _task, (_k, _p, _g, _s, image), registry = self._run(missing, 300)
        assert image is None
        assert _task not in registry


class TestCardSize:
    """The "Card size" slider (`duplicate_card_size`): the card
    thumbnail's edge length, persisted, re-sizes the shown cards in place
    (debounced), and decodes the file — instead of re-scaling the list
    thumbnail — for a size above the thumbnail's resolution."""

    def test_slider_defaults_and_visibility(self, make_dialog, load_images):
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model)
        slider = dialog.card_size_slider
        assert slider.minimum() == fdd._CARD_SIZE_MIN == 50
        assert slider.maximum() == fdd._CARD_SIZE_MAX == 600
        # The default (fresh settings): the historical card size.
        assert slider.value() == fdd._CARD_SIZE_DEFAULT == 140
        assert dialog.card_size == 140
        assert dialog.card_size_value_label.text() == '140'
        # The card size is mode-independent: visible in both modes.
        assert slider.isVisibleTo(dialog)
        assert dialog.card_size_label.isVisibleTo(dialog)

    def test_near_mode_shows_card_size(self, make_dialog, load_images):
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        assert dialog.card_size_slider.isVisibleTo(dialog)

    def test_value_label_follows_the_slider(self, make_dialog, load_images):
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model)
        dialog.card_size_slider.setValue(250)
        assert dialog.card_size_value_label.text() == '250'
        assert dialog.card_size == 250

    def test_persisted_value_restored(self, make_dialog, load_images):
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model)
        dialog.card_size_slider.setValue(300)
        assert dialog.card_size == 300
        # A new dialog restores the persisted value (and its label).
        dialog2 = make_dialog(model)
        assert dialog2.card_size_slider.value() == 300
        assert dialog2.card_size == 300
        assert dialog2.card_size_value_label.text() == '300'

    def test_live_resize_from_thumbnail(self, make_dialog, load_images):
        # The list thumbnails (200 px wide) are larger than the card sizes
        # used here, so the shown cards are re-scaled in place from the
        # already-decoded thumbnails — no decode from the file.
        model, _base, _copy, _unique = _loaded_model(load_images)
        _wait_for_thumbnails(model)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._group_cards) == 1
        group_cards = dialog._group_cards[0]
        label = group_cards.card_thumbnail_labels[0]
        # The default card size: the label is 140x140, the pixmap a smooth
        # downscale of the thumbnail; nothing was decoded from the file.
        assert label.size() == QSize(140, 140)
        assert not label.pixmap().isNull()
        assert dialog._card_pixmap_cache == {}
        assert dialog._card_decode_pending == set()
        row_height = group_cards.cards_scroll.height()

        # A smaller size re-scales the shown cards in place (the debounced
        # `_apply_card_size`), still without a decode; the card row's
        # height follows by the same delta (the thumbnail is the only
        # size-dependent card child).
        dialog.card_size_slider.setValue(80)
        _wait_for_card_size(dialog, 80)
        assert label.size() == QSize(80, 80)
        assert group_cards.cards_scroll.height() == row_height - 60
        assert not label.pixmap().isNull()
        assert dialog._card_pixmap_cache == {}
        assert dialog._card_decode_pending == set()

    def test_fast_resize_sets_row_height_in_one_apply(self, make_dialog,
                                                       load_images):
        """A fast slider drag is a single debounced `_apply_card_size`:
        the card row's height must land at the target size's height in
        that one apply. Reading the row layout's `sizeHint` right after
        re-sizing the labels (the old code) returned the previous size's
        height — Qt does not invalidate a layout's size-hint cache when a
        child is re-sized — and the row then stayed short, the text below
        the thumbnails clipped, until a next apply a fast drag never
        fires. Ground truth: dialogs built directly at 140 and at 400 —
        a fresh layout computes the size hint correctly, no stale cache."""
        model, *_rest = _loaded_model(load_images)
        _wait_for_thumbnails(model)

        def built_at(size):
            get_settings().setValue('duplicate_card_size', size)
            d = make_dialog(model)
            d.show()
            _wait_for_scanner(d)
            assert len(d._group_cards) == 1
            return (d, d._group_cards[0].cards_scroll.height(),
                    d.results_container.height())

        _d140, h140, c140 = built_at(140)
        _d400, h400, c400 = built_at(400)
        assert h400 > h140

        dialog, row, container = built_at(140)
        assert row == h140
        assert container == c140
        # One jump to 400: the debounce fires exactly one apply, and it
        # must land the row and the results container at the 400-built
        # heights in that one pass (`_wait_for_card_size` returns as soon
        # as the labels are re-sized, i.e. right after the apply — no
        # event loop turns in between to hide a stale read).
        dialog.card_size_slider.setValue(400)
        _wait_for_card_size(dialog, 400)
        assert dialog._group_cards[0].cards_scroll.height() == h400
        assert dialog.results_container.height() == c400

    def test_stepped_resize_keeps_row_height_current(self, make_dialog,
                                                     load_images):
        """A slow drag fires the debounced apply per step (a pause longer
        than the debounce interval between them). After every apply the
        row's height must already be that step's height — the old code
        lagged one apply behind (each `setFixedHeight` only refreshed the
        size-hint cache for the next apply), so a stepped drag ended at
        the previous step's height unless trailing jitter fired an extra
        apply. Ground truth: fresh dialogs built directly at each step's
        size."""
        model, *_rest = _loaded_model(load_images)
        _wait_for_thumbnails(model)

        def built_at(size):
            get_settings().setValue('duplicate_card_size', size)
            d = make_dialog(model)
            d.show()
            _wait_for_scanner(d)
            assert len(d._group_cards) == 1
            return d._group_cards[0].cards_scroll.height()

        get_settings().setValue('duplicate_card_size', 140)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._group_cards) == 1
        assert dialog._group_cards[0].cards_scroll.height() == built_at(140)
        for target in (200, 300, 400):
            dialog.card_size_slider.setValue(target)
            _wait_for_card_size(dialog, target)
            assert dialog._group_cards[0].cards_scroll.height() == \
                built_at(target)

    def test_live_resize_decodes_above_the_thumbnail(self, make_dialog,
                                                       load_images):
        # A 1000x750 source: its list thumbnail is 200x150, so a card size
        # above that resolution cannot be served by re-scaling the
        # thumbnail — the card shows a placeholder, then the file decoded
        # at the card size (300x225 here).
        def populate(directory):
            base = make_image(directory / 'base.png', size=(1000, 750),
                              random=False)
            copy = make_duplicate(base, directory / 'copy.png')
            return base, copy
        model = load_images(populate)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._group_cards) == 1
        group_cards = dialog._group_cards[0]
        label = group_cards.card_thumbnail_labels[0]
        member = _member_image(group_cards.cards[0][1])

        # Growing the card past the thumbnail's resolution queues a
        # background decode; the label is re-sized and a placeholder shown
        # until it lands.
        dialog.card_size_slider.setValue(300)
        _wait_for_card_size(dialog, 300)  # the apply queued the decode
        assert label.size() == QSize(300, 300)
        _wait_for_card_decode(dialog, member)
        size, pixmap, _bytes = dialog._card_pixmap_cache[
            fdd._card_cache_key(member)]
        assert size == 300
        assert not pixmap.isNull()
        assert (pixmap.width(), pixmap.height()) == (300, 225)
        assert not label.pixmap().isNull()

    def test_initial_build_shows_decodes_that_land_during_the_build(
            self, make_dialog, load_images):
        """Regression: a card's file decode is queued while the card is
        built, and the initial build runs while the group boxes are still
        parentless (`_build_group_cards` builds every box before the swap
        inserts them, yielding the event loop in between). A decode that
        completes inside that window — routinely, once the result set is
        large enough that the build's yields outlast a decode — landed
        before any card of it was shown: `_update_shown_cards_pixmap`
        found no label and only the pixmap cache was set, so the first
        paint showed the upscaled-thumbnail placeholder until the card-size
        slider was moved (its re-resolve hit the cache). The shown cards
        must carry the decoded pixmaps right after the initial build.

        The decode is made synchronous (`_queue_card_decode` runs the task
        inline) so it is guaranteed to land inside the build window. The
        replica mirrors the real method (including its content key, via
        `_card_cache_key`) so it cannot drift from it."""
        def populate(directory):
            # Random pixels: the file decode (a 400x300 downscale of the
            # 1000x750 source) and the placeholder (the 200x150 thumbnail
            # upscaled) are then different pixmaps, so showing the wrong
            # one is detectable.
            base = make_image(directory / 'base.png', size=(1000, 750))
            copy = make_duplicate(base, directory / 'copy.png')
            return base, copy
        model = load_images(populate)
        _wait_for_thumbnails(model)
        get_settings().setValue('duplicate_card_size', 400)
        dialog = make_dialog(model)

        original_queue = dialog._queue_card_decode

        def queue_inline(image, size):
            key = fdd._card_cache_key(image)
            if key in dialog._card_decode_pending:
                return
            dialog._card_decode_pending.add(key)
            task = fdd._CardPixmapTask(key, image.path, size,
                                       dialog._card_decode_generation,
                                       dialog._card_decode_tasks)
            task.finished.connect(dialog._on_card_decode_finished)
            task.run()  # inline: the decode lands inside the build

        dialog._queue_card_decode = queue_inline
        dialog.show()
        _wait_for_scanner(dialog)
        dialog._queue_card_decode = original_queue

        assert len(dialog._group_cards) == 1
        group_cards = dialog._group_cards[0]
        for (_card, member), label in zip(group_cards.cards,
                                          group_cards
                                          .card_thumbnail_labels):
            image = _member_image(member)
            # 400 is above the 200x150 thumbnails' resolution, so every
            # card was decoded from the file (the two copies share the
            # content's one decode): the decoded pixmap is cached and the
            # card shows it, not the placeholder.
            cached = dialog._card_pixmap_cache.get(
                fdd._card_cache_key(image))
            assert cached is not None and cached[0] == 400
            assert not cached[1].isNull()
            # The label carries the decoded pixmap (QPixmap's `==` is an
            # identity comparison and the label holds a copy; `cacheKey`
            # is the content hash — the placeholder's key is different,
            # and a not-yet-generated key would read as 0).
            label_pixmap = label.pixmap()
            assert label_pixmap.cacheKey() != 0
            assert cached[1].cacheKey() != 0
            assert label_pixmap.cacheKey() == cached[1].cacheKey()

    def test_rebuild_after_size_change_uses_the_current_size(self,
                                                              make_dialog,
                                                              load_images):
        # Cards built later (a rescan) pick the size up from the slider at
        # build time, so a change made before a rebuild is not lost.
        model, _base, _copy, _unique = _loaded_model(load_images)
        _wait_for_thumbnails(model)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        # A size within the thumbnail's resolution (the 200x150 decode of
        # the 64x48 sources), so the rebuild stays on the thumbnail path.
        dialog.card_size_slider.setValue(120)
        _wait_for_card_size(dialog, 120)
        # A new scan rebuilds the cards at the current size.
        dialog.start_scan()
        _wait_for_scanner(dialog)
        for group_cards in dialog._group_cards:
            for label in group_cards.card_thumbnail_labels:
                assert label.size() == QSize(120, 120)

    def test_clear_results_drops_card_decodes(self, make_dialog,
                                              load_images):
        def populate(directory):
            base = make_image(directory / 'base.png', size=(1000, 750),
                              random=False)
            copy = make_duplicate(base, directory / 'copy.png')
            return base, copy
        model = load_images(populate)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        dialog.card_size_slider.setValue(300)
        _wait_for_card_size(dialog, 300)  # the apply queued the decode
        group_cards = dialog._group_cards[0]
        member = _member_image(group_cards.cards[0][1])
        _wait_for_card_decode(dialog, member)
        generation = dialog._card_decode_generation
        assert dialog._card_pixmap_cache
        assert dialog._card_pixmap_cache_bytes > 0
        # Clearing the results supersedes the decodes (a newer size) and
        # drops the cached pixmaps.
        dialog._clear_results()
        assert dialog._card_pixmap_cache == {}
        assert dialog._card_pixmap_cache_bytes == 0
        assert dialog._card_decode_pending == set()
        assert dialog._card_decode_generation == generation + 1

    def test_identical_copies_share_one_decode_per_content(
            self, make_dialog, load_images):
        """Byte-identical copies (different paths, the same content)
        share one decode and one cached pixmap: the cache and the
        in-flight set are keyed by the image's content hash, not its
        path — a 100-copy group would otherwise decode the same file
        100 times and cache 100 identical pixmaps."""
        def populate(directory):
            base = make_image(directory / 'base.png', size=(1000, 750))
            copy1 = make_duplicate(base, directory / 'copy1.png')
            copy2 = make_duplicate(base, directory / 'copy2.png')
            return base, copy1, copy2
        model = load_images(populate)
        _wait_for_thumbnails(model)
        get_settings().setValue('duplicate_card_size', 400)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._group_cards) == 1
        group_cards = dialog._group_cards[0]
        assert len(group_cards.cards) == 3
        member = _member_image(group_cards.cards[0][1])
        key = fdd._card_cache_key(member)
        _wait_for_card_decode(dialog, member)
        # One decode, one cache entry: the three copies share the
        # content's hash, not three path keys.
        assert list(dialog._card_pixmap_cache) == [key]
        cached = dialog._card_pixmap_cache[key]
        assert cached[0] == 400
        assert not cached[1].isNull()
        assert (cached[1].width(), cached[1].height()) == (400, 300)
        assert dialog._card_pixmap_cache_bytes == cached[2]
        assert dialog._card_decode_pending == set()
        assert dialog._card_decode_tasks == set()  # the registry drained
        # Every card of the group shows the shared decoded pixmap.
        for (_card, m), label in zip(group_cards.cards,
                                     group_cards.card_thumbnail_labels):
            assert fdd._card_cache_key(_member_image(m)) == key
            label_pixmap = label.pixmap()
            assert label_pixmap.cacheKey() != 0
            assert label_pixmap.cacheKey() == cached[1].cacheKey()

    def test_byte_budget_bounds_the_cache(self, make_dialog, load_images,
                                          monkeypatch):
        """A decode that would overflow the byte budget evicts the
        oldest cached entries until it fits, so the cache's total pixel
        bytes stay within the budget while every landing is still cached
        (the cards show the decoded pixmaps either way — an evicted
        entry's labels keep their copies). The old drop-on-overflow left
        such a landing uncached: one that landed while the group's box
        was still parentless was then lost entirely (the card kept its
        upscaled-thumbnail placeholder). The old count cap, checked at
        queue time, gave no byte bound at all: the cache only grows when
        decodes land, so after a rebuild every card passed the check
        before the first decode landed."""
        # Each 400x300 decode (a 1000x750 source at the 400 card size)
        # is ~480,000 bytes, so at most one of the two distinct contents
        # fits this budget.
        monkeypatch.setattr(fdd, '_CARD_PIXMAP_CACHE_MAX_BYTES', 500_000)

        def populate(directory):
            a = make_image(directory / 'a.png', size=(1000, 750))
            a_copy = make_duplicate(a, directory / 'a_copy.png')
            b = make_image(directory / 'b.png', size=(1000, 750))
            b_copy = make_duplicate(b, directory / 'b_copy.png')
            return a, a_copy, b, b_copy
        model = load_images(populate)
        _wait_for_thumbnails(model)
        get_settings().setValue('duplicate_card_size', 400)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._group_cards) == 2
        # Both groups' contents were decoded from the file (400 is above
        # the 200x150 thumbnails' resolution).
        for group_cards in dialog._group_cards:
            member = _member_image(group_cards.cards[0][1])
            _wait_for_card_decode(dialog, member)
        assert dialog._card_decode_pending == set()
        # Exactly one decode is cached — the later landing evicted the
        # earlier one (the budget fits one of the ~480,000-byte 400x300
        # decodes, not two); the byte counter tracks it.
        assert len(dialog._card_pixmap_cache) == 1
        assert dialog._card_pixmap_cache_bytes == \
            sum(entry[2] for entry in dialog._card_pixmap_cache.values())
        assert dialog._card_pixmap_cache_bytes <= 500_000
        # The evicted content's cards still show the decoded pixmap
        # (their labels hold copies of it).
        for group_cards in dialog._group_cards:
            for (_card, _member), label in zip(
                    group_cards.cards, group_cards.card_thumbnail_labels):
                label_pixmap = label.pixmap()
                assert label_pixmap.cacheKey() != 0

    def test_show_more_groups_caches_decodes_that_land_during_the_build(
            self, make_dialog, load_images, monkeypatch):
        """Regression: "Show next 100 groups" appended groups whose cards
        showed only some of the decoded pixmaps. The appended boxes are
        built parentless before they are inserted (`_add_group_cards`
        builds the batch, then inserts it one box at a time), and a
        decode that lands inside that window finds no shown card — only
        the pixmap cache is set, so the post-insertion re-apply
        (`_reapply_decoded_card_pixmap`) is the only thing that can still
        show it. It reads only the cache: under the old drop-on-overflow
        semantics, once the byte budget was full, every landing that hit
        the parentless window was lost — cached nowhere, applied to no
        label — and the card kept its upscaled-thumbnail placeholder
        until a card-size change. The landing must therefore evict to
        fit, so that the re-apply always finds it.

        The decode is made synchronous (`_queue_card_decode` runs the
        task inline, as in the initial-build regression) so it is
        guaranteed to land inside the parentless window, and the budget
        is shrunk to one decode's bytes so the landing must evict."""
        monkeypatch.setattr(fdd, '_MAX_GROUPS_SHOWN', 1)

        def populate(directory):
            base0 = make_image(directory / 'base0.png', size=(1000, 750))
            copy0 = make_duplicate(base0, directory / 'copy0.png')
            base1 = make_image(directory / 'base1.png', size=(1000, 750))
            copy1 = make_duplicate(base1, directory / 'copy1.png')
            return base0, copy0, base1, copy1
        model = load_images(populate)
        _wait_for_thumbnails(model)
        get_settings().setValue('duplicate_card_size', 400)
        dialog = make_dialog(model)

        original_queue = dialog._queue_card_decode

        def queue_inline(image, size):
            key = fdd._card_cache_key(image)
            if key in dialog._card_decode_pending:
                return
            dialog._card_decode_pending.add(key)
            task = fdd._CardPixmapTask(key, image.path, size,
                                       dialog._card_decode_generation,
                                       dialog._card_decode_tasks)
            task.finished.connect(dialog._on_card_decode_finished)
            task.run()  # inline: the decode lands inside the build

        dialog._queue_card_decode = queue_inline
        dialog.show()
        _wait_for_scanner(dialog)

        # The initial build showed the first group only; its cards carry
        # the decoded pixmaps (the inline landing hit the cache, the
        # re-apply after the swap hit the cache).
        assert len(dialog._group_cards) == 1
        first = _member_image(dialog._group_cards[0].cards[0][1])
        first_key = fdd._card_cache_key(first)
        assert dialog._card_pixmap_cache[first_key][0] == 400
        first_label_key = dialog._group_cards[0] \
            .card_thumbnail_labels[0].pixmap().cacheKey()
        assert first_label_key != 0
        # Shrink the budget to the first decode's own bytes: the next
        # landing must evict it to fit.
        budget = dialog._card_pixmap_cache_bytes
        assert budget > 0
        monkeypatch.setattr(fdd, '_CARD_PIXMAP_CACHE_MAX_BYTES', budget)

        # The inline patch stays on for the append: the appended group's
        # decode must land inside its (parentless) build window.
        dialog.show_more_groups()
        dialog._queue_card_decode = original_queue

        assert len(dialog._group_cards) == 2
        second = _member_image(dialog._group_cards[1].cards[0][1])
        second_key = fdd._card_cache_key(second)
        # The second landing (inside the parentless window) evicted the
        # first to fit: the cache holds the second at the budget's limit.
        assert list(dialog._card_pixmap_cache) == [second_key]
        assert dialog._card_pixmap_cache_bytes <= budget
        # The appended group's cards show the decoded pixmaps — the
        # re-apply found the landing in the cache (under the old code
        # the landing was dropped and these labels would still carry the
        # upscaled-thumbnail placeholder).
        cached = dialog._card_pixmap_cache[second_key][1]
        for (_card, member), label in zip(dialog._group_cards[1].cards,
                                          dialog._group_cards[1]
                                          .card_thumbnail_labels):
            assert fdd._card_cache_key(_member_image(member)) == second_key
            label_pixmap = label.pixmap()
            assert label_pixmap.cacheKey() != 0
            assert label_pixmap.cacheKey() == cached.cacheKey()
        # Evicting the first content did not touch its already-shown
        # cards (their labels hold copies of the decoded pixmaps).
        assert dialog._group_cards[0].card_thumbnail_labels[0] \
            .pixmap().cacheKey() == first_label_key

    def test_landing_evicts_oldest_entries_until_it_fits(self, make_dialog,
                                                          load_images,
                                                          monkeypatch):
        """The byte budget is enforced at the landing by evicting the
        oldest entries (a bounded FIFO window of the most recent
        decodes): the byte total never exceeds the budget, entries are
        evicted in land order, and the byte counter tracks the evictions
        exactly. Hermetic: the landings are synthetic `QImage`s driven
        straight into the slot (no file, no pool)."""
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model)  # never shown: no scan runs

        probe = QImage(40, 30, QImage.Format.Format_RGB32)
        entry_bytes = probe.bytesPerLine() * probe.height()
        assert entry_bytes > 0
        monkeypatch.setattr(fdd, '_CARD_PIXMAP_CACHE_MAX_BYTES',
                            entry_bytes * 2)

        def land(key):
            image = QImage(40, 30, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.white)
            dialog._on_card_decode_finished(
                key, f'{key}.png', dialog._card_decode_generation, 400,
                image)

        land('a')
        assert dialog._card_pixmap_cache_bytes == entry_bytes
        land('b')
        assert dialog._card_pixmap_cache_bytes == entry_bytes * 2
        # The third does not fit: the oldest ('a') is evicted first, so
        # the landing is cached and the total stays at the budget.
        land('c')
        assert list(dialog._card_pixmap_cache) == ['b', 'c']
        assert dialog._card_pixmap_cache_bytes == entry_bytes * 2
        # And again: 'b' goes, 'd' lands.
        land('d')
        assert list(dialog._card_pixmap_cache) == ['c', 'd']
        assert dialog._card_pixmap_cache_bytes == entry_bytes * 2

    def test_stale_landing_keeps_the_replacement_decode_pending(
            self, make_dialog, load_images, monkeypatch):
        """Regression: a superseded decode's landing must not drop the
        pending entry of the replacement decode that the superseding
        size change queued for the same content (the pending set is
        keyed by content only). Dropping it let a same-generation
        rebuild queue a second decode of the content, whose landing
        re-inserted the pixmap and counted its bytes twice. Hermetic:
        the landings are synthetic `QImage`s driven straight into the
        slot (no file, no pool)."""
        model, *_rest = _loaded_model(load_images)
        dialog = make_dialog(model)  # never shown: no scan runs

        probe = QImage(40, 30, QImage.Format.Format_RGB32)
        probe.fill(Qt.GlobalColor.white)
        entry_bytes = probe.bytesPerLine() * probe.height()
        monkeypatch.setattr(fdd, '_CARD_PIXMAP_CACHE_MAX_BYTES',
                            entry_bytes * 10)

        key = 'the-content'
        # A decode of `key` is in flight at the current generation...
        dialog._card_decode_pending.add(key)
        # ...when a size change supersedes it: the generation bumps,
        # the pending set is cleared, and a replacement decode of the
        # same content is queued (the sequence `_apply_card_size`
        # runs).
        stale_generation = dialog._card_decode_generation
        dialog._card_decode_generation += 1
        dialog._card_decode_pending.clear()
        dialog._card_decode_pending.add(key)
        # The superseded decode's landing arrives: its pixels are
        # discarded, but the replacement's pending entry must survive
        # it (a rebuild may now queue nothing, but may not queue a
        # second decode)...
        dialog._on_card_decode_finished(
            key, f'{key}.png', stale_generation, 400, probe)
        assert key in dialog._card_decode_pending
        assert dialog._card_pixmap_cache == {}
        # ...and the replacement's landing is the content's only
        # landing: the bytes are counted exactly once.
        dialog._on_card_decode_finished(
            key, f'{key}.png', dialog._card_decode_generation, 400, probe)
        assert dialog._card_pixmap_cache_bytes == entry_bytes
        assert dialog._card_decode_pending == set()

    def test_at_or_below_the_thumbnail_resolution_nothing_is_decoded(
            self, make_dialog, load_images):
        """A card size at or below the list thumbnail's resolution is a
        smooth downscale of the already-decoded thumbnail: no file decode
        is queued, no `_CardPixmapTask` runs, and none of the decode
        machinery (pending set, task registry, pixmap cache, the landing
        handler) is touched — the card-size feature costs nothing for
        cards the thumbnail can already serve. The 1000x750 sources'
        thumbnails are 200x150, so 150 is the boundary: 150 and below are
        served from the thumbnail, 151 engages the decode path."""
        def populate(directory):
            base = make_image(directory / 'base.png', size=(1000, 750))
            copy = make_duplicate(base, directory / 'copy.png')
            return base, copy
        model = load_images(populate)
        _wait_for_thumbnails(model)
        get_settings().setValue('duplicate_card_size', 150)
        dialog = make_dialog(model)

        queue_calls = []
        land_calls = []
        dialog._queue_card_decode = lambda image, size: queue_calls.append(
            (image, size))
        dialog._on_card_decode_finished = (
            lambda *args: land_calls.append(args))

        dialog.show()
        _wait_for_scanner(dialog)

        # 150 is exactly the thumbnails' minimum edge (200x150): served
        # from the thumbnail — nothing was decoded, nothing landed, and
        # the decode machinery is untouched.
        assert queue_calls == []
        assert land_calls == []
        assert dialog._card_pixmap_cache == {}
        assert dialog._card_decode_pending == set()
        assert dialog._card_decode_tasks == set()
        assert len(dialog._group_cards) == 1
        for label in dialog._group_cards[0].card_thumbnail_labels:
            assert label.size() == QSize(150, 150)
            assert not label.pixmap().isNull()
            assert label.pixmap().width() == 150
            assert 112 <= label.pixmap().height() <= 113  # the 4:3 ratio

        # Just above the boundary, the file decode path engages (the spy
        # records it but queues nothing, so nothing lands).
        dialog.card_size_slider.setValue(151)
        _wait_for_card_size(dialog, 151)
        assert len(queue_calls) >= 1
        assert land_calls == []


class TestDuplicatesAutoScan:
    def test_auto_scan_on_show(self, make_dialog, load_images, tmp_path):
        model, _base, copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)

        assert len(dialog._scanned_groups) == 1
        group = dialog._scanned_groups[0]
        assert {i.path for i in group} == {model.images[0].path,
                                           model.images[1].path}
        # The copy (the newer mtime) sorts first in the member order.
        assert group[0].path == copy.path
        assert dialog._skipped_count == 0
        assert len(dialog._group_cards) == 1
        box = dialog._group_cards[0].box
        assert box.title() == 'Exact duplicates \u2014 2 images'
        assert box.isVisible()
        assert dialog.status_label.text() == \
            'Found 1 duplicate group (2 images) among 3 scanned.'
        assert dialog.scope_count_label.text() == '(3 images)'
        assert dialog.delete_button.isEnabled()
        assert dialog.move_button.isEnabled()
        assert not dialog.tag_button.isEnabled()  # sqlite mode
        assert dialog._reloads == []

    def test_progress_dialog_is_destroyed_after_each_scan(
            self, make_dialog, load_images, tmp_path):
        # Every scan parents a QProgressDialog to the dialog. When it
        # finishes it is hidden AND destroyed, so repeated scans (the
        # dialog encourages them: slider tweaks, "Scan again" after
        # destructive actions) do not accumulate hidden dialogs.
        model, _base, _copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        QApplication.processEvents()
        QCoreApplication.instance().sendPostedEvents(
            None, QEvent.Type.DeferredDelete)
        assert dialog._progress_dialog is None
        assert dialog.findChildren(QProgressDialog) == []

        dialog.start_scan()
        _wait_for_scanner(dialog)
        QApplication.processEvents()
        QCoreApplication.instance().sendPostedEvents(
            None, QEvent.Type.DeferredDelete)
        assert dialog._progress_dialog is None
        assert dialog.findChildren(QProgressDialog) == []

    def test_no_images_status(self, make_dialog, image_list_model):
        dialog = make_dialog(image_list_model)
        assert not dialog._auto_scan_pending  # nothing to scan
        dialog.show()
        QApplication.processEvents()
        assert dialog._scanner is None
        dialog.start_scan()
        assert dialog.status_label.text() == \
            'No images are loaded. Load a directory first.'

    def test_scope_too_small_status(self, make_dialog, load_images,
                                    image_list_model, tmp_path):
        def populate(directory):
            make_image(directory / 'only.png')
        load_images(populate)
        dialog = make_dialog(image_list_model)
        dialog.start_scan()
        assert dialog.status_label.text() == (
            'The scope "All images" contains 1 image. '
            'At least 2 are needed to look for duplicates.')

    def test_mode_combo_disabled_while_scan_runs(self, make_dialog,
                                                 load_images, monkeypatch,
                                                 tmp_path):
        # Regression (m3): the mode combo used to be changeable mid-scan —
        # `_on_mode_changed` early-returns while a scanner runs, so the
        # mode-dependent widgets stayed in the old mode's state and the
        # in-flight scan's results were discarded under the new mode. The
        # combo (with the scan and clear-cache buttons) is disabled for the
        # scan's duration and re-enabled on every scan exit.
        model, _base, _copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)

        # A no-op `run` keeps the scanner in place: the `finished` signal
        # never fires, so the scan "runs" until the test finishes it by
        # hand.
        monkeypatch.setattr(_DuplicateScanTask, 'run', lambda self: None)

        dialog.start_scan()
        assert dialog._scanner is not None
        assert not dialog.mode_combo_box.isEnabled()
        assert not dialog.scan_button.isEnabled()
        assert not dialog.clear_cache_button.isEnabled()
        assert not dialog.clear_data_button.isEnabled()

        # Finish the scan by hand (a canned payload): every control is
        # re-enabled.
        dialog._on_exact_scan_finished([], 0)
        assert dialog._scanner is None
        assert dialog.mode_combo_box.isEnabled()
        assert dialog.scan_button.isEnabled()
        assert dialog.clear_cache_button.isEnabled()
        assert dialog.clear_data_button.isEnabled()


class TestExactScanFailure:
    def test_task_emits_failed_on_unexpected_error(self, monkeypatch):
        # Regression (m4): an unexpected exception inside the exact-scan
        # worker used to leave the `finished` signal unemitted — the
        # dialog's scanner stayed set, the Scan button stayed disabled and
        # the modal dialog was stuck until closed (an uncaught exception
        # in `QRunnable.run` does not abort the process in this PySide6
        # build — it prints and continues). `run` now catches it and
        # emits `failed` instead, the mirror of `_PhashScanTask`.
        registry = set()
        task = _DuplicateScanTask([], 1, registry)
        failed = []
        finished = []
        task.failed.connect(lambda message: failed.append(message))
        task.finished.connect(
            lambda groups, skipped: finished.append((groups, skipped)))

        def _boom():
            raise RuntimeError('boom')
        monkeypatch.setattr(task, '_scan_groups', _boom)

        task.run()  # must not raise

        assert failed == ['boom']
        assert finished == []
        # The task removed itself from the registry (the `finally`).
        assert task not in registry

    def test_scan_failure_unsticks_the_dialog(self, make_dialog,
                                              load_images, monkeypatch):
        model, _base, _copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)

        messages = []

        def _critical(parent, title, message):
            messages.append((title, message))
        monkeypatch.setattr(fdd.QMessageBox, 'critical', _critical)

        # The worker "runs" and fails immediately: the real `run` is
        # replaced by the call it makes after catching the exception, so
        # the real signal wiring (`scanner.failed.connect` in
        # `_start_exact_scan`) is what is under test.
        monkeypatch.setattr(
            _DuplicateScanTask, 'run',
            lambda self: self._emit_failed('boom'))

        dialog.start_scan()
        assert dialog._scanner is not None

        _wait_for_scanner(dialog)
        # The failure path is mode-agnostic: the scanner is released, the
        # scan controls are re-enabled and the error is reported.
        assert dialog._scanner is None
        assert dialog.mode_combo_box.isEnabled()
        assert dialog.scan_button.isEnabled()
        assert dialog.clear_cache_button.isEnabled()
        assert dialog.clear_data_button.isEnabled()
        assert messages == [('Find Duplicates', 'The scan failed: boom')]


class TestDuplicatesRendering:
    @pytest.fixture
    def scanned_dialog(self, make_dialog, load_images, tmp_path):
        """A shown dialog whose auto-scan has finished: one 2-member
        group (base + copy) plus one unique image."""
        model, base, copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        return dialog, model, base, copy

    def test_keep_rule_seeding(self, scanned_dialog):
        dialog, model, base, copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        # The default keep rule (largest resolution) ties here, so the
        # first member in the scan order (the newest mtime: the copy) is
        # the keeper, and exactly one "Keep" radio is checked.
        checked = [(widget, member) for widget, member in
                   group_cards.keep_widgets if widget.isChecked()]
        assert len(checked) == 1
        assert checked[0][1] is not None
        keeper = _member_image(checked[0][1])
        assert keeper.path == copy.path
        assert group_cards.keep_member.path == copy.path
        assert dialog._kept_images == {copy.path}
        # The per-group buttons act on the group's non-kept images.
        assert group_cards.group_delete_button.text() == 'Delete (1)'
        assert group_cards.group_move_button.text() == 'Move (1)'
        assert group_cards.group_delete_button.isEnabled()
        assert group_cards.group_move_button.isEnabled()
        # The "Select all" button is a Near Duplicates mode control.
        assert group_cards.open_button is None

    def test_apply_keep_rule(self, scanned_dialog):
        dialog, _model, base, copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        dialog.keep_rule_combo_box.setCurrentText(KEEP_OLDEST_FILE)
        dialog.apply_keep_rule()
        # The base has the older mtime: it is the keeper now.
        checked = [member for widget, member in group_cards.keep_widgets
                   if widget.isChecked()]
        assert len(checked) == 1
        assert _member_image(checked[0]).path == base.path
        assert dialog._kept_images == {base.path}
        # The rule combo persists its value (a QSettings-backed widget).
        assert get_settings().value('duplicate_keep_rule') == \
            KEEP_OLDEST_FILE

    def test_radio_exclusivity_and_card_click(self, scanned_dialog):
        dialog, _model, base, copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        base_widget = next(widget for widget, member in
                           group_cards.keep_widgets
                           if _member_image(member).path == base.path)
        copy_widget = next(widget for widget, member in
                           group_cards.keep_widgets
                           if _member_image(member).path == copy.path)
        # A click on the base's card (a left press without Shift) checks
        # its exclusive radio and unchecks the copy's.
        base_card = next(card for card, member in group_cards.cards
                         if _member_image(member).path == base.path)
        base_card.clicked.emit(False)
        assert base_widget.isChecked()
        assert not copy_widget.isChecked()
        assert dialog._kept_images == {base.path}

    def test_relation_labels(self, scanned_dialog):
        dialog, _model, base, _copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        labels = {(_member_image(member).path): relation_label
                  for relation_label, _info, member in
                  group_cards.card_labels}
        # The keeper's label is bold; the other reads "Identical file".
        copy_label = labels[dialog._kept_images.pop()]
        other_label = labels[base.path]
        assert copy_label.text() == '<b>Kept</b>'
        assert other_label.text() == 'Identical file'

    def test_card_menu_is_deleted_after_closing(self, scanned_dialog,
                                                monkeypatch):
        # The card menu is parented to the dialog, so without an explicit
        # deleteLater one hidden QMenu would accumulate per right-click.
        # The real `exec()` is modal (it would block the test), so the
        # menu class is replaced with a fake that records the calls —
        # the module's name binding, the pattern `stubbed_dialogs` uses.
        dialog, _model, _base, _copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        member = next(member for _widget, member in
                      group_cards.keep_widgets)

        class FakeMenu:
            constructed = []

            def __init__(self, parent=None):
                self.deleted = False
                self.executed_at = None
                FakeMenu.constructed.append(self)

            def addAction(self, text, slot=None):
                pass

            def exec(self, pos=None):
                self.executed_at = pos

            def deleteLater(self):
                self.deleted = True

        monkeypatch.setattr(fdd, 'QMenu', FakeMenu)
        dialog._show_card_menu(member, group_cards, QPoint(10, 10))

        menu = FakeMenu.constructed[-1]
        assert menu.executed_at == QPoint(10, 10)
        # `exec` returning schedules the deletion (the fix): before it the
        # menu lived until the dialog closed.
        assert menu.deleted

    def test_large_group_more_tile(self, make_dialog, image_list_model,
                                   qtbot, tmp_path):
        def populate(directory):
            base = make_image(directory / 'base.png')
            for index in range(1, 13):  # 13 copies in total
                make_duplicate(base, directory / f'copy{index:02d}.png')
            make_image(directory / 'unique.png')
        _load_directory(image_list_model, populate, qtbot, tmp_path)
        dialog = make_dialog(image_list_model)
        dialog.show()
        _wait_for_scanner(dialog)

        group_cards = dialog._group_cards[0]
        assert len(dialog._scanned_groups[0]) == 13
        # Only the first 12 cards are shown initially.
        assert group_cards.shown_count == 12
        assert len(group_cards.cards) == 12
        assert 'Some groups are large' in dialog.status_label.text()
        # Expanding shows every member.
        group_cards.expand()
        assert group_cards.shown_count == 13
        assert len(group_cards.cards) == 13

    def test_more_tile_click_defers_the_expand(self, make_dialog,
                                               image_list_model, qtbot,
                                               tmp_path):
        # Clicking the "+N more" tile re-populates the card row, and
        # `setWidget` deletes the previously set row — i.e. this very tile,
        # whose click handler is still on the stack — so the expand is
        # deferred to the next event loop pass (a synchronous expand
        # destroys the tile mid-event and segfaults).
        def populate(directory):
            base = make_image(directory / 'base.png')
            for index in range(1, 13):  # 13 copies in total
                make_duplicate(base, directory / f'copy{index:02d}.png')
            make_image(directory / 'unique.png')
        _load_directory(image_list_model, populate, qtbot, tmp_path)
        dialog = make_dialog(image_list_model)
        dialog.show()
        _wait_for_scanner(dialog)

        group_cards = dialog._group_cards[0]
        assert group_cards.shown_count == 12
        row = group_cards.cards_scroll.widget()
        more_tile = next(label for label in
                         row.findChildren(fdd._ClickableLabel)
                         if 'more' in label.text())
        assert more_tile.text().startswith('+1 more')

        # A real left press on the tile: the handler runs and survives.
        QTest.mouseClick(more_tile, Qt.MouseButton.LeftButton)
        # Not yet: the expand is deferred behind this very event.
        assert not group_cards.expanded
        deadline = time.time() + 10
        while not group_cards.expanded and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        assert group_cards.expanded
        assert group_cards.shown_count == 13
        assert len(group_cards.cards) == 13

    def test_preview_expands_the_group(self, make_dialog, image_list_model,
                                       qtbot, tmp_path, monkeypatch):
        # Opening the preview from a collapsed group expands it first: the
        # viewer pages through (and counts) every image of the group, and
        # the card row shows the full set behind the preview. The expand
        # re-populates the row (deleting the clicked card's widget), so it
        # must not run inside the click event — the preview opens from the
        # deferred re-invocation instead.
        def populate(directory):
            base = make_image(directory / 'base.png')
            for index in range(1, 13):  # 13 copies in total
                make_duplicate(base, directory / f'copy{index:02d}.png')
            make_image(directory / 'unique.png')
        _load_directory(image_list_model, populate, qtbot, tmp_path)
        dialog = make_dialog(image_list_model)
        dialog.show()
        _wait_for_scanner(dialog)

        group_cards = dialog._group_cards[0]
        assert group_cards.shown_count == 12
        calls = _fake_preview_dialog(monkeypatch)

        # A real left press on the 5th shown card's thumbnail (the exact
        # path the deferral protects: the press handler is still on the
        # stack when the deferred re-populate deletes the card row).
        card, member = group_cards.cards[4]
        QTest.mouseClick(card._preview_zone, Qt.MouseButton.LeftButton)
        # Not yet: the preview is deferred behind the re-populate.
        assert calls == []
        deadline = time.time() + 10
        while not calls and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        assert len(calls) == 1
        keep_widgets, index = calls[0]
        # The preview sees the whole group (not the first dozen) and
        # starts at the clicked image.
        assert len(keep_widgets) == 13
        assert index == 4
        assert _member_image(keep_widgets[4][1]).path == \
            _member_image(member).path
        # The group's row is expanded behind the preview.
        assert group_cards.expanded
        assert group_cards.shown_count == 13

    def test_preview_small_group_opens_without_deferral(
            self, scanned_dialog, monkeypatch):
        # A group with no hidden members opens the preview synchronously
        # (no deferral pass) and stays collapsed.
        dialog, _model, _base, _copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        calls = _fake_preview_dialog(monkeypatch)

        dialog._show_preview(group_cards, group_cards.cards[0][1])

        assert len(calls) == 1  # before any event loop pass
        keep_widgets, index = calls[0]
        assert len(keep_widgets) == 2
        assert index == 0
        assert not group_cards.expanded

    def test_ignore_persists_exact_key(self, scanned_dialog):
        dialog, _model, _base, copy = scanned_dialog
        group_cards = dialog._group_cards[0]
        key = f'exact:{copy.content_hash}'
        assert load_ignored_groups(dialog.db_path) == []

        group_cards.ignore_check_box.setChecked(True)
        # The dismissal is persisted (the seed is the group's content
        # hash, the Duplicates mode carries an empty threshold key).
        assert load_ignored_groups(dialog.db_path) == [
            (key, copy.content_hash, MODE_DUPLICATES, '')]
        assert dialog._ignored_groups == {key}
        assert group_cards.ignored
        # In place: the card area is disabled (black and white), the
        # action buttons never act on the group.
        assert not group_cards.cards_scroll.isEnabled()
        assert not group_cards.group_delete_button.isEnabled()
        assert not group_cards.group_move_button.isEnabled()
        # The box stays shown ("Show ignored" is on by default).
        assert group_cards.box.isVisible()

        group_cards.ignore_check_box.setChecked(False)
        assert load_ignored_groups(dialog.db_path) == []
        assert dialog._ignored_groups == set()
        assert not group_cards.ignored
        assert group_cards.cards_scroll.isEnabled()
        assert group_cards.group_delete_button.isEnabled()

    def test_ignore_hides_with_show_ignored_off(self, scanned_dialog):
        dialog, _model, _base, copy = scanned_dialog
        key = f'exact:{copy.content_hash}'
        dialog.show_ignored_check_box.setChecked(False)
        # The "Show ignored" toggle rebuilds the boxes: re-fetch the
        # group's cards.
        group_cards = dialog._group_cards[0]

        # Ignoring now hides the group in place right away.
        group_cards.ignore_check_box.setChecked(True)
        assert not group_cards.box.isVisible()
        assert len(dialog._group_cards) == 0
        assert dialog._groups == []
        assert dialog.status_label.text() == \
            'No duplicate files found among 3 images.'
        assert not dialog.delete_button.isEnabled()
        assert not dialog.move_button.isEnabled()

        # Toggling "Show ignored" back on rebuilds the results: the
        # ignored group is back, still ignored (its checkbox checked, its
        # cards disabled).
        dialog.show_ignored_check_box.setChecked(True)
        group_cards = dialog._group_cards[0]
        assert group_cards.box.isVisible()
        assert group_cards.ignored
        assert group_cards.ignore_check_box.isChecked()
        assert not group_cards.cards_scroll.isEnabled()
        assert load_ignored_groups(dialog.db_path) == [
            (key, copy.content_hash, MODE_DUPLICATES, '')]

    def test_mode_switch_clears_results_and_rescans(self, scanned_dialog):
        dialog, _model, _base, _copy = scanned_dialog
        assert len(dialog._group_cards) == 1

        dialog.mode_combo_box.setCurrentText(MODE_NEAR_DUPPLICATES)
        QApplication.processEvents()
        # The Duplicates results are gone; the near mode waits for a
        # "Scan" press.
        assert dialog._scanned_groups == []
        assert dialog._group_cards == []
        assert dialog.status_label.text() == \
            'Click "Scan" to look for similar images.'
        assert not dialog.delete_button.isEnabled()

        # Switching back to Duplicates re-runs the instant exact scan
        # without a "Scan" press.
        dialog.mode_combo_box.setCurrentText(MODE_DUPLICATES)
        _wait_for_scanner(dialog)
        assert len(dialog._group_cards) == 1
        assert dialog._group_cards[0].box.title() == \
            'Exact duplicates \u2014 2 images'


# --- Near Duplicates mode: the synthesized scan state -------------------------
#
# These tests group a *synthesized* scan result (the in-memory state
# `_on_near_scan_finished` records) instead of running the real scan: no
# image is decoded, `imagehash`/`scipy` are never imported, and the
# neighbor lists are exactly the ones being grouped. The real scan is
# covered by the `slow` end-to-end test at the bottom of this file.


def _populate_distinct(directory, specs):
    """`specs`: (file name, (width, height)) pairs — random images, so
    every file has its own content hash (and, in the real scan, its own
    pHash)."""
    images = []
    for name, size in specs:
        images.append(make_image(directory / name, size=size))
    return images


def _synth_near_scan(dialog, threshold, links=None, mirrored=False,
                     neighbors=None, hashes=None, phashes=None,
                     mirror_phashes=None):
    """Record a completed Near Duplicates scan in the dialog's in-memory
    state (the `_on_near_scan_finished` bookkeeping, synthesized).

    `hashes` are the distinct content hashes the scan produced (one
    `_hashes_keys` entry each; by default one per model image, which must
    all be distinct), and the neighbor lists are the pair links of `links`
    at or below `threshold` — or `neighbors` given explicitly, for the
    one-way links the mirror option produces (the pair distance is not
    symmetric then). `phashes` are the 256-bit pHash values the scan
    cached per distinct content (aligned with `hashes`; the real scan
    always sets them — the default all-zeros keeps the length invariant
    only, pass real values when a test asserts on distances re-measured
    from them, e.g. after the representative's content was deleted), and
    `mirror_phashes` the mirrored pHash values (the mirror option). The
    seed meta (one (area, size, path) per hash, from the content's first
    in-scope copy) is derived from the model, the way the real scan
    captures it from its own list copy."""
    model = dialog.image_list_model
    if hashes is None:
        hashes = [image.content_hash for image in model.images]
        assert len(set(hashes)) == len(hashes), 'needs distinct contents'
    if phashes is None:
        phashes = [0] * len(hashes)
    assert len(phashes) == len(hashes)
    if mirror_phashes is not None:
        assert len(mirror_phashes) == len(hashes)
    if neighbors is None:
        neighbors = [[] for _ in hashes]
        for (i, j), distance in dict(links or {}).items():
            if distance <= threshold:
                neighbors[i].append((j, distance, False))
                neighbors[j].append((i, distance, False))
    stats = {}
    seed_meta = []
    for content_hash in hashes:
        first = next(image for image in model.images
                     if image.content_hash == content_hash)
        width, height = (first.dimensions or (0, 0))
        stat = first.path.stat()
        seed_meta.append(((width or 0) * (height or 0), stat.st_size,
                          str(first.path)))
    for image in model.images:
        stat = image.path.stat()
        stats[image.path] = (stat.st_size, stat.st_mtime_ns)
    dialog._neighbors = neighbors
    dialog._hashes = list(phashes)
    dialog._mirrors = (list(mirror_phashes)
                       if mirror_phashes is not None else None)
    dialog._hashes_keys = hashes
    dialog._seed_meta = seed_meta
    dialog._stats = stats
    dialog._skipped_count = 0
    dialog._scanned_count = len(model.images)
    dialog._scan_generation = 1
    dialog._scanned_threshold = threshold
    dialog._applied_threshold = threshold
    dialog._scanned_mirrored = mirrored
    dialog._scanned_paths = frozenset(image.path for image in model.images)


class TestNearGrouping:
    """`_apply_grouping` over the synthesized scan state: seed ordering,
    threshold filtering, the 1-image-group drop, one-way mirror links,
    the extra copies of the representative, and the fast in-memory
    regroup on a "Scan" press."""

    def test_seed_grouping_drops_single_image_groups(self, make_dialog,
                                                     load_images):
        # I2 (c.png, the largest) has two links, as does I1, so the seed
        # tie falls to the area: I2 seeds first and takes I1 and I3. I0
        # links only to the already-grouped I1 — not to the
        # representative I2 — so the non-transitive grouping leaves it in
        # a 1-image group, which the dialog drops.
        specs = [('a.png', (64, 48)), ('b.png', (64, 48)),
                 ('c.png', (200, 100)), ('d.png', (64, 48))]
        model = load_images(lambda directory: _populate_distinct(
            directory, specs))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2, (1, 2): 3,
                                            (2, 3): 5})
        dialog._apply_grouping()

        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        members = _group_members(group)
        assert len(members) == 3
        assert {member['hash'] for member in members} == {
            model.images[1].content_hash, model.images[2].content_hash,
            model.images[3].content_hash}
        # The representative (the seed) is the first member with no
        # distance; the others carry the seed's link distances.
        by_hash = {member['hash']: member for member in members}
        seed = model.images[2].content_hash
        assert members[0]['hash'] == seed
        assert members[0]['distance'] is None
        assert by_hash[model.images[1].content_hash]['distance'] == 3
        assert by_hash[model.images[3].content_hash]['distance'] == 5
        assert group.group_key == f'phash:10:{seed}'
        # The dropped image is not skipped (its content was fine).
        assert dialog._skipped_count == 0
        assert len(dialog._group_cards) == 1
        assert dialog.status_label.text() == \
            'Found 1 similar group (3 images) among 4 scanned.'

    def test_applied_threshold_filters_neighbors(self, make_dialog,
                                                 load_images):
        # The neighbor lists were computed at the scanned threshold (10);
        # the grouping runs at the *applied* threshold, which filters the
        # cached links — the one at 5 drops out of the grouping.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48)), ('d.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2, (1, 2): 3,
                                            (2, 3): 5})
        dialog._applied_threshold = 3
        dialog._apply_grouping()

        # At 3, I3 has no link at all and is in no group; the group is
        # the I0~I1~I2 chain (I1 seeds: two links).
        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        members = _group_members(group)
        assert {member['hash'] for member in members} == {
            model.images[0].content_hash, model.images[1].content_hash,
            model.images[2].content_hash}
        # The group key embeds the applied threshold, not the scanned one.
        assert group.group_key == \
            f'phash:3:{model.images[1].content_hash}'

    def test_start_scan_fast_regroups_in_memory(self, make_dialog,
                                                load_images):
        # A "Scan" press at or below the scanned threshold, with the image
        # set and the mirror option unchanged, re-groups in memory: no
        # scanner task and no progress dialog, and the applied threshold
        # becomes the slider's value.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48)), ('d.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2, (1, 2): 3,
                                            (2, 3): 5})
        dialog.threshold_slider.setValue(3)
        dialog.start_scan()

        assert dialog._scanner is None
        assert dialog._progress_dialog is None
        assert dialog._applied_threshold == 3
        assert dialog._scanned_threshold == 10  # unchanged: no rescan
        assert len(dialog._groups) == 1
        assert dialog._groups[0].group_key == \
            f'phash:3:{model.images[1].content_hash}'

    def test_fast_regroup_conditions(self, make_dialog, load_images):
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        images = model.images
        # Nothing scanned yet.
        assert not dialog._fast_regroup_available(images)

        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        assert dialog._fast_regroup_available(images)

        # Above the scanned threshold: the distance pass must re-run.
        dialog.threshold_slider.setValue(11)
        assert not dialog._fast_regroup_available(images)
        dialog.threshold_slider.setValue(6)

        # A changed mirror option changes the pair distances.
        dialog.match_mirrored_check_box.setChecked(True)
        assert not dialog._fast_regroup_available(images)
        dialog.match_mirrored_check_box.setChecked(False)

        # A changed image set.
        extra = Image(path=Path('/nonexistent/other.png'), dimensions=(0, 0))
        assert not dialog._fast_regroup_available(images + [extra])
        assert dialog._fast_regroup_available(images)

    def test_start_scan_rescans_above_scanned_threshold(self, make_dialog,
                                                        load_images):
        # Raising the slider above the scanned threshold cannot be served
        # from the cached neighbor lists: a real scan runs (it decodes the
        # images and re-computes the distances at the new threshold).
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48)), ('d.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        dialog.threshold_slider.setValue(12)
        dialog.start_scan()

        assert dialog._scanner is not None
        assert dialog._scanned_threshold == 12
        _wait_for_scanner(dialog)
        # The random images are far apart in pHash space: at 12 no pairs
        # link, so the rescan finds nothing.
        assert dialog._groups == []
        assert dialog._group_cards == []
        assert dialog.status_label.text() == \
            'No similar images found among 4 images.'
        # The rescan rebuilt the fast-regroup state at the new threshold.
        assert dialog._fast_regroup_available(model.images)

    def test_one_way_mirror_link(self, make_dialog, load_images):
        # With "Match mirrored versions" the pair distance is not
        # symmetric: this link exists only in I0's list (its mirrored
        # version matches the representative better than its direct image
        # does). The link still counts in either direction for the
        # grouping, and the member's distance and mirrored flag come from
        # its own list.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, mirrored=True,
                         neighbors=[[(1, 2, True)], []])
        dialog._apply_grouping()

        # I1 (the larger) seeds; I0 links to it (in one direction), so it
        # joins instead of being stranded.
        assert len(dialog._groups) == 1
        members = _group_members(dialog._groups[0])
        assert len(members) == 2
        assert members[0]['hash'] == model.images[1].content_hash
        assert members[0]['distance'] is None
        assert members[1]['hash'] == model.images[0].content_hash
        assert members[1]['distance'] == 2
        assert members[1]['mirrored'] is True
        # The card's relation line carries the mirror metric.
        labels = {_member_image(member).path: relation.text()
                  for relation, _info, member in
                  dialog._group_cards[0].card_labels}
        assert labels[model.images[0].path] == 'mirrored: 2 / 256'
        assert labels[model.images[1].path] == '<b>Representative</b>'
        # The representative's tooltip is the normal one (its content is
        # still the seed's — the degenerate wording appears only in a
        # regroup after the seed's content is gone).
        rep_label = next(relation for relation, _info, member in
                         dialog._group_cards[0].card_labels
                         if _member_image(member).path
                         == model.images[1].path)
        assert rep_label.toolTip() == (
            'This image is the group\'s representative: every other '
            'member of the group is within the threshold of its pHash.')

    def test_extra_copies_of_the_representative(self, make_dialog,
                                                load_images):
        # The model can hold several byte-identical copies of the
        # representative's content: the scan keeps one neighbor entry per
        # distinct content (the copies share it), but the group gets a
        # card per copy — the first is the representative, the rest have a
        # pHash difference of 0 (they are byte-identical to it).
        def populate(directory):
            first = make_image(directory / 'a.png', size=(200, 100))
            make_duplicate(first, directory / 'b.png')
            make_image(directory / 'c.png', size=(64, 48))

        model = load_images(populate)
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        assert model.images[0].content_hash == model.images[1].content_hash
        content = [model.images[0].content_hash,
                   model.images[2].content_hash]
        _synth_near_scan(
            dialog, 10,
            hashes=content,
            neighbors=[[(1, 2, False)], [(0, 2, False)]])
        dialog._apply_grouping()

        assert len(dialog._groups) == 1
        members = _group_members(dialog._groups[0])
        assert len(members) == 3
        assert members[0]['hash'] == content[0]
        assert members[0]['distance'] is None
        assert members[1]['hash'] == content[0]
        assert members[1]['distance'] == 0
        assert members[1]['mirrored'] is False
        assert members[2]['hash'] == content[1]
        assert members[2]['distance'] == 2
        # One card per copy (3 cards, not 2).
        assert len(dialog._group_cards[0].cards) == 3
        labels = {_member_image(member).path: relation.text()
                  for relation, _info, member in
                  dialog._group_cards[0].card_labels}
        assert labels[model.images[0].path] == '<b>Representative</b>'
        assert labels[model.images[1].path] == 'pHash difference: 0 / 256'
        assert labels[model.images[2].path] == 'pHash difference: 2 / 256'

    def test_ignored_near_group_key_and_filter(self, make_dialog,
                                               load_images):
        # Two disjoint pairs: ignoring one persists the threshold- and
        # seed-specific key, "Show ignored" off drops it from the shown
        # list (the rebuild keeps the other group's key stable), and
        # "on" brings it back in black and white.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48)), ('d.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2, (2, 3): 2})
        dialog._apply_grouping()
        assert len(dialog._groups) == 2

        group_cards = dialog._group_cards[0]
        group = group_cards.group
        key = f'phash:10:{group.seed_hash}'
        assert group.group_key == key
        assert load_ignored_groups(dialog.db_path) == []

        group_cards.ignore_check_box.setChecked(True)
        assert load_ignored_groups(dialog.db_path) == [
            (key, group.seed_hash, MODE_NEAR_DUPPLICATES, '10')]
        assert dialog._ignored_groups == {key}
        assert group_cards.ignored
        assert group_cards.ignore_check_box.isChecked()
        assert not group_cards.cards_scroll.isEnabled()
        assert not group_cards.group_delete_button.isEnabled()

        # "Show ignored" off: the group disappears from the shown list,
        # the other group is untouched.
        dialog.show_ignored_check_box.setChecked(False)
        assert len(dialog._group_cards) == 1
        remaining = dialog._group_cards[0].group
        assert remaining.group_key != key
        assert not remaining.ignored
        assert load_ignored_groups(dialog.db_path) == [
            (key, group.seed_hash, MODE_NEAR_DUPPLICATES, '10')]

        # "on" again: both are shown, the ignored one in black and white.
        dialog.show_ignored_check_box.setChecked(True)
        assert len(dialog._group_cards) == 2
        cards_by_key = {c.group.group_key: c for c in dialog._group_cards}
        assert cards_by_key[key].ignored
        assert not cards_by_key[key].cards_scroll.isEnabled()
        assert cards_by_key[key].ignore_check_box.isChecked()

        # Un-ignoring restores the normal state and removes the row.
        cards_by_key[key].ignore_check_box.setChecked(False)
        assert load_ignored_groups(dialog.db_path) == []
        assert not cards_by_key[key].ignored
        assert cards_by_key[key].cards_scroll.isEnabled()


# --- Near Duplicates mode: the remembered keep picks --------------------------
#
# The user's per-image keep decisions persist in `similarity_kept_images`
# (keyed by content hash) only in Near Duplicates mode: they survive a
# close/reopen, a mode switch and a rescan. Only deviations from the
# default (the representative kept) are stored; a content back in its
# default state has its row removed.


def _near_pair_dialog(make_dialog, load_images):
    """A shown near-mode dialog whose (synthesized) scan grouped two
    distinct linked images: the larger (b.png) is the representative, the
    default kept image. Returns (dialog, model, group, group_cards)."""
    model = load_images(lambda directory: _populate_distinct(
        directory, [('a.png', (64, 48)), ('b.png', (200, 100))]))
    dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
    dialog.show()
    _synth_near_scan(dialog, 10, links={(0, 1): 2})
    dialog._apply_grouping()
    assert len(dialog._groups) == 1
    group = dialog._groups[0]
    assert group.seed_hash == model.images[1].content_hash
    return dialog, model, group, dialog._group_cards[0]


def _keep_widget(group_cards, path):
    return next(widget for widget, member in group_cards.keep_widgets
                if _member_image(member).path == path)


class TestNearKeptPicks:
    def test_representative_kept_by_default(self, make_dialog, load_images):
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        # The representative is kept, the other is not; nothing is stored
        # (that is the default state, and only deviations are persisted).
        assert dialog._kept_images == {model.images[1].path}
        assert _keep_widget(group_cards, model.images[1].path).isChecked()
        assert not _keep_widget(group_cards, model.images[0].path).isChecked()
        assert load_similarity_kept(dialog.db_path) == {}

    def test_explicit_keep_persists_one(self, make_dialog, load_images):
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        _keep_widget(group_cards, model.images[0].path).setChecked(True)

        assert dialog._kept_images == {model.images[0].path,
                                       model.images[1].path}
        assert load_similarity_kept(dialog.db_path) == {
            model.images[0].content_hash: 1}

    def test_unkeeping_the_representative_persists_zero(self,
                                                        make_dialog,
                                                        load_images):
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        # Unchecking the default keeper is a stored "no" (it wins over the
        # representative default on the next seed).
        _keep_widget(group_cards, model.images[1].path).setChecked(False)

        assert dialog._kept_images == set()
        assert load_similarity_kept(dialog.db_path) == {
            model.images[1].content_hash: 0}

    def test_returning_to_the_default_removes_the_row(self, make_dialog,
                                                      load_images):
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        rep = _keep_widget(group_cards, model.images[1].path)
        rep.setChecked(False)
        assert load_similarity_kept(dialog.db_path) == {
            model.images[1].content_hash: 0}
        # Back to the default state: the stored decision is forgotten.
        rep.setChecked(True)
        assert load_similarity_kept(dialog.db_path) == {}
        assert dialog._kept_picks == {}

    def test_explicit_zero_wins_over_the_representative(self, make_dialog,
                                                        load_images):
        # A stored "no" for the representative's content is read when the
        # dialog opens (in `__init__`) and beats the representative
        # default when the group's cards are seeded.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100))]))
        rep_hash = model.images[1].content_hash
        update_similarity_kept(model.storage.db_path,
                               {rep_hash: 0}, [])
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        assert dialog._kept_picks == {rep_hash: 0}
        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        dialog._apply_grouping()

        assert dialog._kept_images == set()
        group_cards = dialog._group_cards[0]
        assert not _keep_widget(group_cards, model.images[1].path).isChecked()
        assert not _keep_widget(group_cards, model.images[0].path).isChecked()

    def test_picks_survive_reopen(self, make_dialog, load_images):
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        # Keep the non-representative and un-keep the representative:
        # both are deviations from the default, so both are stored.
        _keep_widget(group_cards, model.images[0].path).setChecked(True)
        _keep_widget(group_cards, model.images[1].path).setChecked(False)
        assert load_similarity_kept(dialog.db_path) == {
            model.images[0].content_hash: 1,
            model.images[1].content_hash: 0}

        # A fresh dialog over the same model re-seeds from the stored
        # picks: the explicit "yes" is kept, the explicit "no" beats the
        # representative default.
        dialog2 = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog2.show()
        _synth_near_scan(dialog2, 10, links={(0, 1): 2})
        dialog2._apply_grouping()
        assert dialog2._kept_images == {model.images[0].path}
        group_cards2 = dialog2._group_cards[0]
        assert _keep_widget(group_cards2, model.images[0].path).isChecked()
        assert not _keep_widget(group_cards2, model.images[1].path).isChecked()

    def test_picks_survive_a_rebuild(self, make_dialog, load_images):
        # The "Show ignored" toggle rebuilds every box; the user's picks
        # must come back with them (the cards are re-seeded from the
        # recorded state, not the default).
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        _keep_widget(group_cards, model.images[0].path).setChecked(True)
        # The representative stays kept (its default), so both are in the
        # kept set; only the deviation (the non-representative) is stored.
        assert dialog._kept_images == {model.images[0].path,
                                       model.images[1].path}

        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)
        group_cards = dialog._group_cards[0]
        assert dialog._kept_images == {model.images[0].path,
                                       model.images[1].path}
        assert _keep_widget(group_cards, model.images[0].path).isChecked()
        assert _keep_widget(group_cards, model.images[1].path).isChecked()
        # The rebuild re-applied the state the user set: no new row.
        assert load_similarity_kept(dialog.db_path) == {
            model.images[0].content_hash: 1}

    def test_forget_kept_picks_removes_the_rows(self, make_dialog,
                                                load_images):
        dialog, model, _group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        _keep_widget(group_cards, model.images[0].path).setChecked(True)
        assert load_similarity_kept(dialog.db_path) != {}

        dialog._forget_kept_picks([model.images[0].content_hash])
        assert load_similarity_kept(dialog.db_path) == {}
        assert dialog._kept_picks == {}


# --- Regrouping over a model that changed behind the dialog -------------------
#
# A per-group destructive action removes the acted-on group's box in place
# and starts the directory reload (the fast-diff path) — which lands in
# the model asynchronously, possibly after the user has already regrouped
# (the "Show ignored" toggle, a "Scan" press). The regroup is a
# pure re-derivation: the grouping runs on the scan's own neighbor lists
# and seed ordering (captured at scan time), and every group's members are
# re-materialized against the CURRENT in-scope images, excluding the
# images the action removed until the reload has dropped them (the
# `_pending_removed_paths` set, healed against the model on every
# regroup). The groups' persisted keys (the seed's content hash and the
# applied threshold) are identical to the original scan's, so the
# persisted ignore dismissals and kept picks stay attached.


def _simulate_reload(model, directory, added=(), removed=()):
    """Apply a fast-diff refresh the way the asynchronous reload would:
    drop `removed` from the model and append `added` (fresh `Image`
    objects for the files now on disk)."""
    model.apply_refresh_result(RefreshResult(
        directory,
        [Image(path=image.path, dimensions=image.dimensions,
               content_hash=image.content_hash) for image in added],
        set(removed), {}))


class TestRegroupAfterPerGroupAction:
    @staticmethod
    def _two_group_dialog(make_dialog, load_images):
        """A shown near-mode dialog whose synthesized scan grouped four
        distinct images into two linked pairs (two groups)."""
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100)),
                        ('c.png', (64, 48)), ('d.png', (300, 100))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 3, (2, 3): 3})
        dialog._apply_grouping()
        assert len(dialog._groups) == 2
        return dialog, model

    def test_per_group_delete_keeps_the_scan_state(self, make_dialog,
                                                   load_images, trash_stub,
                                                   stubbed_dialogs):
        dialog, model = self._two_group_dialog(make_dialog, load_images)
        group_cards = dialog._group_cards[0]
        _kept, others = dialog._keeper_pair(group_cards)
        deleted_paths = {image.path for image in others}

        group_cards._on_group_delete()

        # The acted-on group is removed in place (the other one is still
        # shown) and the reload ran — but the cached pHash state (the
        # neighbor lists, hashes and seed meta) is kept: a regroup over
        # it is a live re-derivation (see the next test), not a refusal.
        assert len(dialog._group_cards) == 1
        assert dialog._reloads == [1]
        assert len(dialog._neighbors) == len(model.images)
        assert dialog._hashes_keys == [image.content_hash
                                       for image in model.images]
        assert len(dialog._seed_meta) == len(model.images)
        # The deleted image's path is pending removal until the reload
        # drops it from the model.
        assert dialog._pending_removed_paths == deleted_paths

    def test_regroup_after_per_group_delete_before_the_reload(self,
                                                              make_dialog,
                                                              load_images,
                                                              trash_stub,
                                                              stubbed_dialogs):
        # The original repro: a per-group delete leaves the reload
        # unlanded (the model still lists the deleted file), and the
        # "Show ignored" toggle regroups — the deleted image must not
        # reappear, and the other group must be untouched.
        dialog, model = self._two_group_dialog(make_dialog, load_images)
        group_cards = dialog._group_cards[0]
        _kept, others = dialog._keeper_pair(group_cards)
        deleted_paths = {image.path for image in others}
        other_key = next(group.group_key for group in dialog._groups
                         if group is not group_cards.group)

        group_cards._on_group_delete()
        assert len(dialog._group_cards) == 1

        # The reload has not landed: the model still lists the deleted
        # file, but the regroup excludes it. Toggling "Show ignored"
        # off/on re-groups from the cached state.
        assert any(image.path in deleted_paths
                   for image in model.images)
        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        assert len(dialog._groups) == 1
        remaining = dialog._groups[0]
        assert remaining.group_key == other_key
        paths = {_member_image(member).path
                 for member in _group_members(remaining)}
        assert deleted_paths.isdisjoint(paths)
        assert len(paths) == 2
        # The remaining group's box is the one that was already shown.
        assert dialog._group_cards[0].group.group_key == other_key

    def test_regroup_self_heals_after_the_reload_lands(self, make_dialog,
                                                       load_images,
                                                       trash_stub,
                                                       stubbed_dialogs):
        # Once the reload has dropped the deleted file, the pending
        # entry is stale (a byte-identical file loaded later is a fresh
        # image) and heals away: the regroup no longer needs it, and the
        # set is empty again.
        dialog, model = self._two_group_dialog(make_dialog, load_images)
        group_cards = dialog._group_cards[0]
        _kept, others = dialog._keeper_pair(group_cards)
        (pending,) = {image.path for image in others}

        # Delete the first group's non-kept member (the representative
        # of the pair is kept, so exactly one path is removed).
        group_cards._on_group_delete()
        assert dialog._pending_removed_paths == {pending}

        # The reload lands: the deleted file leaves the model.
        _simulate_reload(model, pending.parent, removed=[pending])
        assert pending not in {image.path for image in model.images}

        # The next regroup heals the stale entry.
        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)
        assert dialog._pending_removed_paths == set()
        # The deleted group is left with its keeper alone and is
        # dropped; the other group is untouched.
        assert len(dialog._groups) == 1
        paths = {_member_image(member).path
                 for member in _group_members(dialog._groups[0])}
        assert pending not in paths

    def test_regroup_after_the_reload_moved_a_copy_into_the_directory(
            self, make_dialog, load_images, monkeypatch, stubbed_dialogs):
        # A move into a subfolder of the loaded directory: after the
        # reload, the moved file is back in scope under its new path, and
        # the regroup re-materializes the group with it (the group key is
        # unchanged — it names the seed's content, not any path).
        directory_holder = {}

        def populate(directory):
            directory_holder['path'] = directory
            _populate_distinct(
                directory, [('a.png', (64, 48)), ('b.png', (200, 100))])

        model = load_images(populate)
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        group_key = dialog._groups[0].group_key
        a, b = model.images[0], model.images[1]
        assert b.path.name == 'b.png'  # the larger one: the representative

        # Move a.png (the non-kept one) into a subfolder of the loaded
        # directory.
        destination = directory_holder['path'] / 'moved'
        destination.mkdir()

        class _FakeFileDialog:
            @staticmethod
            def getExistingDirectory(parent, title, directory):
                return str(destination)

        monkeypatch.setattr(fdd, 'QFileDialog', _FakeFileDialog)
        dialog._group_cards[0]._on_group_move()

        assert not a.path.exists()
        new_path = destination / a.path.name
        assert new_path.exists()
        assert b.path.exists()  # the kept one is untouched
        assert dialog._pending_removed_paths == {a.path}

        # The reload lands: the old path is gone, the new one is back.
        new_image = Image(path=new_path, dimensions=a.dimensions,
                          content_hash=a.content_hash)
        _simulate_reload(model, directory_holder['path'],
                         added=[new_image], removed=[a.path])
        assert a.path not in {image.path for image in model.images}
        assert new_path in {image.path for image in model.images}

        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        assert group.group_key == group_key
        paths = {_member_image(member).path
                 for member in _group_members(group)}
        assert paths == {b.path, new_path}

    def test_regroup_resurrects_a_group_with_its_picks(self, make_dialog,
                                                       load_images,
                                                       trash_stub,
                                                       stubbed_dialogs):
        # A group that keeps two of its three images: after the per-group
        # delete of the third, the "Show ignored" toggle re-forms the
        # group (same key) and re-seeds its kept state from the
        # remembered picks.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        a, b, c = model.images
        # I0 (a.png) links to both of the others, so it seeds and is the
        # representative. Keep b.png and c.png (un-keeping the
        # representative), so a.png is the only non-kept image.
        _synth_near_scan(dialog, 10, links={(0, 1): 2, (0, 2): 3})
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        group_key = dialog._groups[0].group_key
        dialog._group_cards[0].set_kept({b.path, c.path})
        assert load_similarity_kept(dialog.db_path) == {
            b.content_hash: 1, c.content_hash: 1,
            a.content_hash: 0}

        dialog._group_cards[0]._on_group_delete()
        assert dialog._group_cards == []
        assert not a.path.exists()
        # The deleted image's pick is forgotten; the kept ones' picks
        # survive.
        assert load_similarity_kept(dialog.db_path) == {
            b.content_hash: 1, c.content_hash: 1}

        # The toggle regroups (the reload has not landed yet: the model
        # still lists a.png, but it is excluded).
        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        assert group.group_key == group_key
        paths = {_member_image(member).path
                 for member in _group_members(group)}
        assert paths == {b.path, c.path}
        # The picks are re-seeded from the remembered ones.
        assert dialog._kept_images == {b.path, c.path}
        group_cards = dialog._group_cards[0]
        assert _keep_widget(group_cards, b.path).isChecked()
        assert _keep_widget(group_cards, c.path).isChecked()

    def test_group_key_is_stable_across_the_action_and_regroup(
            self, make_dialog, load_images, trash_stub, stubbed_dialogs):
        dialog, model = self._two_group_dialog(make_dialog, load_images)
        group_cards = dialog._group_cards[0]
        deleted_key = group_cards.group.group_key
        other_key = next(group.group_key for group in dialog._groups
                         if group is not group_cards.group)

        group_cards._on_group_delete()
        _simulate_reload(model, model.images[0].path.parent,
                         removed=list(dialog._pending_removed_paths))

        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        # The surviving group re-formed under the exact key its (possibly
        # persisted) dismissal and kept picks are keyed by — not a
        # re-derived key of any other shape.
        assert [group.group_key for group in dialog._groups] == [other_key]
        assert deleted_key != other_key

    def test_regroup_in_exact_mode_after_per_group_delete(
            self, make_dialog, load_images, trash_stub, stubbed_dialogs):
        # Duplicates mode has the same twin: the "Show ignored" toggle
        # after a per-group delete must not resurrect the deleted group
        # with its stale members (the model still lists the deleted file
        # until the reload lands).
        model = load_images(_populate_two_pairs)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._groups) == 2
        first = dialog._group_cards[0]
        first_key = dialog._group_key_of(first.group)

        first._on_group_delete()
        assert len(dialog._group_cards) == 1
        # The model still lists the deleted file (the reload is
        # asynchronous).
        assert dialog._pending_removed_paths

        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        # The deleted group is left with 1 member (its keeper) and is
        # dropped; the other group is untouched.
        assert len(dialog._groups) == 1
        assert dialog._group_key_of(dialog._groups[0]) != first_key
        for member in _group_members(dialog._groups[0]):
            assert _member_image(member).path.exists()

    def test_clear_group_data_after_per_group_delete(self, make_dialog,
                                                     load_images, trash_stub,
                                                     stubbed_dialogs):
        # "Clear group data" clears the results too (a blank slate —
        # unlike the old "Clear group ignores", which regrouped in place):
        # once the directory reload has landed and a rescan has run, the
        # dismissed group is back, un-ignored, and the group a per-group
        # delete removed stays gone.
        dialog, model = self._two_group_dialog(make_dialog, load_images)
        first_key = dialog._groups[0].group_key
        first_cards = dialog._group_cards[0]
        other_cards = dialog._group_cards[1]
        # The dismissed group's members (both stay on disk): the rescan
        # must re-group them.
        survivor_paths = {_member_image(member).path
                          for member in _group_members(dialog._groups[0])}

        # Dismiss the first group, then delete the second.
        first_cards.ignore_check_box.setChecked(True)
        assert first_key in dialog._ignored_groups
        _kept, others = dialog._keeper_pair(other_cards)
        deleted_paths = {image.path for image in others}
        other_cards._on_group_delete()
        assert len(dialog._group_cards) == 1

        dialog.clear_group_data()

        # A blank slate: the results and the persisted decisions are gone,
        # and no in-memory scan state remains that could regroup.
        assert dialog._groups == []
        assert dialog._group_cards == []
        assert dialog._neighbors == []
        assert load_ignored_groups(dialog.db_path) == []
        assert dialog._ignored_groups == set()

        # The reload lands (the deleted file drops out of the model),
        # then a rescan (synthesized: only the surviving pair links).
        deleted = list(deleted_paths)
        _simulate_reload(model, deleted[0].parent, removed=deleted)
        index_of = {image.path: i for i, image in enumerate(model.images)}
        i, j = sorted(index_of[path] for path in survivor_paths)
        _synth_near_scan(dialog, 10, links={(i, j): 3})
        dialog._apply_grouping()

        # The dismissed group is back, un-ignored; the deleted group
        # stays gone (its non-kept member is gone; it is left with 1).
        assert [group.group_key for group in dialog._groups] == [first_key]
        rebuilt = dialog._group_cards[0]
        assert not rebuilt.ignored
        assert not rebuilt.ignore_check_box.isChecked()
        assert rebuilt.cards_scroll.isEnabled()
        paths = {_member_image(member).path
                 for member in _group_members(rebuilt.group)}
        assert paths == survivor_paths

    def test_regroup_with_the_seed_content_deleted(self, make_dialog,
                                                   load_images, trash_stub,
                                                   stubbed_dialogs):
        # The seed's (representative's) content is fully deleted but the
        # group still has 2 survivors: the group re-forms under the same
        # key (the seed's hash), the first surviving member becomes the
        # representative, and the other survivor's displayed difference
        # is re-measured from the new representative (not the seed's
        # neighbor list).
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (200, 100)), ('b.png', (64, 48)),
                        ('c.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        a, b, c = model.images
        # Every pair links — the pHash values make the link distances
        # real Hamming distances (a~b 2, a~c 3, b~c 5) — and the seed
        # tie falls to the area: a.png is the largest. Un-keep it and
        # keep the other two, so the per-group delete removes it.
        _synth_near_scan(dialog, 10,
                         links={(0, 1): 2, (0, 2): 3, (1, 2): 5},
                         phashes=[0, (1 << 0) | (1 << 1),
                                  (1 << 2) | (1 << 3) | (1 << 4)])
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        assert group.seed_hash == a.content_hash
        group_key = group.group_key
        dialog._group_cards[0].set_kept({b.path, c.path})

        dialog._group_cards[0]._on_group_delete()
        assert dialog._group_cards == []
        assert not a.path.exists()

        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        # Same key: it names the seed's content, which is gone — the
        # group is still the dismissal and the kept picks are keyed by.
        assert group.group_key == group_key
        assert group.seed_hash == a.content_hash
        members = _group_members(group)
        assert len(members) == 2
        # The first survivor (b.png, the original member order) is the
        # representative.
        assert _member_image(members[0]).path == b.path
        assert members[0]['distance'] is None
        assert _member_image(members[1]).path == c.path
        # c.png's difference is re-measured from the new representative:
        # the b~c distance (5), not the a~c one (3) the seed's neighbor
        # list carried.
        assert members[1]['distance'] == 5
        assert members[1]['mirrored'] is False
        # The relation labels and tooltips say so.
        labels = {_member_image(member).path: relation
                  for relation, _info, member in
                  dialog._group_cards[0].card_labels}
        assert labels[b.path].text() == '<b>Representative</b>'
        assert labels[c.path].text() == 'pHash difference: 5 / 256'
        assert labels[c.path].toolTip() == (
            'This image\'s pHash differs from the group\'s '
            'representative by 5 bits (out of 256).')
        # The representative's tooltip no longer claims the members are
        # within the threshold of its pHash (they are within the
        # threshold of the original representative's).
        assert labels[b.path].toolTip() == (
            'This image is the group\'s representative: the original '
            'representative has been deleted or moved, and every other '
            'member of the group is within the threshold of its pHash.')

    def test_regroup_with_the_seed_content_deleted_remeasures_the_mirror(
            self, make_dialog, load_images, trash_stub, stubbed_dialogs):
        # The mirror variant of the same regroup: the survivor's
        # re-measured difference from the new representative is the
        # mirrored one (the member's mirrored version is the better
        # match) — and above the scanned threshold, so it is not among
        # the cached links (the re-measure is a direct computation over
        # the cached pHash values, not a neighbor-list lookup).
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        a, b, c = model.images
        # Direct distances: a~b 2, a~c 11 and b~c 13 (only a~b is within
        # the threshold of 10 — c reaches the group only through its
        # mirrored version: a~c 9, a one-way link in a.png's list). The
        # re-measured b~c distance is the mirrored 11.
        h_a = 0
        h_b = (1 << 0) | (1 << 1)
        h_c = sum(1 << bit for bit in range(2, 13))
        m_a = 1 << 200
        m_b = (1 << 100) | (1 << 101)
        m_c = sum(1 << bit for bit in range(5, 14))
        _synth_near_scan(
            dialog, 10, mirrored=True,
            phashes=[h_a, h_b, h_c], mirror_phashes=[m_a, m_b, m_c],
            neighbors=[[(1, 2, False), (2, 9, True)],
                       [(0, 2, False)], []])
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        assert group.seed_hash == a.content_hash
        members = _group_members(group)
        assert [member['hash'] for member in members] == [
            a.content_hash, b.content_hash, c.content_hash]
        # c.png joined via the one-way mirror link.
        assert members[2]['distance'] == 9
        assert members[2]['mirrored'] is True

        # Un-keep the representative and delete it.
        dialog._group_cards[0].set_kept({b.path, c.path})
        dialog._group_cards[0]._on_group_delete()
        assert dialog._group_cards == []
        assert not a.path.exists()

        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)

        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        assert group.group_key == f'phash:10:{a.content_hash}'
        members = _group_members(group)
        assert _member_image(members[0]).path == b.path
        assert _member_image(members[1]).path == c.path
        # c.png's difference is re-measured from b.png: the mirrored
        # one (11), not the a~c link (9) the seed's list carried.
        assert members[1]['distance'] == 11
        assert members[1]['mirrored'] is True
        labels = {_member_image(member).path: relation
                  for relation, _info, member in
                  dialog._group_cards[0].card_labels}
        assert labels[c.path].text() == 'mirrored: 11 / 256'


# --- The model changing while the dialog is open ------------------------------
#
# The dialog is application-modal (it is exec'd from the main window), so
# the main window cannot act while it is shown — but model changes can
# still land behind it: a refresh that was already in flight when the
# dialog opened (an in-app delete or F5 just before it) and the directory
# reload the dialog's own destructive action started (the fast-diff refresh
# lands asynchronously). The dialog keeps the shown results in step with
# the model: a structural model change (rows inserted or removed, a reset
# — never `dataChanged`, which fires for every thumbnail and tag edit)
# re-runs the in-memory regroup over the last scan's state (no file is
# re-read, no database row is touched; a no-op until a scan has run) and
# refreshes the scope count, coalesced to one regroup per burst of
# signals. Without this, the displayed groups stay stale until the user
# presses "Scan" or toggles "Show ignored": a file the refresh removed
# from the model is still shown in its group.


def _land_model_change(dialog):
    """Let the coalesced model-change update run: the regroup is deferred
    to the next event-loop turn (a refresh emits one `rowsRemoved` per
    removed file in one synchronous call, and regrouping on every signal
    would rebuild the group boxes once per file)."""
    QApplication.processEvents()


class TestModelChangeWhileDialogOpen:
    def test_refresh_removing_an_image_updates_the_shown_groups(
            self, make_dialog, load_images):
        # The original repro: a refresh that was in flight when the dialog
        # opened lands behind it and removes a group member from the model
        # — the shown results follow the model immediately (the group is
        # left with one image and is dropped), without a "Scan" press or a
        # "Show ignored" toggle.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100)),
                        ('c.png', (64, 48)), ('d.png', (300, 100))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 3, (2, 3): 3})
        dialog._apply_grouping()
        assert len(dialog._groups) == 2
        a, b, c, d = model.images
        first_key = next(group.group_key for group in dialog._groups
                         if a.content_hash in
                         {member['hash'] for member in group.members})
        other_key = next(group.group_key for group in dialog._groups
                         if group.group_key != first_key)

        # A refresh lands behind the open dialog: a.png is gone from disk
        # and from the model (its group's representative, b.png, remains).
        a.path.unlink()
        _simulate_reload(model, a.path.parent, removed=[a.path])
        _land_model_change(dialog)

        assert len(dialog._groups) == 1
        assert dialog._groups[0].group_key == other_key
        paths = {_member_image(member).path
                 for member in _group_members(dialog._groups[0])}
        assert paths == {c.path, d.path}
        assert len(dialog._group_cards) == 1
        assert dialog.scope_count_label.text() == '(3 images)'
        assert dialog.status_label.text() == \
            'Found 1 similar group (2 images) among 4 scanned.'

    def test_refresh_removing_a_copy_updates_the_shown_groups_in_exact_mode(
            self, make_dialog, load_images):
        # Duplicates mode (the auto-scanned dialog): the same defect — a
        # refresh that lands behind the open dialog removes one copy of a
        # group, and the group is dropped without a "Scan" press.
        model = load_images(lambda directory: _populate_two_pairs(directory))
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._groups) == 2
        removed = next(image for image in model.images
                       if image.path.name == 'p1.png')

        removed.path.unlink()
        _simulate_reload(model, removed.path.parent, removed=[removed.path])
        _land_model_change(dialog)

        assert len(dialog._groups) == 1
        assert {image.path for image in dialog._groups[0]} == {
            image.path for image in model.images
            if image.path.name.startswith('p2')}
        assert len(dialog._group_cards) == 1
        assert dialog.scope_count_label.text() == '(3 images)'
        assert dialog.status_label.text() == \
            'Found 1 duplicate group (2 images) among 4 scanned.'

    def test_refresh_landing_mid_scan_is_reflected_when_the_scan_finishes(
            self, make_dialog, load_images, monkeypatch):
        # A refresh lands while the auto-scan is still running (it was in
        # flight when the dialog opened): the regroup is deferred — a
        # regroup over a running scan's state is refused — and the
        # finished scan's groups are re-filtered against the model that
        # changed meanwhile.
        model = load_images(lambda directory: _populate_two_pairs(directory))
        dialog = make_dialog(model)
        # Keep the scan in flight: a no-op `run` (the `finished` signal
        # never fires until the test finishes the scan by hand).
        monkeypatch.setattr(fdd._DuplicateScanTask, 'run', lambda self: None)
        dialog.show()
        QApplication.processEvents()  # the deferred auto-scan starts
        assert dialog._scanner is not None
        removed = next(image for image in model.images
                       if image.path.name == 'p1.png')
        removed.path.unlink()
        _simulate_reload(model, removed.path.parent, removed=[removed.path])
        assert dialog._group_cards == []  # the regroup was refused

        # The scan finishes with the groups it saw (all four images): the
        # finish handler's regroup re-filters against the current model.
        p1_copy = next(image for image in model.images
                       if image.path.name == 'p1_copy.png')
        p2 = next(image for image in model.images
                  if image.path.name == 'p2.png')
        p2_copy = next(image for image in model.images
                       if image.path.name == 'p2_copy.png')
        dialog._on_exact_scan_finished([[removed, p1_copy], [p2, p2_copy]],
                                       0)

        assert len(dialog._groups) == 1
        assert {image.path for image in dialog._groups[0]} == {p2.path,
                                                               p2_copy.path}

    def test_refresh_readding_a_moved_copy_rematerializes_the_group(
            self, make_dialog, load_images, monkeypatch):
        # The per-group move into a subfolder of the loaded directory
        # (the load is recursive, so the file re-enters the model under
        # its new path): when the action's own reload lands, the group
        # re-materializes with the moved copy — automatically, without a
        # "Scan" press or a "Show ignored" toggle.
        directory_holder = {}

        def populate(directory):
            directory_holder['path'] = directory
            _populate_distinct(directory, [('a.png', (64, 48)),
                                           ('b.png', (200, 100))])

        model = load_images(populate)
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        group_key = dialog._groups[0].group_key
        a, b = model.images[0], model.images[1]

        destination = directory_holder['path'] / 'moved'
        destination.mkdir()

        class _FakeFileDialog:
            @staticmethod
            def getExistingDirectory(parent, title, directory):
                return str(destination)

        monkeypatch.setattr(fdd, 'QFileDialog', _FakeFileDialog)
        dialog._group_cards[0]._on_group_move()
        assert not a.path.exists()
        new_path = destination / a.path.name
        assert new_path.exists()

        # The reload lands: the old path is gone, the new one is back.
        new_image = Image(path=new_path, dimensions=a.dimensions,
                          content_hash=a.content_hash)
        _simulate_reload(model, directory_holder['path'],
                         added=[new_image], removed=[a.path])
        _land_model_change(dialog)

        # The regroup re-materializes the group under the same key (it
        # names the seed's content, not any path).
        assert len(dialog._groups) == 1
        group = dialog._groups[0]
        assert group.group_key == group_key
        paths = {_member_image(member).path
                 for member in _group_members(group)}
        assert paths == {b.path, new_path}

    def test_scan_press_during_the_reload_window_keeps_the_moved_image_out(
            self, make_dialog, load_images, monkeypatch):
        # A per-group move to a folder outside the loaded directory: the
        # model still lists the moved file until the reload lands. A
        # "Scan" press in that window takes the fast in-memory regroup
        # path (the scanned image set is unchanged) — the moved image is
        # excluded by the pending-removal set and its group is dropped;
        # when the reload then lands, the auto-regroup is a no-op (the
        # stale pending entry heals).
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        a, b = model.images[0], model.images[1]

        destination = a.path.parent.parent / 'outside'
        destination.mkdir(parents=True, exist_ok=True)

        class _FakeFileDialog:
            @staticmethod
            def getExistingDirectory(parent, title, directory):
                return str(destination)

        monkeypatch.setattr(fdd, 'QFileDialog', _FakeFileDialog)
        dialog._group_cards[0]._on_group_move()
        assert not a.path.exists()
        assert a.path in {image.path for image in model.images}
        assert dialog._pending_removed_paths == {a.path}

        # "Scan" in the window: the fast path re-groups in memory (no
        # task, no rescan) and the moved image stays out.
        dialog.start_scan()
        assert dialog._scanner is None
        assert dialog._groups == []
        assert dialog._pending_removed_paths == {a.path}

        # The reload lands: a.png leaves the model, the stale pending
        # entry heals, and the auto-regroup leaves the blank slate alone.
        _simulate_reload(model, a.path.parent, removed=[a.path])
        _land_model_change(dialog)
        assert dialog._pending_removed_paths == set()
        assert dialog._groups == []
        assert dialog._group_cards == []

    def test_model_change_landing_mid_scan_is_applied_when_the_scan_is_cancelled(
            self, make_dialog, load_images):
        # A model change that lands while a scan is in flight is refused
        # (a regroup over a running scan's state is meaningless) and kept
        # pending: a *cancelled* scan applies it over the last completed
        # scan's state, so the shown groups follow the model.
        model = load_images(lambda directory: _populate_two_pairs(directory))
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._groups) == 2
        removed = next(image for image in model.images
                       if image.path.name == 'p1.png')

        # A second scan is in flight (a fake scanner stands in for the
        # task — the test never starts a real one), and the refresh lands
        # behind it.
        class _FakeScanner:
            generation = dialog._scan_generation
            cancelled = True

        dialog._scanner = _FakeScanner()
        removed.path.unlink()
        _simulate_reload(model, removed.path.parent, removed=[removed.path])
        _land_model_change(dialog)
        assert dialog._model_change_pending  # the regroup was refused
        assert len(dialog._groups) == 2      # still the old results

        # The scan is cancelled: the pending change is applied over the
        # last completed scan's state, and the cancel notice stays the
        # final status.
        dialog._on_exact_scan_finished([], 0)

        assert not dialog._model_change_pending
        assert len(dialog._groups) == 1
        assert {image.path for image in dialog._groups[0]} == {
            image.path for image in model.images
            if image.path.name.startswith('p2')}
        assert dialog.scope_count_label.text() == '(3 images)'
        assert dialog.status_label.text() == 'Scan cancelled.'

    def test_model_change_landing_mid_scan_is_applied_when_the_scan_fails(
            self, make_dialog, load_images):
        # The same as the cancelled-scan case, but the scan fails (an
        # uncaught worker exception): the pending model change is applied
        # after the error message (the stubbed `QMessageBox.critical`
        # returns at once), over the last completed scan's state.
        model = load_images(lambda directory: _populate_two_pairs(directory))
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        removed = next(image for image in model.images
                       if image.path.name == 'p1.png')

        class _FakeScanner:
            generation = dialog._scan_generation
            cancelled = False

        dialog._scanner = _FakeScanner()
        removed.path.unlink()
        _simulate_reload(model, removed.path.parent, removed=[removed.path])
        _land_model_change(dialog)
        assert dialog._model_change_pending  # the regroup was refused

        dialog._on_scan_failed('boom')

        assert not dialog._model_change_pending
        assert len(dialog._groups) == 1
        assert {image.path for image in dialog._groups[0]} == {
            image.path for image in model.images
            if image.path.name.startswith('p2')}
        assert dialog.scope_count_label.text() == '(3 images)'

    def test_model_change_is_deferred_while_a_preview_is_open(
            self, make_dialog, load_images, monkeypatch):
        # The preview holds the group's keep widgets. A model change that
        # lands while it is open must not rebuild the boxes underneath it
        # (that would destroy the widgets the preview references, and the
        # next keep toggle / navigation would hit a deleted C++ object):
        # the regroup is refused and kept pending, then applied when the
        # preview closes.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100)),
                        ('c.png', (64, 48)), ('d.png', (300, 100))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        _synth_near_scan(dialog, 10, links={(0, 1): 3, (2, 3): 3})
        dialog._apply_grouping()
        assert len(dialog._groups) == 2

        group_cards = dialog._group_cards[0]
        removed_image = _member_image(group_cards.cards[0][1])
        removed_image.path.unlink()
        observed = {}

        class _FakePreviewDialog:
            def __init__(self, parent, keep_widgets, index, thumbnails=None,
                         stats=None, relations=None):
                pass

            def setAttribute(self, *args):
                pass

            def exec(self):
                # The refresh lands while the preview is open; the
                # coalesced regroup fires on the next event-loop turn.
                _simulate_reload(model, removed_image.path.parent,
                                 removed=[removed_image.path])
                QApplication.processEvents()
                observed['pending'] = dialog._model_change_pending
                observed['groups'] = len(dialog._groups)
                return 0

        monkeypatch.setattr(fdd, '_PreviewDialog', _FakePreviewDialog)
        dialog._show_preview(group_cards, group_cards.cards[0][1])

        # While the preview was open the regroup was refused: the change
        # stayed pending and the shown groups were untouched.
        assert observed['pending'] is True
        assert observed['groups'] == 2

        # Closing the preview applies the deferred change on the next
        # event-loop turn: the group lost its removed member (a 1-image
        # group is not a group) and dropped.
        deadline = time.time() + 10
        while dialog._model_change_pending and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        assert not dialog._model_change_pending
        assert len(dialog._groups) == 1
        shown = {_member_image(member).path
                 for group in dialog._groups
                 for member in _group_members(group)}
        assert removed_image.path not in shown


# --- The destructive and other group actions ----------------------------------
#
# Delete (to the stubbed Recycle Bin), move (to a stubbed QFileDialog
# folder), the "tag as duplicate" action, the no-target warning, and the
# two "clear" buttons. In Duplicates mode the actions run against the
# auto-scanned 2-member group; the tag actions additionally run against a
# synthesized Near Duplicates group (in database storage mode the exact
# copies share one tag record, so the tag actions are Duplicates-mode-
# disabled and only make sense in Near Duplicates mode there).


def _populate_two_pairs(directory):
    """Two byte-identical pairs (two duplicate groups). The copy is the
    newer member of each pair, so the member sort (newest first) and the
    keep rule's tie fallback make it the keeper of its group."""
    p1a = make_image(directory / 'p1.png')
    p1b = make_duplicate(p1a, directory / 'p1_copy.png')
    p2a = make_image(directory / 'p2.png')
    p2b = make_duplicate(p2a, directory / 'p2_copy.png')
    now = time.time_ns()
    os.utime(p1a, ns=(now - 2 * 10**9, now - 2 * 10**9))
    os.utime(p1b, ns=(now - 10**9, now - 10**9))
    os.utime(p2a, ns=(now - 3 * 10**9, now - 3 * 10**9))
    os.utime(p2b, ns=(now, now))
    return {'p1.png': p1a, 'p1_copy.png': p1b,
            'p2.png': p2a, 'p2_copy.png': p2b}


class TestDestructiveActions:
    @pytest.fixture
    def scanned_dialog(self, make_dialog, load_images):
        """A shown Duplicates-mode dialog whose auto-scan has finished:
        one 2-member group (base + copy, the newer copy is the keeper)
        plus one unique image."""
        model, base, copy, _unique = _loaded_model(load_images)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        return dialog, model, base, copy

    def test_delete_others(self, scanned_dialog, trash_stub, stubbed_dialogs):
        dialog, model, base, copy = scanned_dialog
        dialog.delete_others()

        # The non-kept image is in the (stubbed) Recycle Bin; the keeper
        # is untouched. The directory reload ran, the results are
        # cleared, and the status asks for a new scan.
        assert not base.path.exists()
        assert (trash_stub / base.path.name).exists()
        assert copy.path.exists()
        assert dialog._reloads == [1]
        assert dialog._groups == []
        assert dialog._group_cards == []
        assert not dialog._actions_enabled
        assert dialog.status_label.text() == (
            'Moved 1 image to the Recycle Bin. '
            'The directory is reloading \u2014 click "Scan" again to '
            'check for any remaining duplicates.')

    def test_delete_others_merges_tags_into_the_kept_image(
            self, make_dialog, load_images, trash_stub, stubbed_dialogs):
        # Near Duplicates mode (the tag actions work there in both
        # storage modes): the non-kept image's missing tags are copied to
        # the kept image before it is trashed, as one undo step.
        dialog, model, group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        a, b = model.images[0], model.images[1]
        a.tags = ['x', 'y']
        b.tags = ['x']
        dialog.merge_tags_check_box.setChecked(True)
        dialog.delete_others()

        assert not a.path.exists()
        assert (trash_stub / a.path.name).exists()
        assert set(b.tags) == {'x', 'y'}
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].action_name == 'Merge Duplicate Tags'
        assert dialog._reloads == [1]

    def test_delete_others_merges_into_every_kept_image(
            self, make_dialog, load_images, trash_stub, stubbed_dialogs):
        # A Near Duplicates group can keep several images: the non-kept
        # image's missing tags then go to every kept one.
        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (64, 48)),
                        ('c.png', (64, 48))]))
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        # I0 (a.png) links to both of the others, so it seeds and is the
        # representative. Keep b.png and c.png (un-keeping the
        # representative), so a.png is the only non-kept image.
        _synth_near_scan(dialog, 10, links={(0, 1): 2, (0, 2): 3})
        dialog._apply_grouping()
        assert len(dialog._groups) == 1
        group_cards = dialog._group_cards[0]
        group_cards.set_kept({model.images[1].path, model.images[2].path})
        a, b, c = model.images[0], model.images[1], model.images[2]
        a.tags = ['z']
        b.tags = ['p']
        c.tags = ['q']
        dialog.merge_tags_check_box.setChecked(True)
        dialog.delete_others()

        assert not a.path.exists()
        assert (trash_stub / a.path.name).exists()
        assert set(b.tags) == {'p', 'z'}
        assert set(c.tags) == {'q', 'z'}
        assert model.undo_stack[-1].action_name == 'Merge Duplicate Tags'

    def test_per_group_delete_keeps_the_other_groups(
            self, make_dialog, load_images, trash_stub, stubbed_dialogs):
        model = load_images(_populate_two_pairs)
        dialog = make_dialog(model)
        dialog.show()
        _wait_for_scanner(dialog)
        assert len(dialog._groups) == 2

        # Deleting one group removes only its box, in place: the other
        # group is untouched and still shown (with the old model data),
        # and the directory is reloaded as in the global actions.
        first = dialog._group_cards[0]
        first_key = dialog._group_key_of(first.group)
        first_members = [_member_image(member)
                         for member in _group_members(first.group)]
        keeper = next(_member_image(member)
                      for widget, member in first.keep_widgets
                      if widget.isChecked())
        other = next(image for image in first_members
                     if image.path != keeper.path)
        first._on_group_delete()
        assert len(dialog._group_cards) == 1
        remaining = dialog._group_cards[0]
        assert dialog._group_key_of(remaining.group) != first_key
        assert dialog._reloads == [1]
        # The deleted group's keeper survives; its other member is in
        # the Recycle Bin. The remaining group's files are untouched.
        assert keeper.path.exists()
        assert not other.path.exists()
        assert (trash_stub / other.path.name).exists()
        for member in _group_members(remaining.group):
            assert _member_image(member).path.exists()
        assert dialog.status_label.text() == (
            'Moved 1 image to the Recycle Bin. '
            'The remaining groups are still shown.')

        # Deleting the last group leaves the "no groups" state.
        remaining._on_group_delete()
        assert dialog._group_cards == []
        assert dialog._reloads == [1, 1]
        assert dialog.status_label.text() == (
            'Moved 1 image to the Recycle Bin. '
            'No groups are left \u2014 click "Scan" to look again.')
        assert not dialog._actions_enabled


    def test_move_others(self, scanned_dialog, monkeypatch, tmp_path,
                         stubbed_dialogs):
        dialog, model, base, copy = scanned_dialog
        destination = tmp_path / 'moved'
        destination.mkdir()

        class _FakeFileDialog:
            @staticmethod
            def getExistingDirectory(parent, title, directory):
                return str(destination)

        monkeypatch.setattr(fdd, 'QFileDialog', _FakeFileDialog)
        dialog.move_others()

        # The non-kept image is in the chosen folder; the keeper is
        # untouched; the reload ran; the status names the folder.
        assert not base.path.exists()
        assert (destination / base.path.name).exists()
        assert copy.path.exists()
        assert dialog._reloads == [1]
        assert dialog._groups == []
        assert dialog.status_label.text() == (
            f'Moved 1 image to {destination}. '
            'The directory is reloading \u2014 click "Scan" again to '
            'check for any remaining duplicates.')

    def test_move_others_aborts_on_empty_folder(self, scanned_dialog,
                                                monkeypatch,
                                                stubbed_dialogs):
        # An aborted folder picker does nothing: no move, no reload, the
        # status is left alone.
        dialog, model, base, copy = scanned_dialog
        status_before = dialog.status_label.text()

        class _AbortFileDialog:
            @staticmethod
            def getExistingDirectory(parent, title, directory):
                return ''

        monkeypatch.setattr(fdd, 'QFileDialog', _AbortFileDialog)
        dialog.move_others()

        assert base.path.exists()
        assert dialog._reloads == []
        assert dialog._groups  # the results are kept
        assert dialog.status_label.text() == status_before

    def test_move_others_remembers_destination(self, scanned_dialog,
                                               monkeypatch, tmp_path,
                                               stubbed_dialogs):
        # The move picker opens in the folder duplicates were last moved
        # to (the `duplicate_move_directory` setting), falling back to the
        # app's directory until one has been chosen.
        dialog, model, base, copy = scanned_dialog
        first = tmp_path / 'first'
        first.mkdir()
        second = tmp_path / 'second'
        second.mkdir()
        app_dir = tmp_path / 'app'
        app_dir.mkdir()
        get_settings().setValue('directory_path', str(app_dir))

        opened_in = []

        class _PickFileDialog:
            @staticmethod
            def getExistingDirectory(parent, title, directory):
                opened_in.append(directory)
                return str(first) if len(opened_in) == 1 else str(second)

        monkeypatch.setattr(fdd, 'QFileDialog', _PickFileDialog)

        dialog.move_others()
        # Nothing was remembered yet: the picker opened at the app's
        # directory, and the chosen folder is remembered.
        assert opened_in == [str(app_dir)]
        assert get_settings().value('duplicate_move_directory') == \
            str(first)
        assert (first / base.path.name).exists()
        assert dialog._groups == []

        # Restore the moved image and rescan: the next move's picker opens
        # in the remembered folder, which is replaced by this move's pick.
        base.path.write_bytes((first / base.path.name).read_bytes())
        dialog.start_scan()
        _wait_for_scanner(dialog)
        assert len(dialog._groups) == 1

        dialog.move_others()
        assert opened_in == [str(app_dir), str(first)]
        assert get_settings().value('duplicate_move_directory') == \
            str(second)
        # Exactly one of the two copies is in the new folder now (the
        # keeper is whichever the keep rule picked after the restore).
        assert len(list(second.iterdir())) == 1
        assert dialog._groups == []

    def test_move_directory_start_dir_fallback(self, make_dialog,
                                               load_images, tmp_path):
        model = load_images(_populate_duplicates)
        dialog = make_dialog(model)
        app_dir = tmp_path / 'app'
        app_dir.mkdir()
        get_settings().setValue('directory_path', str(app_dir))

        # Nothing remembered: the app's directory.
        assert dialog._move_directory_start_dir() == str(app_dir)

        # Remembered and present: the remembered folder.
        remembered = tmp_path / 'moved'
        remembered.mkdir()
        get_settings().setValue('duplicate_move_directory',
                                str(remembered))
        assert dialog._move_directory_start_dir() == str(remembered)

        # Remembered but gone: back to the app's directory.
        remembered.rmdir()
        assert dialog._move_directory_start_dir() == str(app_dir)

        # Neither remembered nor an app directory: empty.
        get_settings().remove('duplicate_move_directory')
        get_settings().remove('directory_path')
        assert dialog._move_directory_start_dir() == ''

    def test_tag_others(self, make_dialog, load_images, stubbed_dialogs):
        dialog, model, group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        a, b = model.images[0], model.images[1]
        a.tags = ['x']
        b.tags = ['x']

        dialog.tag_others()

        # The non-kept image gains the "duplicate" tag (one undo step);
        # the kept image is untouched; nothing was deleted.
        assert set(a.tags) == {'x', 'duplicate'}
        assert list(b.tags) == ['x']
        assert len(model.undo_stack) == 1
        assert model.undo_stack[-1].action_name == 'Tag Duplicates'
        assert a.path.exists() and b.path.exists()
        assert dialog.status_label.text() == (
            'Tagged 1 similar image as "duplicate". '
            'Nothing was deleted.')

    def test_tag_others_twice_reports_already_tagged(self, make_dialog,
                                                     load_images,
                                                     stubbed_dialogs):
        # `add_tags_per_image` skips a tag an image already has (case-
        # insensitively), so a second press changes nothing: it must not
        # claim a second tagging and must not push an undo entry.
        dialog, model, _group, _group_cards = _near_pair_dialog(
            make_dialog, load_images)
        dialog.tag_others()
        undo_count = len(model.undo_stack)

        dialog.tag_others()

        assert len(model.undo_stack) == undo_count
        assert dialog.status_label.text() == (
            'Image already tagged "duplicate". Nothing was changed.')

    def test_actions_without_targets_warn(self, make_dialog, load_images,
                                          monkeypatch, stubbed_dialogs):
        # With no shown group to act on, the action buttons warn instead
        # of doing anything.
        captured = []
        monkeypatch.setattr(
            fdd.QMessageBox, 'information',
            staticmethod(lambda *args, **kwargs: captured.append(args)))

        model = load_images(lambda directory: _populate_distinct(
            directory, [('a.png', (64, 48)), ('b.png', (200, 100))]))
        near = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        near.show()
        # No scan: no groups.
        near.delete_others()
        assert captured
        assert captured[0][2] == ('There is nothing to act on: every '
                                  'shown group is ignored or keeps all '
                                  'its images.')

        # The near dialog's construction persisted `similarity_mode`, so
        # set it back explicitly for the exact-mode dialog.
        exact = make_dialog(model, mode=MODE_DUPLICATES)
        exact.show()
        captured.clear()
        exact.tag_others()
        assert captured
        assert captured[0][2] == ('There is nothing to act on: every '
                                  'shown group is ignored. Un-ignore a '
                                  'group first.')
        assert near._reloads == [] and exact._reloads == []

    def test_clear_cache(self, make_dialog, load_images, stubbed_dialogs):
        dialog, model, group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        for image in model.images:
            buffer_phash_row(dialog.db_path, image.content_hash,
                             'ab' * 32, PHASH_VERSION)
        flush_phash_cache(dialog.db_path)
        assert load_phashes(dialog.db_path)

        dialog.clear_cache()

        # The cached perceptual hashes are gone; the current results are
        # kept until the next scan.
        assert load_phashes(dialog.db_path) == {}
        assert len(dialog._groups) == 1
        assert len(dialog._group_cards) == 1
        assert dialog.status_label.text() == (
            'Similarity cache cleared. Click "Scan" to rescan; the '
            'current results are kept until then.')

        # The in-memory scan state is dropped with the cache: the next
        # "Scan" must be a full rescan (re-decode, re-hash), not the fast
        # in-memory regroup over the stale neighbor lists — the regroup
        # would never touch the cache again, and the promise of the
        # confirmation ("the next scan will have to re-decode and
        # re-hash them all") would not hold.
        assert dialog._neighbors == []
        assert not dialog._fast_regroup_available(model.images)

        dialog.start_scan()

        assert dialog._scanner is not None
        _wait_for_scanner(dialog)
        # The rescan re-built the cache from the decoded images (the
        # random pixels are far apart in pHash space, so no group forms
        # and the stale results are replaced).
        assert set(load_phashes(dialog.db_path)) == {
            image.content_hash for image in model.images}
        assert dialog._groups == []
        assert dialog._group_cards == []

    def test_clear_group_data(self, make_dialog, load_images, stubbed_dialogs):
        dialog, model, group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        # Seed the pHash cache the way a real scan would have: the action
        # keeps it (the next scan re-decodes nothing).
        for image in model.images:
            buffer_phash_row(dialog.db_path, image.content_hash,
                             'ab' * 32, PHASH_VERSION)
        flush_phash_cache(dialog.db_path)
        # Both kinds of remembered per-group state: a non-default keep
        # pick and an ignored group.
        _keep_widget(group_cards, model.images[0].path).setChecked(True)
        assert load_similarity_kept(dialog.db_path) == {
            model.images[0].content_hash: 1}
        group_cards.ignore_check_box.setChecked(True)
        key = f'phash:10:{group.seed_hash}'
        assert load_ignored_groups(dialog.db_path) == [
            (key, group.seed_hash, MODE_NEAR_DUPPLICATES, '10')]

        dialog.clear_group_data()

        # A blank slate: the remembered decisions (database and mirror)
        # and the current results are gone, and the actions are disabled
        # with them.
        assert load_similarity_kept(dialog.db_path) == {}
        assert dialog._kept_picks == {}
        assert load_ignored_groups(dialog.db_path) == []
        assert dialog._ignored_groups == set()
        assert dialog._kept_images == set()
        assert dialog._groups == []
        assert dialog._group_cards == []
        assert dialog._neighbors == []
        assert not dialog.delete_button.isEnabled()
        assert not dialog.move_button.isEnabled()
        # The pHash cache is kept.
        assert set(load_phashes(dialog.db_path)) == {
            image.content_hash for image in model.images}
        assert dialog.status_label.text() == (
            'Group data cleared. Click "Scan" to start fresh; the '
            'cached perceptual hashes are kept.')
        # Nothing can resurrect the groups: a "Show ignored" toggle (a
        # regroup) early-returns on the empty scan state.
        dialog.show_ignored_check_box.setChecked(False)
        dialog.show_ignored_check_box.setChecked(True)
        assert dialog._groups == []
        assert dialog._group_cards == []

    def test_clear_group_data_forgets_the_kept_picks(self, make_dialog,
                                                     load_images,
                                                     stubbed_dialogs):
        # The reported bug: "Clear group ignores" cleared the group
        # dismissals but not the remembered keep picks — the
        # `similarity_kept_images` rows (and the dialog's in-memory
        # mirror) survived, and a rescan re-seeded the rebuilt cards
        # with them. "Clear group data" clears them too, so the rescan
        # seeds from the default (the representative only).
        dialog, model, group, group_cards = _near_pair_dialog(
            make_dialog, load_images)
        # A non-default pick: keep both images (the deviation from the
        # representative default is persisted).
        _keep_widget(group_cards, model.images[0].path).setChecked(True)
        assert load_similarity_kept(dialog.db_path) == {
            model.images[0].content_hash: 1}
        group_cards.ignore_check_box.setChecked(True)

        dialog.clear_group_data()

        assert load_similarity_kept(dialog.db_path) == {}
        assert dialog._kept_picks == {}
        assert load_ignored_groups(dialog.db_path) == []

        # Rescan (synthesized, as the neighboring tests do): the rebuilt
        # cards seed from the default, not the remembered pick.
        _synth_near_scan(dialog, 10, links={(0, 1): 2})
        dialog._apply_grouping()

        assert len(dialog._groups) == 1
        rebuilt = dialog._group_cards[0]
        assert _keep_widget(rebuilt, model.images[1].path).isChecked()
        assert not _keep_widget(rebuilt, model.images[0].path).isChecked()
        # And no pick row was re-persisted.
        assert load_similarity_kept(dialog.db_path) == {}


# --- End-to-end Near Duplicates scan (slow) -----------------------------------
#
# The real `_PhashScanTask` decodes the images and pulls in `imagehash`
# (and `scipy`) on first use, so these tests are `slow`-marked (the
# default run includes them — the overhead is too small to be worth
# skipping). The fixture images are deterministic,
# but the isolated per-test database means no cached record from a prior
# run can interfere (and `noise` is random, so its content is unique).


@pytest.mark.slow
class TestNearScanEndToEnd:
    @staticmethod
    def _make_images(directory):
        """Five images with known pHash relationships:

        - `base`: a 320x240 left-to-right gradient (R ramps up, B ramps
          down, G constant) with a yellow ellipse on it — asymmetric
          under a horizontal flip;
        - `scaled`: `base` at half size (pHash is scale-invariant up to
          a few bits of resampling noise: distance 2 with the BILINEAR
          resize, versus 10 for the brightness shift and 128 for the
          flip);
        - `bright`: `base` with 60 added to every channel (a small
          distance);
        - `flipped`: `base` flipped left-right (far from `base`
          directly, but its mirror matches `base` exactly);
        - `noise`: random pixels (far from everything).
        """
        from PIL import ImageDraw

        width, height = 320, 240
        pixels = bytearray()
        for _y in range(height):
            for x in range(width):
                pixels += bytes((min(255, x * 2), 120, max(0, 200 - x)))
        base = PilImage.frombytes('RGB', (width, height), bytes(pixels))
        draw = ImageDraw.Draw(base)
        draw.ellipse([40, 60, 110, 130], fill=(255, 255, 0))
        images = {
            'base': base,
            'scaled': base.resize((160, 120),
                                  PilImage.Resampling.BILINEAR),
            'bright': PilImage.eval(base, lambda value: min(255, value + 60)),
            'flipped': base.transpose(PilImage.FLIP_LEFT_RIGHT),
            'noise': PilImage.frombytes(
                'RGB', (width, height), os.urandom(width * height * 3)),
        }
        for name, image in images.items():
            path = directory / f'{name}.png'
            image.save(path)
            images[name] = path
        return images

    def test_phash_distances_of_the_fixture_images(self, tmp_path):
        from models.similarity import compute_phash, compute_phash_mirrored
        from models.similarity import hamming_distance

        paths = self._make_images(tmp_path)
        phash = {name: compute_phash(path) for name, path in paths.items()}
        assert all(value is not None for value in phash.values())
        base, flipped = phash['base'], phash['flipped']
        # The scaled copy is within a few bits (resampling noise; the
        # exact count is Pillow-version-sensitive, and the end-to-end
        # grouping test below at threshold 8 is the real check), the
        # brightness shift is close, and the flip is far.
        assert hamming_distance(base, phash['scaled']) < 4
        assert hamming_distance(base, phash['bright']) == 10
        # The flip is far from the original ...
        assert hamming_distance(base, flipped) == 128
        # ... but each one's mirror matches the other exactly.
        assert hamming_distance(compute_phash_mirrored(paths['flipped']),
                                base) == 0
        assert hamming_distance(compute_phash_mirrored(paths['base']),
                                flipped) == 0
        # The random image is far from the fixture (its exact distance
        # varies per run; only "far" is asserted).
        assert hamming_distance(base, phash['noise']) > 100

    def test_scan_groups_only_the_scaled_copy(self, make_dialog, load_images):
        model = load_images(self._make_images)
        by_name = {image.path.name: image for image in model.images}
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        dialog.threshold_slider.setValue(8)
        dialog.start_scan()
        _wait_for_scanner(dialog)

        # At 8, only the scale-invariant pair links (the brightness
        # shift is 10 bits off): one group of base + scaled; the other
        # three images are 1-image groups, which the dialog drops.
        assert dialog._skipped_count == 0
        assert len(dialog._groups) == 1
        members = {member['hash'] for member in
                   _group_members(dialog._groups[0])}
        assert members == {by_name['base.png'].content_hash,
                           by_name['scaled.png'].content_hash}
        assert dialog.status_label.text() == \
            'Found 1 similar group (2 images) among 5 scanned.'

    def test_match_mirrored_pulls_in_the_flipped_copy(
            self, make_dialog, load_images):
        model = load_images(self._make_images)
        by_name = {image.path.name: image for image in model.images}
        dialog = make_dialog(model, mode=MODE_NEAR_DUPPLICATES)
        dialog.show()
        dialog.threshold_slider.setValue(8)
        dialog.match_mirrored_check_box.setChecked(True)
        dialog.start_scan()
        _wait_for_scanner(dialog)

        # The flip now links to the group through its mirror (distance
        # 0, not its direct 128-bit distance), so the group holds three.
        assert len(dialog._groups) == 1
        members = {member['hash']: member for member in
                   _group_members(dialog._groups[0])}
        assert set(members) == {by_name['base.png'].content_hash,
                                by_name['scaled.png'].content_hash,
                                by_name['flipped.png'].content_hash}
        flipped = members[by_name['flipped.png'].content_hash]
        assert flipped['distance'] == 0
        assert flipped['mirrored'] is True
        labels = {_member_image(member).path.name: relation.text()
                  for relation, _info, member in
                  dialog._group_cards[0].card_labels}
        assert labels['flipped.png'] == 'mirrored: 0 / 256'
