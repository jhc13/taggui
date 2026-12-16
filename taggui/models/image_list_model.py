import os
import random
import re
import sqlite3
import sys
import threading
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import exifread
import imagesize
from PySide6.QtCore import (QAbstractListModel, QModelIndex, QCoreApplication,
                            QObject, QRunnable, QSize, Qt, QThreadPool, Signal,
                            Slot)
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QMessageBox

from models.image_storage import (ImageStorage,
                                   export_images_to_text_files,
                                   get_database_path, get_image_storage,
                                   import_images, read_caption_file)
from utils.enums import ImageListSortBy, SortOrder
from utils.image import Image
from utils.settings import DEFAULT_SETTINGS, get_settings
from utils.thumbnail_cache import get_max_cache_bytes
from utils.thumbnail_generation import (ThumbnailCacheEvictionTask,
                                        ThumbnailGenerationTask,
                                        ThumbnailGenerationWorker)
from utils.utils import get_confirmation_dialog_reply, pluralize

UNDO_STACK_SIZE = 32
# How long (in milliseconds) to wait for background tasks to finish when the
# application is quitting. Destroying a thread pool while its worker threads
# are still running tasks makes Qt report worker-thread exceptions (and can
# even abort the process), so the in-flight work is given a brief, bounded
# chance to finish. The wait is capped so that quitting is never blocked for
# a long time: all of the work is read-only, so abandoning it is safe.
SHUTDOWN_TIMEOUT_MS = 2000
# How many images one `DirectoryLoadChunkTask` loads. The metadata load is
# split into chunks (rather than one task per image) so that a 40,000-image
# directory schedules ~160 tasks instead of 40,000, and the GUI can merge
# each chunk's results in place and update the list row by row as the chunks
# complete.
DIRECTORY_LOAD_CHUNK_SIZE = 250


def get_file_paths(directory_path: Path) -> set[Path]:
    """
    Recursively get all file paths in a directory, including those in
    subdirectories. Directories are tracked by their real path, so a
    symlinked directory that resolves to an already-visited directory is
    not followed again: a symlink cycle cannot recurse forever (the load
    would otherwise fail with a RecursionError and come up empty), and
    two symlinks pointing at the same directory load its files once
    instead of once per link (the old recursive implementation walked
    every link, loading the shared files once per path).
    """
    file_paths = set()
    visited: set[str] = set()
    pending = [directory_path]
    while pending:
        path = pending.pop()
        marker = os.path.realpath(path)
        if marker in visited:
            continue
        visited.add(marker)
        for child in path.iterdir():
            if child.is_file():
                file_paths.add(child)
            elif child.is_dir():
                pending.append(child)
    return file_paths


def get_image_dimensions(image_path: Path) -> tuple[int, int] | None:
    """
    The (width, height) of an image file, accounting for its Exif
    orientation. None when the dimensions could not be determined (the
    image still loads).
    """
    dimensions = None
    try:
        # `exif_rotation=False`: the Exif orientation is applied by the
        # block below, from one authority (exifread) for every format.
        # imagesize's own rotation (its default) already swaps the axes
        # for JPEG/TIFF/HEIF, which would double-apply here — an
        # orientation-6 photo would report its raw (stored) dimensions
        # instead of its display dimensions.
        dimensions = imagesize.get(image_path, exif_rotation=False)
        # Check the Exif orientation tag and rotate the dimensions if
        # necessary.
        with open(image_path, 'rb') as image_file:
            try:
                exif_tags = exifread.process_file(
                    image_file, details=False,
                    stop_tag='Image Orientation')
                if 'Image Orientation' in exif_tags:
                    orientations = (exif_tags['Image Orientation']
                                    .values)
                    if any(value in orientations
                           for value in (5, 6, 7, 8)):
                        dimensions = (dimensions[1], dimensions[0])
            except Exception as exception:
                print(f'Failed to get Exif tags for {image_path}: '
                      f'{exception}', file=sys.stderr)
    except (ValueError, OSError) as exception:
        print(f'Failed to get dimensions for {image_path}: '
              f'{exception}', file=sys.stderr)
        dimensions = None
    return dimensions


def get_image_suffixes() -> list:
    """The image file suffixes (with a leading dot, lower-cased) from the
    settings."""
    settings = get_settings()
    image_suffixes_string = settings.value(
        'image_list_file_formats',
        defaultValue=DEFAULT_SETTINGS['image_list_file_formats'], type=str)
    image_suffixes = []
    for suffix in image_suffixes_string.split(','):
        suffix = suffix.strip().lower()
        if not suffix.startswith('.'):
            suffix = '.' + suffix
        image_suffixes.append(suffix)
    return image_suffixes


@dataclass
class HistoryItem:
    action_name: str
    tags: list[list[str]]
    descriptions: list[str]
    should_ask_for_confirmation: bool
    # The grouped tag panel's tag order from just before this change was
    # applied, so undoing/redoing it puts every tag back exactly where it was.
    # Set by the Image Tags pane; None when the change was not made in the
    # grouped view.
    group_order_state: object = None


class Scope(str, Enum):
    ALL_IMAGES = 'All images'
    FILTERED_IMAGES = 'Filtered images'
    SELECTED_IMAGES = 'Selected images'


class Location(str, Enum):
    CAPTIONS = 'Captions'
    DESCRIPTIONS = 'Descriptions'


class DirectoryScanTask(QObject, QRunnable):
    """
    Walk a directory tree on a worker thread and collect the image file
    paths (see `ImageListModel.load_directory`), so the walk never blocks
    the GUI thread. The paths are returned sorted, so the model's rows are
    in sorted-by-path order from the moment the placeholders are inserted
    (the user's sort, if it is not the default Path/Ascending one the scan
    produces, is applied once at the end, in `on_directory_loaded`).

    A failed walk (the directory was removed or is unreadable) reports an
    empty list rather than failing the load.

    When the load is superseded before the task starts, the task does none
    of the work (its worker's `abandoned` flag is set; see
    `ImageListModel.load_directory`).

    The task is added to a `registry` set and removed from it when it is
    done. The set keeps a strong reference to the task so that it is not
    garbage collected while the thread pool still references it.
    """

    # (generation, sorted image paths)
    scan_complete = Signal(int, list)

    def __init__(self, directory_path: Path, image_suffixes: list,
                 generation: int, worker: 'DirectoryLoadWorker',
                 registry: set):
        QObject.__init__(self)
        QRunnable.__init__(self)
        # The thread pool must not delete the C++ object while Python may
        # still reference it.
        self.setAutoDelete(False)
        self.directory_path = directory_path
        self.image_suffixes = image_suffixes
        self.generation = generation
        self.worker = worker
        self.registry = registry
        registry.add(self)

    @Slot()
    def run(self):
        # The load was superseded while this task was still queued: the
        # model loads a different directory now, so do none of the work
        # (the generation checks would discard the result anyway).
        if self.worker.abandoned.is_set():
            self.registry.discard(self)
            return
        image_paths: list[Path] = []
        try:
            file_paths = get_file_paths(self.directory_path)
            image_paths = sorted(path for path in file_paths
                                 if path.suffix.lower()
                                 in self.image_suffixes)
        except Exception as exception:
            # The directory may have been removed or become unreadable:
            # report no images so the load simply ends with an empty list.
            print(f'Failed to scan {self.directory_path}: {exception}',
                  file=sys.stderr)
        self._notify(image_paths)
        self.registry.discard(self)

    def _notify(self, image_paths: list[Path]):
        try:
            self.scan_complete.emit(self.generation, image_paths)
        except RuntimeError:
            # The receiver (and therefore the image list model) has been
            # destroyed, so there is no one to notify.
            pass


class DirectoryLoadWorker(QObject):
    """
    Count the chunks of one directory load and notify the model when the
    load is complete.

    The chunks' images are merged into the model's placeholder rows by the
    model itself (on the GUI thread), so this worker only needs to know
    when the last chunk has finished: it then emits `directory_loaded`
    (from a worker thread, delivered to the connected slot on the GUI
    thread via a queued connection) with the paths whose images failed to
    load.

    The worker also owns the load's `abandoned` flag: when a new load
    supersedes this one, the model sets it, and the load's tasks that have
    not started yet see it at the top of `run()` and do none of their work
    (see `ImageListModel.load_directory`).
    """
    # (generation, failed paths)
    directory_loaded = Signal(int, list)

    def __init__(self, generation: int, parent: QObject = None):
        super().__init__(parent)
        self.generation = generation
        self._lock = threading.Lock()
        self._pending_chunk_count = 0
        self._failed_paths: list[Path] = []
        self.abandoned = threading.Event()

    def abandon(self):
        """
        Mark the load as superseded, so that its tasks that have not
        started yet do none of their work (see `load_directory`).
        """
        self.abandoned.set()

    def chunk_started(self):
        with self._lock:
            self._pending_chunk_count += 1

    def chunk_finished(self, failed_paths: list[Path]):
        with self._lock:
            self._failed_paths.extend(failed_paths)
            self._pending_chunk_count -= 1
            is_last_chunk = self._pending_chunk_count == 0
        if is_last_chunk:
            self.directory_loaded.emit(self.generation, self._failed_paths)


class DirectoryLoadChunkTask(QObject, QRunnable):
    """
    Load the metadata (dimensions, tags, description) of one chunk of
    images on a worker thread.

    Each path yields a full `Image`, or is reported in `failed_paths` when
    it could not be loaded (the file is gone or unreadable). The model
    merges the chunk's images into the placeholder rows in place (it never
    swaps the `Image` objects, so the rows stay stable).

    When the load is superseded before the task starts, the task does none
    of the work (its worker's `abandoned` flag is set; see
    `ImageListModel.load_directory`).

    The task is added to a `registry` set and removed from it when it is
    done. The set keeps a strong reference to the task so that it is not
    garbage collected while the thread pool still references it.
    """

    # (generation, loaded images, failed paths)
    chunk_loaded = Signal(int, list, list)

    def __init__(self, generation: int, image_paths: list[Path],
                 storage: ImageStorage, worker: DirectoryLoadWorker,
                 registry: set):
        QObject.__init__(self)
        QRunnable.__init__(self)
        # The thread pool must not delete the C++ object while Python may
        # still reference it.
        self.setAutoDelete(False)
        self.generation = generation
        self.image_paths = image_paths
        self.storage = storage
        self.worker = worker
        self.registry = registry
        registry.add(self)
        worker.chunk_started()

    @Slot()
    def run(self):
        # The load was superseded while this task was still queued: the
        # model loads a different directory now, so do none of the work
        # (the generation checks would discard the result anyway).
        if self.worker.abandoned.is_set():
            self.registry.discard(self)
            return
        images: list[Image] = []
        failed_paths: list[Path] = []
        for image_path in self.image_paths:
            try:
                dimensions = get_image_dimensions(image_path)
                tags, description, content_hash = (
                    self.storage.load_image(image_path))
                images.append(Image(image_path, dimensions, tags,
                                    description, content_hash=content_hash))
            except Exception as exception:
                print(f'Failed to load {image_path}: {exception}',
                      file=sys.stderr)
                failed_paths.append(image_path)
        self._notify(images, failed_paths)
        self.registry.discard(self)

    def _notify(self, images: list[Image], failed_paths: list[Path]):
        try:
            self.chunk_loaded.emit(self.generation, images, failed_paths)
        except RuntimeError:
            # The receiver (and therefore the image list model) has been
            # destroyed, so there is no one to notify.
            pass
        try:
            self.worker.chunk_finished(failed_paths)
        except RuntimeError:
            # The worker (and therefore the image list model) has been
            # destroyed, so there is no one to notify.
            pass


@dataclass
class RefreshResult:
    """The outcome of a background directory refresh (see RefreshScanner)."""
    directory_path: Path
    added_images: list
    removed_paths: set
    # path -> {'file': (snapshot_mtime, new_mtime, dimensions,
    #              content_hash, tags, description),
    #          'caption': (snapshot_mtime, new_mtime, tags, description)}
    updates: dict


class RefreshScanner(QObject, QRunnable):
    """
    Re-scans the current directory off the main thread to detect the files
    that were added, removed or changed since the model was loaded (or last
    refreshed), then reports a diff.

    All disk I/O (directory walk, stats, resolving the tags and description
    of the changed images) happens here, in a worker thread, so refreshing
    never freezes the UI. The resulting diff is applied on the main thread by
    `ImageListModel.apply_refresh_result`, which does only fast in-memory
    work.

    The task is added to a `registry` set and removed from it when it is
    done. The set keeps a strong reference to the task so that it is not
    garbage collected while the thread pool still references it.
    """

    refresh_complete = Signal(object)

    def __init__(self, directory_path: Path, image_suffixes: list,
                 storage: ImageStorage, images: list, registry: set):
        QObject.__init__(self)
        QRunnable.__init__(self)
        # The thread pool must not delete the C++ object while Python may
        # still reference it.
        self.setAutoDelete(False)
        self.directory_path = directory_path
        self.image_suffixes = image_suffixes
        self.storage = storage
        # A copy of the model's image list (the GUI thread does only the
        # cheap `list(...)` copy): the snapshot below is built from it in
        # the worker thread, so the stat I/O never blocks the UI.
        self.images = images
        # path -> (image mtime_ns, caption mtime_ns or None) for every image
        # currently loaded; built by `run` before the scan.
        self.snapshot: dict = {}
        self.registry = registry
        registry.add(self)

    @Slot()
    def run(self):
        try:
            self.snapshot = self._take_snapshot()
            result = self._scan()
        except Exception as exception:
            # The snapshot or the scan may fail (the directory may have been
            # removed or become unreadable while scanning). Report an empty
            # (no-op) diff so the UI simply skips this refresh; the next
            # refresh will try again. (Any other error is handled the same
            # way, so refreshing never stops working — `refresh_complete`
            # must always fire, or the refresh stays blocked.)
            if not isinstance(exception, OSError):
                print(f'Failed to refresh {self.directory_path}: '
                      f'{exception}', file=sys.stderr)
            result = RefreshResult(self.directory_path, [], set(), {})
        self._notify(result)
        self.registry.discard(self)

    def _take_snapshot(self) -> dict:
        """
        For every loaded image, `(image mtime_ns, caption mtime_ns)`,
        captured now (in the worker thread, a few milliseconds after the
        refresh was requested — a change in that window is simply picked up
        by the next refresh) as the baseline the scan compares against
        after re-scanning the directory.

        The caption file's time is only recorded in text-file mode: in
        database mode the database is the source of truth for the tags and
        description, so the caption file is irrelevant (and stat'ing it
        would double the per-image cost). None when the file (or caption)
        could not be stat'ed.
        """
        snapshot: dict = {}
        text_file_mode = not self.storage.shared_content_records
        for image in self.images:
            try:
                image_mtime = image.path.stat().st_mtime_ns
            except OSError:
                image_mtime = None
            if text_file_mode:
                try:
                    caption_mtime = (image.path.with_suffix('.txt')
                                     .stat().st_mtime_ns)
                except OSError:
                    caption_mtime = None
            else:
                caption_mtime = None
            snapshot[image.path] = (image_mtime, caption_mtime)
        return snapshot

    def _notify(self, result: 'RefreshResult'):
        try:
            self.refresh_complete.emit(result)
        except RuntimeError:
            # The receiver (and therefore the image list model) has been
            # destroyed, so there is no one to notify.
            pass

    def _scan(self) -> 'RefreshResult':
        file_paths = get_file_paths(self.directory_path)
        image_paths = {path for path in file_paths
                       if path.suffix.lower() in self.image_suffixes}
        existing_paths = set(self.snapshot.keys())
        removed_paths = existing_paths - image_paths
        added_paths = sorted(image_paths - existing_paths)

        # Build full Image objects for the newly added files (read-only
        # work). `load_image` resolves the content hash (and, in database
        # mode, the stored record for it) and the tags and description.
        added_images = []
        for image_path in added_paths:
            dimensions = get_image_dimensions(image_path)
            try:
                image_path.stat()
            except OSError:
                # The file is gone or unreadable (it was deleted or moved
                # after the directory was scanned). Skip it; the next
                # refresh will pick it up if it reappears.
                continue
            tags, description, content_hash = (
                self.storage.load_image(image_path))
            added_images.append(Image(image_path, dimensions, tags,
                                      description,
                                      content_hash=content_hash))
        added_images.sort(key=lambda image: image.path)

        # Detect changes to images that already existed at snapshot time.
        updates: dict = {}
        # The database is the source of truth for the tags and description
        # in database mode, so only the image file's own time matters (and
        # stat'ing the caption file as well would double the per-image cost
        # of the snapshot). In text-file mode the caption file holds them.
        text_file_mode = not self.storage.shared_content_records
        for image_path, (snapshot_mtime, snapshot_caption_mtime) \
                in self.snapshot.items():
            if image_path in removed_paths:
                continue
            entry: dict = {}

            try:
                new_mtime = image_path.stat().st_mtime_ns
            except OSError:
                # Unreadable (it was deleted after the scan started): the
                # removal is reported above (or was already, if the file was
                # gone at the walk), so skip the change check.
                continue
            if new_mtime != snapshot_mtime:
                dimensions = get_image_dimensions(image_path)
                tags, description, content_hash = (
                    self.storage.load_image(image_path))
                entry['file'] = (snapshot_mtime, new_mtime, dimensions,
                                 content_hash, tags, description)

            if text_file_mode:
                text_file_path = image_path.with_suffix('.txt')
                try:
                    new_caption_mtime = text_file_path.stat().st_mtime_ns
                except OSError:
                    new_caption_mtime = None
                # Also catches a caption file that appeared since the
                # snapshot (its mtime was then None).
                if new_caption_mtime != snapshot_caption_mtime:
                    if new_caption_mtime is None:
                        # The caption file is gone (or unreadable).
                        tags, description = [], ''
                    else:
                        tags, description = read_caption_file(
                            text_file_path, self.storage.tag_separator)
                    entry['caption'] = (snapshot_caption_mtime,
                                        new_caption_mtime, tags,
                                        description)

            if entry:
                updates[image_path] = entry

        return RefreshResult(self.directory_path, added_images,
                             removed_paths, updates)


class BatchSaveTask(QObject, QRunnable):
    """
    Saves a batch operation's images (their tags and descriptions) off the
    GUI thread.

    `storage.save_images` (one atomic transaction in database mode, one
    caption file per image in text-file mode) runs on the save pool — a
    single thread, so the writes are serialized in schedule order and the
    last-scheduled save for an image is also the last one written for it.

    Follows the `RefreshScanner` pattern: the task is added to a
    strong-reference `registry` set (so it is not garbage collected while
    the thread pool still references it) and removed from it when it is
    done. It reports by signal, which is delivered to the GUI thread; the
    generation number lets the receiver discard the result for the images
    a newer save has superseded (see
    `ImageListModel.on_batch_save_finished`).

    The storage backends read the `Image` objects' tags and description
    when the save runs (as they do for a synchronous save); a newer edit
    scheduled while this save was in flight is saved by its own, later
    task, which runs after this one on the single save thread.
    """

    batch_save_finished = Signal(int, object, object)

    def __init__(self, generation: int, storage: ImageStorage,
                 images: list[Image], registry: set):
        QObject.__init__(self)
        QRunnable.__init__(self)
        self.generation = generation
        self.storage = storage
        self.images = images
        self.registry = registry
        # The thread pool must not delete the C++ object while Python may
        # still reference it.
        self.setAutoDelete(False)
        registry.add(self)

    @Slot()
    def run(self):
        try:
            failed = self.storage.save_images(self.images)
        except Exception as exception:
            # A backend may raise instead of reporting per-image failures
            # (see the default `ImageStorage.save_images`): in that case
            # report every image as unsaved.
            print(f'Failed to save tags for {len(self.images)} image(s): '
                  f'{exception}', file=sys.stderr)
            failed = list(self.images)
        self._notify(failed)
        self.registry.discard(self)

    def _notify(self, failed: list[Image]):
        try:
            self.batch_save_finished.emit(self.generation, self.images,
                                          failed)
        except RuntimeError:
            # The receiver (and therefore the image list model) has been
            # destroyed, so there is no one to notify.
            pass


class TokenCountTask(QObject, QRunnable):
    """
    Compute the token counts a `Token count` sort is missing, on a worker
    thread, so that the first token sort of a large directory does not
    tokenize every caption on the GUI thread (a multi-second freeze at the
    worst moment — right after a load).

    The captions to tokenize are captured on the GUI thread before the task
    starts (the task itself never reads the model's images), and the result
    is only applied when the task's generation still matches the model's, so
    a task superseded by a newer sort or a directory load is discarded.
    """
    counts_ready = Signal(int, list, list)

    def __init__(self, generation: int, tokenizer,
                 captions: list[tuple[Path, str]], registry: set):
        QObject.__init__(self)
        QRunnable.__init__(self)
        # The thread pool must not delete the C++ object while Python may
        # still reference it.
        self.setAutoDelete(False)
        self.generation = generation
        self.tokenizer = tokenizer
        self.captions = captions
        self.registry = registry
        registry.add(self)

    @Slot()
    def run(self):
        try:
            counts = []
            failed = []
            for path, caption in self.captions:
                try:
                    # Subtract 2 for the start-of-text and newline tokens.
                    count = len(self.tokenizer(caption).input_ids) - 2
                except Exception as exception:
                    # A failing tokenizer must not take the sort down with
                    # it: an uncaught exception on a QThreadPool worker
                    # aborts the process (as the sibling tasks' per-item
                    # guards protect against). The caption is reported to
                    # the model, which caches it with a zero count (like an
                    # empty caption) so the sort completes; it is
                    # recomputed when the caption changes.
                    print(f'Failed to count tokens for {path.name}: '
                          f'{exception}', file=sys.stderr)
                    failed.append((path, caption))
                    continue
                counts.append((path, caption, count))
            self._notify(counts, failed)
        finally:
            self.registry.discard(self)

    def _notify(self, counts: list[tuple[Path, str, int]],
                failed: list[tuple[Path, str]]):
        try:
            self.counts_ready.emit(self.generation, counts, failed)
        except RuntimeError:
            # The receiver (and therefore the image list model) has been
            # destroyed, so there is no one to notify.
            pass


class ImageListModel(QAbstractListModel):
    update_undo_and_redo_actions_requested = Signal()
    # Emitted on the GUI thread when a directory has finished loading and the
    # images are available.
    directory_loaded = Signal()
    # Emitted on the GUI thread when a directory load starts, after the list
    # has been reset to empty (the file paths are still being scanned, so no
    # rows exist yet).
    directory_load_started = Signal()
    # Emitted on the GUI thread when a directory load starts (True) and ends
    # (False). `directory_loaded` is emitted right after the False emission,
    # so the final state (all metadata loaded, the last thumbnail pass
    # started) is in place by the time the UI is re-enabled.
    directory_load_in_progress_changed = Signal(bool)
    # Emitted on the GUI thread as the metadata load progresses:
    # (images loaded so far, total number of images in the directory).
    directory_load_progress = Signal(int, int)
    # Emitted on the GUI thread after a background token-count computation
    # (for the `Token count` sort field, see `TokenCountTask`) has filled the
    # model's cache and `on_token_counts_ready` has re-applied the active
    # sort (synchronously, because every count is cached by then). The
    # payload is whether that re-application actually reordered the model —
    # and so reset it, clearing the view's selection. The image list uses it
    # to restore the selection it captured when the sort was requested.
    token_sort_ready = Signal(bool)

    def __init__(self, image_list_image_width: int, tag_separator: str):
        super().__init__()
        self.image_list_image_width = image_list_image_width
        self.tag_separator = tag_separator
        # Where the tags and descriptions of the loaded images are read from
        # and written to (a SQLite database or caption files next to the
        # images), based on the storage backend setting.
        self.storage = get_image_storage()
        self.images: list[Image] = []
        # The row of each loaded image (path -> row), so that a load chunk's
        # result can be merged into its placeholder row in place without
        # searching. Rebuilt when the placeholder rows are inserted and again
        # when the rows whose images failed to load are removed at the end
        # of the load (during the load the rows are stable).
        self._path_to_row: dict[Path, int] = {}
        # The directory load in progress: how many images the scan found and
        # how many of them have been loaded so far (used to emit
        # `directory_load_progress`).
        self.directory_load_total = 0
        self.directory_load_processed = 0
        # Content hash -> the rows of the loaded images sharing it, for groups
        # of two or more images only. Both storage modes detect duplicates this
        # way (by content). In database mode the storage record is keyed by the
        # image's content, so a save to one copy must be reflected in the
        # in-memory copies of the others (see `_sync_duplicate_images`); in
        # text-file mode each copy has its own caption file, so the copies are
        # never synced. Rebuilt on every directory load.
        self._duplicate_index: dict[str, list[int]] = {}
        self.undo_stack = deque(maxlen=UNDO_STACK_SIZE)
        self.redo_stack = []
        # What the most recent `add_to_undo_stack` call displaced (the oldest
        # undo entry dropped by the size limit, and the cleared redo stack), so
        # a bulk operation that ends up changing nothing can be fully undone
        # from the history. None when there is nothing to restore.
        self._last_undo_push = None
        # (old_tags, new_tags) for the image most recently updated through
        # `update_image_tags`, so the tag counter can apply that one image's
        # change incrementally instead of recounting every image (see
        # `MainWindow.on_image_data_changed`). Set right before the
        # `dataChanged` is emitted and consumed (and cleared) by that slot;
        # None when the most recent change did not come from
        # `update_image_tags`.
        self._pending_tag_delta: tuple[list[str], list[str]] | None = None
        # True when the most recent change came from
        # `update_image_description` (a description-only change, for which
        # the tag counter needs no update at all). Same lifecycle as
        # `_pending_tag_delta`.
        self._pending_description_only = False
        # (old_tags, new_tags) for each duplicate copy a save synced (see
        # `on_batch_save_finished` and `_sync_duplicate_images`; set for
        # the copies a completed batch save synced and, by
        # `update_image_tags`, for the copies a single-image save
        # refreshed), so the tag counter can be adjusted per synced copy
        # instead of recounting every image. Same lifecycle as
        # `_pending_tag_delta`: set right before the sync's `dataChanged`
        # is emitted and consumed (and cleared) by the slot; None when the
        # most recent change did not sync duplicate copies.
        self._pending_sync_deltas: (
            list[tuple[list[str], list[str]]] | None) = None
        # True only while restoring tags from the undo/redo history. Consumers
        # (e.g. the Common/Differences panel) use this to distinguish a genuine
        # new edit from a history restore, so an undone/redone tag returns to
        # its original position while a freshly added tag lands at the end.
        self.is_restoring_history = False
        # While restoring: (item being restored, its reverse item). See
        # `restore_history_tags_and_description`.
        self.restoring_history_items = None
        # The entry most recently added by `add_to_undo_stack`, until the
        # grouped tag panel has saved its tag order with it (see HistoryItem).
        self.newest_history_item = None
        # Set only while a rename-like operation reports its change: maps each
        # renamed tag to the tag(s) that replaced it, so the grouped tag panel
        # can keep the new name in the old tag's position.
        self.tag_renames: dict[str, list[str]] | None = None
        # Batch-synchronization state (see `_begin_batch_sync`,
        # `_finish_batch_rows` and `_sync_duplicate_images`). While a batch
        # operation (e.g. `rename_tags`) saves its images in a loop,
        # `_sync_duplicate_images` records the refreshed duplicate copies here
        # instead of emitting a `dataChanged` for each; the operation then
        # emits one combined `dataChanged` (and thus one tag recount) instead
        # of one per touched duplicate group.
        self._batch_depth = 0
        self._deferred_sync_rows: list[int] = []
        self.proxy_image_list_model = None
        self.image_list_selection_model = None
        # Thumbnails are generated on background threads so that image
        # decoding never blocks the GUI thread (which made scrolling the
        # image list slow with many images).
        self.thumbnail_worker = ThumbnailGenerationWorker(self)
        self.thumbnail_worker.thumbnail_ready.connect(self.thumbnail_ready)
        self.thumbnail_thread_pool = QThreadPool(self)
        self.thumbnail_thread_pool.setMaxThreadCount(
            min(8, os.cpu_count() or 4))
        # Directory contents are loaded on background threads.
        self.directory_load_thread_pool = QThreadPool(self)
        self.directory_load_thread_pool.setMaxThreadCount(
            min(8, os.cpu_count() or 4))
        # Batch saves (a batch operation's tags/description writes) run on
        # a single-threaded pool, off the GUI thread: the writes are
        # serialized (disk order = schedule order) and the GUI thread is
        # never blocked by them (see `write_images_tags_to_disk`). Unlike
        # the read-only pools above, a save that is dropped or left
        # unfinished at exit leaves that image's tags stale on disk, so
        # `wait_for_pending_work` handles it separately.
        self.save_thread_pool = QThreadPool(self)
        self.save_thread_pool.setMaxThreadCount(1)
        # Strong references to running/queued save tasks (each task removes
        # itself from the set when it is done); `wait_for_pending_work`
        # reports the tasks still here at exit as unsaved.
        self._save_tasks: set = set()
        # Bumped for each scheduled batch save (see
        # `_schedule_batch_save`).
        self._save_generation = 0
        # id(image) -> the generation of the newest save scheduled for that
        # image (see `_schedule_batch_save` / `on_batch_save_finished`): a
        # save that completes after a newer one was scheduled for the same
        # image must not apply its result for that image. A save's stamps
        # are dropped when that save completes, so the dict does not grow
        # without bound over a session.
        self._image_save_generation: dict[int, int] = {}
        self.directory_load_worker = None
        # Incremented for each directory load. Used to discard the results of
        # loads that are superseded by a newer load.
        self.directory_load_generation = 0
        # Incremented for each thumbnail generation pass. Used to discard the
        # results of passes that are superseded by a newer directory load.
        self.thumbnail_generation = 0
        # Strong references to running tasks so that they are not garbage
        # collected while the thread pools still reference them.
        self._running_tasks: set = set()
        # The token counter (see `MainWindow`), set after construction via
        # `set_tokenizer` (the model is built before the tokenizer). Used by
        # the `Token count` sort field; None until set (the field then
        # compares every image as zero, like the `tokens:` filter before the
        # tokenizer is available).
        self.tokenizer = None
        # (caption text, count) per image path for the `Token count` sort
        # field. The stored text lets a re-sort detect the entries whose tags
        # changed since (and recompute just those) without any invalidation at
        # the edit sites; cleared on a directory load (the paths are gone).
        self._token_counts: dict[Path, tuple[str, int]] = {}
        # Incremented for each token-count sort task and by `load_directory`;
        # a task that completes after a newer one started (or a load) is
        # discarded.
        self._token_sort_generation = 0
        # The on-disk thumbnail cache may hold entries from earlier sessions
        # (see `thumbnail_cache.py`); evict the least recently used ones
        # past the configured size limit, on a background thread so the
        # startup does not block on it.
        self.thumbnail_thread_pool.start(ThumbnailCacheEvictionTask(
            get_max_cache_bytes(), self._running_tasks))
        # When the application is about to quit, give the background tasks a
        # bounded chance to finish so that the thread pools are not destroyed
        # while worker threads are still running tasks (which makes Qt report
        # worker-thread exceptions, and can even abort the process).
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.wait_for_pending_work)

    def rowCount(self, parent=None) -> int:
        return len(self.images)

    def path_to_row(self, path: Path) -> int | None:
        """The row of the loaded image at `path` (the image list widget's
        "Sort by" reorder restores the selection through it), or None when
        the image is not loaded."""
        return self._path_to_row.get(path)

    def data(self, index, role=None) -> Image | str | QIcon | QSize:
        # The index may be invalid or point past the end of `self.images`:
        # the selection model and the proxy can briefly hold an index that
        # was valid before a directory load reset the list (the load runs on
        # background threads, so the reset and the deferred view re-syncs
        # interleave). `data()` is a virtual called from C++, so it must
        # never raise -- a Python exception escaping it aborts the process
        # (a segfault). Callers already treat a `None` result as "no image"
        # (e.g. `ImageTagsEditor.load_image_tags`), so return `None` for a
        # bad index instead of indexing the list.
        if index is None or not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self.images):
            return None
        image = self.images[row]
        if role == Qt.ItemDataRole.UserRole:
            return image
        if role == Qt.ItemDataRole.DisplayRole:
            # The text shown next to the thumbnail in the image list.
            text = image.path.name
            if image.tags:
                caption = self.tag_separator.join(image.tags)
                text += f'\n{caption}'
            return text
        if role == Qt.ItemDataRole.ToolTipRole:
            # The full file name and tag list, for when the image list
            # delegate only shows a truncated preview.
            text = image.path.name
            if image.tags:
                text += f'\n{self.tag_separator.join(image.tags)}'
            if image.duplicate_count > 1:
                text += (f'\nDuplicate: {image.duplicate_position} of '
                         f'{image.duplicate_count} files have '
                         f'identical content')
            return text
        if role == Qt.ItemDataRole.DecorationRole:
            # The thumbnail, if it has been generated yet. Thumbnails are
            # generated on background threads (see
            # `start_thumbnail_generation`), so `data()` never blocks the GUI
            # thread on image decoding.
            return image.thumbnail
        if role == Qt.ItemDataRole.SizeHintRole:
            if image.thumbnail:
                return image.thumbnail.availableSizes()[0]
            dimensions = image.dimensions
            if not dimensions:
                return QSize(self.image_list_image_width,
                             self.image_list_image_width)
            width, height = dimensions
            # Scale the dimensions to the image width.
            return QSize(self.image_list_image_width,
                         int(self.image_list_image_width * height / width))

    def load_directory(self, directory_path: Path):
        """
        Load the images in a directory.

        The walk and the metadata load happen on background threads so that
        the GUI thread stays responsive. The file paths are scanned on a
        worker thread first, and once they are known the list is filled with
        one placeholder row per image (the file name only, no thumbnail,
        tags or description). The remaining metadata is then loaded in
        chunks on worker threads and merged into the placeholder rows in
        place, updating the list row by row as the chunks complete. When the
        load is complete, `directory_loaded` is emitted on the GUI thread.
        """
        # The view now shows an empty list until the load is complete.
        self.beginResetModel()
        self.images.clear()
        self._duplicate_index = {}
        self._path_to_row = {}
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._last_undo_push = None
        self.endResetModel()
        self.update_undo_and_redo_actions_requested.emit()
        # Discard the results of any in-flight thumbnail generation pass.
        self.thumbnail_generation += 1
        self.directory_load_generation += 1
        # A new directory replaces the images: the token-count cache is for
        # the old paths, and any in-flight token-count task (which was started
        # for the previous list) is superseded.
        self._token_counts.clear()
        self._token_sort_generation += 1
        generation = self.directory_load_generation
        # Abandon the load this one supersedes: its tasks that have not
        # started yet see the flag at the top of run() and do none of their
        # work (the generation checks discard their results anyway), and
        # every task that runs removes itself from the registry, so nothing
        # leaks. The pool must not be cleared instead: a cleared task never
        # runs and would never remove itself from the registry.
        if self.directory_load_worker is not None:
            self.directory_load_worker.abandon()
        # This load supersedes any previous one (whose result will be
        # discarded by the generation check): the worker is set as soon as
        # the load starts, so refreshes (and edits) are blocked while the
        # walk and the metadata load are in flight.
        worker = DirectoryLoadWorker(generation, self)
        self.directory_load_worker = worker
        worker.directory_loaded.connect(self.on_directory_loaded)
        self.directory_load_in_progress_changed.emit(True)
        self.directory_load_started.emit()
        scan_task = DirectoryScanTask(
            directory_path, get_image_suffixes(), generation, worker,
            self._running_tasks)
        scan_task.scan_complete.connect(self.on_directory_scan_finished)
        self.directory_load_thread_pool.start(scan_task)

    @Slot(int, list)
    def on_directory_scan_finished(self, generation: int,
                                   image_paths: list[Path]):
        """
        The directory walk is done (see `DirectoryScanTask`). Runs on the
        GUI thread: insert one placeholder row per image, then start the
        tasks that load the remaining metadata in chunks.
        """
        # The load has been superseded by a newer load.
        if generation != self.directory_load_generation:
            return
        total = len(image_paths)
        if total == 0:
            # There are no images to load: the load is over.
            self.directory_load_worker = None
            self.directory_load_in_progress_changed.emit(False)
            self.directory_loaded.emit()
            return
        self.directory_load_total = total
        self.directory_load_processed = 0
        # One placeholder row per image, in the scan's sorted order: from
        # now on the rows are stable for the rest of the load (the load
        # never has to sort or reorder the list; the user's sort, if it is
        # not the default Path/Ascending one the scan produces, is applied
        # once at the end, in `on_directory_loaded`).
        self.beginInsertRows(QModelIndex(), 0, total - 1)
        self.images = [Image(path, None, [], '') for path in image_paths]
        self.endInsertRows()
        self._path_to_row = {image.path: row
                             for row, image in enumerate(self.images)}
        self.directory_load_progress.emit(0, total)
        worker = self.directory_load_worker
        # Create all tasks (which increments the worker's pending-task count)
        # before starting any of them. If tasks were started as they were
        # created, a fast task could finish and trigger the "last task" check
        # before the remaining tasks were even counted, causing
        # `directory_loaded` to be emitted (partially) more than once.
        tasks = []
        for start in range(0, total, DIRECTORY_LOAD_CHUNK_SIZE):
            task = DirectoryLoadChunkTask(
                generation,
                image_paths[start:start + DIRECTORY_LOAD_CHUNK_SIZE],
                self.storage, worker, self._running_tasks)
            task.chunk_loaded.connect(self.on_directory_chunk_loaded)
            tasks.append(task)
        for task in tasks:
            self.directory_load_thread_pool.start(task)

    @Slot(int, list, list)
    def on_directory_chunk_loaded(self, generation: int, images: list[Image],
                                  failed_paths: list[Path]):
        """
        Merge one chunk's loaded images into the placeholder rows. Runs on
        the GUI thread.

        The placeholder `Image` objects are updated in place (never replaced),
        so the rows stay stable and in-flight thumbnail tasks keep pointing
        at the right images.
        """
        # The load has been superseded by a newer load.
        if generation != self.directory_load_generation:
            return
        changed_rows = []
        for image in images:
            row = self._path_to_row.get(image.path)
            if row is None:
                continue
            placeholder = self.images[row]
            if (placeholder.dimensions != image.dimensions
                    or placeholder.tags != image.tags
                    or placeholder.description != image.description
                    or placeholder.content_hash != image.content_hash):
                placeholder.dimensions = image.dimensions
                placeholder.tags = image.tags
                placeholder.description = image.description
                placeholder.content_hash = image.content_hash
                changed_rows.append(row)
            # Record the duplicate group the image now belongs to. The index
            # is provisional while the load is in flight (chunks finish in
            # arbitrary order): it is rebuilt at the end of the load, which
            # fixes the group positions to the final row order and the size
            # of the members that were not re-stamped while the group grew.
            # (Re-stamping every member on each addition would be quadratic
            # in the group size, so mid-load a badge shows the group size at
            # the time it was last updated.) Each path is loaded exactly
            # once, so a row is appended to its group at most once.
            if image.content_hash:
                rows = self._duplicate_index.setdefault(image.content_hash,
                                                        [])
                rows.append(row)
                if len(rows) == 2:
                    # The group just became a duplicate group: make the
                    # duplicate indicator (tooltip, `n/k` badge) visible on
                    # the two members.
                    for position, member_row in enumerate(rows, start=1):
                        member = self.images[member_row]
                        member.duplicate_count = len(rows)
                        member.duplicate_position = position
                        changed_rows.append(member_row)
                elif len(rows) > 2:
                    # A later member of a group that is still growing: stamp
                    # only the new member (the other members are corrected
                    # when the load completes).
                    placeholder.duplicate_count = len(rows)
                    placeholder.duplicate_position = len(rows)
                    changed_rows.append(row)
        # One combined `dataChanged` over the changed rows (the rows are
        # stable during the load, and a range that spans a few extra
        # unchanged rows is cheaper than one signal per row).
        if changed_rows:
            changed_rows.sort()
            self.dataChanged.emit(self.index(changed_rows[0]),
                                  self.index(changed_rows[-1]))
        # Now that the chunk's images have their content hashes, start
        # generating the thumbnails the chunk made possible.
        chunk_rows = [self._path_to_row[image.path] for image in images
                      if image.path in self._path_to_row]
        self.start_thumbnail_generation_for_rows(chunk_rows)
        self.directory_load_processed += len(images) + len(failed_paths)
        self.directory_load_progress.emit(self.directory_load_processed,
                                          self.directory_load_total)

    @Slot(int, list)
    def on_directory_loaded(self, generation: int,
                            failed_paths: list[Path]):
        """
        Complete a directory load: remove the rows whose images failed to
        load and finalize the duplicate groups. Runs on the GUI thread,
        after every chunk of the load has been merged (the worker emits
        `directory_loaded` only after the last chunk's `chunk_finished`
        call, and each chunk posts its `chunk_loaded` signal before
        calling it, so all the merges have been delivered by then).
        """
        # The load has been superseded by a newer load.
        if generation != self.directory_load_generation:
            return
        if failed_paths:
            # Remove the rows whose images failed to load (the file was
            # removed or is unreadable), from the bottom up so that a
            # removal does not shift the rows that are still to be removed.
            failed_rows = sorted((self._path_to_row[path]
                                  for path in failed_paths
                                  if path in self._path_to_row),
                                 reverse=True)
            for row in failed_rows:
                self.beginRemoveRows(QModelIndex(), row, row)
                del self.images[row]
                self.endRemoveRows()
        # The removals shifted the rows: discard the in-flight thumbnail
        # tasks (their row numbers are stale), then rebuild the path -> row
        # map around the surviving rows.
        self.thumbnail_generation += 1
        self._path_to_row = {image.path: row
                             for row, image in enumerate(self.images)}
        # Apply the user's sort (see `sort_images`): the scan produced the
        # default Path/Ascending order, which a non-default sort replaces.
        # The rows are stable up to here (the chunk merges are in place), so
        # a reorder is one final reset; the duplicate positions fixed below
        # then follow the final row order.
        reordered = self._sort_loaded_images()
        # The duplicate groups are now complete: reset the flags of the
        # images that turned out to be unique and fix the group positions to
        # the final row order (the sort already rebuilt the index when it
        # reordered the rows, so it is rebuilt here only otherwise). The
        # flags are captured after that, so the rows reported changed below
        # are the ones whose flags changed while the load was in flight
        # (after a reorder there are none: the reset already re-drew every
        # row with the final flags).
        old_flags = {id(image): (image.duplicate_count,
                                 image.duplicate_position)
                     for image in self.images}
        if not reordered:
            self._build_duplicate_index()
        changed_rows = [row for row, image in enumerate(self.images)
                        if (image.duplicate_count,
                            image.duplicate_position)
                        != old_flags[id(image)]]
        # One combined `dataChanged` over the changed rows (a range that
        # spans a few extra unchanged rows is cheaper than one signal per
        # row).
        if changed_rows:
            self.dataChanged.emit(self.index(changed_rows[0]),
                                  self.index(changed_rows[-1]))
        # Persist the derived data the load computed (for example the
        # SQLite storage's buffered hash-cache rows). Safe here: this runs
        # on the GUI thread after every worker task of this load has
        # finished, and the backends implement it best-effort.
        self.storage.flush_hash_cache()
        # The load is over: a directory refresh is allowed to start again
        # (it is blocked while `directory_load_worker` is set), and the
        # editing affordances are re-enabled. The `dataChanged` emissions
        # above must happen before the flag is cleared, so they take the
        # load-in-progress path in the tag counter's `dataChanged` handler
        # (the single full recount happens in the `directory_loaded`
        # receiver).
        self.directory_load_worker = None
        self.directory_load_in_progress_changed.emit(False)
        self.directory_loaded.emit()
        if not reordered:
            # The load's sort reordered the rows: `_reorder_images` already
            # started a full thumbnail pass for exactly these rows (all of
            # them lack a thumbnail, and nothing can complete a task in
            # between — the `thumbnail_ready` deliveries are queued behind
            # this still-running slot), so a pass here would only re-decode
            # every image.
            self.start_thumbnail_generation()

    def set_tokenizer(self, tokenizer) -> None:
        """Set the token counter used by the `Token count` sort field (set
        by `MainWindow`, where it is constructed once for the `tokens:`
        filter, the tag editor's counter and the model). Until it is set,
        the field counts every image as zero, like the `tokens:` filter
        before the tokenizer is available."""
        self.tokenizer = tokenizer

    def _current_sort(self) -> tuple[ImageListSortBy, SortOrder]:
        """The sort the image list should be in, from the persisted
        `image_list_sort_by` / `image_list_sort_order` settings (a stored
        value with no matching enum member falls back to the default, like
        the Find Duplicates dialog's mode combo)."""
        settings = get_settings()
        sort_by = settings.value(
            'image_list_sort_by',
            defaultValue=DEFAULT_SETTINGS['image_list_sort_by'], type=str)
        try:
            sort_by = ImageListSortBy(sort_by)
        except ValueError:
            sort_by = ImageListSortBy.PATH
        sort_order = settings.value(
            'image_list_sort_order',
            defaultValue=DEFAULT_SETTINGS['image_list_sort_order'], type=str)
        try:
            sort_order = SortOrder(sort_order)
        except ValueError:
            sort_order = SortOrder.ASCENDING
        return sort_by, sort_order

    def _stale_token_captions(self) -> list[tuple[Path, str]]:
        """The (path, caption text) pairs whose token count the `Token
        count` sort field does not have yet: never computed, or computed
        for a different tag list. The cache entry stores the caption text
        it was computed from, so a re-sort detects the changed entries
        without any invalidation at the tag edit sites."""
        stale = []
        for image in self.images:
            cached = self._token_counts.get(image.path)
            caption = self.tag_separator.join(image.tags)
            if cached is None or cached[0] != caption:
                stale.append((image.path, caption))
        return stale

    def _start_token_count_task_if_needed(self) -> bool:
        """Start the background computation of the token counts a `Token
        count` sort is missing (see `TokenCountTask`). Returns True when
        the sort must wait for the task: it is then applied by
        `on_token_counts_ready`, which emits `token_sort_ready`."""
        if self.tokenizer is None:
            return False
        stale_captions = self._stale_token_captions()
        if not stale_captions:
            return False
        self._token_sort_generation += 1
        task = TokenCountTask(self._token_sort_generation, self.tokenizer,
                              stale_captions, self._running_tasks)
        task.counts_ready.connect(self.on_token_counts_ready)
        self.directory_load_thread_pool.start(task)
        return True

    @Slot(int, list, list)
    def on_token_counts_ready(self, generation: int,
                              counts: list[tuple[Path, str, int]],
                              failed: list[tuple[Path, str]]):
        # The task was superseded by a newer token-count task or a
        # directory load: its counts belong to a list that is gone.
        if generation != self._token_sort_generation:
            return
        for path, caption, count in counts:
            self._token_counts[path] = (caption, count)
        # The captions the tokenizer refused are cached with a zero count
        # (like an empty caption) so the sort completes instead of
        # re-requesting the same captions in a loop; they are recomputed
        # when the caption changes (the cache keys the count by the
        # caption text).
        for path, caption in failed:
            self._token_counts[path] = (caption, 0)
        # The counts the sort was waiting for are cached now: apply the
        # sort (whatever field is active; with the token field active every
        # count is cached, so it runs synchronously) and tell the image
        # list whether the re-application reordered the model — it restores
        # the selection it captured when the sort was requested
        # (unconditionally when the reorder reset the model and cleared the
        # view's selection).
        reordered = self.sort_images()
        self.token_sort_ready.emit(reordered)

    def _build_sort_key(self, sort_by: ImageListSortBy):
        """Return the key function of one `sort_images` pass.

        The keys compare case-sensitively, and the path is the tie-break of
        every field (two loaded images always have different paths), so the
        order is total. The file fields read one `os.stat` per path for the
        duration of the pass (memoized; a path that cannot be stat'ed
        sorts as the oldest / smallest file).
        """
        file_stat_by_path: dict[Path, os.stat_result | None] = {}

        def get_file_stat(image: Image) -> os.stat_result | None:
            file_stat = file_stat_by_path.get(image.path)
            if file_stat is not None:
                return file_stat
            try:
                file_stat = image.path.stat()
            except OSError:
                file_stat = None
            file_stat_by_path[image.path] = file_stat
            return file_stat

        def get_sort_key(image: Image):
            if sort_by is ImageListSortBy.PATH:
                # The `Path` itself: `sorted()` compares paths by their
                # parts, which is exactly the order the directory scan
                # produces (the default sort's fast path relies on the
                # identity).
                primary_sort = image.path
            elif sort_by is ImageListSortBy.NAME:
                primary_sort = image.path.name
            elif sort_by is ImageListSortBy.MODIFIED_TIME:
                file_stat = get_file_stat(image)
                primary_sort = file_stat.st_mtime_ns if file_stat else 0
            elif sort_by is ImageListSortBy.CREATED_TIME:
                # `st_ctime` is the creation time on Windows, but the
                # inode-change time on Linux (a copied file shows the copy
                # time, not its origin).
                file_stat = get_file_stat(image)
                primary_sort = file_stat.st_ctime_ns if file_stat else 0
            elif sort_by is ImageListSortBy.FILE_SIZE:
                file_stat = get_file_stat(image)
                primary_sort = file_stat.st_size if file_stat else 0
            elif sort_by is ImageListSortBy.RESOLUTION:
                if image.dimensions:
                    width, height = image.dimensions
                    primary_sort = width * height
                else:
                    primary_sort = 0
            elif sort_by is ImageListSortBy.TAG_COUNT:
                primary_sort = len(image.tags)
            elif sort_by is ImageListSortBy.TOKEN_COUNT:
                cached = self._token_counts.get(image.path)
                primary_sort = cached[1] if cached else 0
            else:  # ImageListSortBy.DESCRIPTION_LENGTH
                primary_sort = len(image.description)
            return primary_sort, image.path

        return get_sort_key

    def sort_images(self) -> bool:
        """
        Sort the loaded images by the persisted `image_list_sort_by` /
        `image_list_sort_order` settings (the image list's "Sort by" combo
        and order button).

        Returns True when the rows were actually reordered (the model was
        reset, the position-based undo/redo history cleared, and the
        duplicate positions re-fixed), so that the caller can restore the
        selection it remembers. A `Token count` sort whose counts are not
        all cached yet starts the computation on a worker thread and
        returns False; the sort is then applied by
        `on_token_counts_ready`, which emits `token_sort_ready`.

        A directory load applies the same sort itself in
        `on_directory_loaded` (skipping it entirely for the default
        Path/Ascending order, which the scan produces), so a sort while a
        load is in flight is discarded.
        """
        if self.directory_load_worker is not None or len(self.images) <= 1:
            return False
        sort_by, sort_order = self._current_sort()
        if sort_by is ImageListSortBy.TOKEN_COUNT:
            if self._start_token_count_task_if_needed():
                return False
        return self._reorder_images(sort_by, sort_order)

    def _sort_loaded_images(self) -> bool:
        """Apply the persisted sort to the freshly loaded list (see
        `sort_images`). Called from `on_directory_loaded`, where the rows
        are stable and the load is still in progress, so the
        load-in-progress guard of `sort_images` does not apply. For the
        default Path/Ascending order the scan already produced exactly the
        sort order (its `sorted()` over `Path` objects is what the `Path`
        key compares), so it skips the whole sort pass: no keys, no
        `sorted()` call, no identity check, no reset."""
        if len(self.images) <= 1:
            return False
        sort_by, sort_order = self._current_sort()
        if (sort_by is ImageListSortBy.PATH
                and sort_order is SortOrder.ASCENDING):
            return False
        if sort_by is ImageListSortBy.TOKEN_COUNT:
            if self._start_token_count_task_if_needed():
                return False
        return self._reorder_images(sort_by, sort_order)

    def _reorder_images(self, sort_by: ImageListSortBy,
                        sort_order: SortOrder) -> bool:
        """Reorder `self.images` by `sort_by` / `sort_order` with one
        model reset. Returns True when the order actually changed."""
        get_sort_key = self._build_sort_key(sort_by)
        sorted_images = sorted(self.images, key=get_sort_key,
                               reverse=(sort_order is SortOrder.DESCENDING))
        # The no-op check compares identities, not values: it is cheaper
        # than a field-wise `Image` comparison, and it stays correct if
        # `Image`'s compared fields ever change (the paths are unique among
        # the loaded images, so the two would say the same today).
        if all(current is reordered
               for current, reordered in zip(self.images, sorted_images)):
            return False
        # The undo/redo history stores the images' tags and descriptions by
        # row position (see `HistoryItem`), which a reorder invalidates:
        # clear it, exactly as a directory load or a refresh does.
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._last_undo_push = None
        self.newest_history_item = None
        self.beginResetModel()
        self.images = sorted_images
        # The duplicate positions (the `n/k` badges) follow the list
        # order: fix them inside the reset so the re-laid-out rows are
        # drawn with the final positions.
        self._build_duplicate_index()
        self.endResetModel()
        self._path_to_row = {image.path: row
                             for row, image in enumerate(self.images)}
        # The in-flight thumbnail tasks are keyed by row: their row
        # numbers are stale. Discard that pass (the generation bump) and
        # restart the generation for the rows that still lack a
        # thumbnail — `data()` DecorationRole is not lazy, so a row whose
        # thumbnail had not finished generating at sort time would never
        # get one otherwise (and a refresh's full pass, started just
        # before a re-sort, would be invalidated without being restarted).
        self.start_thumbnail_generation()
        self.update_undo_and_redo_actions_requested.emit()
        return True

    def _build_duplicate_index(self):
        """
        Map each content hash to the rows of the loaded images that share it,
        keeping only groups of two or more images, and record the group size
        and each member's 1-based position in it on the image
        (`Image.duplicate_count` and `Image.duplicate_position`; both 0 for
        unique or unhashed images).

        In database mode a record is keyed by the image's content, so a group
        of two or more files is a set of duplicates sharing one record. The
        position follows the list order (the scan's path order, or the
        user's sort when one is active, see `sort_images`).
        """
        rows_by_hash: dict[str, list[int]] = {}
        for row, image in enumerate(self.images):
            if image.content_hash:
                rows_by_hash.setdefault(image.content_hash, []).append(row)
        self._duplicate_index = {content_hash: rows
                                 for content_hash, rows
                                 in rows_by_hash.items()
                                 if len(rows) > 1}
        for image in self.images:
            image.duplicate_count = 0
            image.duplicate_position = 0
        for rows in self._duplicate_index.values():
            for position, row in enumerate(rows, start=1):
                image = self.images[row]
                image.duplicate_count = len(rows)
                image.duplicate_position = position

    def apply_refresh_result(self, result: 'RefreshResult') -> tuple[bool, list]:
        """
        Apply a `RefreshResult` (see `RefreshScanner`) to the loaded images.
        Runs on the GUI thread; it does only in-memory work (the disk I/O was
        done by the scanner on a worker thread).

        The diff is applied with the model's row-removal and row-insertion
        signals so that the proxy model (and the view) stays in sync.

        Returns `(structure_changed, changed_rows)`: whether rows were added
        or removed or an image's content changed (so the thumbnails must be
        regenerated), and the rows of the images whose data changed. The
        position-based undo/redo history is cleared whenever the structure,
        a file's content, or (in text-file mode) a caption file changed.
        """
        # A directory load is in progress (see
        # `MainWindow.on_refresh_complete`): it replaces the whole list, so
        # the diff must not be applied against it.
        if self.directory_load_worker is not None:
            return (False, [])
        structure_changed = False
        content_changed = False
        caption_changed = False
        changed_rows = []

        # Removals: files that are gone from disk.
        if result.removed_paths:
            rows_to_remove = [row for row, image in enumerate(self.images)
                              if image.path in result.removed_paths]
            for row in sorted(rows_to_remove, reverse=True):
                self.beginRemoveRows(QModelIndex(), row, row)
                del self.images[row]
                self.endRemoveRows()
            if rows_to_remove:
                structure_changed = True
            # The removed files' hash-cache rows are stale (the files are
            # gone): drop them. A file re-created at the same path has a new
            # ctime, so it would miss the cache and be re-hashed anyway; this
            # is for tidiness.
            self.storage.prune_hash_cache(result.removed_paths)
            # The removed images' cached token counts are for paths that are
            # gone: drop them (a re-created file's tags may differ, and the
            # cache entry's stored text detects that when it reappears).
            for image_path in result.removed_paths:
                self._token_counts.pop(image_path, None)

        # Additions: files that newly appeared. Append them as one batch,
        # in the scanner's path-sorted order (one row insertion instead of
        # one per image, each of which would make the proxy model and the
        # view process an insertion on its own). With the default
        # Path/Ascending sort the appended files stay at the end of the
        # list until the user re-sorts (see `sort_images`); with any other
        # active sort the caller re-applies it, which puts the new rows
        # where the sort puts them.
        if result.added_images:
            existing_paths = {image.path for image in self.images}
            new_images = [image for image in result.added_images
                          if image.path not in existing_paths]
            if new_images:
                structure_changed = True
                first_row = len(self.images)
                self.beginInsertRows(QModelIndex(), first_row,
                                     first_row + len(new_images) - 1)
                self.images.extend(new_images)
                self.endInsertRows()
        # The removals and additions shifted the rows: rebuild the path ->
        # row map (the updates below and consumers such as the image list
        # widget's selection restore look rows up through it). Updates alone
        # do not shift rows, so a refresh without them keeps the map as it
        # is — rebuilding it is an O(n) pass every refresh.
        if structure_changed:
            self._path_to_row = {image.path: row
                                 for row, image in enumerate(self.images)}

        # Updates: files whose content (and, in text-file mode, whose
        # caption file) changed on disk.
        if result.updates:
            for image_path, entry in result.updates.items():
                row = self._path_to_row.get(image_path)
                if row is None:
                    continue
                image = self.images[row]
                if 'file' in entry:
                    (_, new_mtime, dimensions, content_hash, tags,
                     description) = entry['file']
                    if dimensions is not None:
                        image.dimensions = dimensions
                    if (content_hash is not None
                            and content_hash != image.content_hash):
                        # The file's content changed (it now has a different
                        # hash), so the in-memory tags and description belong
                        # to the old content: adopt the record the storage
                        # read for the new content (in database mode, the
                        # record stored for that content, or the caption file
                        # imported for it). When the hash is the same, the
                        # in-memory values are kept -- they are at least as
                        # fresh (a save that failed to reach the storage must
                        # not be reverted by a storage read).
                        image.tags = tags
                        image.description = description
                        image.content_hash = content_hash
                        # The old thumbnail is for the old content.
                        image.thumbnail = None
                        content_changed = True
                    changed_rows.append(row)
                if 'caption' in entry:
                    (snapshot_caption_mtime, new_caption_mtime, tags,
                     description) = entry['caption']
                    if new_caption_mtime is not None:
                        try:
                            current_caption_mtime = (
                                image.path.with_suffix('.txt')
                                .stat().st_mtime_ns)
                        except OSError:
                            current_caption_mtime = None
                        if (current_caption_mtime is not None
                                and current_caption_mtime
                                != new_caption_mtime):
                            # The caption changed again between the scan (on
                            # a worker thread) and now (e.g. an edit saved
                            # while the scan was running): the scan's read is
                            # stale, so re-read the current content.
                            tags, description = read_caption_file(
                                image.path, self.tag_separator)
                    if (not tags and not description
                            and (image.tags or image.description)):
                        # The scan read this caption as empty (the file may
                        # have been deleted, or it may have been in the
                        # instant it is rewritten). Before letting an empty
                        # read replace a caption that currently has content,
                        # re-read the file synchronously here (on the GUI
                        # thread) to confirm it is really empty. This never
                        # blocks a genuinely emptied or deleted file (an
                        # intentional clear still applies); it only rejects
                        # the transient empty read that would otherwise wipe
                        # a saved caption.
                        reread_tags, reread_description = read_caption_file(
                            image.path, self.tag_separator)
                        if reread_tags or reread_description:
                            tags = reread_tags
                            description = reread_description
                    if (tags != image.tags
                            or description != image.description):
                        image.tags = tags
                        image.description = description
                        # An external caption edit replaced the in-memory
                        # tags and description: the position-based
                        # undo/redo history (which would restore the old
                        # values and persist them, overwriting the edit) is
                        # stale now (text-file mode only — the scanner
                        # reports captions there). An mtime change with
                        # unchanged content (a touch) is not an edit: the
                        # in-memory values are still the truth, and the
                        # history and the tag counter stay as they are.
                        caption_changed = True
                        changed_rows.append(row)

        if structure_changed or content_changed or caption_changed:
            # The duplicate groups may have changed (files removed, added, or
            # content replaced): rebuild the index and record the rows whose
            # (duplicate_count, duplicate_position) changed.
            previous_flags = {id(image): (image.duplicate_count,
                                          image.duplicate_position)
                              for image in self.images}
            self._build_duplicate_index()
            for row, image in enumerate(self.images):
                if (image.duplicate_count, image.duplicate_position) \
                        != previous_flags[id(image)]:
                    changed_rows.append(row)
            # The list's structure (or the content of a file, or the
            # caption of an image in text-file mode) changed, so the
            # position-based undo/redo history no longer refers to the
            # same images and contents: clear it, exactly as a directory
            # load does.
            self.undo_stack.clear()
            self.redo_stack.clear()
            self._last_undo_push = None
            self.newest_history_item = None
            self.update_undo_and_redo_actions_requested.emit()

        if changed_rows:
            # One combined `dataChanged` over all changed rows. The
            # `on_image_data_changed` handler sees no pending flags (this did
            # not come from a single-image update) and recounts the tags of
            # all images and drops the cached database tag names.
            first_row = min(changed_rows)
            last_row = max(changed_rows)
            self.dataChanged.emit(self.index(first_row),
                                  self.index(last_row))
        # Write the hash-cache rows the scanner's `load_image` calls queued
        # (and any rows a still-running load queued): the buffer is drained
        # best-effort, and this is a no-op when it is empty.
        self.storage.flush_hash_cache()

        if structure_changed or content_changed:
            # Rows were added or removed, or a file's content was replaced,
            # so the in-flight thumbnail tasks may reference stale rows (or
            # stale content): discard them and (re)generate the thumbnails
            # that are missing.
            self.start_thumbnail_generation()
        elif changed_rows:
            # Only tags and descriptions changed: the existing thumbnails are
            # still valid, so generate only the ones that are missing.
            self.start_thumbnail_generation_for_rows(changed_rows)
        # A content replacement counts as a structure change (see the
        # docstring): the caller's "structure changed and no rows changed"
        # check still identifies the pure add/remove case, because a content
        # change always reports its row in `changed_rows`.
        return structure_changed or content_changed, changed_rows

    def start_thumbnail_generation(self):
        """Start generating thumbnails for every loaded image, on background
        threads."""
        # Discard the results of any in-flight generation pass: its tasks may
        # reference rows that no longer exist (or stale content) after a
        # structural change or a content replacement.
        self.thumbnail_generation += 1
        self.start_thumbnail_generation_for_rows(range(len(self.images)))

    def start_thumbnail_generation_for_rows(self, rows):
        """Start generating thumbnails for the given rows, on background
        threads, using the current generation (it does not bump it: in-flight
        tasks keep their results valid). Rows that already have a thumbnail
        (or no longer exist) are skipped."""
        generation = self.thumbnail_generation
        count = len(self.images)
        for row in rows:
            if row < 0 or row >= count:
                continue
            image = self.images[row]
            if image.thumbnail is not None:
                continue
            task = ThumbnailGenerationTask(
                row, image.path, self.image_list_image_width, generation,
                self.thumbnail_worker, self._running_tasks,
                image.content_hash)
            self.thumbnail_thread_pool.start(task)

    @Slot(int, QImage, int)
    def thumbnail_ready(self, row: int, image: QImage, generation: int):
        """Receive a generated thumbnail. Runs on the GUI thread."""
        # The pass has been superseded by a newer directory load, or the
        # image is no longer in the model.
        if generation != self.thumbnail_generation or row >= len(self.images):
            return
        image_model_image = self.images[row]
        if image_model_image.thumbnail is not None or image.isNull():
            return
        image_model_image.thumbnail = QIcon(QPixmap.fromImage(image))
        index = self.index(row, 0)
        self.dataChanged.emit(index, index,
                              [Qt.ItemDataRole.DecorationRole])

    @Slot()
    def wait_for_pending_work(self):
        """
        Shut down the background task pools when the application is quitting.

        The queued tasks are discarded and the few tasks already running are
        given a bounded chance to finish, so that the pools are destroyed
        without worker threads still inside a task (which makes Qt report
        worker-thread exceptions, and can even abort the process). All of
        the read-only work (directory loads, thumbnails) is discardable:
        its results are no longer needed.

        The save pool is different: a save that is dropped or left
        unfinished leaves that image's tags stale on disk. It gets the same
        bounded chance to finish (only the one running — queued saves are
        dropped), and the images of the saves that could not complete are
        logged so the user knows what to re-run.
        """
        for pool in (self.directory_load_thread_pool,
                     self.thumbnail_thread_pool,
                     self.save_thread_pool):
            pool.clear()
            pool.waitForDone(SHUTDOWN_TIMEOUT_MS)
        # The tasks still referenced here (queued and dropped, or still
        # running after the timeout) have not saved their images.
        unsaved = [image for task in list(self._save_tasks)
                   for image in getattr(task, 'images', [])]
        if unsaved:
            print(f'Unsaved images ({len(unsaved)}): the save did not '
                  f'finish before exit; re-run the operation to save them:',
                  file=sys.stderr)
            for image in unsaved[:100]:
                print(f'  {image.path}', file=sys.stderr)
            if len(unsaved) > 100:
                print(f'  ... and {len(unsaved) - 100} more',
                      file=sys.stderr)

    def add_to_undo_stack(self, action_name: str,
                          should_ask_for_confirmation: bool):
        """Add the current state of the image tags and descriptions to the
        undo stack."""
        tags = [image.tags.copy() for image in self.images]
        descriptions = [image.description for image in self.images]
        self._push_history_item(HistoryItem(
            action_name, tags, descriptions, should_ask_for_confirmation))

    def _push_history_item(self, history_item: HistoryItem):
        dropped_item = (self.undo_stack[0]
                        if len(self.undo_stack) == self.undo_stack.maxlen
                        else None)
        self._last_undo_push = (dropped_item, self.redo_stack.copy())
        self.newest_history_item = history_item
        self.undo_stack.append(self.newest_history_item)
        self.redo_stack.clear()
        self.update_undo_and_redo_actions_requested.emit()

    def discard_last_undo_entry(self):
        """Remove the entry just added by `add_to_undo_stack`, for an operation
        that turned out to change nothing, restoring the history exactly as it
        was before (including the redo stack)."""
        if self._last_undo_push is None or not self.undo_stack:
            return
        dropped_item, previous_redo_stack = self._last_undo_push
        self._last_undo_push = None
        if self.undo_stack[-1] is self.newest_history_item:
            self.newest_history_item = None
        self.undo_stack.pop()
        if dropped_item is not None:
            self.undo_stack.appendleft(dropped_item)
        self.redo_stack[:] = previous_redo_stack
        self.update_undo_and_redo_actions_requested.emit()

    @Slot(Image)
    def write_image_tags_to_disk(self, image: Image,
                                 deltas: list | None = None):
        # A directory load is in progress (the rows are still being
        # populated), so the edit is discarded: the editing affordances are
        # disabled while a load runs, and this is the backstop.
        if self.directory_load_worker is not None:
            return
        # `deltas` (see `_sync_duplicate_images`): when given, the
        # (old_tags, new_tags) pairs of the duplicate copies the save
        # refreshes are appended to it, so the caller can hand them to the
        # `dataChanged` handler via `_pending_sync_deltas` instead of
        # triggering a full tag recount. Optional: this method is also
        # connected directly to a signal that passes only the image.
        try:
            self.storage.save_image(image)
        except (OSError, sqlite3.Error) as exception:
            print(f'Failed to save tags for {image.path}: {exception}',
                  file=sys.stderr)
            error_message_box = QMessageBox()
            error_message_box.setWindowTitle('Error')
            error_message_box.setIcon(QMessageBox.Icon.Critical)
            error_message_box.setText(f'Failed to save tags for {image.path}.')
            error_message_box.exec()
            # The save failed, so the storage still holds the old values; do
            # not sync the other in-memory copies to the unsaved ones.
            return
        self._sync_duplicate_images(image, deltas=deltas)

    def write_images_tags_to_disk(self, images: list[Image]) -> bool:
        """
        Save several images' tags and descriptions (a single atomic
        transaction in database mode; see `ImageStorage.save_images`) on
        the save pool, off the GUI thread.

        The caller has already updated the images' in-memory state and
        emitted the `dataChanged` for the edited rows; this only persists
        it. When the save finishes, `on_batch_save_finished` brings the
        other in-memory copies of each saved image's content in line (a
        small second `dataChanged`, only when duplicates exist and were
        not already set by the operation itself) and shows one
        consolidated error dialog when the save failed, instead of one
        dialog per image. Return True when the save was scheduled (or
        there was nothing to save).
        """
        # A directory load is in progress, so the save is discarded (see
        # `write_image_tags_to_disk`); True so the caller treats it as a
        # no-op.
        if self.directory_load_worker is not None:
            return True
        if not images:
            return True
        self._schedule_batch_save(images)
        return True

    def _schedule_batch_save(self, images: list[Image]):
        """
        Schedule the images' save on the save pool (see
        `write_images_tags_to_disk`): one `BatchSaveTask` per batch
        operation, on a single save thread.

        Each image is stamped with the save's generation (see
        `on_batch_save_finished`), so a save that completes after a newer
        save was scheduled for the same image neither refreshes that
        image's duplicate copies nor reports its failure.
        """
        self._save_generation += 1
        generation = self._save_generation
        for image in images:
            self._image_save_generation[id(image)] = generation
        task = BatchSaveTask(generation, self.storage, list(images),
                             self._save_tasks)
        task.batch_save_finished.connect(self.on_batch_save_finished)
        self.save_thread_pool.start(task)

    @Slot(int, object, object)
    def on_batch_save_finished(self, generation: int, images: object,
                              failed: object):
        """
        A batch save finished on the save pool (the signal is queued, so
        this runs on the GUI thread).

        Bring the in-memory copies of the saved images' other duplicates
        in line with what was saved (see `_sync_duplicate_images`), with
        one combined `dataChanged` for all of them — or none at all, which
        is the common case: a batch operation over the whole scope already
        set every copy, so there is nothing to refresh. The synced copies'
        (old, new) tag pairs are handed to the `dataChanged` handler via
        `_pending_sync_deltas`, so the tag counter is adjusted per synced
        copy instead of being recounted for every image. Show one
        consolidated error dialog when the save failed (the storage still
        holds the old values, so the copies must not be synced to the
        unsaved ones, as for a failed single-image save).

        An image stamped with a newer save generation while this one was
        in flight is skipped for both: the newer save defines the final
        state (with a single save thread it is also the last one written
        to disk), so this older save must neither sync that image's copies
        nor report its failure. The same applies to a sibling copy of a
        saved image that a newer save owns: `_sync_duplicate_images` leaves
        it alone (`newer_generation=generation`) so that the newer save's
        completion — which runs after this one — syncs the group with the
        final values.
        """
        failed_ids = {id(image) for image in failed}
        newly_failed = []
        sync_deltas = []
        self._begin_batch_sync()
        try:
            for image in images:
                if self._image_save_generation.get(id(image)) != generation:
                    continue
                if id(image) in failed_ids:
                    newly_failed.append(image)
                else:
                    self._sync_duplicate_images(image,
                                                newer_generation=generation,
                                                deltas=sync_deltas)
        finally:
            rows = self._finish_batch_rows([])
        if rows is not None:
            # The synced copies' (old, new) tag pairs, so the only
            # `dataChanged` handler can adjust the tag counter per synced
            # copy instead of recounting every image (see
            # `MainWindow.on_image_data_changed`).
            self._pending_sync_deltas = sync_deltas
            self.dataChanged.emit(self.index(rows[0]), self.index(rows[1]))
        # This save's stamps are now dead: a stamp matters only while its
        # save is pending (the guard above) and for the save's own
        # completion (this call). No save with a generation this old can
        # still be pending (the pool runs saves in schedule order), so
        # dropping exactly this generation's entries never drops a pending
        # save's stamp — and it keeps the dict from growing without bound
        # over a session with repeated directory reloads.
        self._image_save_generation = {
            image_id: stamped_generation
            for image_id, stamped_generation
            in self._image_save_generation.items()
            if stamped_generation != generation}
        if newly_failed:
            print(f'Failed to save tags for {len(newly_failed)} image(s):',
                  file=sys.stderr)
            for image in newly_failed:
                print(f'  {image.path}', file=sys.stderr)
            error_message_box = QMessageBox()
            error_message_box.setWindowTitle('Error')
            error_message_box.setIcon(QMessageBox.Icon.Critical)
            error_message_box.setText(
                f'Failed to save tags for {len(newly_failed)} '
                f'{pluralize("image", len(newly_failed))}.')
            shown_paths = newly_failed[:100]
            error_message_box.setInformativeText(
                '\n'.join(str(image.path) for image in shown_paths)
                + (f'\n... and {len(newly_failed) - 100} more'
                   if len(newly_failed) > 100 else ''))
            error_message_box.exec()

    def _sync_duplicate_images(self, image: Image,
                               newer_generation: int | None = None,
                               deltas: list | None = None):
        """
        Bring the in-memory copies of the other loaded images that share
        `image`'s content in line with the values that were just saved.

        In database mode the storage record is keyed by the image's content,
        so all duplicates share the record that the save updated. Without
        this, the other copies would keep showing — and, if edited, write
        back — stale tags. Emits `dataChanged` for the refreshed images so
        the image list and the tag editor show the new values. Suppressed
        while an undo/redo restore is in progress: the restore's own final
        `dataChanged` covers the refreshed copies, and an intermediate
        refresh would disturb the grouped tag panel's order bookkeeping.

        When `newer_generation` is given (a batch save is completing), a
        sibling copy that has a save scheduled with a strictly newer
        generation is left alone: that newer save defines the group's final
        state (with the single save thread it is also the last one written
        to disk) and its completion syncs the remaining copies. Overwriting
        the sibling now would clobber the newer edit — in memory, and on
        disk if the newer save has not run yet, since the storage backends
        read the `Image` objects' current values when the save runs.

        In text-file mode the copies each have their own caption file and do
        not share a record, so a save to one must not change the in-memory
        values of the others — they would then disagree with their file on
        disk. To apply a tag change to all copies, select the duplicates and
        run a batch operation on the selection.
        """
        if not self.storage.shared_content_records:
            # Text-file mode: the copies do not share a storage record (each
            # has its own caption file), so skip the sync (see the
            # `shared_content_records` attribute on the storage backends).
            return
        rows = self._duplicate_index.get(image.content_hash)
        if not rows:
            return
        changed_rows = []
        for row in rows:
            if row >= len(self.images):
                continue
            sibling = self.images[row]
            if sibling is image:
                continue
            if (newer_generation is not None
                    and self._image_save_generation.get(id(sibling), 0)
                    > newer_generation):
                # A newer save is pending for this copy (see the docstring):
                # its completion will sync the group, so leave its values
                # alone instead of clobbering them with this older save's.
                continue
            if (sibling.tags != image.tags
                    or sibling.description != image.description):
                if deltas is not None and sibling.tags != image.tags:
                    # The tag counter can be adjusted for this copy without
                    # a full recount (see `_pending_sync_deltas`).
                    deltas.append((list(sibling.tags), list(image.tags)))
                sibling.tags = image.tags.copy()
                sibling.description = image.description
                changed_rows.append(row)
        if not changed_rows or self.is_restoring_history:
            return
        if self._batch_depth:
            # A batch operation is in progress: it will emit one combined
            # `dataChanged` covering these refreshed copies (see
            # `_finish_batch_rows`), so just record the rows for it instead of
            # emitting -- every one of those emissions would trigger a full
            # tag recount.
            self._deferred_sync_rows.extend(changed_rows)
            return
        self.dataChanged.emit(self.index(min(changed_rows)),
                              self.index(max(changed_rows)))

    def _begin_batch_sync(self):
        """
        Enter batch-synchronization mode. The duplicate copies refreshed by
        the saves that follow (see `_sync_duplicate_images`) are deferred
        instead of each emitting its own `dataChanged`; end the mode with
        `_finish_batch_rows`.
        """
        self._batch_depth += 1

    def _finish_batch_rows(self, changed_rows: list[int]) -> tuple[int, int] | None:
        """
        End batch-synchronization mode. Combine the rows a batch operation
        changed with the duplicate copies its saves refreshed (deferred by
        `_sync_duplicate_images`), clear the deferred rows, and return their
        overall (min, max) row so the operation can emit one `dataChanged`
        over them. Return None when nothing changed.
        """
        all_rows = list(changed_rows)
        all_rows.extend(self._deferred_sync_rows)
        self._deferred_sync_rows = []
        self._batch_depth = max(0, self._batch_depth - 1)
        if not all_rows:
            return None
        return min(all_rows), max(all_rows)

    def set_storage(self, storage: ImageStorage):
        """
        Switch the active storage backend (called after a successful storage
        mode switch in the settings).
        """
        self.storage = storage

    def export_loaded_images_to_text_files(self) -> tuple[int, list[Path]]:
        """
        Write the loaded images' tags and descriptions to caption files next
        to the images (used when switching to text-file storage with the
        override checked). Only images with non-empty tags or a description
        are written, so no empty caption files are created. Return the number
        of written caption files and the paths of the images that failed to
        write.
        """
        images = [image for image in self.images
                  if image.tags or image.description]
        failed_paths = export_images_to_text_files(images, self.tag_separator)
        return len(images) - len(failed_paths), failed_paths

    def import_loaded_images_to_database(self) -> int:
        """
        Import the loaded images' tags and descriptions into the database
        (used when switching to database storage with the override checked).
        Only images with non-empty tags or a description are imported, so
        records of images without data are left untouched. Return the number
        of imported images.
        """
        images = [image for image in self.images
                  if image.tags or image.description]
        import_images(images, get_database_path())
        return len(images)

    def restore_history_tags_and_description(self, is_undo: bool):
        # A directory load is in progress, so the restore is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        if is_undo:
            source_stack = self.undo_stack
            destination_stack = self.redo_stack
        else:
            # Redo.
            source_stack = self.redo_stack
            destination_stack = self.undo_stack
        if not source_stack:
            return
        history_item = source_stack[-1]
        if history_item.should_ask_for_confirmation:
            undo_or_redo_string = 'Undo' if is_undo else 'Redo'
            reply = get_confirmation_dialog_reply(
                title=undo_or_redo_string,
                question=f'{undo_or_redo_string} '
                         f'"{history_item.action_name}"?')
            if reply != QMessageBox.StandardButton.Yes:
                return
        source_stack.pop()
        self._last_undo_push = None
        tags = [image.tags.copy() for image in self.images]
        descriptions = [image.description for image in self.images]
        reverse_item = HistoryItem(
            history_item.action_name, tags, descriptions,
            history_item.should_ask_for_confirmation)
        destination_stack.append(reverse_item)
        # The flag spans the whole restore (not just the final
        # `dataChanged`): the restore's duplicate sync (see
        # `_sync_duplicate_images`) and the grouped tag panel's bookkeeping
        # must not refresh the panel mid-restore.
        self.is_restoring_history = True
        try:
            # Compute the changed images from the *pre-restore* state: the
            # batch save below syncs the in-memory copies of the other
            # duplicates (see `_sync_duplicate_images`), so a sibling may
            # already match the history value by the time the sync reaches
            # it, and computing the list mid-loop would drop it from the
            # `dataChanged` range, leaving its row stale in the views.
            changed_image_indices = [
                image_index
                for (image_index, (image, history_image_tags,
                                   history_image_description)) in enumerate(
                        zip(self.images, history_item.tags,
                            history_item.descriptions))
                if (image.tags != history_image_tags
                        or image.description != history_image_description)]
            for image_index in changed_image_indices:
                image = self.images[image_index]
                image.tags = history_item.tags[image_index].copy()
                image.description = history_item.descriptions[image_index]
            if changed_image_indices:
                # One atomic transaction for the whole restore (and one
                # consolidated error dialog on failure, instead of one per
                # image). The save runs on the save pool (off the GUI
                # thread); its duplicate sync finds every copy already
                # matching the restored values (the restore set them all),
                # so it emits nothing.
                self.write_images_tags_to_disk(
                    [self.images[i] for i in changed_image_indices])
                # Lets the grouped tag panel restore the tag order saved with
                # the item being restored, and save the current order with its
                # reverse.
                self.restoring_history_items = (history_item, reverse_item)
                self.dataChanged.emit(
                    self.index(changed_image_indices[0]),
                    self.index(changed_image_indices[-1]))
        finally:
            self.is_restoring_history = False
            self.restoring_history_items = None
        self.update_undo_and_redo_actions_requested.emit()

    @Slot()
    def undo(self):
        """Undo the last action."""
        self.restore_history_tags_and_description(is_undo=True)

    @Slot()
    def redo(self):
        """Redo the last undone action."""
        self.restore_history_tags_and_description(is_undo=False)

    def is_image_in_scope(self, scope: Scope | str, image_index: int,
                          image: Image) -> bool:
        if scope == Scope.ALL_IMAGES:
            return True
        if scope == Scope.FILTERED_IMAGES:
            return self.proxy_image_list_model.is_image_in_filtered_images(
                image)
        if scope == Scope.SELECTED_IMAGES:
            proxy_index = self.proxy_image_list_model.mapFromSource(
                self.index(image_index))
            return self.image_list_selection_model.isSelected(proxy_index)

    def get_images_in_scope(self, scope: Scope | str) -> list[Image]:
        """The images in the given scope, in model order."""
        return [image for image_index, image in enumerate(self.images)
                if self.is_image_in_scope(scope, image_index, image)]

    def get_text_match_count(self, text: str, scope: Scope | str,
                             whole_tags_only: bool, use_regex: bool,
                             location: Location | str =
                             Location.CAPTIONS) -> int:
        """Get the number of instances of a text in all captions or
        descriptions."""
        match_count = 0
        for image_index, image in enumerate(self.images):
            if not self.is_image_in_scope(scope, image_index, image):
                continue
            if location == Location.DESCRIPTIONS:
                if use_regex:
                    match_count += len(re.findall(pattern=text,
                                                  string=image.description))
                else:
                    match_count += image.description.count(text)
            elif whole_tags_only:
                if use_regex:
                    match_count += len([
                        tag for tag in image.tags
                        if re.fullmatch(pattern=text, string=tag)
                    ])
                else:
                    match_count += image.tags.count(text)
            else:
                caption = self.tag_separator.join(image.tags)
                if use_regex:
                    match_count += len(re.findall(pattern=text,
                                                  string=caption))
                else:
                    match_count += caption.count(text)
        return match_count

    def find_and_replace(self, find_text: str, replace_text: str,
                         scope: Scope | str, use_regex: bool,
                         location: Location | str = Location.CAPTIONS):
        """
        Find and replace arbitrary text in captions, within and across tag
        boundaries, or in descriptions.

        Raises whatever `re.sub` raises for an invalid replacement text in
        regex mode (a bad group reference, say) — before anything is
        changed, so a failure never leaves the operation half-applied.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        if not find_text:
            return
        # Every replacement is computed first, before any state changes:
        # in regex mode the replacement text is a `re.sub` template, and an
        # invalid one (a group reference the pattern has no, say) raises
        # here — before the undo entry is pushed and the batch sync is
        # entered, so a failure leaves nothing half-applied (an exception
        # between `_begin_batch_sync` and `_finish_batch_rows` would stick
        # the batch depth and defer every later duplicate refresh forever).
        planned = []
        for image_index, image in enumerate(self.images):
            if not self.is_image_in_scope(scope, image_index, image):
                continue
            if location == Location.DESCRIPTIONS:
                text = image.description
            else:
                text = self.tag_separator.join(image.tags)
            if use_regex:
                if not re.search(pattern=find_text, string=text):
                    continue
                text = re.sub(pattern=find_text, repl=replace_text,
                              string=text)
            else:
                if find_text not in text:
                    continue
                text = text.replace(find_text, replace_text)
            planned.append((image_index, image, text))
        if not planned:
            # Nothing matched: do not push an undo entry for a no-op (the
            # same as `rename_tags` / `delete_tags` do).
            return
        self.add_to_undo_stack(action_name='Find and Replace',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image, text in planned:
            changed_image_indices.append(image_index)
            if location == Location.DESCRIPTIONS:
                image.description = text
            else:
                # Empty pieces are dropped (a replacement that empties a
                # tag leaves a dangling separator): every other load path
                # strips them, so the in-memory tags must round-trip to
                # what the caption file reads back.
                image.tags = [tag for tag in text.split(self.tag_separator)
                              if tag]
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    def sort_tags_alphabetically(self, do_not_reorder_first_tag: bool):
        """Sort the tags for each image in alphabetical order."""
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        self.add_to_undo_stack(action_name='Sort Tags',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if len(image.tags) < 2:
                continue
            old_caption = self.tag_separator.join(image.tags)
            if do_not_reorder_first_tag:
                first_tag = image.tags[0]
                image.tags = [first_tag] + sorted(image.tags[1:])
            else:
                image.tags.sort()
            new_caption = self.tag_separator.join(image.tags)
            if new_caption != old_caption:
                changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if not changed_image_indices:
            # Nothing was sorted: discard the undo entry (no dead entry).
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    def sort_tags_by_frequency(self, tag_counter: Counter,
                               do_not_reorder_first_tag: bool):
        """
        Sort the tags for each image by the total number of times a tag appears
        across all images.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        self.add_to_undo_stack(action_name='Sort Tags',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if len(image.tags) < 2:
                continue
            old_caption = self.tag_separator.join(image.tags)
            if do_not_reorder_first_tag:
                first_tag = image.tags[0]
                image.tags = [first_tag] + sorted(
                    image.tags[1:], key=lambda tag: tag_counter[tag],
                    reverse=True)
            else:
                image.tags.sort(key=lambda tag: tag_counter[tag], reverse=True)
            new_caption = self.tag_separator.join(image.tags)
            if new_caption != old_caption:
                changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if not changed_image_indices:
            # Nothing was sorted: discard the undo entry (no dead entry).
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    def reverse_tags_order(self, do_not_reorder_first_tag: bool):
        """Reverse the order of the tags for each image."""
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        self.add_to_undo_stack(action_name='Reverse Order of Tags',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if len(image.tags) < 2:
                continue
            old_caption = self.tag_separator.join(image.tags)
            if do_not_reorder_first_tag:
                image.tags = [image.tags[0]] + list(reversed(image.tags[1:]))
            else:
                image.tags = list(reversed(image.tags))
            if self.tag_separator.join(image.tags) != old_caption:
                changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if not changed_image_indices:
            # Nothing changed (e.g. palindromic tags): discard the undo
            # entry (no dead entry).
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    def shuffle_tags(self, do_not_reorder_first_tag: bool):
        """Shuffle the tags for each image randomly."""
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        self.add_to_undo_stack(action_name='Shuffle Tags',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if len(image.tags) < 2:
                continue
            old_caption = self.tag_separator.join(image.tags)
            if do_not_reorder_first_tag:
                first_tag, *remaining_tags = image.tags
                random.shuffle(remaining_tags)
                image.tags = [first_tag] + remaining_tags
            else:
                random.shuffle(image.tags)
            if self.tag_separator.join(image.tags) != old_caption:
                changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if not changed_image_indices:
            # Nothing changed (e.g. identical tags): discard the undo entry
            # (no dead entry).
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    def move_tags_to_front(self, tags_to_move: list[str]):
        """
        Move one or more tags to the front of the tags list for each image.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        # Empty entries would duplicate an image's existing empty tag (the
        # Batch Reorder dialog's split keeps them for text like ",,"), so
        # never move them.
        tags_to_move = [tag for tag in tags_to_move if tag]
        if not tags_to_move:
            return
        self.add_to_undo_stack(action_name='Move Tags to Front',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if not any(tag in image.tags for tag in tags_to_move):
                continue
            old_caption = self.tag_separator.join(image.tags)
            moved_tags = []
            for tag in tags_to_move:
                tag_count = image.tags.count(tag)
                moved_tags.extend([tag] * tag_count)
            unmoved_tags = [tag for tag in image.tags if tag not in moved_tags]
            image.tags = moved_tags + unmoved_tags
            new_caption = self.tag_separator.join(image.tags)
            if new_caption != old_caption:
                changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if not changed_image_indices:
            # Nothing matched: discard the undo entry (no dead entry).
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    def remove_duplicate_tags(self) -> int:
        """
        Remove duplicate tags for each image. Return the number of removed
        tags.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`); 0 so the caller reports nothing
        # found.
        if self.directory_load_worker is not None:
            return 0
        self.add_to_undo_stack(action_name='Remove Duplicate Tags',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        removed_tag_count = 0
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            tag_count = len(image.tags)
            unique_tag_count = len(set(image.tags))
            if tag_count == unique_tag_count:
                continue
            changed_image_indices.append(image_index)
            removed_tag_count += tag_count - unique_tag_count
            # Use a dictionary instead of a set to preserve the order.
            image.tags = list(dict.fromkeys(image.tags))
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))
        return removed_tag_count

    def remove_empty_tags(self) -> int:
        """
        Remove empty tags (tags that are empty strings or only contain
        whitespace) for each image. Return the number of removed tags.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`); 0 so the caller reports nothing
        # found.
        if self.directory_load_worker is not None:
            return 0
        self.add_to_undo_stack(action_name='Remove Empty Tags',
                               should_ask_for_confirmation=True)
        changed_image_indices = []
        removed_tag_count = 0
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            old_tag_count = len(image.tags)
            image.tags = [tag for tag in image.tags if tag.strip()]
            new_tag_count = len(image.tags)
            if old_tag_count == new_tag_count:
                continue
            changed_image_indices.append(image_index)
            removed_tag_count += old_tag_count - new_tag_count
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        rows = self._finish_batch_rows(changed_image_indices)
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))
        return removed_tag_count

    def update_image_tags(self, image_index: QModelIndex, tags: list[str]):
        # A directory load is in progress, so the edit is discarded (see
        # `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
        if image.tags == tags:
            return
        # Remember the old and new tag lists so the tag counter can apply
        # this image's change incrementally (see
        # `MainWindow.on_image_data_changed`) instead of recounting every
        # image for each caption.
        self._pending_tag_delta = (list(image.tags), list(tags))
        self._pending_description_only = False
        image.tags = tags
        # Save before emitting `dataChanged`: listeners (e.g. the tag
        # suggestions) may read the storage, so it must already reflect the
        # new tags and description. Batch mode defers the duplicate
        # copies' refresh so that one combined `dataChanged` covers the
        # edited image and its updated copies. The copies' tag changes are
        # recorded in `sync_deltas` and handed to the `dataChanged` handler
        # via `_pending_sync_deltas`, so the tag counter is adjusted for
        # them incrementally too: the combined change spans several rows,
        # which the handler would otherwise treat as an unexplained batch
        # and answer with a full recount of every image.
        sync_deltas: list[tuple[list[str], list[str]]] = []
        self._begin_batch_sync()
        self.write_image_tags_to_disk(image, deltas=sync_deltas)
        rows = self._finish_batch_rows([image_index.row()])
        if rows is not None:
            self._pending_sync_deltas = sync_deltas or None
            self.dataChanged.emit(self.index(rows[0]), self.index(rows[1]))

    def update_image_description(self, image_index: QModelIndex, description: str):
        # A directory load is in progress, so the edit is discarded (see
        # `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
        if image.description == description:
            return
        # Description-only change: the tag counter needs no update (see
        # `MainWindow.on_image_data_changed`).
        self._pending_tag_delta = None
        self._pending_description_only = True
        image.description = description
        # Save before emitting `dataChanged` (see `update_image_tags`).
        self._begin_batch_sync()
        self.write_image_tags_to_disk(image)
        rows = self._finish_batch_rows([image_index.row()])
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]), self.index(rows[1]))

    def _valid_indices(self, image_indices: list) -> list[QModelIndex]:
        """Drop indices that no longer point at an image (e.g. after the
        image was removed), so a stale target can't write elsewhere."""
        return [index for index in image_indices
                if index is not None and index.isValid()
                and 0 <= index.row() < len(self.images)]

    @Slot(list, list)
    def add_tags(self, tags: list[str], image_indices: list[QModelIndex]):
        """Add one or more tags to one or more images."""
        self.add_tags_per_image([(index, tags) for index in image_indices],
                                f'Add {pluralize("Tag", len(tags))}')

    def add_tags_per_image(self, tags_by_index: list[tuple[QModelIndex,
                                                           list[str]]],
                           action_name: str):
        """Add each image's own list of tags to it, as one undo step. Tags
        an image already has are skipped."""
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        valid_rows = range(len(self.images))
        tags_by_index = [(index, tags) for index, tags in tags_by_index
                         if tags and index is not None and index.isValid()
                         and index.row() in valid_rows]
        if not tags_by_index:
            return
        should_ask_for_confirmation = len(tags_by_index) > 1
        self.add_to_undo_stack(action_name, should_ask_for_confirmation)
        changed_indices = []
        self._begin_batch_sync()
        for image_index, tags in tags_by_index:
            image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
            # A tag that only differs in letter case from one the image
            # already has counts as a duplicate, like in the Image Tags pane.
            existing = {tag.casefold() for tag in image.tags}
            new_tags = []
            for tag in tags:
                if tag.casefold() not in existing:
                    existing.add(tag.casefold())
                    new_tags.append(tag)
            if not new_tags:
                continue
            image.tags.extend(new_tags)
            changed_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.data(index, Qt.ItemDataRole.UserRole)
             for index in changed_indices])
        if not changed_indices:
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows([index.row() for index in
                                       changed_indices])
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    @Slot(list, list)
    def remove_tags_from_images(self, tags: list[str],
                                image_indices: list[QModelIndex]):
        """Remove one or more tags from an explicit set of images.

        Unlike `delete_tags` (which works by scope across the whole model),
        this targets exactly the given image indices, as needed by the grouped
        multi-image tags view ("remove from all selected" / "remove from the
        current image"). Only images that actually contain one of the tags are
        modified and written to disk.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        image_indices = self._valid_indices(image_indices)
        if not image_indices or not tags:
            return
        tags_to_remove = set(tags)
        action_name = f'Remove {pluralize("Tag", len(tags))}'
        should_ask_for_confirmation = len(image_indices) > 1
        self.add_to_undo_stack(action_name, should_ask_for_confirmation)
        changed_indices = []
        self._begin_batch_sync()
        for image_index in image_indices:
            image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
            if not any(tag in tags_to_remove for tag in image.tags):
                continue
            image.tags = [tag for tag in image.tags
                          if tag not in tags_to_remove]
            changed_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.data(index, Qt.ItemDataRole.UserRole)
             for index in changed_indices])
        if not changed_indices:
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows([index.row() for index in
                                       changed_indices])
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    @Slot(list)
    def clear_tags(self, image_indices: list[QModelIndex]):
        """Clear all tags from an explicit set of images, as one undo step.

        The counterpart of the image list's 'Delete Tags' action (and its
        hotkey). Like `remove_tags_from_images` it targets exactly the given
        image indices, but empties every image's tag list instead of removing
        specific tags. Only images that actually have tags are modified and
        written to disk.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        image_indices = self._valid_indices(image_indices)
        if not image_indices:
            return
        should_ask_for_confirmation = len(image_indices) > 1
        self.add_to_undo_stack('Delete Tags', should_ask_for_confirmation)
        changed_indices = []
        self._begin_batch_sync()
        for image_index in image_indices:
            image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
            if not image.tags:
                # Nothing to clear: skip it (no save, no dataChanged row).
                continue
            image.tags = []
            changed_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.data(index, Qt.ItemDataRole.UserRole)
             for index in changed_indices])
        if not changed_indices:
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        rows = self._finish_batch_rows([index.row() for index in
                                        changed_indices])
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    @Slot(list)
    def clear_descriptions(self, image_indices: list[QModelIndex]):
        """Clear the descriptions of an explicit set of images, as one undo
        step.

        The counterpart of the image list's 'Delete Description' action (and
        its hotkey). Only images that actually have a description are modified
        and written to disk. This is a description-only change, so it sets
        `_pending_description_only` (like `update_image_description`) and the
        tag counter needs no recount.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        image_indices = self._valid_indices(image_indices)
        if not image_indices:
            return
        should_ask_for_confirmation = len(image_indices) > 1
        self.add_to_undo_stack('Delete Description',
                               should_ask_for_confirmation)
        changed_indices = []
        self._begin_batch_sync()
        for image_index in image_indices:
            image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
            if not image.description:
                # Nothing to clear: skip it (no save, no dataChanged row).
                continue
            image.description = ''
            changed_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.data(index, Qt.ItemDataRole.UserRole)
             for index in changed_indices])
        if not changed_indices:
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
            return
        # Description-only change: the tag counter needs no update (consumed
        # by `MainWindow.on_image_data_changed`). Set only when something
        # changed, right before the emit, so it is never left dangling.
        self._pending_tag_delta = None
        self._pending_description_only = True
        rows = self._finish_batch_rows([index.row() for index in
                                        changed_indices])
        if rows is not None:
            self.dataChanged.emit(self.index(rows[0]),
                                  self.index(rows[1]))

    @Slot(str, str, list)
    def rename_tag_in_images(self, old_tag: str, new_tag: str,
                             image_indices: list[QModelIndex]):
        """Rename a tag on an explicit set of images (grouped view in-place
        edit).

        Mirrors `remove_tags_from_images` but for an in-place rename: only
        the given images that actually contain `old_tag` are modified, the new
        tag takes the old tag's position, and duplicates are collapsed. No-op
        when the new tag is empty or unchanged. A new name containing the tag
        separator (e.g. "a, b") is split into several tags, like the Add Tag
        box does, so the list matches what the caption file reloads as.
        """
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        new_tags = [tag.strip() for tag in new_tag.split(self.tag_separator)
                    if tag.strip()]
        image_indices = self._valid_indices(image_indices)
        if (not image_indices or not old_tag or not new_tags
                or new_tags == [old_tag]):
            return
        targets = [index for index in image_indices
                   if old_tag in self.data(index,
                                           Qt.ItemDataRole.UserRole).tags]
        if not targets:
            return
        self.add_to_undo_stack(
            action_name='Rename Tag',
            should_ask_for_confirmation=len(targets) > 1)
        self._begin_batch_sync()
        for image_index in targets:
            image: Image = self.data(image_index, Qt.ItemDataRole.UserRole)
            renamed = []
            for tag in image.tags:
                renamed.extend(new_tags if tag == old_tag else [tag])
            image.tags = list(dict.fromkeys(renamed))
        self.write_images_tags_to_disk(
            [self.data(index, Qt.ItemDataRole.UserRole) for index in targets])
        rows = self._finish_batch_rows([index.row() for index in targets])
        if rows is not None:
            self._emit_renamed(self.index(rows[0]), self.index(rows[1]),
                               {old_tag: new_tags})

    def _emit_renamed(self, first_index: QModelIndex, last_index: QModelIndex,
                      renames: dict[str, list[str]]):
        """Emit dataChanged while publishing which tags were renamed to what
        (see `tag_renames`)."""
        self.tag_renames = renames
        try:
            self.dataChanged.emit(first_index, last_index)
        finally:
            self.tag_renames = None

    @staticmethod
    def _note_rename(renames: dict[str, list[str]], old_tag: str,
                     new_tags: list[str]):
        """Record the first replacement seen for `old_tag` (ignoring no-ops)."""
        if new_tags != [old_tag] and old_tag not in renames:
            renames[old_tag] = list(new_tags)

    @Slot(list, str)
    def rename_tags(self, old_tags: list[str], new_tag: str,
                    scope: Scope | str = Scope.ALL_IMAGES,
                    use_regex: bool = False):
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        pattern = re.compile(old_tags[0]) if use_regex else None
        self.add_to_undo_stack(
            action_name=f'Rename {pluralize("Tag", len(old_tags))}',
            should_ask_for_confirmation=True)
        changed_image_indices = []
        renames: dict[str, list[str]] = {}
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if not self.is_image_in_scope(scope, image_index, image):
                continue
            if use_regex:
                if not any(pattern.fullmatch(image_tag)
                           for image_tag in image.tags):
                    continue
                for image_tag in image.tags:
                    if pattern.fullmatch(image_tag):
                        self._note_rename(renames, image_tag, [new_tag])
                # Collapse duplicates: a rename target the image already has
                # would otherwise appear twice (inflating the token count and
                # the tag counter), like `rename_tag_in_images` and
                # `add_tags_per_image` do.
                image.tags = list(dict.fromkeys(
                    new_tag if pattern.fullmatch(image_tag)
                    else image_tag for image_tag in image.tags))
            else:
                if not any(old_tag in image.tags for old_tag in old_tags):
                    continue
                image.tags = list(dict.fromkeys(
                    new_tag if image_tag in old_tags else image_tag
                    for image_tag in image.tags))
            changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if not use_regex:
            for old_tag in old_tags:
                self._note_rename(renames, old_tag, [new_tag])
        if changed_image_indices:
            rows = self._finish_batch_rows(changed_image_indices)
            if rows is not None:
                self._emit_renamed(self.index(rows[0]), self.index(rows[1]),
                                   renames)
        else:
            self._finish_batch_rows([])
            self.discard_last_undo_entry()

    @Slot(list)
    def delete_tags(self, tags: list[str],
                    scope: Scope | str = Scope.ALL_IMAGES,
                    use_regex: bool = False):
        # A directory load is in progress, so the operation is discarded
        # (see `write_image_tags_to_disk`).
        if self.directory_load_worker is not None:
            return
        self.add_to_undo_stack(
            action_name=f'Delete {pluralize("Tag", len(tags))}',
            should_ask_for_confirmation=True)
        changed_image_indices = []
        self._begin_batch_sync()
        for image_index, image in enumerate(self.images):
            if not self.is_image_in_scope(scope, image_index, image):
                continue
            if use_regex:
                pattern = tags[0]
                if not any(re.fullmatch(pattern=pattern, string=image_tag)
                           for image_tag in image.tags):
                    continue
                image.tags = [image_tag for image_tag in image.tags
                              if not re.fullmatch(pattern=pattern,
                                                  string=image_tag)]
            else:
                if not any(tag in image.tags for tag in tags):
                    continue
                image.tags = [image_tag for image_tag in image.tags
                              if image_tag not in tags]
            changed_image_indices.append(image_index)
        self.write_images_tags_to_disk(
            [self.images[i] for i in changed_image_indices])
        if changed_image_indices:
            rows = self._finish_batch_rows(changed_image_indices)
            if rows is not None:
                self.dataChanged.emit(self.index(rows[0]),
                                      self.index(rows[1]))
        else:
            self._finish_batch_rows([])
            self.discard_last_undo_entry()
