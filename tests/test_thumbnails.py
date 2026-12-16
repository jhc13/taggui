"""
Thumbnail generation and the on-disk thumbnail cache's best-effort contract:

- `get_thumbnail_cache_dir` never raises when the cache directory cannot
  be created (permissions, a regular file blocking the path, a read-only
  file system) — it just means there is no cache
- `ThumbnailGenerationTask.run` never raises: a cache failure degrades to
  a direct decode without cache, and a decode failure to a null image
  (which the `thumbnail_ready` slot skips)
- `ThumbnailCacheEvictionTask.run` never raises either (the cache is a
  disposable optimization — "failures to read, write, or evict it are
  always best-effort and never surface as errors", `thumbnail_cache.py`)

The regressions:

- m5: the cache directory's `mkdir` was unguarded, so an uncreatable
  directory made EVERY thumbnail task for an image with a content hash
  raise inside `run()` — PySide6 prints "Error calling Python override of
  QRunnable::run()" per image and the app runs with no thumbnails at all
- n2: crash-leftover `.tmp` files (in-flight save artifacts) counted as
  cache entries, so one leftover could push the cache over its size limit
  and evict valid `.jpg` entries at startup
- B5: the scaled-decode target was not axis-swapped for transposing Exif
  orientations (5-8), so rotated phone photos decoded their thumbnail
  width too small and the `scaledToWidth` fixup upscaled it — blurrier,
  wrong aspect
"""
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QImageReader

from utils.thumbnail_cache import (clear_cache, evict_to_limit,
                                   get_cache_path, get_cache_size_bytes,
                                   get_thumbnail_cache_dir, has_cache_files)
from utils.thumbnail_generation import (ThumbnailCacheEvictionTask,
                                        ThumbnailGenerationTask,
                                        ThumbnailGenerationWorker)

from tests.helpers import make_image


def _mse(a: QImage, b: QImage) -> float:
    """The mean squared error per channel of two same-sized images."""
    a = a.convertToFormat(QImage.Format.Format_RGB32)
    b = b.convertToFormat(QImage.Format.Format_RGB32)
    assert a.size() == b.size()
    total = 0
    for y in range(a.height()):
        for x in range(a.width()):
            pa = a.pixel(x, y)
            pb = b.pixel(x, y)
            for shift in (16, 8, 0):  # R, G, B (alpha ignored)
                diff = ((pa >> shift) & 0xFF) - ((pb >> shift) & 0xFF)
                total += diff * diff
    return total / (a.width() * a.height() * 3)


def _block_cache_dir(tmp_path: Path, monkeypatch):
    """Point the platform cache directory at a temp dir with a REGULAR
    FILE at `<xdg>/taggui-describe`, so the cache directory's
    `mkdir(parents=True)` raises `NotADirectoryError` (an `OSError`)."""
    cache_base = tmp_path / 'xdg-cache'
    monkeypatch.setenv('XDG_CACHE_HOME', str(cache_base))
    blocker = cache_base / 'taggui-describe'
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text('not a directory')
    return cache_base / 'taggui-describe' / 'thumbnails'


def _fresh_cache_dir(tmp_path: Path, monkeypatch) -> Path:
    """Point the platform cache directory at a fresh (creatable) temp dir
    and return the cache directory itself."""
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg-cache'))
    return get_thumbnail_cache_dir()


class TestUncreatableCacheDirectory:
    def test_get_thumbnail_cache_dir_does_not_raise(self, tmp_path,
                                                     monkeypatch):
        blocked = _block_cache_dir(tmp_path, monkeypatch)
        # Returns the (nonexistent) path without raising: a missing cache
        # directory is not an error, it just means there is no cache.
        assert get_thumbnail_cache_dir() == blocked

    def test_cache_path_does_not_raise(self, tmp_path, monkeypatch):
        _block_cache_dir(tmp_path, monkeypatch)
        path = get_cache_path('deadbeef', 100)
        assert path.name == 'deadbeef_100.jpg'

    def test_thumbnail_task_degrades_to_a_plain_decode(self, tmp_path,
                                                       monkeypatch):
        # The reported regression: every task for an image WITH a content
        # hash raised inside `run()` (the unguarded `mkdir`), so the app
        # ran with no thumbnails at all. `run` must deliver a real
        # (uncached) thumbnail instead.
        expected_dir = _block_cache_dir(tmp_path, monkeypatch)
        image_path = make_image(tmp_path / 'image.png')

        worker = ThumbnailGenerationWorker()
        ready = []
        worker.thumbnail_ready.connect(
            lambda row, image, generation: ready.append(image))
        registry = set()
        task = ThumbnailGenerationTask(0, image_path, 100, 1, worker,
                                       registry, content_hash='deadbeef')

        task.run()  # must not raise

        # The null image is skipped by the `thumbnail_ready` slot, so a
        # delivered (non-null) image proves the fallback decode ran — and
        # the task removed itself from the registry.
        assert len(ready) == 1
        assert not ready[0].isNull()
        assert task not in registry
        # Nothing was cached (the directory does not exist).
        assert not expected_dir.exists()

    def test_thumbnail_task_degrades_to_a_null_image(self, tmp_path,
                                                     monkeypatch):
        # Even a decode failure must not escape `run`: the task then
        # emits a null image (skipped by the `thumbnail_ready` slot) and
        # the row simply stays thumbnail-less.
        _block_cache_dir(tmp_path, monkeypatch)
        image_path = make_image(tmp_path / 'image.png')

        worker = ThumbnailGenerationWorker()
        ready = []
        worker.thumbnail_ready.connect(
            lambda row, image, generation: ready.append(image))
        task = ThumbnailGenerationTask(0, image_path, 100, 1, worker,
                                       set(), content_hash='deadbeef')
        def _cache_boom():
            raise RuntimeError('cache boom')

        def _decode_boom():
            raise RuntimeError('decode boom')

        monkeypatch.setattr(task, '_generate_thumbnail', _cache_boom)
        monkeypatch.setattr(task, '_decode', _decode_boom)

        task.run()  # must not raise

        assert len(ready) == 1
        assert ready[0].isNull()

    def test_eviction_task_does_not_raise(self, tmp_path, monkeypatch):
        import utils.thumbnail_generation as generation_module
        _block_cache_dir(tmp_path, monkeypatch)

        def _boom(max_bytes):
            raise OSError('eviction boom')

        # The task calls the name binding in its own module.
        monkeypatch.setattr(generation_module, 'evict_to_limit', _boom)

        registry = set()
        task = ThumbnailCacheEvictionTask(1024, registry)

        task.run()  # must not raise

        assert task not in registry


class TestTransposedOrientationTarget:
    # Regression (B5): `QImageReader` scales to *exactly* the given size
    # BEFORE applying the Exif orientation transform, so a transposing
    # orientation (5-8 — the common rotated phone photo) needs the target's
    # axes swapped. With the unswapped target the thumbnail's width is
    # decoded too small and the `scaledToWidth` fixup upscales it — a
    # visibly blurrier image with the wrong aspect.

    @staticmethod
    def _oriented_photo(path: Path) -> Path:
        """A 2400x1600 gradient stored with Exif orientation 6 (rotate 90
        CW): it displays as 200x300 at a thumbnail width of 200."""
        import numpy as np
        from PIL import Image as PilImage
        width, height = 2400, 1600
        xs = np.arange(width)[None, :]
        ys = np.arange(height)[:, None]
        array = np.zeros((height, width, 3), dtype=np.uint8)
        array[..., 0] = (xs * 255 // width).astype(np.uint8)
        array[..., 1] = (ys * 255 // height).astype(np.uint8)
        array[..., 2] = ((xs + ys) * 255 // (width + height)
                         ).astype(np.uint8)
        exif = PilImage.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 CW
        PilImage.fromarray(array, 'RGB').save(
            path, format='JPEG', quality=90, exif=exif.tobytes())
        return path

    def test_transposed_orientation_decodes_at_the_swapped_target(
            self, tmp_path):
        path = self._oriented_photo(tmp_path / 'photo.jpg')
        worker = ThumbnailGenerationWorker()
        ready = []
        worker.thumbnail_ready.connect(
            lambda row, image, generation: ready.append(image))
        task = ThumbnailGenerationTask(0, path, 200, 1, worker, set(),
                                       content_hash=None)  # no cache
        task.run()

        thumbnail = ready[0]
        # The display aspect (2:3) at width 200 is exactly 200x300: the
        # swapped target decodes straight to it. The unswapped target would
        # decode the width too small (133) and the `scaledToWidth` fixup
        # would upscale it to 200x301 — the wrong aspect, blurrier.
        assert thumbnail.size() == QSize(200, 300)

        # Quality: close to a full-decode reference scaled smoothly (the
        # measured MSE of the swapped target is ~0.5; a blurry upscale is
        # far above the threshold).
        reference = QImageReader(str(path))
        reference.setAutoTransform(True)
        reference = reference.read().scaledToWidth(
            200, Qt.TransformationMode.SmoothTransformation)
        assert _mse(thumbnail, reference) < 25


class TestTempFileCacheAccounting:
    # Regression (n2): `_is_cache_file` matched both `.jpg` and `.tmp`, so
    # a crash-leftover temp file (an in-flight save artifact) counted as a
    # cache entry — one leftover could push the cache over its size limit
    # (evicting valid `.jpg` entries at startup) and the eviction loop
    # could even delete a `.tmp` a running session is still writing.

    def test_cache_size_ignores_temp_files(self, tmp_path, monkeypatch):
        cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
        (cache_dir / 'aaa.jpg').write_bytes(b'x' * 100)
        (cache_dir / 'bbb.jpg.1.2.tmp').write_bytes(b'x' * (4 * 1024 * 1024))
        assert get_cache_size_bytes() == 100

    def test_eviction_ignores_temp_files(self, tmp_path, monkeypatch):
        cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
        (cache_dir / 'aaa.jpg').write_bytes(b'x' * 100)
        (cache_dir / 'bbb.jpg.1.2.tmp').write_bytes(b'x' * (4 * 1024 * 1024))
        # The `.jpg` total (100 B) is under the limit; the `.tmp` (4 MiB)
        # would push it over only if it were counted.
        evict_to_limit(1024)
        assert (cache_dir / 'aaa.jpg').is_file()  # not evicted
        # A temp file is never evicted (it may belong to a running save).
        assert (cache_dir / 'bbb.jpg.1.2.tmp').is_file()

    def test_clear_cache_deletes_temp_files_too(self, tmp_path, monkeypatch):
        cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
        (cache_dir / 'aaa.jpg').write_bytes(b'x')
        (cache_dir / 'bbb.jpg.1.2.tmp').write_bytes(b'x')
        # `clear_cache` is the one operation that removes the leftovers
        # (existing behavior — keep it green).
        assert clear_cache() == 2


def test_has_cache_files_reports_emptiness(tmp_path, monkeypatch):
    # O1: a cheap emptiness probe — the settings dialog's "Clear Thumbnail
    # Cache" confirmation only needs to know whether there is anything, and
    # this never stats a large cache the way `get_cache_size_bytes` does.
    cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
    # The cache directory exists but is empty (get_thumbnail_cache_dir
    # creates it): no finished thumbnails.
    assert has_cache_files() is False
    # A finished thumbnail: not empty.
    (cache_dir / 'aaa.jpg').write_bytes(b'x')
    assert has_cache_files() is True
    # A leftover temp file alone is not a cache file.
    (cache_dir / 'aaa.jpg').unlink()
    (cache_dir / 'leftover.jpg.1.2.tmp').write_bytes(b'x')
    assert has_cache_files() is False


def test_has_cache_files_degrades_to_false_on_an_unusable_cache_dir(
        tmp_path, monkeypatch):
    # An uncreatable cache directory simply means there are no cache files.
    _block_cache_dir(tmp_path, monkeypatch)
    assert has_cache_files() is False
