"""
`CaptioningThread.run_captioning` against a duck-typed fake manager (the
`ensure_model` / `caption` / `is_alive` interface):

- the console is cleared *before* the (possibly long) model load
- the per-image loop order and the payload (`path`, `tags`, `description`)
- `caption_generated` payloads per `caption_position` (cross-checked
  against `add_caption_to_tags` / `add_caption_to_description`)
- the selection is resolved by path: an image deleted from the list during
  the run is skipped (never aborting the run), and shifted rows are
  followed to the image's new position
- `progress_bar_update_requested` only for multi-image runs
- the error paths: a per-image error skips the image (the worker is still
  alive), a dead worker stops the whole run, and a dead worker *with*
  `is_canceled` set is a clean stop (a cancel is never an error)
- `run()` wraps unexpected exceptions in `is_error`

The thread body is driven directly (`run_captioning()`), so no second
thread and no event loop are needed.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QAbstractListModel, QObject, Qt

from auto_captioning.captioning_thread import (
    CaptioningThread,
    add_caption_to_tags,
)
from utils.enums import CaptionPosition
from utils.image import Image


def _image(name: str, tags: list[str], description: str) -> Image:
    return Image(path=Path(f'/x/{name}'), dimensions=(1, 1), tags=list(tags),
                 description=description)


def _images() -> list[Image]:
    return [_image('a.png', ['a'], 'd1'), _image('b.png', ['b'], 'd2')]


def _settings(position: CaptionPosition =
              CaptionPosition.BEFORE_FIRST_TAG) -> dict:
    return {
        'model_id': 'owner/model',
        'prompt': '',
        'caption_position': position,
        'device': 'CPU',
        'gpu_index': 0,
        'load_in_4_bit': False,
        'remove_tag_separators': True,
        'generation_parameters': {},
        'wd_tagger_settings': {},
    }


class _FakeImageModel(QAbstractListModel):
    """Duck for `ImageListModel`: the thread calls
    `data(index, Qt.ItemDataRole.UserRole)` and `path_to_row(path)`; the
    selected images themselves are passed to the constructor. A real
    `QAbstractListModel` because PySide6 exposes no public `QModelIndex`
    constructor — the thread's per-image lookups go through a model's
    `index()`."""

    def __init__(self, images: list[Image]):
        super().__init__()
        self.images = images

    def rowCount(self, parent=None) -> int:
        return len(self.images)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        return self.images[index.row()]

    def path_to_row(self, path):
        # Resolved against the current list: the row-shift tests delete
        # images from `self.images` after the selection was captured.
        for row, image in enumerate(self.images):
            if image.path == path:
                return row
        return None


class _FakeManager:
    def __init__(self):
        self.ensure_calls = []
        self.caption_calls = []
        self.alive = True
        self.ensure_result = True
        self.load_error = None
        self.ensure_raises = None
        self.ensure_log = None
        self.captions = {}          # path -> (caption, console_output)
        self.caption_errors = {}    # path -> RuntimeError message
        self.on_caption = None      # hook: called with the payload

    def ensure_model(self, caption_settings, models_directory_path,
                     tag_separator, log, on_load_error):
        self.ensure_calls.append((caption_settings, models_directory_path,
                                  tag_separator))
        if self.ensure_raises is not None:
            raise self.ensure_raises
        if self.ensure_log is not None:
            log(self.ensure_log)
        if self.load_error is not None:
            on_load_error(self.load_error)
            return False
        return self.ensure_result

    def is_alive(self):
        return self.alive

    def caption(self, payload, log):
        self.caption_calls.append(dict(payload))
        if self.on_caption is not None:
            self.on_caption(payload)
        if payload['path'] in self.caption_errors:
            raise RuntimeError(self.caption_errors[payload['path']])
        return self.captions.get(payload['path'], ('a caption', None))


def _thread(images: list[Image], manager: _FakeManager,
            settings: dict | None = None) -> CaptioningThread:
    parent = QObject()
    parent.model_manager = manager
    model = _FakeImageModel(images)
    thread = CaptioningThread(
        parent, model, images,
        settings or _settings(), ', ', Path('/models'))
    # Keep a Python reference to the C++ parent: dropping it would delete
    # the QObject (and with it the QThread's C++ object) mid-test.
    thread._test_parent = parent
    return thread


# --- the per-image loop ------------------------------------------------------------


class TestRunCaptioning:

    def test_console_is_cleared_before_the_model_load(self, qapp):
        manager = _FakeManager()
        thread = _thread(_images(), manager)
        events = []
        thread.clear_console_text_edit_requested.connect(
            lambda: events.append('clear'))
        real_ensure = manager.ensure_model

        def ensure(*args, **kwargs):
            events.append('ensure')
            return real_ensure(*args, **kwargs)

        manager.ensure_model = ensure
        thread.run_captioning()
        assert events[0] == 'clear'
        assert events.index('clear') < events.index('ensure')

    def test_the_payload_carries_path_tags_and_description(self, qapp):
        manager = _FakeManager()
        images = _images()
        thread = _thread(images, manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        thread.run_captioning()
        assert manager.caption_calls == [
            {'path': '/x/a.png', 'tags': ['a'], 'description': 'd1'},
            {'path': '/x/b.png', 'tags': ['b'], 'description': 'd2'},
        ]
        # The tags list is a copy: later edits to the image never alias the
        # payload that was already sent to the worker.
        assert manager.caption_calls[0]['tags'] is not images[0].tags
        assert len(generated) == 2
        assert [entry[0] for entry in generated] == [
            '/x/a.png', '/x/b.png']

    def test_default_caption_and_console_output(self, qapp):
        # The fake answers with ('a caption', None) for unknown paths; the
        # None console output is replaced by the caption itself for the
        # console print (pinned by the payload the thread computes).
        manager = _FakeManager()
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        thread.run_captioning()
        # The signal is typed `Signal(str, str, list)`: a `None`
        # description is delivered as `''` (the C++ `QString` conversion).
        # The app's handler branches on truthiness, so the two are
        # equivalent to it.
        assert generated == [
            ('/x/a.png', '', ['a caption', 'a']),
            ('/x/b.png', '', ['a caption', 'b']),
        ]

    def test_caption_positions(self, qapp):
        cases = {
            # position -> (expected description, expected tags). The `''`
            # is the `None` a tag position produces, after the typed
            # signal's str conversion (see test_default_caption...).
            CaptionPosition.BEFORE_FIRST_TAG: ('', ['cap', 'a']),
            CaptionPosition.AFTER_LAST_TAG: ('', ['a', 'cap']),
            CaptionPosition.OVERWRITE_FIRST_TAG: ('', ['cap']),
            CaptionPosition.OVERWRITE_ALL_TAGS: ('', ['cap']),
            CaptionPosition.BEFORE_DESCRIPTION: ('cap d1', ['a']),
            CaptionPosition.AFTER_DESCRIPTION: ('d1 cap', ['a']),
            CaptionPosition.OVERWRITE_DESCRIPTION: ('cap', ['a']),
        }
        for position, (description, tags) in cases.items():
            manager = _FakeManager()
            manager.captions = {'/x/a.png': ('cap', 'console')}
            thread = _thread([_image('a.png', ['a'], 'd1')], manager,
                             _settings(position))
            generated = []
            thread.caption_generated.connect(
                lambda path, description, tags:
                generated.append((description, tags)))
            thread.run_captioning()
            assert generated == [(description, tags)], position

    def test_do_not_add_still_captions_but_emits_nothing(self, qapp):
        manager = _FakeManager()
        thread = _thread(_images(), manager,
                         _settings(CaptionPosition.DO_NOT_ADD))
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        thread.run_captioning()
        # Both images were captioned by the worker...
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png', '/x/b.png']
        # ...but nothing was applied to the model.
        assert generated == []

    def test_progress_only_for_multi_image_runs(self, qapp):
        manager = _FakeManager()
        thread = _thread(_images(), manager)
        progress = []
        thread.progress_bar_update_requested.connect(progress.append)
        thread.run_captioning()
        assert progress == [1, 2]

        manager = _FakeManager()
        thread = _thread(_images()[:1], manager)
        progress = []
        thread.progress_bar_update_requested.connect(progress.append)
        thread.run_captioning()
        assert progress == []

    def test_worker_logs_reach_the_console_signal(self, qapp):
        manager = _FakeManager()
        manager.ensure_log = 'loading the model'
        thread = _thread(_images(), manager)
        output = []
        thread.text_outputted.connect(output.append)
        thread.run_captioning()
        assert 'loading the model' in output


# --- the error paths ----------------------------------------------------------------


class TestErrorPaths:

    def test_a_per_image_error_skips_the_image(self, qapp):
        manager = _FakeManager()
        manager.caption_errors = {'/x/a.png': 'the caption blew up'}
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        thread.run_captioning()
        # The worker is still alive: the run continues with the next image.
        assert thread.is_error is False
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png', '/x/b.png']
        assert generated == [('/x/b.png', '', ['a caption', 'b'])]

    def test_a_dead_worker_stops_the_run_with_an_error(self, qapp):
        manager = _FakeManager()
        manager.alive = False
        manager.caption_errors = {'/x/a.png': 'the worker died'}
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        thread.run_captioning()
        assert thread.is_error is True
        # The run stopped at the first image.
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png']
        assert generated == []

    def test_a_dead_worker_after_a_cancel_is_a_clean_stop(self, qapp):
        # `ModelSubprocessManager.cancel()` terminates the worker to stop
        # an in-flight generation: the resulting process death is the
        # expected outcome of a cancel, not an error.
        manager = _FakeManager()
        manager.alive = False
        manager.caption_errors = {'/x/a.png': 'the worker died'}
        thread = _thread(_images(), manager)
        thread.is_canceled = True
        thread.run_captioning()
        assert thread.is_error is False

    def test_cancelling_between_images_stops_the_run(self, qapp):
        manager = _FakeManager()

        def cancel_on_first_caption(payload):
            thread.is_canceled = True

        manager.on_caption = cancel_on_first_caption
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        thread.run_captioning()
        assert thread.is_error is False
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png']
        assert [entry[0] for entry in generated] == ['/x/a.png']

    def test_a_failed_load_sets_the_error_flag(self, qapp):
        manager = _FakeManager()
        manager.load_error = 'the model could not be loaded'
        thread = _thread(_images(), manager)
        thread.run_captioning()
        assert thread.is_error is True
        assert manager.caption_calls == []

    def test_a_failed_load_after_a_cancel_is_a_clean_stop(self, qapp):
        # Canceling while the model is still loading terminates the worker
        # in the middle of the load: also a clean stop.
        manager = _FakeManager()
        manager.load_error = 'the model could not be loaded'
        thread = _thread(_images(), manager)
        thread.is_canceled = True
        thread.run_captioning()
        assert thread.is_error is False
        assert manager.caption_calls == []

    def test_an_unexpected_exception_sets_the_error_and_reraises(self, qapp):
        manager = _FakeManager()
        manager.ensure_raises = ValueError('kaboom')
        thread = _thread(_images(), manager)
        with pytest.raises(ValueError, match='kaboom'):
            thread.run()
        assert thread.is_error is True


# --- the caption's tags must not duplicate the image's tags --------------------------


class TestCaptionTagDedup:
    """`add_caption_to_tags` must not store a tag the image already has:
    the Image Tags pane rejects such additions with feedback
    (`ImageTagsEditor.add_tag`), and `ImageListModel.add_tags_per_image`
    skips them (case-insensitively) — the caption path, which adds model
    output back to an image that is usually already tagged, must follow
    the same rule. Otherwise a re-caption stores the same tag twice on
    one image, and the All Tags count (how many images use the tag)
    diverges from the `tag:` filter, which counts images."""

    def test_existing_tags_are_not_added_again(self, qapp):
        # The caption repeats one of the image's tags, in any letter case.
        assert add_caption_to_tags(
            ['cat'], 'cat, dog', CaptionPosition.AFTER_LAST_TAG) == \
            ['cat', 'dog']
        assert add_caption_to_tags(
            ['cat'], 'Cat, dog', CaptionPosition.BEFORE_FIRST_TAG) == \
            ['dog', 'cat']

    def test_the_caption_dedupes_its_own_tags(self, qapp):
        assert add_caption_to_tags(
            [], 'cat, cat, dog', CaptionPosition.OVERWRITE_ALL_TAGS) == \
            ['cat', 'dog']
        # First occurrence wins (its letter case is kept).
        assert add_caption_to_tags(
            [], 'Cat, cat', CaptionPosition.OVERWRITE_ALL_TAGS) == ['Cat']

    def test_overwrite_first_tag_dedupes_against_the_remaining_tags(
            self, qapp):
        # The replaced first tag comes back through the caption, and the
        # caption repeats a tag further down the list: neither is stored
        # twice.
        assert add_caption_to_tags(
            ['cat', 'dog'], 'cat, mouse',
            CaptionPosition.OVERWRITE_FIRST_TAG) == ['cat', 'mouse', 'dog']
        assert add_caption_to_tags(
            ['cat', 'dog'], 'dog, mouse',
            CaptionPosition.OVERWRITE_FIRST_TAG) == ['mouse', 'dog']

    def test_whitespace_only_tags_are_dropped(self, qapp):
        assert add_caption_to_tags(
            ['x'], 'a, ,  , b', CaptionPosition.AFTER_LAST_TAG) == \
            ['x', 'a', 'b']

    def test_an_empty_caption_changes_nothing(self, qapp):
        assert add_caption_to_tags(
            ['cat'], '', CaptionPosition.AFTER_LAST_TAG) == ['cat']
        assert add_caption_to_tags(
            [], '   ', CaptionPosition.AFTER_LAST_TAG) == []


# --- a run whose model list shifts (deletes during the run) ---------------------------


class TestRowShiftsDuringTheRun:
    """The selection is captured when the run starts. While the run is in
    flight the model list can shift (the user's deletions, a "Sort by"
    re-sort, a refresh that re-applies the sort): the thread must then
    read and write the right images, which it does by resolving each
    image by its path instead of the captured index (an out-of-range
    index reads `None` from `ImageListModel.data` and used to abort the
    whole run; a shifted one used to caption the wrong image)."""

    def _thread_with(self, images, manager):
        parent = QObject()
        parent.model_manager = manager
        model = _FakeImageModel(images)
        thread = CaptioningThread(
            parent, model, images,
            _settings(), ', ', Path('/models'))
        thread._test_parent = parent
        return thread

    def test_a_removed_image_is_skipped_and_the_run_continues(self, qapp):
        manager = _FakeManager()
        images = _images()
        thread = self._thread_with(images, manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, description, tags)))
        # The first image is deleted from the model after the selection
        # was captured: the thread must neither read nor write it.
        del images[0]
        thread.run_captioning()
        assert thread.is_error is False
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/b.png']
        assert generated == [('/x/b.png', '', ['a caption', 'b'])]

    def test_shifted_rows_are_captioned_from_their_new_positions(self, qapp):
        manager = _FakeManager()
        images = [_image('a.png', ['a'], 'd1'),
                  _image('b.png', ['b'], 'd2'),
                  _image('c.png', ['c'], 'd3')]
        thread = self._thread_with(images, manager)
        generated = []
        thread.caption_generated.connect(
            lambda path, description, tags:
            generated.append((path, tags)))
        # 'b.png' is deleted after the selection was captured: 'c.png'
        # moves from row 2 to row 1, and the index the thread captured
        # for it is out of range.
        images.remove(images[1])
        thread.run_captioning()
        assert thread.is_error is False
        # Each surviving image is captioned from its own (shifted) row
        # with its own tags.
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png', '/x/c.png']
        assert generated == [
            ('/x/a.png', ['a caption', 'a']),
            ('/x/c.png', ['a caption', 'c'])]
