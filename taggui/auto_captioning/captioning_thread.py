from datetime import datetime
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QThread, Qt, Signal

from models.image_list_model import ImageListModel
from utils.enums import CaptionPosition
from utils.image import Image
from utils.settings import get_tag_separator


def add_caption_to_description(description: str, caption: str,
                               caption_position: CaptionPosition) -> str:
    if not caption:
        return None
    separator = ' '
    # Prevent white space from being added if there is no description
    if not description:
        separator = ''
    if caption_position == CaptionPosition.BEFORE_DESCRIPTION:
        return f"{caption}{separator}{description}"
    if caption_position == CaptionPosition.AFTER_DESCRIPTION:
        return f"{description}{separator}{caption}"
    if caption_position == CaptionPosition.OVERWRITE_DESCRIPTION:
        return caption
    return None


def add_caption_to_tags(tags: list[str], caption: str,
                        caption_position: CaptionPosition) -> list[str]:
    if not caption:
        return tags
    tag_separator = get_tag_separator()
    # The caption's tags, cleaned: whitespace-only pieces are dropped and
    # duplicates removed case-insensitively (the first occurrence wins, so
    # its letter case is kept) — the same rule as the Image Tags pane and
    # `ImageListModel.add_tags_per_image`: an image must never store the
    # same tag twice, whatever the path that added it.
    seen: set[str] = set()
    new_tags: list[str] = []
    for tag in caption.split(tag_separator):
        tag = tag.strip()
        if not tag:
            continue
        folded = tag.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        new_tags.append(tag)
    # Make a copy of the tags so that the tags in the image list model are
    # not modified.
    tags = tags.copy()
    if caption_position == CaptionPosition.BEFORE_FIRST_TAG:
        # The caption's tags go in front, skipping ones the image already
        # has (case-insensitively).
        existing = {tag.casefold() for tag in tags}
        tags[:0] = [tag for tag in new_tags
                    if tag.casefold() not in existing]
    elif caption_position == CaptionPosition.AFTER_LAST_TAG:
        existing = {tag.casefold() for tag in tags}
        tags.extend(tag for tag in new_tags if tag.casefold() not in existing)
    elif caption_position == CaptionPosition.OVERWRITE_FIRST_TAG:
        if tags:
            # The first tag is replaced, so a caption tag equal to it is
            # simply kept; the remaining tags are still deduped against.
            remaining = tags[1:]
            existing = {tag.casefold() for tag in remaining}
            kept = [tag for tag in new_tags
                    if tag.casefold() not in existing]
            tags[:] = kept + remaining
        else:
            tags = new_tags
    elif caption_position == CaptionPosition.OVERWRITE_ALL_TAGS:
        # The whole list is replaced, so only the caption's own dedup
        # applies.
        tags = new_tags
    return tags


def format_duration(seconds: float) -> str:
    seconds_per_minute = 60
    seconds_per_hour = 60 * seconds_per_minute
    seconds_per_day = 24 * seconds_per_hour
    if seconds < seconds_per_minute:
        return f'{seconds:.1f} seconds'
    if seconds < seconds_per_hour:
        minutes = seconds / seconds_per_minute
        return f'{minutes:.1f} minutes'
    if seconds < seconds_per_day:
        hours = seconds / seconds_per_hour
        return f'{hours:.1f} hours'
    days = seconds / seconds_per_day
    return f'{days:.1f} days'


class CaptioningThread(QThread):
    text_outputted = Signal(str)
    clear_console_text_edit_requested = Signal()
    # The image's path, the caption, and the tags with the caption added.
    # The path — not an index — is the image's identity: the list can shift
    # between the emission (worker thread) and the handler (GUI thread), and
    # the handler re-resolves the row by path. The third parameter must be
    # declared as `list` instead of `list[str]` for it to work.
    caption_generated = Signal(str, str, list)
    progress_bar_update_requested = Signal(int)

    def __init__(self, parent, image_list_model: ImageListModel,
                 selected_images: list[Image],
                 caption_settings: dict, tag_separator: str,
                 models_directory_path: Path | None):
        super().__init__(parent)
        self.image_list_model = image_list_model
        # The selection's images, by path — captured here, on the GUI
        # thread and before the run starts, from the Image objects the
        # caller resolved while the selection was guaranteed fresh (it
        # resolves them before any confirmation dialog's nested event loop,
        # where an in-flight refresh could shift the rows and stale indices
        # would read the wrong image — or no image at all). The model list
        # can shift while the run is in flight (the user's deletes, a
        # "Sort by" re-sort, a refresh that re-applies the sort): the
        # thread re-resolves each image by path at iteration time.
        self.image_paths = [image.path for image in selected_images]
        self.caption_settings = caption_settings
        self.tag_separator = tag_separator
        self.models_directory_path = models_directory_path
        self.is_error = False
        self.is_canceled = False

    def run_captioning(self):
        manager = self.parent().model_manager
        # Clear any stale output from a previous run before the (possibly
        # long) model load starts.
        self.clear_console_text_edit_requested.emit()

        def log(text):
            self.write(text)   # emits text_outputted -> console

        def on_load_error(message):
            if self.is_canceled:
                # The user canceled while the model was loading. That is the
                # expected outcome of `ModelSubprocessManager.cancel()`
                # terminating the worker, not an error.
                print('Canceled captioning (the model was still loading).')
                return
            self.is_error = True
            print(message)

        loaded = manager.ensure_model(
            self.caption_settings, self.models_directory_path, self.tag_separator,
            log=log,
            on_load_error=on_load_error)
        if not loaded or self.is_canceled:
            return
        selected_image_count = len(self.image_paths)
        are_multiple_images_selected = selected_image_count > 1
        captioning_start_datetime = datetime.now()
        caption_position = self.caption_settings['caption_position']
        for i, image_path in enumerate(self.image_paths):
            start_time = perf_counter()
            if self.is_canceled:
                return
            # Re-resolve the image at iteration time: the list may have
            # shifted since the paths were captured.
            row = self.image_list_model.path_to_row(image_path)
            if row is None:
                # The image is no longer in the list (a delete, or a
                # directory reload without it): nothing to caption here, and
                # skipping it must not abort the run.
                print(f'Skipping {image_path.name}: the image is no longer '
                      f'in the list.')
                continue
            image = self.image_list_model.data(
                self.image_list_model.index(row, 0), Qt.ItemDataRole.UserRole)
            # Maybe prompt/caption settings to the payload to update whatever settings are needed?
            payload = {
                'path': str(image_path),
                'tags': list(image.tags),
                'description': getattr(image, 'description', ''),
            }
            try:
                caption, console_output_caption = manager.caption(payload, log=log)
            except RuntimeError as exception:
                if not manager.is_alive():
                    # The worker process is gone, so no further images can be
                    # captioned. Stop the whole run.
                    if self.is_canceled:
                        # `ModelSubprocessManager.cancel()` terminated the
                        # worker to stop an in-flight generation. That is the
                        # expected outcome of a cancel, not an error.
                        print(f'Canceled captioning of {image_path.name}.')
                        return
                    print(f'Aborting captioning: {str(exception)}')
                    self.is_error = True
                    return
                print(f'Skipping {image_path.name} due to error: {str(exception)}')
                continue
            if caption_position != CaptionPosition.DO_NOT_ADD:
                tags = add_caption_to_tags(image.tags, caption, caption_position)
                description = add_caption_to_description(image.description, caption, caption_position)
                self.caption_generated.emit(str(image_path), description, tags)
            if are_multiple_images_selected:
                self.progress_bar_update_requested.emit(i + 1)
            if console_output_caption is None:
                console_output_caption = caption
            print(f'{image_path.name} ({perf_counter() - start_time:.1f} s):\n'
                  f'{console_output_caption}')
        if are_multiple_images_selected:
            captioning_end_datetime = datetime.now()
            total_captioning_duration = ((captioning_end_datetime
                                          - captioning_start_datetime)
                                         .total_seconds())
            average_captioning_duration = (total_captioning_duration /
                                           selected_image_count)
            print(f'Finished captioning {selected_image_count} images in '
                  f'{format_duration(total_captioning_duration)} '
                  f'({average_captioning_duration:.1f} s/image) at '
                  f'{captioning_end_datetime.strftime("%Y-%m-%d %H:%M:%S")}.')

    def run(self):
        try:
            self.run_captioning()
        except Exception as exception:
            self.is_error = True
            # Show the error message in the console text edit.
            raise exception

    def write(self, text: str):
        self.text_outputted.emit(text)

    def flush(self):
        pass  # No buffering — each write() emits immediately via Qt signal

    def isatty(self) -> bool:
        return False  # Not a real TTY; prevents colour-code injection attempts
