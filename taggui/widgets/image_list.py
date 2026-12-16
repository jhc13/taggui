import os
import shutil
from collections import Counter
from enum import Enum
from functools import reduce
from operator import or_
from pathlib import Path

from PySide6.QtCore import (QByteArray, QFile, QItemSelection,
                            QItemSelectionModel, QItemSelectionRange,
                            QModelIndex, QRect, QSize, QUrl, Qt, Signal, Slot)
from PySide6.QtGui import (QColor, QContextMenuEvent, QDesktopServices,
                           QFont, QFontMetrics, QIcon, QPainter, QKeyEvent,
                           QPalette, QPen, QPixmap)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDockWidget,
                               QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListView, QMenu, QMessageBox, QProgressBar,
                               QPushButton,
                               QStyle, QStyleOptionViewItem,
                               QStyledItemDelegate, QVBoxLayout, QWidget)
from pyparsing import (CaselessKeyword, CaselessLiteral, Group, OpAssoc,
                       ParseException, QuotedString, Suppress, Word,
                       infix_notation, nums, one_of, printables)

from dialogs.filter_help_dialog import FilterHelpDialog
from models.image_export import list_existing_names, unique_name
from models.proxy_image_list_model import ProxyImageListModel
from utils.enums import ImageListSortBy, SortOrder
from utils.image import Image
from utils.settings import DEFAULT_SETTINGS, get_settings
from utils.settings_widgets import (FocusedScrollSettingsComboBox,
                                    SettingsComboBox)
from utils.utils import (get_confirmation_dialog_reply, get_resource_path,
                         pluralize)


def replace_filter_wildcards(filter_: str | list) -> str | list:
    """
    Replace escaped wildcard characters to make them compatible with the
    `fnmatch` module.
    """
    if isinstance(filter_, str):
        filter_ = filter_.replace(r'\*', '[*]').replace(r'\?', '[?]')
        return filter_
    replaced_filter = []
    for element in filter_:
        replaced_element = replace_filter_wildcards(element)
        replaced_filter.append(replaced_element)
    return replaced_filter


def format_error_summary(errors: list[str], max_shown: int = 10) -> str:
    """The lines of a list of error messages, for a single error dialog."""
    lines = errors[:max_shown]
    if len(errors) > max_shown:
        lines.append(f'...and {len(errors) - max_shown} more.')
    return '\n'.join(lines)


def trash_images(parent, image_paths: list[Path],
                 all_image_paths: list[Path]) -> list[Path]:
    """Move the images (and their caption files) to the Recycle Bin, without
    confirmation. A caption file that another loaded image still uses
    (`a.png` and `a.jpg` sharing `a.txt`) is kept. Any errors are shown in a
    single dialog. `all_image_paths` are all the loaded images' paths.
    Returns the paths of the images that were moved to the Recycle Bin."""

    def caption_key(image_path: Path) -> str:
        # The image's caption file, as a comparison key: ignoring upper/lower
        # case makes `a.TXT` and `a.txt` the same caption on every platform.
        return os.path.normcase(str(image_path.with_suffix('.txt')))

    # How many of the loaded images use each caption file. A caption file is
    # trashed only once no remaining loaded image uses it (an image that
    # could not be deleted, or `a.jpg` sharing `a.txt` with `a.png`).
    caption_users = Counter(caption_key(image_path)
                            for image_path in all_image_paths)
    errors = []
    deleted = []
    # Caption key -> caption file of a successfully deleted image.
    orphaned_captions: dict[str, Path] = {}
    for image_path in image_paths:
        if not QFile(image_path).moveToTrash():
            errors.append(f'{image_path.name} could not be moved to the '
                          f'Recycle Bin.')
            continue
        deleted.append(image_path)
        caption_file_path = image_path.with_suffix('.txt')
        if caption_file_path.exists():
            key = caption_key(image_path)
            orphaned_captions[key] = caption_file_path
            caption_users[key] -= 1
    for key, caption_file_path in orphaned_captions.items():
        if caption_users[key] > 0:
            continue
        caption_file = QFile(caption_file_path)
        if caption_file.exists() and not caption_file.moveToTrash():
            errors.append(f'Caption file {caption_file_path.name} could '
                          f'not be moved to the Recycle Bin.')
    if errors:
        image_count = len(image_paths)
        failed_count = image_count - len(deleted)
        heading = (f'{failed_count} of {image_count} '
                   f'{pluralize("image", image_count)} could not '
                   f'be deleted:' if failed_count
                   else 'Some caption files could not be deleted:')
        QMessageBox.critical(
            parent, 'Error', f'{heading}\n\n{format_error_summary(errors)}')
    return deleted


def move_images_to_folder(parent, image_paths: list[Path],
                          destination: Path,
                          all_image_paths: list[Path]
                          ) -> list[tuple[Path, Path]]:
    """Move the images (and their caption files) into `destination`, without
    confirmation. An existing file is never overwritten: a colliding name
    gets a numeric suffix (`cat.jpg`, `cat_1.jpg`, ...), and an image is
    never placed next to an existing caption file it would silently adopt
    (or have its own caption overwrite). A caption file shared by two loaded
    images (`a.png` and `a.jpg` using `a.txt`) is copied rather than moved
    until the last image using it is moved, so the images that stay keep
    their tags. Images that are already in `destination` are skipped. Any
    errors are shown in a single dialog. `all_image_paths` are all the
    loaded images' paths. Returns the (source, destination) path pairs of
    the images that were moved."""

    def caption_key(image_path: Path) -> str:
        # The image's caption file, as a comparison key: ignoring upper/lower
        # case makes `a.TXT` and `a.txt` the same caption on every platform.
        return os.path.normcase(str(image_path.with_suffix('.txt')))

    # How many of the loaded images use each caption file. A caption is only
    # moved away once no image left behind still uses it (an image that
    # could not be moved, or `a.jpg` sharing `a.txt` with `a.png`).
    remaining_users = Counter(caption_key(image_path)
                              for image_path in all_image_paths)
    existing_names = list_existing_names(destination)
    destination_key = os.path.normcase(str(destination.resolve()))
    # Stems (casefolded, like `existing_names`) of the caption files already
    # in `destination`. No image may be moved under a name with one of those
    # stems, whatever its number: its caption file would be placed on top of
    # the existing one (the write below would fail after the image had
    # already been moved) and, on the next load, the image would silently
    # adopt the foreign caption.
    existing_caption_stems = {os.path.splitext(name)[0]
                              for name in existing_names
                              if name.endswith('.txt')}
    errors = []
    moved = []
    skipped = 0
    # Names already planned for earlier images of this batch (casefolded).
    used_names = set()
    # Stems (casefolded) of the destination caption files written by earlier
    # images of this batch. An image that owns its own caption file must not
    # be planned under one of them: its caption write would then land on top
    # of the earlier image's file — and only fail after the image itself had
    # already been moved, stranding it next to a foreign caption (the
    # same-folder shared-caption case is exempt: those images deliberately
    # share one destination caption).
    used_caption_stems: set[str] = set()
    # Source caption key -> caption target keys already written.
    written_captions: dict[str, set[str]] = {}
    for image_path in image_paths:
        if (os.path.normcase(str(image_path.parent.resolve()))
                == destination_key):
            # The image is already in the destination folder.
            skipped += 1
            continue
        # Does an earlier image of this batch that shares this image's
        # caption file already own a destination caption for it? (Same
        # stem in the same source folder, e.g. `cat.jpg` and `cat.png`
        # using `cat.txt`.) Such an image keeps its stem — the pair shares
        # one destination caption, whatever it is.
        caption_file_path = image_path.with_suffix('.txt')
        caption_exists = caption_file_path.exists()
        key = caption_key(image_path)
        shared_caption = caption_exists and key in written_captions
        # `existing_names` holds the names already in `destination`,
        # `used_names` the names planned for earlier images of this batch,
        # `existing_caption_stems` the stems of the caption files already
        # in `destination` (see above), and `used_caption_stems` the stems
        # of the caption files this batch already wrote (see above): every
        # candidate must be free of all of them, so the image is never
        # placed under a name whose caption file it would silently adopt
        # (or that its own caption write would land on top of).
        name = unique_name(
            image_path.name, existing_names | used_names,
            existing_caption_stems if shared_caption
            else existing_caption_stems | used_caption_stems)
        used_names.add(name.casefold())
        destination_path = destination / name
        try:
            # Checked right before writing: never overwrite an existing file
            # (the planning above should already have renamed the image).
            if destination_path.exists() or destination_path.is_symlink():
                raise FileExistsError(f'{destination_path.name} already exists')
            # Unlike `Path.replace`, `shutil.move` also works across drives.
            shutil.move(str(image_path), str(destination_path))
        except OSError as exception:
            errors.append(f'{image_path.name} could not be moved: '
                          f'{exception.strerror or exception}')
            continue
        moved.append((image_path, destination_path))
        caption_file_path = image_path.with_suffix('.txt')
        if not caption_file_path.exists():
            continue
        key = caption_key(image_path)
        remaining_users[key] -= 1
        # The caption is moved (not copied) only once no image left behind
        # still uses it.
        is_last_user = remaining_users[key] <= 0
        destination_caption_path = \
            destination / f'{destination_path.stem}.txt'
        target_caption_key = caption_key(destination_caption_path)
        written_targets = written_captions.setdefault(key, set())
        try:
            if target_caption_key in written_targets:
                # Another moved image that shares this caption already wrote
                # the file; just remove the original once we are the last
                # user of it.
                if is_last_user:
                    caption_file_path.unlink()
            else:
                if (destination_caption_path.exists()
                        or destination_caption_path.is_symlink()):
                    raise FileExistsError(
                        f'{destination_caption_path.name} already exists')
                if is_last_user:
                    shutil.move(str(caption_file_path),
                                str(destination_caption_path))
                else:
                    shutil.copy2(caption_file_path,
                                 destination_caption_path)
                written_targets.add(target_caption_key)
                # A later image of this batch must not be planned under
                # this stem (its own caption write would land on top of
                # this file): claim it now that the file is written
                # (a failed write claims nothing).
                used_caption_stems.add(destination_caption_path.stem
                                       .casefold())
        except OSError as exception:
            errors.append(f'{image_path.name} was moved, but its caption '
                          f'file {caption_file_path.name} could not be: '
                          f'{exception.strerror or exception}')
    if errors:
        attempted_count = len(image_paths) - skipped
        failed_count = attempted_count - len(moved)
        heading = (f'{failed_count} of {attempted_count} '
                   f'{pluralize("image", attempted_count)} could not '
                   f'be moved to {destination}:' if failed_count
                   else f'Some caption files could not be moved to '
                        f'{destination}:')
        QMessageBox.critical(
            parent, 'Error', f'{heading}\n\n{format_error_summary(errors)}')
    return moved


class FilterLineEdit(QLineEdit):
    def __init__(self):
        super().__init__()
        self.setPlaceholderText('Filter Images')
        self.setToolTip(
            'Filter images by tags, captions, descriptions, names, or paths.\n'
            '  tree          partial match on the tags or file path\n'
            '  tag:tree      match a tag\n'
            '  caption:...   match the joined tags\n'
            '  desc:...      match the description\n'
            '  name:...      match the file name\n'
            '  path:...      match the file path\n'
            '  tags:=n       tag count\n'
            '  chars:>=n     caption length in characters\n'
            '  tokens:<=n    token count\n'
            '  AND / OR / NOT combine filters\n'
            '* and ? are wildcards. Click the ? button for full syntax help.')
        self.setStyleSheet('padding: 8px;')
        self.setClearButtonEnabled(True)
        optionally_quoted_string = (QuotedString(quote_char='"', esc_char='\\')
                                    | QuotedString(quote_char="'",
                                                   esc_char='\\')
                                    | Word(printables, exclude_chars='()'))
        string_filter_keys = ['tag', 'caption', 'desc', 'name', 'path']
        string_filter_expressions = [Group(CaselessLiteral(key) + Suppress(':')
                                           + optionally_quoted_string)
                                     for key in string_filter_keys]
        comparison_operator = one_of('= == != < > <= >=')
        number_filter_keys = ['tags', 'chars', 'tokens']
        number_filter_expressions = [Group(CaselessLiteral(key) + Suppress(':')
                                           + comparison_operator + Word(nums))
                                     for key in number_filter_keys]
        string_filter_expressions = reduce(or_, string_filter_expressions)
        number_filter_expressions = reduce(or_, number_filter_expressions)
        filter_expressions = (string_filter_expressions
                              | number_filter_expressions
                              | optionally_quoted_string)
        self.filter_text_parser = infix_notation(
            filter_expressions,
            # Operator, number of operands, associativity.
            [(CaselessKeyword('NOT'), 1, OpAssoc.RIGHT),
             (CaselessKeyword('AND'), 2, OpAssoc.LEFT),
             (CaselessKeyword('OR'), 2, OpAssoc.LEFT)])

    def parse_filter_text(self) -> list | str | None:
        filter_text = self.text()
        if not filter_text:
            self.setStyleSheet('padding: 8px;')
            return None
        try:
            filter_ = self.filter_text_parser.parse_string(
                filter_text, parse_all=True).as_list()[0]
            filter_ = replace_filter_wildcards(filter_)
            self.setStyleSheet('padding: 8px;')
            return filter_
        except ParseException:
            # Change the background color when the filter text is invalid.
            if self.palette().color(self.backgroundRole()).lightness() < 128:
                # Dark red for dark mode.
                self.setStyleSheet('padding: 8px; background-color: #442222;')
            else:
                # Light red for light mode.
                self.setStyleSheet('padding: 8px; background-color: #ffdddd;')
            return None


class SelectionMode(str, Enum):
    DEFAULT = 'Default'
    TOGGLE = 'Toggle'


# The display labels of the `ImageListSortBy` fields in the image list's
# "Sort by" combo (the combo stores the enum's value as the item data; the
# labels differ from the values, which is why the combo's items are added
# one by one with `addItem` instead of `addItems`).
IMAGE_LIST_SORT_DISPLAY_LABELS: dict[ImageListSortBy, str] = {
    ImageListSortBy.PATH: 'Path',
    ImageListSortBy.NAME: 'Name',
    ImageListSortBy.MODIFIED_TIME: 'Modified',
    ImageListSortBy.CREATED_TIME: 'Created',
    ImageListSortBy.FILE_SIZE: 'File size',
    ImageListSortBy.RESOLUTION: 'Resolution',
    ImageListSortBy.TAG_COUNT: 'Tag count',
    ImageListSortBy.TOKEN_COUNT: 'Token count',
    ImageListSortBy.DESCRIPTION_LENGTH: 'Description',
}


class ImageListItemDelegate(QStyledItemDelegate):
    """
    Draw the rows of the image list: the file name on the first line in a
    smaller, dimmer font and the tag preview on the following one or two
    lines. Tags that do not fit are truncated with an ellipsis; the full
    text is shown as a tooltip (see the `ToolTipRole` data in
    `ImageListModel`). Status indicators are drawn on the right side of the
    row: an amber 'n/k' indicator marks an image that has at least one
    duplicate file (n is this copy's position among the k files that share
    one record and the same tags), and a blue dot marks an untagged image.
    When enabled, a 'WxH' resolution badge is painted on the bottom-left
    corner of the thumbnail (its appearance is user-configurable; see
    `set_badge_style`).
    """

    # Number of lines the tag preview may occupy (the file name has its own
    # line above it).
    MAX_TAG_LINES = 2
    # Minimum width (in pixels) reserved on the right of the text for the
    # status indicators, so that the text never runs into them.
    STATUS_COLUMN_WIDTH = 16
    UNTAGGED_DOT_DIAMETER = 7
    UNTAGGED_DOT_COLOR = QColor('#4da3ff')
    DUPLICATE_INDICATOR_COLOR = QColor('#f5a623')

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        # (file name line height, tag line height) per tag font.
        # `sizeHint` is called once per row on every full re-layout of the
        # items (Qt discards the cached item sizes), so the two
        # `QFontMetrics` constructions are cached per font instead of being
        # repeated thousands of times (see `sizeHint`).
        self._text_heights_cache: dict[QFont, tuple[int, int]] = {}
        # Appearance of the resolution badge (see `paint`); the defaults
        # stand in until the view applies the actual settings (see
        # `ImageListView.refresh_resolution_badge_style`).
        self.badge_font_size = DEFAULT_SETTINGS[
            'image_list_resolution_badge_font_size']
        self.badge_background_alpha = self.transparency_to_alpha(
            DEFAULT_SETTINGS['image_list_resolution_badge_transparency'])
        self.show_badge = DEFAULT_SETTINGS['image_list_show_resolution_badge']

    @staticmethod
    def transparency_to_alpha(transparency: int) -> int:
        """0% transparency (fully opaque) maps to alpha 255, 100% to 0."""
        clamped_transparency = max(0, min(transparency, 100))
        return round(255 * (100 - clamped_transparency) / 100)

    def set_badge_style(self, font_size: int, transparency: int,
                        show_badge: bool = True):
        self.badge_font_size = max(font_size, 1)
        self.badge_background_alpha = self.transparency_to_alpha(transparency)
        self.show_badge = show_badge

    def _name_font(self, font: QFont) -> QFont:
        """The file name font: slightly smaller than the tag font."""
        name_font = QFont(font)
        if font.pointSize() > 0:
            name_font.setPointSizeF(font.pointSizeF() * 0.85)
        else:
            name_font.setPixelSize(max(1, int(font.pixelSize() * 0.85)))
        return name_font

    def _icon_size(self, widget: QWidget | None, icon: QIcon) -> QSize:
        if isinstance(widget, QListView):
            return icon.actualSize(widget.iconSize())
        sizes = icon.availableSizes()
        return sizes[0] if sizes else QSize(0, 0)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem,
              index: QModelIndex) -> None:
        widget: QWidget | None = self.parent()
        style = widget.style() if widget is not None else QApplication.style()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        text_color = (option.palette.color(QPalette.ColorRole.HighlightedText)
                      if selected
                      else option.palette.color(QPalette.ColorRole.Text))

        # Let the style draw the item background (including the selection
        # highlight and focus frame); the file name and tags are drawn below.
        background_option = QStyleOptionViewItem(option)
        background_option.text = ''
        background_option.icon = QIcon()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem,
                          background_option, painter, widget)

        # Draw the thumbnail, then the text to its right.
        text_rect = option.rect
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        icon_rect = None
        if icon is not None and not icon.isNull():
            icon_size = self._icon_size(widget, icon)
            icon_rect = QRect(option.rect.left(),
                              option.rect.top() +
                              (option.rect.height() - icon_size.height()) // 2,
                              icon_size.width(), icon_size.height())
            icon.paint(painter, icon_rect, mode=QIcon.Mode.Normal)
            text_rect = option.rect.adjusted(icon_size.width() + 8, 0, 0, 0)

        display_text = index.data(Qt.ItemDataRole.DisplayRole) or ''
        file_name, _, tags_text = display_text.partition('\n')
        image = index.data(Qt.ItemDataRole.UserRole)
        has_untagged = image is not None and not image.tags
        has_duplicate = image is not None and image.duplicate_count > 1
        duplicate_indicator = (f'{image.duplicate_position}'
                               f'/{image.duplicate_count}'
                               if has_duplicate else '')
        name_font = self._name_font(option.font)
        name_metrics = QFontMetrics(name_font)
        tag_metrics = QFontMetrics(option.font)
        # Reserve the status column so the text never overlaps the 'n/k'
        # duplicate indicator and the untagged dot.
        reserved_width = 4
        if has_untagged:
            reserved_width += self.UNTAGGED_DOT_DIAMETER + 4
        if has_duplicate:
            reserved_width += (name_metrics.horizontalAdvance(
                                   duplicate_indicator) + 4)
        text_rect = text_rect.adjusted(
            0, 0, -max(self.STATUS_COLUMN_WIDTH, reserved_width), 0)
        name_height = name_metrics.height()
        tag_height = tag_metrics.height()
        tag_lines = (self._wrap_and_elide(tag_metrics, tags_text,
                                          text_rect.width(), self.MAX_TAG_LINES)
                     if tags_text else [])
        block_height = name_height + len(tag_lines) * tag_height
        y = text_rect.top() + max(0, (text_rect.height() - block_height) // 2)

        draw_flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        name_color = QColor(text_color)
        name_color.setAlphaF(0.6)
        painter.setFont(name_font)
        painter.setPen(name_color)
        painter.drawText(QRect(text_rect.left(), y, text_rect.width(),
                               name_height), draw_flags,
                         name_metrics.elidedText(file_name,
                                                  Qt.TextElideMode.ElideRight,
                                                  text_rect.width()))
        painter.setFont(option.font)
        painter.setPen(text_color)
        line_y = y + name_height
        for line in tag_lines:
            painter.drawText(QRect(text_rect.left(), line_y,
                                   text_rect.width(), tag_height), draw_flags,
                             line)
            line_y += tag_height

        # Draw the status indicators on the right, rightmost to leftmost:
        # a blue dot for an untagged image and the amber 'n/k' duplicate
        # indicator (n = this copy's position among the k duplicate files).
        right_edge = option.rect.right() - 4
        if has_untagged:
            dot_diameter = self.UNTAGGED_DOT_DIAMETER
            dot_x = right_edge - dot_diameter
            dot_y = option.rect.top() + (option.rect.height()
                                         - dot_diameter) // 2
            painter.setPen(QPen(QColor('#ffffff'), 1))
            painter.setBrush(self.UNTAGGED_DOT_COLOR)
            painter.drawEllipse(QRect(dot_x, dot_y, dot_diameter,
                                      dot_diameter))
            right_edge = dot_x - 4
        if has_duplicate:
            indicator_width = name_metrics.horizontalAdvance(
                duplicate_indicator)
            indicator_height = name_metrics.height()
            indicator_y = option.rect.top() + (option.rect.height()
                                               - indicator_height) // 2
            painter.setFont(name_font)
            painter.setPen(self.DUPLICATE_INDICATOR_COLOR)
            painter.drawText(QRect(right_edge - indicator_width,
                                   indicator_y, indicator_width,
                                   indicator_height),
                             Qt.AlignmentFlag.AlignRight
                             | Qt.AlignmentFlag.AlignVCenter,
                             duplicate_indicator)

        # Finally, the resolution badge on the bottom-left corner of the
        # thumbnail: 'WxH' in white on a rounded, semi-transparent black
        # background (its appearance is user-configurable; see
        # `set_badge_style`). Skipped for images without known dimensions or
        # without a thumbnail yet.
        if (self.show_badge and image is not None and image.dimensions
                and icon_rect is not None):
            resolution_text = (f'{image.dimensions[0]}x{image.dimensions[1]}')
            overlay_font = QFont(option.font)
            overlay_font.setPointSize(self.badge_font_size)
            painter.save()
            painter.setFont(overlay_font)
            metrics = painter.fontMetrics()
            badge_text_rect = metrics.boundingRect(resolution_text)
            horizontal_padding = max(3, self.badge_font_size // 3)
            vertical_padding = max(1, self.badge_font_size // 5)
            badge_rect = badge_text_rect.adjusted(
                -horizontal_padding, -vertical_padding,
                horizontal_padding, vertical_padding)
            badge_rect.moveBottomLeft(icon_rect.bottomLeft())
            badge_rect.translate(4, -4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, self.badge_background_alpha))
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setPen(QColor('#ffffff'))
            painter.drawText(badge_rect,
                             Qt.AlignmentFlag.AlignCenter
                             | Qt.TextFlag.TextSingleLine,
                             resolution_text)
            painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem,
                 index: QModelIndex) -> QSize:
        # The row height depends only on the thumbnail (which captioning
        # never changes) and on whether the image has tags, so take both
        # from the `Image` object (UserRole) instead of the DisplayRole:
        # building the display text joins every tag of the image, and
        # `sizeHint` is called once per row on every full re-layout of the
        # items, which would make that join run thousands of times per
        # caption. `image.thumbnail` is exactly what the DecorationRole
        # holds (see `ImageListModel.data`), and `'\n' in display_text`
        # was equivalent to `image.tags` for every realistic file name.
        image: Image | None = index.data(Qt.ItemDataRole.UserRole)
        icon = image.thumbnail if image is not None else None
        icon_height = 0
        if icon is not None and not icon.isNull():
            icon_height = self._icon_size(self.parent(), icon).height()
        name_height, tag_line_height = self._text_heights(option.font)
        tag_height = (tag_line_height * self.MAX_TAG_LINES
                      if image is not None and image.tags else 0)
        text_height = name_height + tag_height + 8
        width = option.rect.width() if option.rect.width() > 0 else 250
        return QSize(width, max(icon_height, text_height))

    def _text_heights(self, font: QFont) -> tuple[int, int]:
        """
        The file name line height and the tag line height for the tag font
        `font`, cached per font (see `sizeHint`). The heights are a pure
        function of the font, so a key-equal font always gets the same
        cached pair; no invalidation is needed.

        `font` is an owning copy: `option.font` is a non-owning (borrowed)
        wrapper whose C++ object is destroyed with the transient style
        option, and a borrowed wrapper must not be kept as a cache key
        (looking it up later would touch a deleted C++ object). `QFont(font)`
        copies it into a new, owned `QFont`.
        """
        key = QFont(font)
        heights = self._text_heights_cache.get(key)
        if heights is None:
            heights = (QFontMetrics(self._name_font(key)).height(),
                       QFontMetrics(key).height())
            self._text_heights_cache[key] = heights
        return heights

    def _wrap_and_elide(self, metrics: QFontMetrics, text: str, width: int,
                        max_lines: int) -> list[str]:
        """
        Wrap `text` into at most `max_lines` lines, each at most `width`
        pixels wide. When the text does not fit, the last line is
        ellipsized.
        """
        words = text.split(' ')
        lines: list[str] = []
        current = ''
        for word in words:
            if not current:
                if metrics.horizontalAdvance(word) <= width:
                    current = word
                else:
                    # A single word longer than the line: elide it.
                    lines.append(metrics.elidedText(
                        word, Qt.TextElideMode.ElideRight, width))
                    return lines[:max_lines]
            elif metrics.horizontalAdvance(f'{current} {word}') <= width:
                current = f'{current} {word}'
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        if len(lines) <= max_lines:
            return lines
        # Keep the first `max_lines - 1` lines and ellipsize the last one
        # from the words that did not fit.
        used_word_count = sum(len(line.split(' '))
                              for line in lines[:max_lines - 1])
        last_line = ''
        for word in words[used_word_count:]:
            candidate = word if not last_line else f'{last_line} {word}'
            if metrics.horizontalAdvance(candidate) <= width:
                last_line = candidate
            else:
                last_line = metrics.elidedText(
                    candidate, Qt.TextElideMode.ElideRight, width)
                break
        lines[max_lines - 1] = last_line
        return lines[:max_lines]


class ImageListView(QListView):
    tags_paste_requested = Signal(list, list)
    tags_clear_requested = Signal(list)
    descriptions_clear_requested = Signal(list)
    directory_reload_requested = Signal()

    def __init__(self, parent, proxy_image_list_model: ProxyImageListModel,
                 tag_separator: str, image_width: int):
        super().__init__(parent)
        self.proxy_image_list_model = proxy_image_list_model
        self.tag_separator = tag_separator
        # The image the context menu was last opened on (set in
        # `contextMenuEvent`). `None` until the first context menu.
        #
        # Store the `Image` object, not a `QModelIndex`: the next model
        # reset (e.g. the directory reload after a deletion) leaves a
        # stored index stale, yet `QModelIndex.isValid()` does not notice
        # that — `data()` on such an index segfaults the app. A Python
        # object reference survives the reset.
        self._context_menu_image = None
        self.setModel(proxy_image_list_model)
        self.setWordWrap(True)
        self.item_delegate = ImageListItemDelegate(self)
        self.setItemDelegate(self.item_delegate)
        # If the actual height of the image is greater than 3 times the width,
        # the image will be scaled down to fit.
        self.setIconSize(QSize(image_width, image_width * 3))
        # Apply the saved badge appearance (the delegate was initialized from
        # the defaults).
        self.refresh_resolution_badge_style()

        invert_selection_action = self.addAction('Invert Selection')
        invert_selection_action.setShortcut('Ctrl+I')
        invert_selection_action.triggered.connect(self.invert_selection)
        copy_tags_action = self.addAction('Copy Tags')
        copy_tags_action.setShortcut('Ctrl+C')
        copy_tags_action.triggered.connect(
            self.copy_selected_image_tags)
        self.paste_tags_action = self.addAction('Paste Tags')
        self.paste_tags_action.setShortcut('Ctrl+V')
        self.paste_tags_action.triggered.connect(
            self.paste_tags)
        self.delete_tags_action = self.addAction('Delete Tags')
        # A Del-based sequence is safe here even though the tag lists handle
        # bare `Del`/`Backspace`: the window-wide action shortcut consumes the
        # key press before the focused widget sees it (the same reason the
        # `Ctrl+Del` above coexists with the tag lists' `Del` handling).
        self.delete_tags_action.setShortcut('Ctrl+Shift+Del')
        self.delete_tags_action.triggered.connect(
            self.delete_tags_from_selected_images)
        self.delete_description_action = self.addAction('Delete Description')
        self.delete_description_action.setShortcut('Ctrl+Shift+Backspace')
        self.delete_description_action.triggered.connect(
            self.delete_description_from_selected_images)
        self.copy_file_names_action = self.addAction('Copy File Name')
        self.copy_file_names_action.setShortcut('Ctrl+Alt+C')
        self.copy_file_names_action.triggered.connect(
            self.copy_selected_image_file_names)
        self.copy_paths_action = self.addAction('Copy Path')
        self.copy_paths_action.setShortcut('Ctrl+Shift+C')
        self.copy_paths_action.triggered.connect(
            self.copy_selected_image_paths)
        self.move_images_action = self.addAction('Move Images to...')
        self.move_images_action.setShortcut('Ctrl+M')
        self.move_images_action.triggered.connect(
            self.move_selected_images)
        self.copy_images_action = self.addAction('Copy Images to...')
        self.copy_images_action.setShortcut('Ctrl+Shift+M')
        self.copy_images_action.triggered.connect(
            self.copy_selected_images)
        self.delete_images_action = self.addAction('Delete Images')
        # Setting the shortcut to `Del` creates a conflict with tag deletion.
        self.delete_images_action.setShortcut('Ctrl+Del')
        self.delete_images_action.triggered.connect(
            self.delete_selected_images)
        self.select_duplicates_action = self.addAction('Select Duplicates')
        self.select_duplicates_action.triggered.connect(
            self.select_duplicate_images)
        self.delete_duplicates_action = self.addAction(
            'Delete Duplicates...')
        self.delete_duplicates_action.triggered.connect(
            self.delete_duplicate_images)
        self.open_image_action = self.addAction('Open Image in Default App')
        self.open_image_action.setShortcut('Ctrl+O')
        self.open_image_action.triggered.connect(self.open_image)

        self.context_menu = QMenu(self)
        self.context_menu.addAction('Select All Images', self.selectAll,
                                    shortcut='Ctrl+A')
        self.context_menu.addAction(invert_selection_action)
        self.context_menu.addSeparator()
        self.context_menu.addAction(copy_tags_action)
        self.context_menu.addAction(self.paste_tags_action)
        self.context_menu.addAction(self.delete_tags_action)
        self.context_menu.addAction(self.delete_description_action)
        self.context_menu.addAction(self.copy_file_names_action)
        self.context_menu.addAction(self.copy_paths_action)
        self.context_menu.addSeparator()
        self.context_menu.addAction(self.move_images_action)
        self.context_menu.addAction(self.copy_images_action)
        self.context_menu.addAction(self.delete_images_action)
        self.context_menu.addAction(self.select_duplicates_action)
        self.context_menu.addAction(self.delete_duplicates_action)
        self.context_menu.addAction(self.open_image_action)
        self.selectionModel().selectionChanged.connect(
            self.update_context_menu_actions)
        # 'Select Duplicates' also depends on the current image, and moving
        # the current index (arrow keys, right-clicking another row) emits
        # `currentChanged` without changing the selection, so update the
        # enabled state on that too.
        self.selectionModel().currentChanged.connect(
            self.update_context_menu_actions)

    def contextMenuEvent(self, event):
        # Remember the image the menu was opened on so the menu actions
        # can act on it — 'Delete Duplicates...' keeps the copy the menu
        # was opened on. For a right-click that is the image under the
        # cursor; for a keyboard-triggered menu the current image: the
        # event position of a keyboard event is synthetic (`pos()` may be
        # null, per the Qt docs), so `indexAt(event.pos())` would pick an
        # arbitrary row — typically the first — instead of the one the
        # user is working with.
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            context_index = self.indexAt(event.pos())
        else:
            context_index = self.currentIndex()
        self._context_menu_image = (
            context_index.data(Qt.ItemDataRole.UserRole)
            if context_index.isValid() else None)
        # Recompute the enabled states right before showing the menu, in
        # case the current index changed since the last
        # `selectionChanged`/`currentChanged` (e.g. right-clicking the row
        # that is already current emits no signal at all).
        self.update_context_menu_actions()
        self.context_menu.exec_(event.globalPos())

    @Slot()
    def invert_selection(self):
        selected_proxy_rows = {index.row() for index in self.selectedIndexes()}
        all_proxy_rows = set(range(self.proxy_image_list_model.rowCount()))
        unselected_proxy_rows = all_proxy_rows - selected_proxy_rows
        first_unselected_proxy_row = min(unselected_proxy_rows, default=0)
        item_selection = QItemSelection()
        for row in unselected_proxy_rows:
            item_selection.append(
                QItemSelectionRange(self.proxy_image_list_model.index(row, 0)))
        self.setCurrentIndex(self.model().index(first_unselected_proxy_row, 0))
        self.selectionModel().select(
            item_selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def get_selected_images(self) -> list[Image]:
        selected_image_proxy_indices = self.selectedIndexes()
        selected_images = [index.data(Qt.ItemDataRole.UserRole)
                           for index in selected_image_proxy_indices]
        return selected_images

    @Slot()
    def copy_selected_image_tags(self):
        # "Copy Tags" (Ctrl+C) is a window-wide shortcut, so it fires no
        # matter which pane is focused. If the focused widget is a tag list
        # (the Image Tags or All Tags pane) that knows how to copy just its
        # selected tags, let it handle the copy instead of copying every tag
        # of the selected images.
        focus_widget = QApplication.focusWidget()
        while focus_widget is not None:
            copy_selected_tags = getattr(
                focus_widget, 'copy_selected_tags_to_clipboard', None)
            if callable(copy_selected_tags) and copy_selected_tags():
                return
            focus_widget = focus_widget.parentWidget()
        selected_images = self.get_selected_images()
        selected_image_captions = [self.tag_separator.join(image.tags)
                                   for image in selected_images]
        QApplication.clipboard().setText('\n'.join(selected_image_captions))

    def get_selected_image_indices(self) -> list[QModelIndex]:
        selected_image_proxy_indices = self.selectedIndexes()
        selected_image_indices = [
            self.proxy_image_list_model.mapToSource(proxy_index)
            for proxy_index in selected_image_proxy_indices]
        return selected_image_indices

    def switch_between_selected_images(self, direction: int) -> bool:
        """Move the current image to the previous (-1) / next (1) selected
        image, keeping the multi-image selection intact.

        Used by the Image Tags pane when the user arrows past the end of the
        tag list (or presses Left/Right in the grouped view). Returns False
        when there is nothing to cycle (fewer than two selected images, the
        current image is not one of them, or the edge is reached).
        """
        selected_proxy_indices = sorted(self.selectedIndexes(),
                                        key=lambda index: index.row())
        if len(selected_proxy_indices) < 2:
            return False
        selected_rows = [index.row() for index in selected_proxy_indices]
        current_row = self.selectionModel().currentIndex().row()
        if current_row not in selected_rows:
            return False
        current_selected_row = selected_rows.index(current_row)
        next_selected_row = current_selected_row + direction
        if next_selected_row < 0 or next_selected_row >= len(selected_rows):
            return False
        next_proxy_index = selected_proxy_indices[next_selected_row]
        self.selectionModel().setCurrentIndex(
            next_proxy_index, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.scrollTo(next_proxy_index,
                      QAbstractItemView.ScrollHint.EnsureVisible)
        return True

    def move_selection_beyond(self, direction: int) -> bool:
        """Select a single image just outside the current multi-selection.

        Used by Ctrl+Up/Down so the arrow keys can deliberately leave a
        multi-image selection, while plain arrows stay within it. Ctrl+Down
        moves to the image after the last selected one, Ctrl+Up to the image
        before the first selected one. Returns False at the end of the list.
        """
        selected_rows = sorted(index.row() for index in self.selectedIndexes())
        if not selected_rows:
            return False
        target_row = (selected_rows[0] - 1 if direction < 0
                      else selected_rows[-1] + 1)
        if target_row < 0 or target_row >= self.model().rowCount():
            return False
        target_index = self.model().index(target_row, 0)
        self.selectionModel().setCurrentIndex(
            target_index, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.scrollTo(target_index,
                      QAbstractItemView.ScrollHint.EnsureVisible)
        return True

    def set_current_image_index(self, index: QModelIndex):
        """Make `index` the current image for a programmatic move (filter
        change, go to next image, etc.). In extended selection mode only that
        image is selected, regardless of any held modifier keys (e.g. Ctrl
        still held from the Ctrl+Up/Ctrl+Down shortcut would otherwise add it
        to the selection instead of replacing it)."""
        self._programmatic_current_change = True
        try:
            self.setCurrentIndex(index)
        finally:
            self._programmatic_current_change = False

    def refresh_resolution_badge_style(self):
        """Apply the saved resolution-badge settings to the item delegate and
        repaint. Called when the Settings dialog changes them (no restart
        needed) and once at construction."""
        settings = get_settings()
        badge_font_size = settings.value(
            'image_list_resolution_badge_font_size',
            defaultValue=DEFAULT_SETTINGS[
                'image_list_resolution_badge_font_size'], type=int)
        badge_transparency = settings.value(
            'image_list_resolution_badge_transparency',
            defaultValue=DEFAULT_SETTINGS[
                'image_list_resolution_badge_transparency'], type=int)
        show_badge = settings.value(
            'image_list_show_resolution_badge',
            defaultValue=DEFAULT_SETTINGS[
                'image_list_show_resolution_badge'], type=bool)
        self.item_delegate.set_badge_style(badge_font_size,
                                           badge_transparency, show_badge)
        self.viewport().update()

    def selectionCommand(self, index, event=None):
        if (event is None
                and getattr(self, '_programmatic_current_change', False)
                and self.selectionMode()
                == QAbstractItemView.SelectionMode.ExtendedSelection):
            return QItemSelectionModel.SelectionFlag.ClearAndSelect
        return super().selectionCommand(index, event)

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        modifiers = event.modifiers()
        # Hold-to-peek: while the thumbnails have focus in the grouped (grid)
        # view, holding Ctrl brightens the current grid cell (keyboard
        # equivalent of hovering it). Ctrl is observed but NOT consumed, so
        # Ctrl+key shortcuts keep working. Kept in sync with GRID_PEEK_KEY in
        # image_tags_editor.
        editor = getattr(self, 'image_tags_editor', None)
        if (editor is not None and editor.is_group_mode()
                and key == Qt.Key.Key_Control and not event.isAutoRepeat()):
            editor.set_grid_peek(True)
        arrow_keys = (Qt.Key.Key_Left, Qt.Key.Key_Right,
                      Qt.Key.Key_Up, Qt.Key.Key_Down)
        # With a multi-image selection, keep the arrow keys "inside" the
        # selection so it can't be lost by accident. Plain Left/Right/Up/Down
        # cycle the current image among the selected ones (stopping at the
        # ends). Ctrl+Up/Down is the deliberate way to select a new image
        # outside the selection; that is handled by the window-wide Ctrl+Up/
        # Down shortcuts (go_to_previous_image / go_to_next_image), so here we
        # only consume the key to stop the default list navigation (which
        # would toggle the selection) from also running. Other combinations
        # (Shift+arrow to extend, etc.) keep their default behavior.
        if len(self.selectedIndexes()) >= 2 and key in arrow_keys:
            control_pressed = bool(
                modifiers & Qt.KeyboardModifier.ControlModifier)
            shift_pressed = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            if control_pressed and not shift_pressed:
                return
            if modifiers == Qt.KeyboardModifier.NoModifier:
                self.switch_between_selected_images(
                    -1 if key in (Qt.Key.Key_Left, Qt.Key.Key_Up) else 1)
                return
        if self._should_redirect_typing_to_tag_input(event):
            editor = self.image_tags_editor
            editor.raise_()
            editor.tag_input_box.setFocus()
            editor.tag_input_box.insert(event.text())
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent):
        # Release the hold-to-peek started in keyPressEvent (see there).
        editor = getattr(self, 'image_tags_editor', None)
        if (editor is not None and editor.is_group_mode()
                and event.key() == Qt.Key.Key_Control
                and not event.isAutoRepeat()):
            editor.set_grid_peek(False)
        super().keyReleaseEvent(event)

    def _should_redirect_typing_to_tag_input(self, event: QKeyEvent) -> bool:
        """Whether a keystroke in the thumbnails should start a new tag.

        When the "auto-focus Add Tag box when typing" setting is enabled,
        typing a printable character while the thumbnails have focus should
        jump to the Add Tag input in the Image Tags pane instead of doing
        nothing. The Filter Images box is a separate widget, so its typing is
        never affected by this.
        """
        editor = getattr(self, 'image_tags_editor', None)
        # Nowhere to redirect to (e.g. before the editor is wired up, or the
        # box is hidden).
        if editor is None or editor.tag_input_box.isHidden():
            return False
        if not get_settings().value(
                'image_list_auto_focus_add_tag_box',
                defaultValue=DEFAULT_SETTINGS['image_list_auto_focus_add_tag_box'],
                type=bool):
            return False
        # Shared with the Image Tags pane. Imported here to avoid a circular
        # import at module load time (image_tags_editor imports ImageList).
        from widgets.image_tags_editor import (
            _should_redirect_typing_to_tag_input as typing_redirects)
        return typing_redirects(event)

    @Slot()
    def paste_tags(self):
        selected_image_count = len(self.selectedIndexes())
        if selected_image_count > 1:
            reply = get_confirmation_dialog_reply(
                title='Paste Tags',
                question=f'Paste tags to {selected_image_count} selected '
                         f'images?')
            if reply != QMessageBox.StandardButton.Yes:
                return
        # Sanitize the clipboard like the manual tag-add box does (strip,
        # drop empties — an empty clipboard must not add an empty tag), and
        # split on newlines as well: "Copy Tags" writes one caption per
        # line, so pasting it back must yield the tags it was copied from.
        tags = [tag.strip()
                for line in QApplication.clipboard().text().split('\n')
                for tag in line.split(self.tag_separator)
                if tag.strip()]
        selected_image_indices = self.get_selected_image_indices()
        self.tags_paste_requested.emit(tags, selected_image_indices)

    @Slot()
    def delete_tags_from_selected_images(self):
        # Clear every tag from the selected images. The confirmation popup is
        # the guard against accidental deletion (and what makes the hotkey
        # safe); an empty selection does nothing rather than wiping everything.
        image_indices = self.get_selected_image_indices()
        if not image_indices:
            return
        count = len(image_indices)
        reply = get_confirmation_dialog_reply(
            title='Delete Tags',
            question=f'Delete all tags from {count} selected '
                     f'{pluralize("image", count)}?\n\n'
                     f'This can be undone with Ctrl+Z.')
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.tags_clear_requested.emit(image_indices)

    @Slot()
    def delete_description_from_selected_images(self):
        # Clear the description of the selected images. Same confirmation
        # guard as 'Delete Tags'; an empty selection does nothing.
        image_indices = self.get_selected_image_indices()
        if not image_indices:
            return
        count = len(image_indices)
        reply = get_confirmation_dialog_reply(
            title='Delete Description',
            question=f'Delete the descriptions of {count} selected '
                     f'{pluralize("image", count)}?\n\n'
                     f'This can be undone with Ctrl+Z.')
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.descriptions_clear_requested.emit(image_indices)

    @Slot()
    def copy_selected_image_file_names(self):
        selected_images = self.get_selected_images()
        selected_image_file_names = [image.path.name
                                     for image in selected_images]
        QApplication.clipboard().setText('\n'.join(selected_image_file_names))

    @Slot()
    def copy_selected_image_paths(self):
        selected_images = self.get_selected_images()
        selected_image_paths = [str(image.path) for image in selected_images]
        QApplication.clipboard().setText('\n'.join(selected_image_paths))

    @Slot()
    def move_selected_images(self):
        selected_images = self.get_selected_images()
        selected_image_count = len(selected_images)
        caption = (f'Select directory to move {selected_image_count} selected '
                   f'{pluralize("Image", selected_image_count)} and '
                   f'{pluralize("caption", selected_image_count)} to')
        settings = get_settings()
        move_directory_path = QFileDialog.getExistingDirectory(
            parent=self, caption=caption,
            dir=settings.value('directory_path', type=str))
        if not move_directory_path:
            return
        move_directory_path = Path(move_directory_path)
        # The shared helper (never-overwrite renaming, shared-caption
        # safety, cross-drive moves, one summary dialog) instead of the
        # old per-image `Path.replace` loop, which silently overwrote,
        # broke shared captions and failed across drives.
        source_model = self.proxy_image_list_model.sourceModel()
        move_images_to_folder(
            self,
            [image.path for image in selected_images],
            move_directory_path,
            [image.path for image in source_model.images])
        self.directory_reload_requested.emit()

    @Slot()
    def copy_selected_images(self):
        selected_images = self.get_selected_images()
        selected_image_count = len(selected_images)
        caption = (f'Select directory to copy {selected_image_count} selected '
                   f'{pluralize("Image", selected_image_count)} and '
                   f'{pluralize("caption", selected_image_count)} to')
        settings = get_settings()
        copy_directory_path = QFileDialog.getExistingDirectory(
            parent=self, caption=caption,
            dir=settings.value('directory_path', type=str))
        if not copy_directory_path:
            return
        copy_directory_path = Path(copy_directory_path)
        for image in selected_images:
            try:
                shutil.copy(image.path, copy_directory_path)
                caption_file_path = image.path.with_suffix('.txt')
                if caption_file_path.exists():
                    shutil.copy(caption_file_path, copy_directory_path)
            except OSError:
                QMessageBox.critical(self, 'Error',
                                     f'Failed to copy {image.path} to '
                                     f'{copy_directory_path}.')

    @Slot()
    def delete_selected_images(self):
        selected_images = self.get_selected_images()
        selected_image_count = len(selected_images)
        if not selected_image_count:
            # Nothing is selected (e.g. the shortcut was used with no
            # selection): do nothing rather than deleting everything.
            return
        title = f'Delete {pluralize("Image", selected_image_count)}'
        question = (f'Delete {selected_image_count} selected '
                    f'{pluralize("image", selected_image_count)} and '
                    f'{"its" if selected_image_count == 1 else "their"} '
                    f'{pluralize("caption", selected_image_count)}?')
        reply = get_confirmation_dialog_reply(title, question)
        if reply != QMessageBox.StandardButton.Yes:
            return
        source_model = self.proxy_image_list_model.sourceModel()
        trash_images(self, [image.path for image in selected_images],
                     [image.path for image in source_model.images])
        self.directory_reload_requested.emit()

    @Slot()
    def select_duplicate_images(self):
        # Select every visible row of an image whose content is the same as
        # the current image's (the copies share one record and the same tags).
        current_index = self.currentIndex()
        if not current_index.isValid():
            return
        current_image = current_index.data(Qt.ItemDataRole.UserRole)
        if (current_image is None or not current_image.content_hash
                or current_image.duplicate_count < 2):
            return
        content_hash = current_image.content_hash
        item_selection = QItemSelection()
        found_count = 0
        for row in range(self.proxy_image_list_model.rowCount()):
            index = self.proxy_image_list_model.index(row, 0)
            image = index.data(Qt.ItemDataRole.UserRole)
            if image is not None and image.content_hash == content_hash:
                if found_count == 0:
                    self.setCurrentIndex(index)
                item_selection.append(QItemSelectionRange(index))
                found_count += 1
        self.selectionModel().select(
            item_selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    @Slot()
    def delete_duplicate_images(self):
        # Keep the image the menu was opened on and move every other loaded
        # copy of the same file content — and any `.txt` caption file next
        # to it — to the trash. The selection is not involved: no
        # pre-selection is needed, and copies hidden by a filter are
        # deleted too (they are looked up among the loaded images, not the
        # visible ones).
        keeper = self._context_menu_image
        if keeper is None:
            current_index = self.currentIndex()
            if current_index.isValid():
                keeper = current_index.data(Qt.ItemDataRole.UserRole)
        if (keeper is None or not keeper.content_hash
                or keeper.duplicate_count < 2):
            return
        content_hash = keeper.content_hash
        source_model = self.proxy_image_list_model.sourceModel()
        deleted_paths = []
        for row in range(source_model.rowCount()):
            image = source_model.index(row, 0).data(Qt.ItemDataRole.UserRole)
            if (image is not None and image is not keeper
                    and image.content_hash == content_hash):
                deleted_paths.append(image.path)
        if not deleted_paths:
            return
        kept_paths = [keeper.path]
        title = 'Delete Duplicate Files'
        question = (f'Delete {len(deleted_paths)} duplicate '
                    f'{pluralize("file", len(deleted_paths))} '
                    f'{"and its" if len(deleted_paths) == 1 else "and their"} '
                    f'caption file(s)?\n\n'
                    f'Kept:\n'
                    f'{"\n".join(f"  {path}" for path in kept_paths)}\n\n'
                    f'Deleted:\n'
                    f'{"\n".join(f"  {path}" for path in deleted_paths)}')
        reply = get_confirmation_dialog_reply(title, question)
        if reply != QMessageBox.StandardButton.Yes:
            return
        trash_images(self, deleted_paths,
                     [image.path for image in source_model.images])
        self.directory_reload_requested.emit()

    @Slot()
    def open_image(self):
        selected_images = self.get_selected_images()
        image_path = selected_images[0].path
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(image_path)))

    @Slot()
    def update_context_menu_actions(self):
        # While a directory is loading, the rows are still placeholders
        # (the tags and content of the images are not loaded yet), so the
        # actions that change files or tags are disabled (the model guards
        # them too).
        directory_load_in_progress = (
            self.proxy_image_list_model.sourceModel()
            .directory_load_worker is not None)
        self.paste_tags_action.setEnabled(not directory_load_in_progress)
        self.delete_tags_action.setEnabled(not directory_load_in_progress)
        self.delete_description_action.setEnabled(
            not directory_load_in_progress)
        self.move_images_action.setEnabled(not directory_load_in_progress)
        self.delete_images_action.setEnabled(not directory_load_in_progress)
        selected_image_count = len(self.selectedIndexes())
        copy_file_names_action_name = (
            f'Copy File {pluralize("Name", selected_image_count)}')
        copy_paths_action_name = (f'Copy '
                                  f'{pluralize("Path", selected_image_count)}')
        move_images_action_name = (
            f'Move {pluralize("Image", selected_image_count)} to...')
        copy_images_action_name = (
            f'Copy {pluralize("Image", selected_image_count)} to...')
        delete_images_action_name = (
            f'Delete {pluralize("Image", selected_image_count)}')
        self.copy_file_names_action.setText(copy_file_names_action_name)
        self.copy_paths_action.setText(copy_paths_action_name)
        self.move_images_action.setText(move_images_action_name)
        self.copy_images_action.setText(copy_images_action_name)
        self.delete_images_action.setText(delete_images_action_name)
        self.open_image_action.setVisible(selected_image_count == 1)
        current_index = self.currentIndex()
        current_image = (current_index.data(Qt.ItemDataRole.UserRole)
                         if current_index.isValid() else None)
        self.select_duplicates_action.setEnabled(
            bool(current_image is not None
                 and current_image.content_hash
                 and current_image.duplicate_count > 1))
        # Enable "Delete Duplicates..." when the menu was opened on a
        # duplicate image: it keeps that copy and deletes the other loaded
        # copies of the same file content, so the selection is not involved.
        context_image = self._context_menu_image
        if context_image is None:
            context_image = current_image
        self.delete_duplicates_action.setEnabled(
            bool(context_image is not None
                 and context_image.content_hash
                 and context_image.duplicate_count > 1
                 and not directory_load_in_progress))


def make_duplicates_icon() -> QIcon:
    """
    Create the icon for the `Duplicates` filter button.
    """
    svg_path = get_resource_path(Path('images/duplicate-images.svg'))
    return QIcon(str(svg_path))


class ImageList(QDockWidget):
    def __init__(self, proxy_image_list_model: ProxyImageListModel,
                 tag_separator: str, image_width: int):
        super().__init__()
        self.proxy_image_list_model = proxy_image_list_model
        # Each `QDockWidget` needs a unique object name for saving its state.
        self.setObjectName('image_list')
        self.setWindowTitle('Images')
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)

        self.filter_line_edit = FilterLineEdit()
        self.filter_help_button = QPushButton('?')
        self.filter_help_button.setFixedWidth(34)
        self.filter_help_button.setToolTip('Filter syntax help')
        self.filter_help_button.clicked.connect(self.show_filter_help_dialog)
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(self.filter_line_edit, stretch=1)
        filter_layout.addWidget(self.filter_help_button)
        selection_mode_layout = QHBoxLayout()
        selection_mode_label = QLabel('Selection mode')
        self.selection_mode_combo_box = SettingsComboBox(
            key='image_list_selection_mode')
        self.selection_mode_combo_box.addItems(list(SelectionMode))
        selection_mode_layout.addWidget(selection_mode_label)
        selection_mode_layout.addWidget(self.selection_mode_combo_box,
                                        stretch=1)
        self.filter_duplicates_button = QPushButton()
        self.filter_duplicates_button.setIcon(make_duplicates_icon())
        self.filter_duplicates_button.setIconSize(QSize(24, 24))
        self.filter_duplicates_button.setFixedWidth(
            self.selection_mode_combo_box.sizeHint().height())
        self.filter_duplicates_button.setFixedHeight(
            self.selection_mode_combo_box.sizeHint().height())
        self.filter_duplicates_button.setCheckable(True)
        self.filter_duplicates_button.setToolTip(
            'Show only duplicate images')
        # Duplicates are detected by content hash in both storage modes, so
        # the button is always visible.
        selection_mode_layout.addWidget(self.filter_duplicates_button)
        sort_layout = QHBoxLayout()
        sort_label = QLabel('Sort by')
        # The combo stores the `ImageListSortBy` value as the item data
        # (the display labels differ from the values, so `addItems` — which
        # would persist and restore the display text — cannot be used); the
        # value is persisted by the change handlers below.
        self.sort_by_combo_box = FocusedScrollSettingsComboBox(
            key='image_list_sort_by')
        for sort_by in ImageListSortBy:
            self.sort_by_combo_box.addItem(
                IMAGE_LIST_SORT_DISPLAY_LABELS[sort_by], sort_by.value)
        saved_sort_by = get_settings().value(
            'image_list_sort_by',
            defaultValue=DEFAULT_SETTINGS['image_list_sort_by'], type=str)
        saved_sort_by_index = self.sort_by_combo_box.findData(saved_sort_by)
        if saved_sort_by_index == -1:
            # A stored value the combo has no item for (e.g. an old value):
            # fall back to the first item, like the Find Duplicates
            # dialog's mode combo.
            saved_sort_by_index = self.sort_by_combo_box.findData(
                ImageListSortBy.PATH.value)
        self.sort_by_combo_box.setCurrentIndex(max(saved_sort_by_index, 0))
        self.sort_order_button = QPushButton()
        self.sort_order_button.setFixedWidth(
            self.sort_order_button.sizeHint().width() + 6)
        saved_sort_order = get_settings().value(
            'image_list_sort_order',
            defaultValue=DEFAULT_SETTINGS['image_list_sort_order'], type=str)
        self.is_sort_descending = (saved_sort_order == SortOrder.DESCENDING)
        self.update_sort_order_button()
        # The selection to restore when a deferred (token-count) sort
        # finishes (set by `apply_current_sort` for a widget-driven sort
        # and by `arm_pending_sort_restore` after a directory load, which
        # can defer its sort the same way); None until such a sort is in
        # flight.
        self._pending_sort_restore: tuple[Path | None, set[Path]] | None = None
        sort_layout.addWidget(sort_label)
        sort_layout.addWidget(self.sort_by_combo_box, stretch=1)
        sort_layout.addWidget(self.sort_order_button)
        # The directory-loading progress bar, shown under the Selection mode
        # row only while a directory load is in flight. It mirrors the
        # Auto-Captioner's bar: indeterminate while the file paths are being
        # scanned, then a count of the loaded images.
        self.loading_progress_bar = QProgressBar()
        self.loading_progress_bar.setFormat('%v / %m images loaded (%p%)')
        self.loading_progress_bar.hide()
        self.list_view = ImageListView(self, proxy_image_list_model,
                                       tag_separator, image_width)
        self.image_index_label = QLabel()
        # A container widget is required to use a layout with a `QDockWidget`.
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addLayout(filter_layout)
        layout.addLayout(selection_mode_layout)
        layout.addLayout(sort_layout)
        layout.addWidget(self.loading_progress_bar)
        layout.addWidget(self.list_view)
        layout.addWidget(self.image_index_label)
        self.setWidget(container)

        self.selection_mode_combo_box.currentTextChanged.connect(
            self.set_selection_mode)
        self.set_selection_mode(self.selection_mode_combo_box.currentText())
        self.sort_by_combo_box.currentIndexChanged.connect(
            lambda _: self.handle_sort_by_changed())
        self.sort_order_button.clicked.connect(self.toggle_sort_order)

        # Show the progress bar for the duration of a directory load.
        source_model = self.proxy_image_list_model.sourceModel()
        source_model.directory_load_started.connect(
            self._on_directory_load_started)
        source_model.directory_load_progress.connect(
            self._on_directory_load_progress)
        source_model.directory_loaded.connect(self._on_directory_loaded)
        source_model.token_sort_ready.connect(self._on_token_sort_ready)
        # Apply the saved sort (a no-op while no directory is loaded; the
        # load applies the same sort itself once the images are in).
        self.apply_current_sort()

    @Slot()
    def _on_directory_load_started(self):
        # The file paths are being scanned: there are no counts to show
        # yet, so the bar runs in the indeterminate style.
        self.loading_progress_bar.setRange(0, 0)
        self.loading_progress_bar.setFormat('Scanning directory...')
        self.loading_progress_bar.show()

    @Slot(int, int)
    def _on_directory_load_progress(self, loaded: int, total: int):
        self.loading_progress_bar.setRange(0, total)
        self.loading_progress_bar.setFormat('%v / %m images loaded (%p%)')
        self.loading_progress_bar.setValue(loaded)

    @Slot()
    def _on_directory_loaded(self):
        self.loading_progress_bar.hide()

    def set_selection_mode(self, selection_mode: str):
        if selection_mode == SelectionMode.DEFAULT:
            self.list_view.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection)
        elif selection_mode == SelectionMode.TOGGLE:
            self.list_view.setSelectionMode(
                QAbstractItemView.SelectionMode.MultiSelection)

    def is_default_sort(self) -> bool:
        """True while the combo holds the default (Path, Ascending) sort:
        the order a directory load produces, which a refresh deliberately
        leaves alone (see `ImageListModel.sort_images`)."""
        return (self.sort_by_combo_box.currentData()
                == ImageListSortBy.PATH.value
                and not self.is_sort_descending)

    def apply_current_sort(self):
        # Remember the current image and the whole selection by path, so
        # the reorder can put them back (a re-sort, e.g. after a refresh,
        # must not lose a multi-selection or move the current image).
        current_image_path, selected_paths = self._capture_image_selection()
        source_model = self.proxy_image_list_model.sourceModel()
        if source_model.sort_images():
            # The rows moved: restore the selection the reorder shuffled.
            self._restore_image_selection(current_image_path, selected_paths)
            self._pending_sort_restore = None
        else:
            # Either the order was already correct (nothing to restore) or
            # a `Token count` sort deferred to the background count
            # computation (the reorder then happens in
            # `on_token_counts_ready` and the restore in
            # `_on_token_sort_ready`). Keeping the capture in both cases is
            # harmless: in the no-op case nothing can follow it (a load
            # would have discarded the in-flight task), so the capture
            # simply stands until the next sort.
            self._pending_sort_restore = (current_image_path,
                                          selected_paths)

    def arm_pending_sort_restore(self):
        """Remember the current selection so the reorder of a pending
        deferred (token-count) sort can restore it. Called by
        `MainWindow.on_directory_loaded` after it has selected the
        requested image: a directory load that deferred its sort to a
        background token-count computation reorders (and resets) the model
        after that selection, and without this the selection would be lost.
        Harmless when no such sort is pending (the capture is simply
        overwritten by the next sort)."""
        self._pending_sort_restore = self._capture_image_selection()

    def handle_sort_by_changed(self):
        sort_by = self.sort_by_combo_box.currentData()
        get_settings().setValue('image_list_sort_by', sort_by)
        self.apply_current_sort()

    def toggle_sort_order(self):
        self.is_sort_descending = not self.is_sort_descending
        get_settings().setValue(
            'image_list_sort_order',
            (SortOrder.DESCENDING if self.is_sort_descending
             else SortOrder.ASCENDING).value)
        self.update_sort_order_button()
        self.apply_current_sort()

    def update_sort_order_button(self):
        if self.is_sort_descending:
            self.sort_order_button.setText('↓')
            return
        self.sort_order_button.setText('↑')

    @Slot(bool)
    def _on_token_sort_ready(self, reordered: bool):
        # The model finished computing the token counts a `Token count`
        # sort was waiting for and re-applied the sort: restore the
        # selection captured when the sort was requested. When the
        # re-application reordered the model, the reset already cleared
        # the view's selection (so the capture is the only state to
        # restore); when it did not, the rows stand as they were and the
        # restore is skipped if the user changed the selection while the
        # counts were computing.
        if self._pending_sort_restore is None:
            return
        current_image_path, selected_paths = self._pending_sort_restore
        self._pending_sort_restore = None
        if not reordered and self._capture_image_selection() \
                != (current_image_path, selected_paths):
            return
        self._restore_image_selection(current_image_path, selected_paths)

    def _capture_image_selection(self) -> tuple[Path | None, set[Path]]:
        """The current image and the selected images, by path (the paths
        survive a reorder; the rows do not)."""
        current_image_path = None
        current_proxy_index = self.list_view.currentIndex()
        if current_proxy_index.isValid():
            current_image = current_proxy_index.data(Qt.ItemDataRole.UserRole)
            if current_image is not None:
                current_image_path = current_image.path
        selected_paths = set()
        for index in self.list_view.selectedIndexes():
            image = index.data(Qt.ItemDataRole.UserRole)
            if image is not None:
                selected_paths.add(image.path)
        return current_image_path, selected_paths

    def _restore_image_selection(self, current_image_path: Path | None,
                                 selected_paths: set[Path]):
        """Re-select the image(s) a sort just moved, by path. Images the
        current filter hides are skipped (they have no visible row to
        select). The current image is restored even when it is not part
        of the selection (e.g. Ctrl+clicking the current row deselects
        it), and when there is no current image at all the current index
        lands on the topmost restored selected row — the selection is
        never dropped just because the current image cannot be found
        among it."""
        source_model = self.proxy_image_list_model.sourceModel()
        proxy_model = self.proxy_image_list_model
        # The visible selected rows: source row -> fresh proxy index.
        selected_rows: dict[int, QModelIndex] = {}
        for path in selected_paths:
            row = source_model.path_to_row(path)
            if row is None:
                continue
            proxy_index = proxy_model.mapFromSource(source_model.index(row))
            if not proxy_index.isValid():
                continue
            selected_rows[row] = proxy_index
        current_proxy_index = None
        if current_image_path is not None:
            row = source_model.path_to_row(current_image_path)
            if row is not None:
                candidate = proxy_model.mapFromSource(source_model.index(row))
                if candidate.isValid():
                    current_proxy_index = candidate
        if current_proxy_index is None:
            if not selected_rows:
                return
            # No current image to restore (or its row is hidden by the
            # current filter): fall back to the topmost selected row.
            current_proxy_index = selected_rows[min(selected_rows)]
        selection = QItemSelection()
        for row in sorted(selected_rows):
            selection.append(QItemSelectionRange(selected_rows[row]))
        # `NoUpdate` never consults the keyboard state (unlike the view's
        # setCurrentIndex, where a held Ctrl would add to the selection),
        # and the ClearAndSelect that follows replaces whatever the reset
        # left behind.
        self.list_view.selectionModel().setCurrentIndex(
            current_proxy_index,
            QItemSelectionModel.SelectionFlag.NoUpdate)
        self.list_view.selectionModel().select(
            selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    @Slot()
    def show_filter_help_dialog(self):
        dialog = FilterHelpDialog(self)
        dialog.exec()

    @Slot()
    def update_image_index_label(self, proxy_image_index: QModelIndex):
        image_count = self.proxy_image_list_model.rowCount()
        unfiltered_image_count = (self.proxy_image_list_model.sourceModel()
                                  .rowCount())
        if proxy_image_index.isValid():
            label_text = f'Image {proxy_image_index.row() + 1} / {image_count}'
        else:
            # No image is selected (for example, while a directory is
            # loading). Use a dash rather than '0' so it does not read as
            # 'first image selected'.
            label_text = f'– / {image_count}'
        if image_count != unfiltered_image_count:
            label_text += f' ({unfiltered_image_count} total)'
        self.image_index_label.setText(label_text)

    @Slot()
    def go_to_previous_image(self):
        # With a multi-image selection, Ctrl+Up is the deliberate way to leave
        # it: select the single image just before the first selected one (see
        # move_selection_beyond). These slots are the sole handlers of the
        # window-wide Ctrl+Up/Down shortcuts (registered in MainWindow); the
        # individual panes only consume the key event, so the navigation
        # happens exactly once.
        if len(self.list_view.selectedIndexes()) >= 2:
            self.list_view.move_selection_beyond(-1)
            return
        if self.list_view.selectionModel().currentIndex().row() == 0:
            return
        self.list_view.clearSelection()
        previous_image_index = self.proxy_image_list_model.index(
            self.list_view.selectionModel().currentIndex().row() - 1, 0)
        self.list_view.set_current_image_index(previous_image_index)

    @Slot()
    def go_to_next_image(self):
        # See go_to_previous_image: with a multi-image selection, Ctrl+Down
        # selects the single image just after the last selected one.
        if len(self.list_view.selectedIndexes()) >= 2:
            self.list_view.move_selection_beyond(1)
            return
        if (self.list_view.selectionModel().currentIndex().row()
                == self.proxy_image_list_model.rowCount() - 1):
            return
        self.list_view.clearSelection()
        next_image_index = self.proxy_image_list_model.index(
            self.list_view.selectionModel().currentIndex().row() + 1, 0)
        self.list_view.set_current_image_index(next_image_index)

    @Slot()
    def jump_to_first_untagged_image(self):
        """
        Select the first image that has no tags, or the last image if all
        images are tagged.
        """
        proxy_image_index = None
        for proxy_image_index in range(self.proxy_image_list_model.rowCount()):
            image: Image = self.proxy_image_list_model.data(
                self.proxy_image_list_model.index(proxy_image_index, 0),
                Qt.ItemDataRole.UserRole)
            if not image.tags:
                break
        if proxy_image_index is None:
            return
        self.list_view.clearSelection()
        self.list_view.set_current_image_index(
            self.proxy_image_list_model.index(proxy_image_index, 0))

    def get_selected_image_indices(self) -> list[QModelIndex]:
        return self.list_view.get_selected_image_indices()
