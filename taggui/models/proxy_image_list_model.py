import operator
from fnmatch import fnmatchcase

from PySide6.QtCore import QModelIndex, QSortFilterProxyModel, Qt

from models.image_list_model import ImageListModel
from utils.clip_tokenizer import ClipTokenizer
from utils.image import Image

# Upper bound for the memoized `tokens:` counts (see `_token_count_cache`):
# the cache only ever serves repeated filter passes, so clearing it when
# full is cheaper than evicting single entries.
_TOKEN_COUNT_CACHE_MAX = 10_000


class ProxyImageListModel(QSortFilterProxyModel):
    def __init__(self, image_list_model: ImageListModel,
                 tokenizer: ClipTokenizer, tag_separator: str):
        super().__init__()
        self.setSourceModel(image_list_model)
        self.tokenizer = tokenizer
        self.tag_separator = tag_separator
        self.filter: list | None = None
        # Set by the "Duplicates" toggle button below the filter line edit:
        # when true, only images with at least one other loaded file with
        # the same content are shown (content-based, so it works in both
        # storage modes).
        self.filter_duplicates: bool = False
        # Memoized `tokens:` counts keyed by the caption text they were
        # computed from: every keystroke of the filter line edit re-runs the
        # filter over all rows, and tokenizing costs ~50 µs per caption (a
        # full pass over 20k images would otherwise cost about a second per
        # keystroke). Keyed by text, not path, so identical captions across
        # images share one entry; a changed caption is simply a new key.
        self._token_count_cache: dict[str, int] = {}

    def does_image_match_filter(self, image: Image,
                                filter_: list | str) -> bool:
        if isinstance(filter_, str):
            return (fnmatchcase(self.tag_separator.join(image.tags),
                                f'*{filter_}*')
                    or fnmatchcase(str(image.path), f'*{filter_}*'))
        if len(filter_) == 1:
            return self.does_image_match_filter(image, filter_[0])
        if len(filter_) == 2:
            if filter_[0] == 'NOT':
                return not self.does_image_match_filter(image, filter_[1])
            if filter_[0] == 'tag':
                return any(fnmatchcase(tag, filter_[1]) for tag in image.tags)
            if filter_[0] == 'caption':
                caption = self.tag_separator.join(image.tags)
                return fnmatchcase(caption, f'*{filter_[1]}*')
            if filter_[0] == 'desc':
                return fnmatchcase(image.description, f'*{filter_[1]}*')
            if filter_[0] == 'name':
                return fnmatchcase(image.path.name, f'*{filter_[1]}*')
            if filter_[0] == 'path':
                return fnmatchcase(str(image.path), f'*{filter_[1]}*')
        if filter_[1] == 'AND':
            return (self.does_image_match_filter(image, filter_[0])
                    and self.does_image_match_filter(image, filter_[2:]))
        if filter_[1] == 'OR':
            return (self.does_image_match_filter(image, filter_[0])
                    or self.does_image_match_filter(image, filter_[2:]))
        comparison_operators = {
            '=': operator.eq,
            '==': operator.eq,
            '!=': operator.ne,
            '<': operator.lt,
            '>': operator.gt,
            '<=': operator.le,
            '>=': operator.ge
        }
        comparison_operator = comparison_operators[filter_[1]]
        number_to_compare = None
        if filter_[0] == 'tags':
            number_to_compare = len(image.tags)
        elif filter_[0] == 'chars':
            caption = self.tag_separator.join(image.tags)
            number_to_compare = len(caption)
        elif filter_[0] == 'tokens':
            caption = self.tag_separator.join(image.tags)
            token_count = self._token_count_cache.get(caption)
            # Subtract 2 for the `<|startoftext|>` and `<|endoftext|>` tokens.
            if token_count is None:
                token_count = len(self.tokenizer(caption).input_ids) - 2
                if len(self._token_count_cache) >= _TOKEN_COUNT_CACHE_MAX:
                    self._token_count_cache.clear()
                self._token_count_cache[caption] = token_count
            number_to_compare = token_count
        return comparison_operator(number_to_compare, int(filter_[2]))

    def filterAcceptsRow(self, source_row: int,
                         source_parent: QModelIndex) -> bool:
        image_index = self.sourceModel().index(source_row, 0)
        image: Image = self.sourceModel().data(image_index,
                                               Qt.ItemDataRole.UserRole)
        return self.is_image_visible(image)

    def is_image_visible(self, image: Image) -> bool:
        """
        Whether the image is shown in the list: it passes the duplicates
        toggle and the filter text (if any).
        """
        if self.filter_duplicates and image.duplicate_count < 2:
            return False
        # Show all images if there is no filter.
        if self.filter is None:
            return True
        return self.does_image_match_filter(image, self.filter)

    def is_image_in_filtered_images(self, image: Image) -> bool:
        return self.is_image_visible(image)
