import sys
import importlib.util
from pathlib import Path
from enum import StrEnum

from PySide6.QtCore import (QObject, QRunnable, QSettings, QSize, Qt,
                            QThreadPool, Signal, Slot)
from PySide6.QtGui import (QFontMetrics, QIcon, QMouseEvent, QPainter,
                           QPainterPath, QPalette, QPaintEvent, QPen,
                           QPixmap, QTextCursor)
from PySide6.QtWidgets import (QAbstractScrollArea, QComboBox, QDockWidget,
                               QFormLayout, QFrame, QHBoxLayout, QLabel,
                               QMessageBox, QPlainTextEdit, QProgressBar,
                               QScrollArea, QSlider, QVBoxLayout, QWidget,
                               QApplication, QPushButton)

from auto_captioning.captioning_thread import CaptioningThread
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            KV_CACHE_TYPE_NAMES,
                                            NGRAM_TABLE_NAMES,
                                            REASONING_EFFORTS,
                                            UNKNOWN_GPU_LAYERS_MAX,
                                            get_llama_defaults,
                                            get_reasoning_effort_default,
                                            get_reasoning_efforts)
from auto_captioning.model_subprocess_manager import ModelSubprocessManager
from auto_captioning.models_list import MODELS, get_setting_groups
from dialogs.caption_multiple_images_dialog import CaptionMultipleImagesDialog
from models.image_list_model import ImageListModel
from utils.big_widgets import TallPushButton
from utils.enums import CaptionDevice, CaptionPosition
from utils.focused_scroll_mixin import FocusedScrollMixin
from utils.settings import DEFAULT_SETTINGS, get_settings, get_tag_separator
from utils.settings_widgets import (FocusedScrollSettingsComboBox,
                                    FocusedScrollSettingsDoubleSpinBox,
                                    FocusedScrollSettingsSpinBox,
                                    SettingsBigCheckBox, SettingsLineEdit,
                                    SettingsPlainTextEdit)
from utils.utils import pluralize
from widgets.image_list import ImageList
from auto_captioning.settings_group import LLAMA_SPECIFIC_GROUPS, SettingGroup


BITSANDBYTES_AVAILABLE = importlib.util.find_spec('bitsandbytes') is not None

# The prompt box's default and minimum heights, in text lines. The grip strip
# under the box is dragged up/down to resize it to whatever height the user
# wants (the saved height is in pixels; the line count only sets the
# default/minimum, so it adapts to the user's font size).
PROMPT_DEFAULT_LINES = 4
PROMPT_MIN_LINES = 2

# The console's default and minimum heights, in text lines — the same grip
# mechanism and persistence convention as the prompt box (the console grip
# persists its height under `console_box_height`).
CONSOLE_DEFAULT_LINES = 4
CONSOLE_MIN_LINES = 2


def set_text_edit_height(text_edit: QPlainTextEdit, line_count: int):
    """
    Set the height of a text edit to the height of a given number of lines.
    """
    # From https://stackoverflow.com/a/46997337.
    document = text_edit.document()
    font_metrics = QFontMetrics(document.defaultFont())
    margins = text_edit.contentsMargins()
    height = int(font_metrics.lineSpacing() * line_count
                 + margins.top() + margins.bottom()
                 + document.documentMargin() * 2
                 + text_edit.frameWidth() * 2)
    text_edit.setFixedHeight(height)


class TextResizeGrip(QFrame):
    """The thin full-width strip under a text box (the prompt box and the
    Auto-Captioner's console).

    Dragged up/down to resize the box to any height (clamped to `min_lines`
    lines); the height is persisted under `settings_key` when the drag ends,
    so the box reopens in the size the user left it in.
    """

    def __init__(self, text_edit: QPlainTextEdit, settings: QSettings,
                 settings_key: str, default_lines: int, min_lines: int,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.text_edit = text_edit
        self.settings = settings
        self.settings_key = settings_key
        self.setFixedHeight(8)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setToolTip('Drag up or down to resize the box. '
                        'The box remembers its height.')
        # The drag floor, in pixels (calibrated from a line count so it
        # adapts to the user's font size).
        set_text_edit_height(self.text_edit, min_lines)
        self._min_height = self.text_edit.minimumHeight()
        # The saved height (in pixels) wins over the default; a missing or
        # non-positive value falls back to the default line count.
        saved = self.settings.value(settings_key, type=int)
        if saved is None or saved <= 0:
            set_text_edit_height(self.text_edit, default_lines)
        else:
            self._apply_height(saved)
        self._drag_start_global_y: int | None = None
        self._drag_start_height: int | None = None

    def _apply_height(self, height: int):
        self.text_edit.setFixedHeight(max(height, self._min_height))

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            # Track the drag in *global* coordinates: as the box grows, this
            # widget moves down with it, so widget-relative deltas would
            # compound (the grip would run away from the cursor).
            self._drag_start_global_y = event.globalPosition().toPoint().y()
            # `setFixedHeight` sets min=max synchronously, so the minimum
            # height is exactly the box's current height.
            self._drag_start_height = self.text_edit.minimumHeight()
            self.grabMouse()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._drag_start_global_y is not None:
            delta = (event.globalPosition().toPoint().y()
                     - self._drag_start_global_y)
            self._apply_height(self._drag_start_height + delta)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if (event.button() == Qt.MouseButton.LeftButton
                and self._drag_start_global_y is not None):
            self._drag_start_global_y = None
            self._drag_start_height = None
            self.releaseMouse()
            self.settings.setValue(
                self.settings_key, self.text_edit.minimumHeight())
            event.accept()

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter(self)
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Mid)))
        x0 = self.width() // 2 - 8
        x1 = self.width() // 2 + 8
        for y in (2, 4, 6):
            painter.drawLine(x0, y, x1, y)
        painter.end()


class HorizontalLine(QFrame):
    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.Shape.HLine)
        self.setFrameShadow(QFrame.Shadow.Raised)


class GpuLayersSlider(FocusedScrollMixin, QSlider):
    """The GPU-layers row: a slider from 0 (the model stays on the CPU)
    up to the selected model's layer count, with the top position meaning
    "All" — the value −1, which offloads every layer to the GPU (llama.cpp's
    `n_gpu_layers` convention).

    The persisted value is the *setting* (−1 or a layer count), not the
    slider position: the top position's meaning changes with the model's
    layer count, so persisting a raw position would silently change the
    value when the model changes.
    """

    def __init__(self, key: str, default: int, max_layers: int):
        super().__init__(Qt.Orientation.Horizontal)
        self.key = key
        self.settings = get_settings()
        self.setRange(0, max_layers + 1)
        self.setValue(self._to_slider_value(
            self.settings.value(key, default, type=int), max_layers))
        self.valueChanged.connect(
            lambda value: self.settings.setValue(
                key, self.setting_value()))

    @staticmethod
    def _to_slider_value(setting_value: int, max_layers: int) -> int:
        # −1 means "All"; a count above the model's layer count is
        # clamped to the count.
        if setting_value == -1:
            return max_layers + 1
        return min(setting_value, max_layers)

    def setting_value(self) -> int:
        """The value the captioning model receives: −1 at the top
        position ("All"), the layer count elsewhere."""
        return -1 if self.value() == self.maximum() else self.value()

    def set_max_layers(self, max_layers: int):
        """Adapt the range to a new model's layer count, keeping the
        persisted value. A count above the new maximum is clamped to it —
        and the clamp persisted — like any other user change; the "All"
        value is never affected."""
        clamped = False
        if (not self.settings.contains(self.key)
                or self.settings.value(self.key, type=int) == -1):
            # Unset (the default is "All") or "All": the top position of
            # the new range. `contains` because `value(..., type=int)`
            # returns 0 — not None — for a missing key.
            slider_value = max_layers + 1
        else:
            stored = self.settings.value(self.key, type=int)
            slider_value = min(stored, max_layers)
            clamped = slider_value != stored
        self.blockSignals(True)
        try:
            self.setRange(0, max_layers + 1)
            self.setValue(slider_value)
        finally:
            self.blockSignals(False)
        if clamped:
            self.settings.setValue(self.key, slider_value)


class LabelPosition(StrEnum):
    # Basic
    ABOVE = 'above'
    BESIDE = 'beside'
    DEFAULT = 'default'


class CaptionSettingsForm(QVBoxLayout):
    def __init__(self):
        super().__init__()
        self.settings = get_settings()

        # Registry: (owning form, field widget, groups, is_advanced)
        self.registered_rows: list[
            tuple[QFormLayout, QWidget, SettingGroup, bool]] = []
        self.advanced_expanded = False

        # ------------------------------------------------------------------
        # Basic settings
        # ------------------------------------------------------------------
        self.basic_settings_form = QFormLayout()
        self.basic_settings_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows)
        self.basic_settings_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.basic_settings_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.basic_settings_form.setFormAlignment(Qt.AlignmentFlag.AlignRight)

        # Model selection — always visible (empty group set).
        self.model_combo_box = FocusedScrollSettingsComboBox(key='model_id')
        # `setEditable()` must be called before `addItems()` to preserve any
        # custom model that was set.
        # TODO: Make more clear you can use custom models by specifying a model path
        self.model_combo_box.setEditable(True)
        self.model_combo_box.addItems(self.get_local_model_paths())
        self.model_combo_box.addItems(MODELS)
        self.model_combo_box.setToolTip(
            'The captioning model to use. If you have a local directory '
            'containing previously downloaded models, set it in '
            'File -> Settings to include them in this list.')
        self._register(self.basic_settings_form,
                       self.model_combo_box, label='Model', group=None)

        # Caption position — always visible (empty group set).
        self.caption_position_combo_box = FocusedScrollSettingsComboBox(
            key='caption_position')
        self.caption_position_combo_box.addItems(list(CaptionPosition))
        self.caption_position_combo_box.setToolTip(
            'Where the generated caption is placed: insert or overwrite '
            'the description or the tags, or do not add it anywhere.')
        self._register(self.basic_settings_form,
                       self.caption_position_combo_box, label='Caption position', group=None)

        # Prompt. The box is short by default; the thin strip under it is
        # dragged up/down to resize the box to whatever height the user
        # wants (the size is remembered, like every other setting).
        self.prompt_text_edit = SettingsPlainTextEdit(key='prompt')
        self.prompt_text_edit.setPlaceholderText(
            'Default prompt in use. Write a custom prompt here.')
        self.prompt_text_edit.setToolTip(
            'Instructions given to the captioning model. You can use '
            '{tags}, {name}, or {directory}/{folder} to insert '
            'information about each image into the prompt.')
        self.prompt_resize_grip = TextResizeGrip(self.prompt_text_edit,
                                                 self.settings,
                                                 'prompt_box_height',
                                                 PROMPT_DEFAULT_LINES,
                                                 PROMPT_MIN_LINES)
        # The grip and the box share one container so the per-model row
        # visibility (the taggers have no prompt row) hides both together.
        self.prompt_box = QWidget()
        prompt_box_layout = QVBoxLayout(self.prompt_box)
        prompt_box_layout.setContentsMargins(0, 0, 0, 0)
        prompt_box_layout.addWidget(self.prompt_text_edit)
        prompt_box_layout.addWidget(self.prompt_resize_grip)
        self._register(self.basic_settings_form,
                       self.prompt_box, SettingGroup.PROMPT)

        # Caption start.
        self.caption_start_line_edit = SettingsLineEdit(key='caption_start')
        self.caption_start_line_edit.setClearButtonEnabled(True)
        self.caption_start_line_edit.setToolTip(
            'Generated captions will start with this text.')
        self._register(self.basic_settings_form,
                       self.caption_start_line_edit,
                       SettingGroup.CAPTION_START)

        # Remove tag separators.
        self.remove_tag_separators_check_box = SettingsBigCheckBox(
            key='remove_tag_separators', default=True)
        self.remove_tag_separators_check_box.setToolTip(
            'If checked, tag separators (commas by default) will be '
            'removed from the generated captions.')
        self._register(self.basic_settings_form,
                       self.remove_tag_separators_check_box,
                       SettingGroup.REMOVE_TAG_SEPARATORS, label_position=LabelPosition.BESIDE)

        # Thinking — the llama.cpp models only. The checkbox is a basic
        # row (it controls the caption itself; the reasoning block is
        # stripped from the caption before it is saved); the reasoning-
        # effort row below it is shown for the models whose template takes
        # an effort variable (the Qwen ones), and its items follow the
        # selected model (see `_update_reasoning_effort_items`). Qwen4 has
        # no checkbox: its effort list includes `off`, so the effort row
        # alone is the thinking control (see `_sync_reasoning_effort_enabled`).
        self.enable_thinking_check_box = SettingsBigCheckBox(
            key='llama_enable_thinking', default=False)
        self.enable_thinking_check_box.setToolTip(
            'Let the model think before writing the caption. This can '
            'improve the quality but uses more of the context and is '
            'slower; the reasoning block is stripped from the saved '
            'caption.')
        self._register(self.basic_settings_form,
                       self.enable_thinking_check_box,
                       SettingGroup.ENABLE_THINKING,
                       label_position=LabelPosition.BESIDE)

        self.reasoning_effort_combo_box = FocusedScrollSettingsComboBox(
            key='llama_reasoning_effort',
            default=DEFAULT_LLAMA_SETTINGS['reasoning_effort'])
        self.reasoning_effort_combo_box.addItems(REASONING_EFFORTS)
        self.reasoning_effort_combo_box.setToolTip(
            'How much the model thinks before writing the caption '
            '(Qwen models only; the available values depend on the '
            'selected model). For Qwen 4, "off" means no thinking '
            'block — the row is the thinking control for that model.')
        self._register(self.basic_settings_form,
                       self.reasoning_effort_combo_box,
                       SettingGroup.REASONING_EFFORT)

        # Qwen4's n-gram table download choice — the size of the table the
        # download path links as the model's second GGUF shard. The other
        # llama models have no table, so the row is Qwen4-only.
        self.ngram_table_combo_box = FocusedScrollSettingsComboBox(
            key='llama_ngram_table',
            default=DEFAULT_LLAMA_SETTINGS['ngram_table'])
        self.ngram_table_combo_box.addItems(NGRAM_TABLE_NAMES)
        self.ngram_table_combo_box.setToolTip(
            'The size of the model\'s n-gram embedding table, downloaded '
            'next to the model as its second GGUF shard: Q8_0 is ~22 GB '
            '(smaller, not benchmarked), BF16 ~41 GB (the model card\'s '
            'recommendation). The table is memory-mapped from the SSD at '
            'runtime, so keep the models directory on a fast drive. The '
            'choice applies when the model files are downloaded; changing '
            'it later re-links the table on the next load.')
        self._register(self.basic_settings_form,
                       self.ngram_table_combo_box,
                       SettingGroup.NGRAM_TABLE)

        # Add seperator line
        self.basic_settings_form.addRow(HorizontalLine())

        # Device.
        self.device_combo_box = FocusedScrollSettingsComboBox(key='device')
        self.device_combo_box.addItems(list(CaptionDevice))
        self.device_combo_box.setToolTip(
            'Where the model runs: the GPU (if available) or the CPU. '
            'GPU generation requires a compatible NVIDIA GPU.')
        self._register(self.basic_settings_form,
                       self.device_combo_box, SettingGroup.DEVICE)

        # Load in 4-bit — arrives as its own layout, so wrap it in a widget.
        self.load_in_4_bit_check_box = SettingsBigCheckBox(
            key='load_in_4_bit', default=True)
        self.load_in_4_bit_check_box.setToolTip(
            'Load the model in 4-bit, using less GPU memory.')
        self.load_in_4_bit_container = self._register(self.basic_settings_form,
                                                      self.load_in_4_bit_check_box, SettingGroup.LOAD_IN_4_BIT, label_position=LabelPosition.BESIDE)

        # Tagger settings, shared by the WD Tagger and the PixAI Tagger.
        # They are split into three composites so that the `Minimum
        # probability` row (WD Tagger only) can be hidden for the PixAI
        # Tagger, which uses per-category thresholds instead (in the
        # advanced settings). The row order is unchanged for the WD Tagger.
        self.show_probabilities_check_box = SettingsBigCheckBox(
            key='show_probabilities', default=True)
        self.show_probabilities_check_box.setToolTip(
            "If checked, the console output shows each tag's probability.")
        self.show_probabilities_container = self._tagger_composite(
            [('Show probabilities', self.show_probabilities_check_box)],
            SettingGroup.TAGGER)

        self.min_probability_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='min_probability', default=0.4, minimum=0.01, maximum=1)
        self.min_probability_spin_box.setSingleStep(0.01)
        self.min_probability_spin_box.setToolTip(
            'A tag is only included if its probability is at least '
            'this value.')
        self.min_probability_container = self._tagger_composite(
            [('Minimum probability', self.min_probability_spin_box)],
            SettingGroup.WD_TAGGER)

        self.max_tags_spin_box = FocusedScrollSettingsSpinBox(
            key='max_tags', default=100, minimum=1, maximum=999)
        self.max_tags_spin_box.setToolTip(
            'The maximum number of tags to generate for an image.')
        self.tags_to_exclude_text_edit = SettingsPlainTextEdit(
            key='tags_to_exclude')
        self.tags_to_exclude_text_edit.setToolTip(
            'Tags that should not be generated, separated by commas.')
        set_text_edit_height(self.tags_to_exclude_text_edit, 3)
        self.tags_to_exclude_container = self._position_label(
            'Tags to exclude', self.tags_to_exclude_text_edit,
            label_position=LabelPosition.ABOVE)
        self.max_tags_container = self._tagger_composite(
            [('Maximum tags', self.max_tags_spin_box),
             (None, self.tags_to_exclude_container)],
            SettingGroup.TAGGER)

        self.addLayout(self.basic_settings_form)

        # ------------------------------------------------------------------
        # Advanced settings toggle
        # ------------------------------------------------------------------
        self.toggle_advanced_settings_button = QPushButton(
            'Show Advanced Settings')
        self.toggle_advanced_settings_button.setCheckable(True)
        # Like the form labels above, this button must not pin the form's
        # minimum width, or the scroll area's horizontal scrollbar reappears
        # at the dock's narrowest widths. `QPushButton` cannot word-wrap (nor
        # can `QToolButton` in this Qt), so instead let the button shrink
        # below its text width: the dock itself cannot get narrower than the
        # "Start Auto-Captioning" button row below the scroll area, and that
        # row is wider than this button's text, so the text always fits in
        # practice — the reduced minimum only affects the layout math.
        self.toggle_advanced_settings_button.setMinimumWidth(100)
        self.toggle_advanced_settings_button.clicked.connect(
            self.toggle_advanced_settings)
        self.addWidget(self.toggle_advanced_settings_button)

        # ------------------------------------------------------------------
        # Advanced settings
        # ------------------------------------------------------------------
        self.advanced_settings_form = QFormLayout()
        # Like the basic form above, let rows wrap the field under the
        # label in a narrow dock. Without this the form's minimum width is
        # the widest label plus the widest field (the Seed row's
        # 10-digit spin box pins it), so the scroll area's horizontal
        # scrollbar appears at the dock's narrowest widths.
        self.advanced_settings_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows)
        self.advanced_settings_form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft)
        self.advanced_settings_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        # Banned words
        self.bad_words_line_edit = SettingsLineEdit(key='bad_words')
        self.bad_words_line_edit.setToolTip(
            'Words or phrases that should not be present in the generated '
            'captions, separated by commas. The words may still be '
            'generated due to limitations related to tokenization.')
        self._register(self.advanced_settings_form,
                       self.bad_words_line_edit, SettingGroup.DISCOURAGED_WORDS, label_position=LabelPosition.ABOVE)

        # Forced words
        self.forced_words_line_edit = SettingsLineEdit(key='forced_words')
        self.forced_words_line_edit.setToolTip(
            'Words or phrases that should be present somewhere in the '
            'generated captions, separated by commas. Use | to let the '
            'model choose between alternatives (for example, '
            'orange|white|black). It is not guaranteed that all of your '
            'specifications will be met.')
        self._register(self.advanced_settings_form,
                       self.forced_words_line_edit, SettingGroup.FORCED_WORDS, label_position=LabelPosition.ABOVE)

        # Add seperator line
        self._register(self.advanced_settings_form, HorizontalLine(), label=None, group=SettingGroup.FORCED_WORDS)

        # Seed
        self.seed_spin_box = FocusedScrollSettingsSpinBox(
            key='seed', default=-1, minimum=-1, maximum=2147483647)
        self.seed_spin_box.setToolTip(
            'The seed of the random number generator: use -1 for a random '
            'seed, or a fixed number to get the same caption for the same '
            'image and settings.')
        self._register(self.advanced_settings_form,
                       self.seed_spin_box,
                       SettingGroup.SEED)

        # Min / max new tokens.
        self.min_new_tokens_spin_box = FocusedScrollSettingsSpinBox(
            key='min_new_tokens', default=1, minimum=1, maximum=4096)
        self.min_new_tokens_spin_box.setToolTip(
            'The minimum number of tokens the model should generate '
            'for a caption.')
        self._register(self.advanced_settings_form,
                       self.min_new_tokens_spin_box,
                       SettingGroup.MIN_TOKENS)

        self.max_new_tokens_spin_box = FocusedScrollSettingsSpinBox(
            key='max_new_tokens', default=2048, minimum=1, maximum=4096)
        self.max_new_tokens_spin_box.setToolTip(
            'The maximum number of tokens the model may generate '
            'for a caption.')
        self._register(self.advanced_settings_form,
                       self.max_new_tokens_spin_box,
                       SettingGroup.MAX_TOKENS)

        # Number of beams.
        self.num_beams_spin_box = FocusedScrollSettingsSpinBox(
            key='num_beams', default=1, minimum=1, maximum=100)
        self.num_beams_spin_box.setToolTip(
            'The number of beams for beam search: 1 is the fastest, higher '
            'values are more thorough but slower. Only used while Use '
            'sampling is off.')
        self._register(self.advanced_settings_form,
                       self.num_beams_spin_box,
                       SettingGroup.NUM_BEAMS)

        # Length penalty.
        self.length_penalty_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='length_penalty', default=1, minimum=-5, maximum=5)
        self.length_penalty_spin_box.setSingleStep(0.1)
        self.length_penalty_spin_box.setToolTip(
            'Exponent applied to the length of the sequence when '
            'computing its score: values above 1 favor shorter captions, '
            'values below 1 favor longer ones. Only used while Use '
            'sampling is off.')
        self._register(self.advanced_settings_form,
                       self.length_penalty_spin_box,
                       SettingGroup.LENGTH_PENALTY)

        # Sampling — shared by transformers and llama.
        self.use_sampling_check_box = SettingsBigCheckBox(
            key='do_sample', default=False)
        self.use_sampling_check_box.setToolTip(
            'Use sampling instead of beam search: when checked, '
            'Temperature, Top-k and Top-p control the generation; when '
            'unchecked, beam search (Number of beams) is used.')
        self._register(self.advanced_settings_form,
                       self.use_sampling_check_box,
                       SettingGroup.USE_SAMPLING)

        self.temperature_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='temperature', default=1, minimum=0.01, maximum=2)
        self.temperature_spin_box.setSingleStep(0.01)
        self.temperature_spin_box.setToolTip(
            'How much the model varies its word choices: lower values '
            'are more deterministic, higher values more creative.')
        self._register(self.advanced_settings_form,
                       self.temperature_spin_box,
                       SettingGroup.TEMPERATURE)

        self.top_k_spin_box = FocusedScrollSettingsSpinBox(
            key='top_k', default=64, minimum=0, maximum=200)
        self.top_k_spin_box.setToolTip(
            'Limits each step to the k most likely next tokens: lower '
            'values are safer, higher values allow rarer words.')
        self._register(self.advanced_settings_form,
                       self.top_k_spin_box,
                       SettingGroup.TOP_K)

        self.top_p_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='top_p', default=0.95, minimum=0, maximum=1)
        self.top_p_spin_box.setSingleStep(0.01)
        self.top_p_spin_box.setToolTip(
            'Limits each step to the set of most likely next tokens '
            'whose probabilities add up to p (for example, 0.95 allows '
            'the most likely 95% of the choices).')
        self._register(self.advanced_settings_form,
                       self.top_p_spin_box,
                       SettingGroup.TOP_P)

        # Repetition penalty — shared by transformers and llama.
        self.repetition_penalty_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='repetition_penalty', default=1, minimum=1, maximum=2)
        self.repetition_penalty_spin_box.setSingleStep(0.01)
        self.repetition_penalty_spin_box.setToolTip(
            'Discourages the model from reusing tokens it has already '
            'generated, to reduce repetition in the caption.')
        self._register(self.advanced_settings_form,
                       self.repetition_penalty_spin_box,
                       SettingGroup.REPETITION_PENALTY)

        # No-repeat n-gram size.
        self.no_repeat_ngram_size_spin_box = FocusedScrollSettingsSpinBox(
            key='no_repeat_ngram_size', default=3, minimum=0, maximum=100)
        self.no_repeat_ngram_size_spin_box.setToolTip(
            'Prevents sequences of n consecutive tokens from being '
            'repeated in the caption (0 or 1 disables it).')
        self._register(self.advanced_settings_form,
                       self.no_repeat_ngram_size_spin_box,
                       SettingGroup.NO_REPEAT_NGRAM)

        # llama.cpp model-load settings — the llama models only. Changing
        # any of them starts a fresh worker process (they are `Llama`
        # constructor arguments, see `_config_signature`).
        self.n_ctx_spin_box = FocusedScrollSettingsSpinBox(
            key='llama_n_ctx',
            default=DEFAULT_LLAMA_SETTINGS['n_ctx'], minimum=512,
            maximum=262144)
        self.n_ctx_spin_box.setSingleStep(512)
        self.n_ctx_spin_box.setToolTip(
            'The model\'s context size in tokens (prompt + caption). '
            'Larger contexts use more memory for the KV cache. The '
            'selected model\'s default is applied until you change '
            'this.')
        self._register(self.advanced_settings_form,
                       self.n_ctx_spin_box, SettingGroup.N_CTX)

        # The slider's top position is "All" (−1: every layer offloaded
        # to the GPU); the other positions are layer counts, 0 keeping the
        # model on the CPU. The value label shows the current value —
        # QSlider has no `specialValueText` of its own.
        self.gpu_layers_slider = GpuLayersSlider(
            key='llama_n_gpu_layers',
            default=DEFAULT_LLAMA_SETTINGS['n_gpu_layers'],
            max_layers=UNKNOWN_GPU_LAYERS_MAX)
        self.gpu_layers_slider.setToolTip(
            'How many of the model\'s layers are moved to the GPU. '
            '"All" offloads every layer; 0 keeps the model on the CPU. '
            'The maximum is the selected model\'s layer count.')
        self.gpu_layers_value_label = QLabel()
        # Wraps like every other label in the form (it is short text, so
        # it never actually reflows — see `test_captioner_form_labels_word_wrap`).
        self.gpu_layers_value_label.setWordWrap(True)
        self._sync_gpu_layers_label()
        self.gpu_layers_slider.valueChanged.connect(
            lambda _value: self._sync_gpu_layers_label())
        gpu_layers_layout = QHBoxLayout()
        gpu_layers_layout.setContentsMargins(0, 0, 0, 0)
        gpu_layers_layout.addWidget(self.gpu_layers_slider)
        gpu_layers_layout.addWidget(self.gpu_layers_value_label)
        self.gpu_layers_container = QWidget()
        self.gpu_layers_container.setLayout(gpu_layers_layout)
        self._register(self.advanced_settings_form,
                       self.gpu_layers_container, SettingGroup.GPU_LAYERS)

        self.kv_cache_type_combo_box = FocusedScrollSettingsComboBox(
            key='llama_kv_cache_type',
            default=DEFAULT_LLAMA_SETTINGS['kv_cache_type'])
        self.kv_cache_type_combo_box.addItems(KV_CACHE_TYPE_NAMES)
        self.kv_cache_type_combo_box.setToolTip(
            'The quantization of the key/value cache. Q8_0 is the '
            'recommended balance of quality and memory; F16 uses the '
            'most memory, Q4_0 the least.')
        self._register(self.advanced_settings_form,
                       self.kv_cache_type_combo_box,
                       SettingGroup.KV_CACHE_TYPE)

        # Add seperator line
        self._register(self.advanced_settings_form, HorizontalLine(),
                       label=None, group=SettingGroup.GPU_INDEX)

        # GPU index.
        self.gpu_index_spin_box = FocusedScrollSettingsSpinBox(
            key='gpu_index', default=0, minimum=0, maximum=100)
        self.gpu_index_spin_box.setToolTip(
            'The index of the GPU to use (0 is the first). Only used '
            'when the device is the GPU.')
        self._register(self.advanced_settings_form,
                       self.gpu_index_spin_box, SettingGroup.GPU_INDEX)

        # Add separator line
        self._register(self.advanced_settings_form, HorizontalLine(),
                       label=None, group=SettingGroup.PIXAI_TAGGER)

        # PixAI Tagger per-category thresholds. The recommended defaults are
        # from the model card (https://huggingface.co/pixai-labs/pixai-tagger-v1.0).
        self.pixai_threshold_spin_boxes = {}
        for category, default in [('general', 0.17),
                                  ('character', 0.27),
                                  ('style', 0.15),
                                  ('copyright', 0.24),
                                  ('meta', 0.17),
                                  ('rating', 0.41)]:
            spin_box = FocusedScrollSettingsDoubleSpinBox(
                key=f'pixai_threshold_{category}', default=default,
                minimum=0.0, maximum=1)
            spin_box.setSingleStep(0.01)
            spin_box.setToolTip(
                f'A {category} tag is only included if its probability is '
                f'greater than this threshold. The default is the '
                f'recommended setting from the model card.')
            self._register(self.advanced_settings_form, spin_box,
                           SettingGroup.PIXAI_TAGGER,
                           label=f'PixAI {category} threshold')
            self.pixai_threshold_spin_boxes[category] = spin_box
        # Add advanced settings
        self.advanced_settings_container = QWidget()
        self.advanced_settings_container.setLayout(self.advanced_settings_form)
        self.addWidget(self.advanced_settings_container)

        # ------------------------------------------------------------------
        # Wiring
        # ------------------------------------------------------------------
        self.device_combo_box.currentTextChanged.connect(
            self.set_load_in_4_bit_visibility)
        self.model_combo_box.currentTextChanged.connect(
            self.show_settings_for_model)
        self.enable_thinking_check_box.stateChanged.connect(
            lambda _state: self._sync_reasoning_effort_enabled())

        # Initial state: advanced collapsed, correct groups for current model.
        self.show_settings_for_model(self.model_combo_box.currentText())
        self._sync_reasoning_effort_enabled()

    @staticmethod
    def _form_label(label_text: str) -> QLabel:
        """A word-wrapping form label.

        A plain label's minimum width is its full text width, so the
        longest label pins the whole form's minimum width and the dock's
        scroll area shows a horizontal scrollbar as soon as the dock is
        narrower than that — long before the dock itself stops shrinking.
        A wrapping label's minimum width is its longest word, so a narrow
        dock reflows the labels onto multiple lines instead (the form's
        minimum width is then just the longest word plus the field's
        minimum), and the labels render on one line whenever there is
        room, exactly like before.
        """
        label = QLabel(label_text)
        label.setWordWrap(True)
        return label

    @staticmethod
    def _position_label(label_text: str, field: QWidget, label_position: LabelPosition = LabelPosition.BESIDE) -> QWidget:
        """Stack a label besides its field inside a single widget so it can be
        added to a QFormLayout as one spanning row (label-above layout), regardless
        of the form's row-wrap policy."""
        label = CaptionSettingsForm._form_label(label_text)
        if label_position is LabelPosition.ABOVE:
            layout = QVBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(label)
            layout.addWidget(field)
        if label_position is LabelPosition.BESIDE:
            layout = QHBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(field)
            layout.addWidget(label)
        layout.addStretch()
        container = QWidget()
        container.setLayout(layout)
        return container

    def _tagger_composite(self,
                          rows: list[tuple[str | None, QWidget]],
                          group: SettingGroup) -> QWidget:
        """Build a sub-form of tagger rows and register it in the basic
        settings form as one composite row belonging to `group`. A `None`
        label means the field already carries its own label."""
        sub_form = QFormLayout()
        sub_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        sub_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        sub_form.setContentsMargins(0, 0, 0, 0)
        for label, field in rows:
            if label is None:
                sub_form.addRow(field)
            else:
                sub_form.addRow(self._form_label(label), field)
        container = QWidget()
        container.setLayout(sub_form)
        self._register(self.basic_settings_form, container, group,
                       label=None)
        return container

    def _register(self, form: QFormLayout, field: QWidget,
                  group: SettingGroup,
                  label: str = '',
                  label_position: LabelPosition = LabelPosition.DEFAULT):
        is_advanced = False
        if group:
            is_advanced = group.is_advanced
            if label == '':
                label = group.value
        if label is not None and label_position is not LabelPosition.DEFAULT:
            # Build our own stacked label+field and add it as a spanning row.
            row_widget = self._position_label(label, field, label_position=label_position)
            form.addRow(row_widget)
            registered_field = row_widget
        elif label is None:
            form.addRow(field)
            registered_field = field
        else:
            form.addRow(self._form_label(label), field)
            registered_field = field
        self.registered_rows.append(
            (form, registered_field, group, is_advanced))
        return registered_field

    def _active_groups(self) -> set[SettingGroup] | None:
        """Return the setting groups for the currently selected model, or
        None if there is no valid model selected yet."""
        model_id = self.model_combo_box.currentText()
        if not model_id:
            return None
        # `get_setting_groups` mirrors `get_model_class`'s dispatch but returns
        # the group set without importing the model class, so constructing this
        # widget (at app startup) does not load the selected backend's heavy
        # libraries (torch, transformers, onnxruntime, ...).
        return get_setting_groups(model_id)

    def get_local_model_paths(self) -> list[str]:
        models_directory_path = self.settings.value(
            'models_directory_path',
            defaultValue=DEFAULT_SETTINGS['models_directory_path'], type=str)
        if not models_directory_path:
            return []
        models_directory_path = Path(models_directory_path)
        print(f'Loading local auto-captioning model paths under '
              f'{models_directory_path}...')
        # Auto-captioning models have a `config.json` file.
        config_paths = set(models_directory_path.glob('**/config.json'))
        # WD Tagger models have a `selected_tags.csv` file.
        selected_tags_paths = set(
            models_directory_path.glob('**/selected_tags.csv'))
        model_directory_paths = [str(path.parent) for path
                                 in config_paths | selected_tags_paths]
        model_directory_paths.sort()
        print(f'Loaded {len(model_directory_paths)} model '
              f'{pluralize("path", len(model_directory_paths))}.')
        return model_directory_paths

    @Slot(str)
    def show_settings_for_model(self, model_id: str):
        active_groups = self._active_groups()
        if active_groups is None:
            # No valid model yet: hide the advanced affordances and leave the
            # always-visible rows (empty group set) showing.
            self.advanced_expanded = False
            self.toggle_advanced_settings_button.setChecked(False)
            self.toggle_advanced_settings_button.setText(
                'Show Advanced Settings')
            self.toggle_advanced_settings_button.setVisible(False)
            self.advanced_settings_container.setVisible(False)
            for form, field, groups, _is_advanced in self.registered_rows:
                form.setRowVisible(field, not groups)
            return

        # Does this model have any relevant advanced rows?
        has_advanced = any(
            group and group.is_advanced and group in active_groups
            for _form, _field, group, is_advanced in self.registered_rows)

        if not has_advanced:
            self.advanced_expanded = False
            self.toggle_advanced_settings_button.setChecked(False)
            self.toggle_advanced_settings_button.setText(
                'Show Advanced Settings')

        # Toggle button + container only exist when there's something to show.
        self.toggle_advanced_settings_button.setVisible(has_advanced)
        self.advanced_settings_container.setVisible(
            has_advanced and self.advanced_expanded)

        for form, field, group, _is_advanced in self.registered_rows:
            visible = (not group) or group in active_groups
            form.setRowVisible(field, visible)

        # The llama rows' per-model defaults and bounds — for the models
        # that show any llama-specific row (every llama-backend model
        # qualifies, Qwen4 included even without the thinking checkbox
        # row). The intersection is with the llama-only groups: the llama
        # and transformers families share rows (PROMPT, MAX_TOKENS, ...),
        # so those do not identify the backend.
        if LLAMA_SPECIFIC_GROUPS & active_groups:
            self._update_llama_rows(model_id)

        # bitsandbytes / device override for the load-in-4-bit row.
        self.set_load_in_4_bit_visibility(self.device_combo_box.currentText())

    def _update_llama_rows(self, model_id: str):
        """Apply the selected llama model's per-model defaults and bounds.

        The context-size default differs per model (the Gemma 4's
        sliding-window layers need a smaller context to fit), so while
        the user has never set the value (the QSettings key is absent)
        the row follows the selected model's default *without*
        persisting it; once the user sets a value it is persisted and
        kept, like every other row. The GPU-layers maximum is the
        selected model's layer count (a value above it is clamped — and
        the clamp persisted — like any other user change; the −1 "All"
        value is never affected).
        """
        defaults = get_llama_defaults(model_id)
        if not self.settings.contains(self.n_ctx_spin_box.key):
            self.n_ctx_spin_box.blockSignals(True)
            try:
                self.n_ctx_spin_box.setValue(defaults['n_ctx'])
            finally:
                self.n_ctx_spin_box.blockSignals(False)
        layers_max = (defaults['gpu_layers_max']
                      or UNKNOWN_GPU_LAYERS_MAX)
        self.gpu_layers_slider.set_max_layers(layers_max)
        # The range/value change above is signal-blocked (it must not
        # persist), so refresh the label here.
        self._sync_gpu_layers_label()
        self._update_reasoning_effort_items(model_id)
        # The effort row's enabled state follows the model too (the
        # checkbox is hidden for the models without a thinking row).
        self._sync_reasoning_effort_enabled()

    def _update_reasoning_effort_items(self, model_id: str):
        """Repopulate the reasoning-effort combo for the selected model.

        The accepted effort values differ per model (the Qwen 4 template
        raises on values its list does not contain), so the items follow
        the model. The persisted value is kept when the new model accepts
        it; otherwise — and while nothing was ever persisted — the combo
        shows the model's default (the Qwen 4 template's `high`, its model
        card's default; the shared `xhigh` for the others) without
        persisting it (the stored value survives for the model that
        accepts it). All under blocked signals so the swap itself is never
        persisted.
        """
        efforts = get_reasoning_efforts(model_id)
        combo_box = self.reasoning_effort_combo_box
        # "Unset" is detected with `contains()` (a missing key reads back
        # as the default value, which would mask it — the same as the
        # context-size row).
        if self.settings.contains(combo_box.key):
            persisted = self.settings.value(combo_box.key, type=str)
        else:
            persisted = None
        target = (persisted if persisted in efforts
                  else get_reasoning_effort_default(model_id))
        combo_box.blockSignals(True)
        try:
            combo_box.clear()
            # `SettingsComboBox.addItems` would connect another persistence
            # handler on every model switch; the base-class method swaps the
            # items without it.
            QComboBox.addItems(combo_box, efforts)
            combo_box.setCurrentText(target)
        finally:
            combo_box.blockSignals(False)

    def _sync_gpu_layers_label(self):
        # The slider's top position is "All"; the other positions are
        # layer counts.
        self.gpu_layers_value_label.setText(
            'All' if self.gpu_layers_slider.value()
            == self.gpu_layers_slider.maximum()
            else str(self.gpu_layers_slider.value()))

    def _sync_reasoning_effort_enabled(self):
        # The reasoning-effort row is only meaningful while thinking is
        # on (the template reads the effort variable in the thinking
        # branch only), so the row's widget follows the checkbox — except
        # for the models whose effort list includes `off`: there the effort
        # row IS the thinking control (no checkbox row is shown for them,
        # so its state must not gate the row), and the row stays enabled.
        efforts = get_reasoning_efforts(self.model_combo_box.currentText())
        self.reasoning_effort_combo_box.setEnabled(
            'off' in efforts
            or self.enable_thinking_check_box.isChecked())

    @Slot(str)
    def set_load_in_4_bit_visibility(self, device: str):
        active_groups = self._active_groups()
        if active_groups is None:
            self.basic_settings_form.setRowVisible(
                self.load_in_4_bit_container, False)
            return
        visible = (SettingGroup.LOAD_IN_4_BIT in active_groups
                   and device == CaptionDevice.GPU
                   and BITSANDBYTES_AVAILABLE)
        self.basic_settings_form.setRowVisible(
            self.load_in_4_bit_container, visible)

    @Slot()
    def toggle_advanced_settings(self):
        # Ignore toggles when there is nothing to show (button should be hidden
        # in that case, but stay defensive).
        if not self.toggle_advanced_settings_button.isVisible():
            return
        self.advanced_expanded = not self.advanced_expanded
        self.toggle_advanced_settings_button.setText(
            'Hide Advanced Settings' if self.advanced_expanded
            else 'Show Advanced Settings')
        self.toggle_advanced_settings_button.setChecked(self.advanced_expanded)
        self.advanced_settings_container.setVisible(self.advanced_expanded)

    def get_caption_settings(self) -> dict:
        return {
            'model_id': self.model_combo_box.currentText(),
            'prompt': self.prompt_text_edit.toPlainText(),
            'caption_start': self.caption_start_line_edit.text(),
            'caption_position': self.caption_position_combo_box.currentText(),
            'device': self.device_combo_box.currentText(),
            'gpu_index': self.gpu_index_spin_box.value(),
            'load_in_4_bit': self.load_in_4_bit_check_box.isChecked(),
            'remove_tag_separators':
                self.remove_tag_separators_check_box.isChecked(),
            'bad_words': self.bad_words_line_edit.text(),
            'forced_words': self.forced_words_line_edit.text(),
            'seed': self.seed_spin_box.value(),
            'generation_parameters': {
                'min_new_tokens': self.min_new_tokens_spin_box.value(),
                'max_new_tokens': self.max_new_tokens_spin_box.value(),
                'num_beams': self.num_beams_spin_box.value(),
                'length_penalty': self.length_penalty_spin_box.value(),
                'do_sample': self.use_sampling_check_box.isChecked(),
                'temperature': self.temperature_spin_box.value(),
                'top_k': self.top_k_spin_box.value(),
                'top_p': self.top_p_spin_box.value(),
                'repetition_penalty': self.repetition_penalty_spin_box.value(),
                'no_repeat_ngram_size':
                    self.no_repeat_ngram_size_spin_box.value()
            },
            'llama_settings': {
                'n_ctx': self.n_ctx_spin_box.value(),
                'n_gpu_layers': self.gpu_layers_slider.setting_value(),
                'kv_cache_type': self.kv_cache_type_combo_box.currentText(),
                'enable_thinking':
                    self.enable_thinking_check_box.isChecked(),
                'reasoning_effort':
                    self.reasoning_effort_combo_box.currentText(),
                'ngram_table': self.ngram_table_combo_box.currentText()
            },
            'wd_tagger_settings': {
                'show_probabilities':
                    self.show_probabilities_check_box.isChecked(),
                'min_probability': self.min_probability_spin_box.value(),
                'max_tags': self.max_tags_spin_box.value(),
                'tags_to_exclude':
                    self.tags_to_exclude_text_edit.toPlainText()
            },
            'pixai_tagger_settings': {
                'general':
                    self.pixai_threshold_spin_boxes['general'].value(),
                'character':
                    self.pixai_threshold_spin_boxes['character'].value(),
                'style':
                    self.pixai_threshold_spin_boxes['style'].value(),
                'copyright':
                    self.pixai_threshold_spin_boxes['copyright'].value(),
                'meta': self.pixai_threshold_spin_boxes['meta'].value(),
                'rating': self.pixai_threshold_spin_boxes['rating'].value()
            }
        }


@Slot()
def restore_stdout_and_stderr():
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__


def make_up_arrow_icon(size: int = 24) -> QIcon:
    """
    Create the up-arrow icon for the model eject button.

    The arrow is drawn rather than taken from a font or a platform theme so
    that it renders consistently on every platform and style. It is tinted
    with the button text color so that it stays visible in light and dark
    styles alike.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    app = QApplication.instance()
    palette = app.palette() if app is not None else QPalette()
    color = palette.color(QPalette.ColorRole.ButtonText)
    # Draw in a 24x24 coordinate space regardless of the target size.
    painter.scale(size / 24, size / 24)
    path = QPainterPath()
    path.moveTo(12, 2)     # tip
    path.lineTo(21, 11)    # right corner of the arrowhead
    path.lineTo(15, 11)    # right edge of the shaft
    path.lineTo(15, 22)    # bottom of the shaft, right
    path.lineTo(9, 22)     # bottom of the shaft, left
    path.lineTo(9, 11)     # left edge of the shaft
    path.lineTo(3, 11)     # left corner of the arrowhead
    path.closeSubpath()
    painter.fillPath(path, color)
    painter.end()
    return QIcon(pixmap)


class ModelUnloadWorker(QObject):
    """
    Receive the outcome of a background model unload and forward it to the
    GUI thread.

    `finished` is emitted from a worker thread and delivered to the
    connected slot on the GUI thread (queued connection).
    """
    # Whether the worker process was unloaded successfully.
    finished = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)


class ModelUnloadTask(QRunnable):
    """
    Unload the captioning model (tear down its worker process) on a worker
    thread.

    `ModelSubprocessManager.shutdown()` can block for several seconds if
    the worker process is unresponsive, so it must not run on the GUI
    thread. The task is added to a `registry` set and removed from it when
    it is done. The set keeps a strong reference to the task so that it is
    not garbage collected while the thread pool still references it.
    """

    def __init__(self, manager: ModelSubprocessManager,
                 worker: ModelUnloadWorker, registry: set):
        super().__init__()
        # The thread pool must not delete the C++ object while Python may
        # still reference it.
        self.setAutoDelete(False)
        self.manager = manager
        self.worker = worker
        self.registry = registry
        registry.add(self)

    def run(self):
        try:
            self.manager.shutdown()
        except Exception:
            self.worker.finished.emit(False)
        else:
            self.worker.finished.emit(True)
        finally:
            self.registry.discard(self)


class AutoCaptioner(QDockWidget):
    # Re-emitted from the captioning thread (same payload: the image's
    # path, the caption, and the tags with the caption added); the main
    # window re-resolves the image by path when it applies the result.
    caption_generated = Signal(str, str, list)
    # Emitted when a captioning run starts or ends (the run ends on
    # `captioning_thread.finished`, which also fires on cancel). The main
    # window uses it to defer the All Tags view reset for the duration of
    # the run (see `TagCounterModel.defer_view_reset`).
    is_captioning_changed = Signal(bool)

    def __init__(self, image_list_model: ImageListModel,
                 image_list: ImageList):
        super().__init__()
        self.image_list_model = image_list_model
        self.image_list = image_list
        self.settings = get_settings()
        self.is_captioning = False
        self.captioning_thread = None
        self.model_manager = ModelSubprocessManager()
        # Ensure there are no orphaned processes on shutdown
        QApplication.instance().aboutToQuit.connect(self.model_manager.shutdown)
        # Whether the last block of text in the console text edit should be
        # replaced with the next block of text that is outputted.
        self.replace_last_console_text_edit_block = False

        # Each `QDockWidget` needs a unique object name for saving its state.
        self.setObjectName('auto_captioner')
        self.setWindowTitle('Auto-Captioner')
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)
        # The start button is pinned above the scroll area so it stays
        # visible no matter how far the settings below are scrolled. A
        # reduced height factor keeps it prominent without being oversized.
        self.start_cancel_button = TallPushButton('Start Auto-Captioning',
                                                  height_factor=1.25)
        # The small eject button sits beside the start button. Clicking it
        # unloads the captioning model from memory, freeing its RAM/VRAM,
        # without closing the dock.
        self.eject_model_button = QPushButton()
        self.eject_model_button.setIcon(make_up_arrow_icon())
        self.eject_model_button.setIconSize(QSize(24, 24))
        self.eject_model_button.setToolTip(
            'Unload the captioning model from memory (frees RAM/VRAM)')
        # Match the start button's (fixed) height so the buttons line up.
        # `sizeHint()` does not reflect a fixed size, so use the fixed
        # height itself (after `setFixedHeight`, min == max == the height).
        eject_button_size = self.start_cancel_button.minimumHeight()
        self.eject_model_button.setFixedSize(eject_button_size,
                                             eject_button_size)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat('%v / %m images captioned (%p%)')
        self.progress_bar.hide()
        self.console_text_edit = QPlainTextEdit()
        self.console_text_edit.setReadOnly(True)
        # The console is resizable like the prompt box: the grip strip under
        # it is dragged up/down to whatever height the user wants, and the
        # height is remembered in the `console_box_height` setting.
        self.console_resize_grip = TextResizeGrip(
            self.console_text_edit, self.settings, 'console_box_height',
            CONSOLE_DEFAULT_LINES, CONSOLE_MIN_LINES)
        # The console and its grip share one container so they show and hide
        # together: the console starts hidden and is revealed with the first
        # console output (the same pattern the prompt box uses).
        self.console_box = QWidget()
        console_box_layout = QVBoxLayout(self.console_box)
        console_box_layout.setContentsMargins(0, 0, 0, 0)
        console_box_layout.addWidget(self.console_text_edit)
        console_box_layout.addWidget(self.console_resize_grip)
        self.console_box.hide()
        self.caption_settings_form = CaptionSettingsForm()
        # Everything below the pinned start button is scrollable. The
        # progress bar is pinned next to the start button so it stays
        # visible while captioning runs.
        scroll_container = QWidget()
        scroll_layout = QVBoxLayout(scroll_container)
        scroll_layout.addWidget(self.console_box)
        scroll_layout.addLayout(self.caption_settings_form)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setSizeAdjustPolicy(
            QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setWidget(scroll_container)
        # A container widget is required to use a layout with a `QDockWidget`.
        container = QWidget()
        layout = QVBoxLayout(container)
        button_row = QHBoxLayout()
        button_row.addWidget(self.start_cancel_button, 1)
        button_row.addWidget(self.eject_model_button)
        layout.addLayout(button_row)
        layout.addWidget(self.progress_bar)
        layout.addWidget(scroll_area)
        self.setWidget(container)

        self.start_cancel_button.clicked.connect(
            self.start_or_cancel_captioning)
        self.eject_model_button.clicked.connect(self.eject_model)
        # Initially no model is loaded into memory.
        self._update_eject_button_state()

        # The model unload runs on a worker thread so that the (potentially
        # slow) worker-process teardown never blocks the GUI thread.
        self._model_unload_worker = ModelUnloadWorker(self)
        self._model_unload_worker.finished.connect(
            self.on_model_unload_finished)
        self._model_unload_thread_pool = QThreadPool(self)
        self._model_unload_thread_pool.setMaxThreadCount(1)
        # Strong references to running tasks so that they are not garbage
        # collected while the thread pool still references them.
        self._running_model_unload_tasks: set = set()
        # When the application is about to quit, give an in-flight model
        # unload a bounded chance to finish so that the thread pool is not
        # destroyed while its worker thread is still running a task (which
        # makes Qt report worker-thread exceptions, and can even abort the
        # process). The bound covers `ModelSubprocessManager.shutdown()`'s
        # worst case (a 5 s join, a terminate, then another 5 s join) plus
        # margin, because abandoning the unload could leave the worker
        # process (and its RAM/VRAM) behind.
        QApplication.instance().aboutToQuit.connect(
            self._wait_for_model_unload)

    @Slot()
    def start_or_cancel_captioning(self):
        if self.is_captioning:
            # Cancel captioning.
            self.captioning_thread.is_canceled = True
            self.model_manager.cancel()
            self.start_cancel_button.setEnabled(False)
            self.start_cancel_button.setText('Canceling Auto-Captioning...')
        else:
            # Start captioning.
            self.generate_captions()

    @Slot()
    def _wait_for_model_unload(self):
        """Give an in-flight model unload a bounded chance to finish before
        the application's thread pool is destroyed."""
        self._model_unload_thread_pool.clear()
        self._model_unload_thread_pool.waitForDone(15000)

    def _update_eject_button_state(self):
        # The eject button is only useful while a model is loaded into
        # memory, and it must not be used while a captioning run is in
        # flight (tearing the worker down mid-run would race the run).
        self.eject_model_button.setEnabled(
            not self.is_captioning and self.model_manager.is_alive())

    @Slot()
    def eject_model(self):
        if self.is_captioning:
            return
        if not self.model_manager.is_alive():
            self.update_console_text_edit('No model is loaded.')
            return
        self.eject_model_button.setEnabled(False)
        self._model_unload_thread_pool.start(
            ModelUnloadTask(self.model_manager, self._model_unload_worker,
                            self._running_model_unload_tasks))

    @Slot(bool)
    def on_model_unload_finished(self, success: bool):
        if success:
            self.update_console_text_edit('Model unloaded from memory.')
        else:
            self.update_console_text_edit('Failed to unload the model.')
        self._update_eject_button_state()

    def set_is_captioning(self, is_captioning: bool):
        if self.is_captioning == is_captioning:
            return
        self.is_captioning = is_captioning
        button_text = ('Cancel Auto-Captioning' if is_captioning
                       else 'Start Auto-Captioning')
        self.start_cancel_button.setText(button_text)
        self._update_eject_button_state()
        self.is_captioning_changed.emit(is_captioning)

    @Slot()
    def _on_captioning_thread_finished(self):
        self.set_is_captioning(False)
        # The run's last console message may have been a bare cursor-up
        # ('\x1b[A'), which leaves the replace-last-block flag set: a later
        # unrelated message (an eject message, say) would then delete the
        # previous run's last block instead of appending. Reset it so the
        # flag only ever spans one run.
        self.replace_last_console_text_edit_block = False
        # Re-enable the button as "Start" once the run is over — except
        # while a directory load is in flight, when a load-triggered
        # cancel raced the load's start: then the load's end re-enables
        # the button (as "Cancel" if a run is still in flight, as "Start"
        # otherwise), and re-enabling now would let a run start against
        # the placeholder rows.
        if self.image_list_model.directory_load_worker is None:
            self.start_cancel_button.setEnabled(True)
        else:
            self.start_cancel_button.setEnabled(False)

    @Slot()
    def _clear_console_text_edit(self):
        self.console_text_edit.clear()
        # A cleared console has no last block to replace: reset the flag so
        # a stale one from the previous run cannot eat into the new run's
        # output.
        self.replace_last_console_text_edit_block = False

    @Slot(str)
    def update_console_text_edit(self, text: str):
        # '\x1b[A' is the ANSI escape sequence for moving the cursor up.
        if text == '\x1b[A':
            self.replace_last_console_text_edit_block = True
            return
        text = text.strip()
        if not text:
            return
        if self.console_box.isHidden():
            self.console_box.show()
        if self.replace_last_console_text_edit_block:
            self.replace_last_console_text_edit_block = False
            # Select and remove the last block of text.
            self.console_text_edit.moveCursor(QTextCursor.MoveOperation.End)
            self.console_text_edit.moveCursor(
                QTextCursor.MoveOperation.StartOfBlock,
                QTextCursor.MoveMode.KeepAnchor)
            self.console_text_edit.textCursor().removeSelectedText()
            # Delete the newline.
            self.console_text_edit.textCursor().deletePreviousChar()
        self.console_text_edit.appendPlainText(text)

    @Slot()
    def show_alert(self):
        if self.captioning_thread.is_canceled:
            return
        if self.captioning_thread.is_error:
            icon = QMessageBox.Icon.Critical
            text = ('An error occurred during captioning. See the '
                    'Auto-Captioner console for more information.')
        else:
            icon = QMessageBox.Icon.Information
            text = 'Captioning has finished.'
        alert = QMessageBox()
        alert.setIcon(icon)
        alert.setText(text)
        alert.exec()

    @Slot()
    def generate_captions(self):
        selected_image_indices = self.image_list.get_selected_image_indices()
        selected_image_count = len(selected_image_indices)
        if selected_image_count == 0:
            # Nothing is selected: there is nothing to caption. Loading the
            # model for an empty run would be wasted work (for a first run,
            # potentially a large download), and the undo entry and the
            # captioning state would describe an operation that does
            # nothing.
            return
        # Resolve the images now, while the indices are guaranteed fresh:
        # the confirmation dialog's nested event loop below can deliver an
        # in-flight refresh that shifts the rows, and indices captured here
        # would then point at different images (or past the end) when the
        # thread resolves them. The Image objects are stable references,
        # independent of the model rows.
        selected_images = [
            self.image_list_model.data(image_index, Qt.ItemDataRole.UserRole)
            for image_index in selected_image_indices]
        show_alert_when_finished = False
        if selected_image_count > 1:
            confirmation_dialog = CaptionMultipleImagesDialog(
                selected_image_count)
            reply = confirmation_dialog.exec()
            if reply != QMessageBox.StandardButton.Yes:
                return
            show_alert_when_finished = (confirmation_dialog
                                        .show_alert_check_box.isChecked())
        self.set_is_captioning(True)
        caption_settings = self.caption_settings_form.get_caption_settings()
        if caption_settings['caption_position'] != CaptionPosition.DO_NOT_ADD:
            self.image_list_model.add_to_undo_stack(
                action_name=f'Generate '
                            f'{pluralize("Caption", selected_image_count)}',
                should_ask_for_confirmation=selected_image_count > 1)
        if selected_image_count > 1:
            self.progress_bar.setRange(0, selected_image_count)
            self.progress_bar.setValue(0)
            self.progress_bar.show()
        # If a model unload is still finishing, `ensure_model` (on the
        # captioning thread) waits for it before spawning a fresh worker, so
        # the new run cannot race the teardown and the GUI thread is never
        # blocked by it.
        tag_separator = get_tag_separator()
        models_directory_path = self.settings.value(
            'models_directory_path',
            defaultValue=DEFAULT_SETTINGS['models_directory_path'], type=str)
        models_directory_path = (Path(models_directory_path)
                                 if models_directory_path else None)
        self.captioning_thread = CaptioningThread(
            self, self.image_list_model, selected_images,
            caption_settings, tag_separator, models_directory_path)
        self.captioning_thread.text_outputted.connect(
            self.update_console_text_edit)
        self.captioning_thread.clear_console_text_edit_requested.connect(
            self._clear_console_text_edit)
        self.captioning_thread.caption_generated.connect(
            self.caption_generated)
        self.captioning_thread.progress_bar_update_requested.connect(
            self.progress_bar.setValue)
        self.captioning_thread.finished.connect(restore_stdout_and_stderr)
        self.captioning_thread.finished.connect(self.progress_bar.hide)
        self.captioning_thread.finished.connect(
            self._on_captioning_thread_finished)
        if show_alert_when_finished:
            self.captioning_thread.finished.connect(self.show_alert)
        # Redirect `stdout` and `stderr` so that the outputs are displayed in
        # the console text edit.
        sys.stdout = self.captioning_thread
        sys.stderr = self.captioning_thread
        self.captioning_thread.start()


    def closeEvent(self, event):
        self.model_manager.shutdown()
        self._update_eject_button_state()
        super().closeEvent(event)
