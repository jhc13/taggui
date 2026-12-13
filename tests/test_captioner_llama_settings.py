"""
The Auto-Captioner's llama.cpp settings rows (context size, GPU layers,
KV cache type, enable thinking, reasoning effort): their per-model
visibility, the per-model context default (applied while the setting is
unset, respected once the user sets it), the GPU-layers bound, the
thinking/effort wiring and the `llama_settings` section of
`get_caption_settings`.
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent

from widgets.auto_captioner import CaptionSettingsForm
from auto_captioning.settings_group import (LLAMA_GROUPS, QWEN38_GROUPS,
                                            QWEN4_GROUPS, SettingGroup)

QWEN_ID = 'HauhauCS/Qwen3.8-27B-Uncensored'
QWEN4_ID = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO'
GEMMA_ID = 'llmfan46/gemma-4-31B-it-uncensored-heretic'
WD_ID = 'SmilingWolf/wd-vit-large-tagger-v3'

# The five llama rows, by group.
LLAMA_GROUPS_IN_FORM = (
    SettingGroup.N_CTX,
    SettingGroup.GPU_LAYERS,
    SettingGroup.KV_CACHE_TYPE,
    SettingGroup.ENABLE_THINKING,
    SettingGroup.REASONING_EFFORT,
)


@pytest.fixture
def make_captioner_form(qapp):
    """Build `CaptionSettingsForm`s.

    Teardown destroys each (unparented) widget tree on the GUI thread via
    `deleteLater` plus an explicit delivery of the deferred-delete event —
    the form's slot connections form a Python reference cycle, so the
    trees must not be left to the cyclic GC (the fixture in
    `test_auto_captioner_prompt.py` documents the mechanism).
    """
    created = []

    def _make() -> CaptionSettingsForm:
        form = CaptionSettingsForm()
        created.append(form)
        return form

    yield _make
    for form in created:
        form.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            form, QEvent.Type.DeferredDelete)


def _select(form, model_id: str):
    form.model_combo_box.setCurrentText(model_id)


def _row(form, group: SettingGroup) -> tuple:
    """The (owning form, registered field) of the row belonging to
    `group` — the field as registered, which is the wrapping container
    for label-positioned rows, so `isRowVisible` sees what
    `setRowVisible` set."""
    for owning_form, field, row_group, _is_advanced in form.registered_rows:
        if row_group is group:
            return owning_form, field
    raise AssertionError(f'no row registered for {group}')


# --- Registration and per-model visibility -----------------------------------


def test_the_llama_rows_are_registered_with_their_groups(make_captioner_form):
    form = make_captioner_form()
    assert _row(form, SettingGroup.N_CTX)[1] is form.n_ctx_spin_box
    # The GPU-layers row is a slider plus a value label, registered as one
    # container.
    assert (_row(form, SettingGroup.GPU_LAYERS)[1]
            is form.gpu_layers_container)
    assert (_row(form, SettingGroup.KV_CACHE_TYPE)[1]
            is form.kv_cache_type_combo_box)
    # The thinking checkbox is label-positioned, so its registered field
    # is the wrapping container, which holds the checkbox.
    thinking_row = _row(form, SettingGroup.ENABLE_THINKING)[1]
    assert (thinking_row is form.enable_thinking_check_box
            or form.enable_thinking_check_box.parent() is thinking_row)
    assert (_row(form, SettingGroup.REASONING_EFFORT)[1]
            is form.reasoning_effort_combo_box)


def test_the_llama_rows_are_hidden_for_the_default_model(
        make_captioner_form):
    # The default model (the first combo box item, an empty local-models
    # directory) is a transformers captioner: none of the llama rows are
    # shown.
    form = make_captioner_form()
    for group in LLAMA_GROUPS_IN_FORM:
        owning_form, field = _row(form, group)
        assert not owning_form.isRowVisible(field), group


def test_the_llama_rows_are_hidden_for_the_wd_tagger(make_captioner_form):
    form = make_captioner_form()
    _select(form, WD_ID)
    for group in LLAMA_GROUPS_IN_FORM:
        owning_form, field = _row(form, group)
        assert not owning_form.isRowVisible(field), group


def test_all_the_llama_rows_are_visible_for_qwen(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    for group in LLAMA_GROUPS_IN_FORM:
        owning_form, field = _row(form, group)
        assert owning_form.isRowVisible(field), group


def test_all_the_llama_rows_are_visible_for_qwen4(make_captioner_form):
    # Qwen4 shows the same rows as the Qwen 3.8 (its settings rows are
    # the llama.cpp ones, even though it runs through the llama-server
    # backend).
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    for group in LLAMA_GROUPS_IN_FORM:
        owning_form, field = _row(form, group)
        assert owning_form.isRowVisible(field), group


def test_the_effort_row_is_visible_only_for_qwen(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert _row(form, SettingGroup.REASONING_EFFORT)[0].isRowVisible(
        _row(form, SettingGroup.REASONING_EFFORT)[1])
    _select(form, GEMMA_ID)
    owning_form, field = _row(form, SettingGroup.REASONING_EFFORT)
    assert not owning_form.isRowVisible(field)
    # ...while the rest of the llama rows stay visible for the Gemma 4.
    for group in LLAMA_GROUPS_IN_FORM:
        if group is SettingGroup.REASONING_EFFORT:
            continue
        assert _row(form, group)[0].isRowVisible(_row(form, group)[1]), group


# --- The per-model context default --------------------------------------------


def test_the_context_default_follows_the_selected_model_until_set(
        make_captioner_form, settings):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert form.n_ctx_spin_box.value() == 8192
    # Applied without persisting: the default follows the model until
    # the user sets a value.
    assert settings.value('llama_n_ctx') is None
    _select(form, GEMMA_ID)
    assert form.n_ctx_spin_box.value() == 4096
    assert settings.value('llama_n_ctx') is None
    _select(form, QWEN_ID)
    assert form.n_ctx_spin_box.value() == 8192


def test_a_user_set_context_value_is_kept_across_models(
        make_captioner_form, settings):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    form.n_ctx_spin_box.setValue(16384)
    assert settings.value('llama_n_ctx', type=int) == 16384
    _select(form, GEMMA_ID)
    assert form.n_ctx_spin_box.value() == 16384


def test_the_qwen4_context_default_is_8192(make_captioner_form, settings):
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    assert form.n_ctx_spin_box.value() == 8192
    # Applied without persisting: the default follows the model until
    # the user sets a value.
    assert settings.value('llama_n_ctx') is None


# --- The GPU-layers bound ------------------------------------------------------


def test_the_gpu_layers_maximum_follows_the_selected_model(
        make_captioner_form):
    form = make_captioner_form()
    # The default (unset) value is −1 "All": the slider's top position.
    assert form.gpu_layers_slider.setting_value() == -1
    assert form.gpu_layers_slider.value() == form.gpu_layers_slider.maximum()
    assert form.gpu_layers_value_label.text() == 'All'
    _select(form, QWEN_ID)
    assert form.gpu_layers_slider.maximum() == 64 + 1
    # "All" (the top position) survives a bound change.
    assert form.gpu_layers_slider.value() == 64 + 1
    assert form.gpu_layers_slider.setting_value() == -1
    _select(form, GEMMA_ID)
    assert form.gpu_layers_slider.maximum() == 60 + 1
    assert form.gpu_layers_slider.value() == 60 + 1
    assert form.gpu_layers_slider.setting_value() == -1
    _select(form, QWEN4_ID)
    assert form.gpu_layers_slider.maximum() == 40 + 1
    assert form.gpu_layers_slider.value() == 40 + 1
    assert form.gpu_layers_slider.setting_value() == -1


def test_a_layer_value_above_the_models_maximum_is_clamped(
        make_captioner_form, settings):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    form.gpu_layers_slider.setValue(64)
    _select(form, GEMMA_ID)
    assert form.gpu_layers_slider.value() == 60
    # The clamp is persisted, like any other user change.
    assert settings.value('llama_n_gpu_layers', type=int) == 60


def test_the_slider_persists_the_setting_not_the_position(
        make_captioner_form, settings):
    # The persisted value is the *setting* (−1 or a layer count), not the
    # slider position: the top position is "All" (−1) at every model, and
    # the other positions are counts.
    form = make_captioner_form()
    _select(form, QWEN_ID)
    form.gpu_layers_slider.setValue(32)
    assert settings.value('llama_n_gpu_layers', type=int) == 32
    form.gpu_layers_slider.setValue(form.gpu_layers_slider.maximum())
    assert settings.value('llama_n_gpu_layers', type=int) == -1
    form.gpu_layers_slider.setValue(0)
    assert settings.value('llama_n_gpu_layers', type=int) == 0


def test_the_value_label_follows_the_slider(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    form.gpu_layers_slider.setValue(17)
    assert form.gpu_layers_value_label.text() == '17'
    form.gpu_layers_slider.setValue(form.gpu_layers_slider.maximum())
    assert form.gpu_layers_value_label.text() == 'All'


# --- The thinking/effort wiring -------------------------------------------------


def test_the_effort_row_follows_the_thinking_checkbox(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    # Thinking is off by default, so the effort row is disabled.
    assert not form.reasoning_effort_combo_box.isEnabled()
    form.enable_thinking_check_box.setChecked(True)
    assert form.reasoning_effort_combo_box.isEnabled()
    form.enable_thinking_check_box.setChecked(False)
    assert not form.reasoning_effort_combo_box.isEnabled()


def test_the_thinking_default_is_off(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert not form.enable_thinking_check_box.isChecked()


# --- The per-model reasoning-effort items --------------------------------------


def test_the_effort_items_follow_the_selected_model(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    combo_box = form.reasoning_effort_combo_box
    assert [combo_box.itemText(i) for i in range(combo_box.count())] == \
        ['xhigh', 'medium', 'low']
    _select(form, QWEN4_ID)
    # The Qwen 4 template raises on 'medium', so it is not offered.
    assert [combo_box.itemText(i) for i in range(combo_box.count())] == \
        ['xhigh', 'high', 'low']


def test_a_persisted_effort_invalid_for_the_model_is_not_persisted_away(
        make_captioner_form, settings):
    # 'medium' is valid for the Qwen 3.8 but not for Qwen4: selecting
    # Qwen4 shows the default without persisting it, so the stored value
    # survives for the model that accepts it.
    settings.setValue('llama_reasoning_effort', 'medium')
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'medium'
    _select(form, QWEN4_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'xhigh'
    assert settings.value('llama_reasoning_effort', type=str) == 'medium'
    _select(form, QWEN_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'medium'


def test_a_persisted_effort_valid_for_the_model_is_kept(make_captioner_form,
                                                       settings):
    settings.setValue('llama_reasoning_effort', 'high')
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    # 'high' is a Qwen 4 value (and not a Qwen 3.8 one).
    assert form.reasoning_effort_combo_box.currentText() == 'high'
    assert settings.value('llama_reasoning_effort', type=str) == 'high'


# --- get_caption_settings --------------------------------------------------------


def test_get_caption_settings_llama_section_defaults(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert form.get_caption_settings()['llama_settings'] == {
        'n_ctx': 8192,
        'n_gpu_layers': -1,
        'kv_cache_type': 'Q8_0',
        'enable_thinking': False,
        'reasoning_effort': 'xhigh',
    }


def test_get_caption_settings_llama_section_defaults_for_qwen4(
        make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    assert form.get_caption_settings()['llama_settings'] == {
        'n_ctx': 8192,
        'n_gpu_layers': -1,
        'kv_cache_type': 'Q8_0',
        'enable_thinking': False,
        'reasoning_effort': 'xhigh',
    }


def test_get_caption_settings_carries_the_llama_section(
        make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    form.n_ctx_spin_box.setValue(16384)
    form.gpu_layers_slider.setValue(32)
    form.kv_cache_type_combo_box.setCurrentText('Q4_0')
    form.enable_thinking_check_box.setChecked(True)
    form.reasoning_effort_combo_box.setCurrentText('medium')
    assert form.get_caption_settings()['llama_settings'] == {
        'n_ctx': 16384,
        'n_gpu_layers': 32,
        'kv_cache_type': 'Q4_0',
        'enable_thinking': True,
        'reasoning_effort': 'medium',
    }


# --- Group-set agreement ---------------------------------------------------------


def test_the_llama_group_sets_differ_only_by_the_effort_row():
    assert QWEN38_GROUPS == LLAMA_GROUPS | {SettingGroup.REASONING_EFFORT}
    # Qwen4 shows the same rows as the Qwen 3.8 (different effort values,
    # same UI rows).
    assert QWEN4_GROUPS == QWEN38_GROUPS
    assert SettingGroup.ENABLE_THINKING in LLAMA_GROUPS
    for group in (SettingGroup.N_CTX, SettingGroup.GPU_LAYERS,
                  SettingGroup.KV_CACHE_TYPE):
        assert group in LLAMA_GROUPS
        assert group.is_advanced
