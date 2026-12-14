"""
The Auto-Captioner's llama.cpp settings rows (context size, GPU layers,
KV cache type, enable thinking, reasoning effort, the Qwen4 n-gram table
choice): their per-model visibility, the per-model context and effort
defaults (applied while the setting is unset, respected once the user
sets it), the GPU-layers bound, the thinking/effort wiring and the
`llama_settings` section of `get_caption_settings`.
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent

from widgets.auto_captioner import CaptionSettingsForm
from auto_captioning.settings_group import (LLAMA_GROUPS,
                                            LLAMA_SPECIFIC_GROUPS,
                                            PIXAI_TAGGER_GROUPS, QWEN38_GROUPS,
                                            QWEN4_GROUPS, SettingGroup,
                                            TRANSFORMERS_GROUPS,
                                            WD_TAGGER_GROUPS)

QWEN_ID = 'HauhauCS/Qwen3.8-27B-Uncensored'
QWEN4_ID = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO'
GEMMA_ID = 'llmfan46/gemma-4-31B-it-uncensored-heretic'
WD_ID = 'SmilingWolf/wd-vit-large-tagger-v3'
FLORENCE_ID = 'microsoft/Florence-2-large'

# The llama rows shown for the Qwen 3.8, by group. Qwen4 shows all of
# them except the thinking checkbox (its effort list includes `off`, so
# the effort row alone is the thinking control) and adds the n-gram
# table row.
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
    assert (_row(form, SettingGroup.NGRAM_TABLE)[1]
            is form.ngram_table_combo_box)


def test_the_llama_rows_are_hidden_for_the_default_model(
        make_captioner_form):
    # The default model (the first combo box item, an empty local-models
    # directory) is a transformers captioner: none of the llama rows are
    # shown.
    form = make_captioner_form()
    for group in (*LLAMA_GROUPS_IN_FORM, SettingGroup.NGRAM_TABLE):
        owning_form, field = _row(form, group)
        assert not owning_form.isRowVisible(field), group


def test_the_llama_rows_are_hidden_for_the_wd_tagger(make_captioner_form):
    form = make_captioner_form()
    _select(form, WD_ID)
    for group in (*LLAMA_GROUPS_IN_FORM, SettingGroup.NGRAM_TABLE):
        owning_form, field = _row(form, group)
        assert not owning_form.isRowVisible(field), group


def test_all_the_llama_rows_are_visible_for_qwen(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    for group in LLAMA_GROUPS_IN_FORM:
        owning_form, field = _row(form, group)
        assert owning_form.isRowVisible(field), group


def test_qwen4_shows_the_llama_rows_without_the_thinking_checkbox(
        make_captioner_form):
    # Qwen4 runs through the llama-server backend and shows the llama
    # rows — but not the thinking checkbox: its effort list includes
    # `off`, so the effort row alone is the thinking control — and it
    # adds the n-gram table choice (the other llama models have none).
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    for group in LLAMA_GROUPS_IN_FORM:
        if group is SettingGroup.ENABLE_THINKING:
            continue
        assert _row(form, group)[0].isRowVisible(_row(form, group)[1]), group
    assert not _row(form, SettingGroup.ENABLE_THINKING)[0].isRowVisible(
        _row(form, SettingGroup.ENABLE_THINKING)[1])
    assert _row(form, SettingGroup.NGRAM_TABLE)[0].isRowVisible(
        _row(form, SettingGroup.NGRAM_TABLE)[1])


def test_the_effort_row_is_visible_only_for_qwen(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert _row(form, SettingGroup.REASONING_EFFORT)[0].isRowVisible(
        _row(form, SettingGroup.REASONING_EFFORT)[1])
    _select(form, GEMMA_ID)
    owning_form, field = _row(form, SettingGroup.REASONING_EFFORT)
    assert not owning_form.isRowVisible(field)
    # ...while the rest of the llama rows stay visible for the Gemma 4
    # (the n-gram row is Qwen4-only).
    for group in LLAMA_GROUPS_IN_FORM:
        if group is SettingGroup.REASONING_EFFORT:
            continue
        assert _row(form, group)[0].isRowVisible(_row(form, group)[1]), group
    assert not _row(form, SettingGroup.NGRAM_TABLE)[0].isRowVisible(
        _row(form, SettingGroup.NGRAM_TABLE)[1])


def test_the_ngram_row_is_visible_only_for_qwen4(make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    assert _row(form, SettingGroup.NGRAM_TABLE)[0].isRowVisible(
        _row(form, SettingGroup.NGRAM_TABLE)[1])
    _select(form, QWEN_ID)
    assert not _row(form, SettingGroup.NGRAM_TABLE)[0].isRowVisible(
        _row(form, SettingGroup.NGRAM_TABLE)[1])


def test_the_llama_defaults_apply_only_to_llama_models(make_captioner_form,
                                                      monkeypatch):
    # The per-model defaults and bounds run for the models that show any
    # llama-specific row. The transformers family shares rows with the
    # llama one (PROMPT, MAX_TOKENS, ...) — those must not trigger it.
    form = make_captioner_form()
    calls = []
    monkeypatch.setattr(form, '_update_llama_rows',
                        lambda model_id: calls.append(model_id))
    _select(form, FLORENCE_ID)
    assert calls == []
    _select(form, WD_ID)
    assert calls == []
    _select(form, QWEN_ID)
    assert calls == [QWEN_ID]
    _select(form, QWEN4_ID)
    assert calls == [QWEN_ID, QWEN4_ID]
    _select(form, GEMMA_ID)
    assert calls == [QWEN_ID, QWEN4_ID, GEMMA_ID]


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


def test_the_effort_row_is_always_enabled_for_qwen4(make_captioner_form):
    # Qwen4 has no thinking checkbox: the effort row IS the thinking
    # control ('off' = no thinking block), so it stays enabled even while
    # the hidden checkbox is unchecked — and switching back to a checkbox
    # model re-syncs the row to the checkbox state.
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    assert form.reasoning_effort_combo_box.isEnabled()
    form.enable_thinking_check_box.setChecked(False)
    assert form.reasoning_effort_combo_box.isEnabled()
    _select(form, QWEN_ID)
    # The Qwen 3.8 row follows the checkbox again (thinking off default).
    assert not form.reasoning_effort_combo_box.isEnabled()
    form.enable_thinking_check_box.setChecked(True)
    assert form.reasoning_effort_combo_box.isEnabled()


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
    # The Qwen 4 template raises on 'medium', so it is not offered;
    # `off` (the model card's thinking-off value) is.
    assert [combo_box.itemText(i) for i in range(combo_box.count())] == \
        ['xhigh', 'high', 'low', 'off']


def test_an_unset_effort_defaults_per_model(make_captioner_form, settings):
    # Nothing persisted yet: the combo shows the model's default without
    # persisting it — the Qwen 4 card's `high`, the shared `xhigh`.
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'xhigh'
    assert settings.value('llama_reasoning_effort') is None
    _select(form, QWEN4_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'high'
    assert settings.value('llama_reasoning_effort') is None


def test_a_persisted_effort_invalid_for_the_model_is_not_persisted_away(
        make_captioner_form, settings):
    # 'medium' is valid for the Qwen 3.8 but not for Qwen4: selecting
    # Qwen4 shows the model default without persisting it, so the stored
    # value survives for the model that accepts it.
    settings.setValue('llama_reasoning_effort', 'medium')
    form = make_captioner_form()
    _select(form, QWEN_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'medium'
    _select(form, QWEN4_ID)
    assert form.reasoning_effort_combo_box.currentText() == 'high'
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
        'ngram_table': 'BF16',
    }


def test_get_caption_settings_llama_section_defaults_for_qwen4(
        make_captioner_form):
    form = make_captioner_form()
    _select(form, QWEN4_ID)
    # The unset effort is the Qwen 4 card's default (`high`).
    assert form.get_caption_settings()['llama_settings'] == {
        'n_ctx': 8192,
        'n_gpu_layers': -1,
        'kv_cache_type': 'Q8_0',
        'enable_thinking': False,
        'reasoning_effort': 'high',
        'ngram_table': 'BF16',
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
    form.ngram_table_combo_box.setCurrentText('BF16')
    assert form.get_caption_settings()['llama_settings'] == {
        'n_ctx': 16384,
        'n_gpu_layers': 32,
        'kv_cache_type': 'Q4_0',
        'enable_thinking': True,
        'reasoning_effort': 'medium',
        'ngram_table': 'BF16',
    }


# --- The n-gram table choice -----------------------------------------------------


def test_the_ngram_row_offers_both_sizes_with_bf16_the_default(
        make_captioner_form):
    form = make_captioner_form()
    combo_box = form.ngram_table_combo_box
    assert [combo_box.itemText(i) for i in range(combo_box.count())] == \
        ['Q8_0', 'BF16']
    # The default is the model card's recommendation.
    assert combo_box.currentText() == 'BF16'


def test_the_ngram_choice_is_persisted_and_restored(make_captioner_form,
                                                    settings):
    form = make_captioner_form()
    form.ngram_table_combo_box.setCurrentText('Q8_0')
    assert settings.value('llama_ngram_table', type=str) == 'Q8_0'
    # A second form reads the choice back (it is not the default).
    other = make_captioner_form()
    assert other.ngram_table_combo_box.currentText() == 'Q8_0'


# --- Group-set agreement ---------------------------------------------------------


def test_the_qwen4_group_set_differs_from_the_qwen_3_8():
    assert QWEN38_GROUPS == LLAMA_GROUPS | {SettingGroup.REASONING_EFFORT}
    # Qwen4 drops the thinking checkbox row (its effort list includes
    # `off`, so the effort row alone is the thinking control) and adds
    # the n-gram table choice.
    assert QWEN4_GROUPS == (
        LLAMA_GROUPS - {SettingGroup.ENABLE_THINKING}) | {
            SettingGroup.REASONING_EFFORT,
            SettingGroup.NGRAM_TABLE,
        }
    assert SettingGroup.ENABLE_THINKING in LLAMA_GROUPS
    assert SettingGroup.ENABLE_THINKING not in QWEN4_GROUPS
    assert SettingGroup.NGRAM_TABLE in QWEN4_GROUPS
    assert SettingGroup.NGRAM_TABLE not in LLAMA_GROUPS
    assert SettingGroup.NGRAM_TABLE not in QWEN38_GROUPS
    for group in (SettingGroup.N_CTX, SettingGroup.GPU_LAYERS,
                  SettingGroup.KV_CACHE_TYPE):
        assert group in LLAMA_GROUPS
        assert group.is_advanced


def test_the_llama_specific_groups_identify_only_the_llama_backends():
    # The gate that applies the llama rows' per-model defaults intersects
    # the selected model's groups with these — they must be absent from
    # every other family's set (the families share rows like PROMPT, so
    # LLAMA_GROUPS itself does not identify the backend), and present in
    # every llama-backend one.
    for other in (TRANSFORMERS_GROUPS, WD_TAGGER_GROUPS, PIXAI_TAGGER_GROUPS):
        assert not LLAMA_SPECIFIC_GROUPS & other
    for llama in (LLAMA_GROUPS, QWEN38_GROUPS, QWEN4_GROUPS):
        assert LLAMA_SPECIFIC_GROUPS & llama
