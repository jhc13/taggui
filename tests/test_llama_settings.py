"""
The llama.cpp backend's load and thinking settings
(`auto_captioning/llama_settings.py`): the KV cache type mapping, the
lenient settings reader, the per-model defaults, the `Llama` constructor
arguments, the chat-template variables and the thinking-block
splitting. The module is pure Python (no `llama_cpp` import), so these
tests run headless under the tier-0 import isolation.
"""
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            KV_CACHE_TYPES,
                                            NGRAM_TABLE_NAMES,
                                            QWEN4_DEFAULT_REASONING_EFFORT,
                                            QWEN4_NGRAM_TABLES,
                                            QWEN4_REASONING_EFFORTS,
                                            QWEN_THINKING_END_TOKEN,
                                            REASONING_EFFORTS,
                                            build_llama_kwargs,
                                            build_template_variables,
                                            get_llama_defaults,
                                            get_llama_settings,
                                            get_reasoning_effort_default,
                                            get_reasoning_efforts,
                                            resolve_reasoning_effort,
                                            split_thinking_block)

# The thinking-block end tokens as rendered in the completions. Built
# from parts so this file never contains the raw markers (they collide
# with markup that the tooling around this repo processes).
QWEN_END_TOKEN = '<' + '/think' + '>'
GEMMA_END_TOKEN = '<channel|>'


def test_kv_cache_types_are_the_ggml_type_values():
    # The values `Llama.__init__` takes as `type_k` / `type_v` (the
    # `ggml_type` enum documented in `llama_cpp/llama.py`).
    assert KV_CACHE_TYPES == {'F16': 1, 'Q4_0': 2, 'Q5_1': 7, 'Q8_0': 8}


def test_reasoning_efforts_are_the_qwen_template_values():
    # The Qwen 3.8 template raises on anything else; `xhigh` is its
    # default. Deliberately NOT the OpenAI low/medium/high set.
    assert REASONING_EFFORTS == ['xhigh', 'medium', 'low']


def test_qwen4_reasoning_efforts_differ_from_qwen_3_8():
    # The Qwen 4 template raises on anything else — and `medium` is NOT
    # one of its values. The model card: "Reasoning effort accepts
    # `xhigh`, `high`, `low` or `off`; the default is `high`" — `off` is
    # the thinking-off value (Qwen4 has no separate thinking toggle), and
    # `xhigh` is kept because that is the effort the model's published
    # quality numbers were measured at.
    assert QWEN4_REASONING_EFFORTS == ['xhigh', 'high', 'low', 'off']


def test_the_qwen4_ngram_table_choices():
    # The Hub file names are verified against the repository's file list;
    # the model card keeps both under `ngram/` ("Either one serves every
    # build"). BF16 (the model card's recommendation) is the default;
    # Q8_0 is the smaller download.
    assert NGRAM_TABLE_NAMES == ['Q8_0', 'BF16']
    assert QWEN4_NGRAM_TABLES == {
        'Q8_0': 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf',
        'BF16': 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf',
    }
    assert DEFAULT_LLAMA_SETTINGS['ngram_table'] == 'BF16'
    assert DEFAULT_LLAMA_SETTINGS['ngram_table'] in NGRAM_TABLE_NAMES


def test_the_qwen_thinking_end_token_is_the_shared_one():
    # Qwen 4 and Qwen 3.8 share the thinking-block end token (verified
    # against the Qwen 4 chat template). Both sides are parts-built, so
    # no literal appears in either file.
    assert QWEN_THINKING_END_TOKEN == QWEN_END_TOKEN


def test_the_qwen_3_8_class_carries_the_same_token():
    # `models/qwen_3_8.py` carries the token as a literal (untouched);
    # the shared constant must stay in sync with it. Compared via AST so
    # the heavy backend module is never imported and no literal is
    # emitted here.
    import ast
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / 'taggui' /
              'auto_captioning' / 'models' / 'qwen_3_8.py')
    token = None
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) \
                        and target.id == 'thinking_end_token':
                    token = ast.literal_eval(node.value)
    assert token == QWEN_THINKING_END_TOKEN


class TestGetLlamaSettings:

    def test_a_missing_section_is_filled_with_the_defaults(self):
        assert get_llama_settings({}) == DEFAULT_LLAMA_SETTINGS
        assert get_llama_settings({'llama_settings': None}) \
            == DEFAULT_LLAMA_SETTINGS

    def test_present_values_override_the_defaults(self):
        merged = get_llama_settings(
            {'llama_settings': {'n_ctx': 8192, 'enable_thinking': True}})
        assert merged['n_ctx'] == 8192
        assert merged['enable_thinking'] is True
        # The untouched keys keep their defaults.
        assert merged['n_gpu_layers'] == -1
        assert merged['kv_cache_type'] == 'Q8_0'
        assert merged['reasoning_effort'] == 'xhigh'

    def test_the_input_is_not_mutated(self):
        caption_settings = {'llama_settings': {'n_ctx': 1024}}
        get_llama_settings(caption_settings)
        assert caption_settings['llama_settings'] == {'n_ctx': 1024}

    def test_the_effort_default_is_per_model_when_unset(self):
        # A hand-built dict without the key behaves like the form's unset
        # state: the Qwen 4 template's `high`, the shared `xhigh` for the
        # others (and for an unknown id).
        assert get_llama_settings(
            {'model_id': 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO'}
        )['reasoning_effort'] == 'high'
        assert get_llama_settings(
            {'model_id': 'HauhauCS/Qwen3.8-27B-Uncensored'}
        )['reasoning_effort'] == DEFAULT_LLAMA_SETTINGS['reasoning_effort']
        assert get_llama_settings({})['reasoning_effort'] == \
            DEFAULT_LLAMA_SETTINGS['reasoning_effort']

    def test_a_set_effort_is_never_refilled(self):
        assert get_llama_settings({
            'model_id': 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO',
            'llama_settings': {'reasoning_effort': 'xhigh'},
        })['reasoning_effort'] == 'xhigh'


class TestGetLlamaDefaults:

    def test_the_known_models(self):
        assert get_llama_defaults(
            'llmfan46/gemma-4-31B-it-uncensored-heretic') == \
            {'n_ctx': 4096, 'gpu_layers_max': 60}
        assert get_llama_defaults('HauhauCS/Qwen3.8-27B-Uncensored') == \
            {'n_ctx': 8192, 'gpu_layers_max': 64}
        assert get_llama_defaults('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == \
            {'n_ctx': 8192, 'gpu_layers_max': 40}

    def test_an_unknown_id_gets_the_safe_fallback(self):
        assert get_llama_defaults('owner/unknown-llama-model') == {
            'n_ctx': DEFAULT_LLAMA_SETTINGS['n_ctx'], 'gpu_layers_max': None}

    def test_the_result_is_not_the_shared_constant(self):
        # Callers may mutate the result without leaking into the next.
        defaults = get_llama_defaults('HauhauCS/Qwen3.8-27B-Uncensored')
        defaults['n_ctx'] = 1
        assert get_llama_defaults('HauhauCS/Qwen3.8-27B-Uncensored')['n_ctx'] \
            == 8192

    def test_the_dispatch_agrees_with_the_group_dispatch(self):
        # Every id that shows the llama rows (per `get_setting_groups`)
        # must have a known layer count, so the form never applies a
        # default for a model whose rows it does not show.
        from auto_captioning.models_list import MODELS, get_setting_groups
        from auto_captioning.settings_group import (LLAMA_GROUPS,
                                                    QWEN38_GROUPS,
                                                    QWEN4_GROUPS)
        for model_id in MODELS:
            if get_setting_groups(model_id) in (LLAMA_GROUPS, QWEN38_GROUPS,
                                               QWEN4_GROUPS):
                defaults = get_llama_defaults(model_id)
                assert defaults['gpu_layers_max'] is not None, model_id
                assert 512 <= defaults['n_ctx'] <= 262144, model_id


class TestGetReasoningEfforts:

    def test_qwen4_gets_its_own_values(self):
        assert get_reasoning_efforts(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == QWEN4_REASONING_EFFORTS

    def test_every_other_id_gets_the_shared_values(self):
        assert get_reasoning_efforts(
            'HauhauCS/Qwen3.8-27B-Uncensored') == REASONING_EFFORTS
        assert get_reasoning_efforts(
            'llmfan46/gemma-4-31B-it-uncensored-heretic') == REASONING_EFFORTS
        assert get_reasoning_efforts('owner/unknown') == REASONING_EFFORTS

    def test_the_result_is_not_the_shared_constant(self):
        efforts = get_reasoning_efforts(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO')
        efforts.append('spoiler')
        assert get_reasoning_efforts(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == QWEN4_REASONING_EFFORTS


class TestReasoningEffortResolution:

    def test_qwen4_defaults_to_the_card_default(self):
        # The Qwen 4 model card's default effort.
        assert get_reasoning_effort_default(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == 'high'
        assert QWEN4_DEFAULT_REASONING_EFFORT == 'high'

    def test_every_other_id_defaults_to_the_shared_default(self):
        shared = DEFAULT_LLAMA_SETTINGS['reasoning_effort']
        assert get_reasoning_effort_default(
            'HauhauCS/Qwen3.8-27B-Uncensored') == shared
        assert get_reasoning_effort_default(
            'llmfan46/gemma-4-31B-it-uncensored-heretic') == shared
        assert get_reasoning_effort_default('owner/unknown') == shared

    def test_a_valid_setting_is_kept(self):
        assert resolve_reasoning_effort(
            {'reasoning_effort': 'low'},
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == 'low'
        # 'off' is a valid Qwen4 value (the thinking-off one).
        assert resolve_reasoning_effort(
            {'reasoning_effort': 'off'},
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == 'off'

    def test_an_invalid_setting_falls_back_to_the_model_default(self):
        # 'medium' is a Qwen 3.8 value; the Qwen 4 template raises on it.
        assert resolve_reasoning_effort(
            {'reasoning_effort': 'medium'},
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == 'high'
        assert resolve_reasoning_effort(
            {'reasoning_effort': 'high'},
            'HauhauCS/Qwen3.8-27B-Uncensored') == 'xhigh'

    def test_a_missing_setting_uses_the_model_default(self):
        assert resolve_reasoning_effort(
            {}, 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO') == 'high'
        assert resolve_reasoning_effort(
            {}, 'HauhauCS/Qwen3.8-27B-Uncensored') == \
            DEFAULT_LLAMA_SETTINGS['reasoning_effort']


class TestBuildLlamaKwargs:

    def test_it_maps_the_settings_to_llama_constructor_kwargs(self):
        kwargs = build_llama_kwargs({'n_ctx': 16384, 'n_gpu_layers': 12,
                                     'kv_cache_type': 'Q5_1'})
        assert kwargs == {'n_ctx': 16384, 'n_gpu_layers': 12,
                          'flash_attn': True, 'verbose': False,
                          'type_k': 7, 'type_v': 7}

    def test_missing_keys_use_the_defaults(self):
        kwargs = build_llama_kwargs({})
        assert kwargs['n_ctx'] == DEFAULT_LLAMA_SETTINGS['n_ctx']
        assert kwargs['n_gpu_layers'] == -1
        # The default KV cache is Q8_0 (ggml type 8) for both caches.
        assert kwargs['type_k'] == 8
        assert kwargs['type_v'] == 8

    def test_flash_attn_is_always_on(self):
        # The quantized KV cache types require it.
        for name in KV_CACHE_TYPES:
            assert build_llama_kwargs(
                {'kv_cache_type': name})['flash_attn'] is True

    def test_an_unknown_kv_cache_type_falls_back_to_the_default(self):
        kwargs = build_llama_kwargs({'kv_cache_type': 'Q1_K'})
        assert kwargs['type_k'] == KV_CACHE_TYPES[
            DEFAULT_LLAMA_SETTINGS['kv_cache_type']]
        assert kwargs['type_v'] == kwargs['type_k']


class TestBuildTemplateVariables:

    def test_thinking_off_only_passes_enable_thinking(self):
        # Even for a model that takes an effort: the template reads the
        # effort in the thinking branch only, so it is not passed with
        # thinking off.
        assert build_template_variables({'enable_thinking': False}, True) == \
            {'enable_thinking': False}

    def test_thinking_on_without_effort_support(self):
        assert build_template_variables({'enable_thinking': True}, False) == \
            {'enable_thinking': True}

    def test_thinking_on_with_effort_support(self):
        assert build_template_variables(
            {'enable_thinking': True, 'reasoning_effort': 'medium'}, True) == \
            {'enable_thinking': True, 'reasoning_effort': 'medium'}

    def test_the_effort_falls_back_to_the_default_when_thinking_is_on(self):
        variables = build_template_variables({'enable_thinking': True}, True)
        assert variables['reasoning_effort'] == 'xhigh'

    def test_an_unknown_effort_falls_back_to_the_default(self):
        # The template would raise on a value it does not know.
        variables = build_template_variables(
            {'enable_thinking': True, 'reasoning_effort': 'high'}, True)
        assert variables['reasoning_effort'] == 'xhigh'

    def test_a_missing_enable_thinking_defaults_to_off(self):
        assert build_template_variables({}, True) == {'enable_thinking': False}

    def test_the_effort_is_validated_against_the_model_list(self):
        # The Qwen 4 template raises on values its list does not contain
        # (`medium` is one of those), so a stored value from another model
        # falls back to the default.
        variables = build_template_variables(
            {'enable_thinking': True, 'reasoning_effort': 'medium'}, True,
            QWEN4_REASONING_EFFORTS)
        assert variables == {'enable_thinking': True,
                             'reasoning_effort': 'xhigh'}
        # A value the list does contain passes through.
        variables = build_template_variables(
            {'enable_thinking': True, 'reasoning_effort': 'high'}, True,
            QWEN4_REASONING_EFFORTS)
        assert variables == {'enable_thinking': True,
                             'reasoning_effort': 'high'}

    def test_thinking_off_with_model_efforts_only_passes_the_checkbox(self):
        # Conflict-safe: the Qwen 4 template raises on an effort passed
        # with thinking off, so it is never passed then.
        assert build_template_variables(
            {'enable_thinking': False, 'reasoning_effort': 'high'}, True,
            QWEN4_REASONING_EFFORTS) == {'enable_thinking': False}


class TestSplitThinkingBlock:

    def test_the_qwen_marker(self):
        raw = ('Let me look at the image carefully. It shows a cat '
               + QWEN_END_TOKEN + ' A cat sitting on a mat.')
        assert split_thinking_block(raw, QWEN_END_TOKEN) == (
            'Let me look at the image carefully. It shows a cat',
            'A cat sitting on a mat.')

    def test_an_immediately_closed_block_yields_the_caption(self):
        # Thinking off primes the template with an empty thinking block;
        # a completion starting with the close token is just the caption.
        raw = QWEN_END_TOKEN + '\nA cat.'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == ('', 'A cat.')

    def test_it_splits_at_the_last_marker(self):
        raw = 'first' + QWEN_END_TOKEN + 'second' \
            + QWEN_END_TOKEN + 'third'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == (
            'first' + QWEN_END_TOKEN + 'second', 'third')

    def test_the_gemma_marker(self):
        raw = ('<|channel>thought\nThe image shows a dog.'
               + GEMMA_END_TOKEN + '\nA dog in a field.')
        assert split_thinking_block(raw, GEMMA_END_TOKEN) == (
            '<|channel>thought\nThe image shows a dog.',
            'A dog in a field.')

    def test_no_marker_keeps_the_text_as_the_caption(self):
        raw = 'A plain caption.'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == ('', raw)

    def test_thinking_that_never_closes_keeps_the_text_as_the_caption(self):
        # A generation cut off inside the block has no end token; the
        # text is ambiguous (caption or reasoning) and is kept (and
        # flagged in the console by the caller).
        raw = 'The model ran out of tokens mid-thought, no closing token.'
        assert split_thinking_block(raw, QWEN_END_TOKEN) == ('', raw)

    def test_nothing_after_the_marker_yields_no_caption(self):
        # The generation ended exactly at the close token: the text is
        # reasoning, so the caption is empty and the caller saves nothing.
        raw = 'A long thought' + QWEN_END_TOKEN
        assert split_thinking_block(raw, QWEN_END_TOKEN) \
            == ('A long thought', '')

    def test_whitespace_after_the_marker_yields_no_caption(self):
        raw = 'A long thought' + QWEN_END_TOKEN + '  \n '
        assert split_thinking_block(raw, QWEN_END_TOKEN) \
            == ('A long thought', '')

    def test_none_token_keeps_the_text_as_the_caption(self):
        assert split_thinking_block('anything', None) == ('', 'anything')
