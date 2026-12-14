"""
The llama.cpp backend's model-load and thinking settings, as plain data.

The settings form (`widgets/auto_captioner.py`, imported at app startup)
and the llama model classes both need the KV-cache type mapping, the
per-model defaults and the chat-template variables, but only the model
classes may import `llama_cpp` (the lazy-startup invariant, see
`auto_captioning/models_list.py`). This module is pure Python, so it can
be imported from anywhere — including the settings form — and unit-tested
headless.
"""
# The KV cache quantization options and their `ggml_type` values (the
# `type_k` / `type_v` arguments of `llama_cpp.Llama.__init__`; see the
# `ggml_type` enum documented in `llama_cpp/llama.py`). The quantized
# types require `flash_attn`, which the app always enables.
KV_CACHE_TYPES: dict[str, int] = {
    'F16': 1,
    'Q4_0': 2,
    'Q5_1': 7,
    'Q8_0': 8,
}
KV_CACHE_TYPE_NAMES: list[str] = list(KV_CACHE_TYPES)

# The Qwen 3.8 chat template's `reasoning_effort` values — the template
# raises on anything else. Deliberately NOT the OpenAI low/medium/high
# set: the template's default is `xhigh`.
REASONING_EFFORTS: list[str] = ['xhigh', 'medium', 'low']

# The Qwen 4 chat template's `reasoning_effort` values — its model card:
# "Reasoning effort accepts `xhigh`, `high`, `low` or `off`; the default
# is `high`". `medium` is NOT one of them. `off` is the thinking-off
# value: Qwen 4 has no separate thinking toggle (no checkbox row), the
# effort value alone is the thinking control. `xhigh` is kept in the list
# because that is the effort the model's published quality numbers were
# measured at.
QWEN4_REASONING_EFFORTS: list[str] = ['xhigh', 'high', 'low', 'off']

# The Qwen 4 template's default effort (its model card's default) — what
# the form shows for Qwen4 while the user has not set one.
QWEN4_DEFAULT_REASONING_EFFORT = 'high'

# The thinking-block end token of the Qwen models — Qwen 3.8 and Qwen 4
# share it (verified against the Qwen 4 chat template); the tokenizer
# renders it as literal text in completions, so the thinking block is
# split at its last occurrence. `models/qwen_3_8.py` carries the same
# token as a literal. Built from parts so no file contains the raw
# marker (it collides with markup that the tooling around this repo
# processes — the same reason `tests/test_llama_settings.py` builds it
# from parts).
QWEN_THINKING_END_TOKEN = '<' + '/think' + '>'

# The GPU-layers spin box's maximum for a llama model whose layer count
# the app does not know (the combo box is editable, so a user can enter a
# custom id that still dispatches to the llama backend).
UNKNOWN_GPU_LAYERS_MAX = 256

# The Qwen4 n-gram table choices: the setting value (and the form's combo
# box items) maps to the Hub file the download path links as the model's
# second shard. Both names are verified against the repository's file
# list; the model card keeps both under `ngram/` and says "Either one
# serves every build". BF16 is the default — the model card's
# recommendation (~41 GB); Q8_0 is the smaller download (~22 GB), not
# benchmarked by the card.
QWEN4_NGRAM_TABLES: dict[str, str] = {
    'Q8_0': 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf',
    'BF16': 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf',
}
NGRAM_TABLE_NAMES: list[str] = list(QWEN4_NGRAM_TABLES)

# The llama.cpp load and thinking defaults. The values mirror what the
# model classes used to hard-code, so the first launch behaves exactly as
# before: Q8_0 KV cache, all layers on the GPU, thinking off. The per-
# model `n_ctx` defaults (the Gemma 4 needs the smaller one — its
# sliding-window layers fall back to a full-size KV cache at larger
# contexts and fail to create the context) come from
# `get_llama_defaults`, not from here; this section's `n_ctx` is the
# fallback for an unknown model.
DEFAULT_LLAMA_SETTINGS: dict = {
    'n_ctx': 4096,
    'n_gpu_layers': -1,
    'kv_cache_type': 'Q8_0',
    'enable_thinking': False,
    'reasoning_effort': 'xhigh',
    # The Qwen4 n-gram table size (its model class hook is the only
    # reader — the other llama models have no n-gram table, so the key
    # is inert for them). BF16 is the model card's recommendation.
    'ngram_table': 'BF16',
}

# Per-model defaults: `n_ctx` (the context size the model used to be
# loaded with) and `gpu_layers_max` (the model's main / repeating layer
# count, the value `n_gpu_layers` is clamped to; −1 "All" is never
# affected. The Qwen 3.8's MTP/nextn layer is allocated separately by
# libllama and is not counted here).
_GEMMA4_DEFAULTS = {'n_ctx': 4096, 'gpu_layers_max': 60}
_QWEN38_DEFAULTS = {'n_ctx': 8192, 'gpu_layers_max': 64}
# Qwen4-35B-A3B: 40 layers (30 Gated DeltaNet + 10 sparse attention). The
# context default fits the worst case (image tokens <= 4096 + prompt +
# `max_new_tokens` 2048); only the 10 sparse-attention layers use KV, so
# the context is cheap. The MTP layer is not counted (it is loaded only
# for speculative decoding, which the app does not use).
_QWEN4_DEFAULTS = {'n_ctx': 8192, 'gpu_layers_max': 40}


def get_llama_settings(caption_settings: dict) -> dict:
    """The `llama_settings` sub-dict of `caption_settings`, filled in
    with the defaults for every key.

    The form always fills the section, but the model reads it leniently:
    a missing section or key falls back to the default, so hand-built
    `caption_settings` dicts keep working. The `reasoning_effort` default
    is per-model (the Qwen 4 template's `high`, the shared `xhigh`
    otherwise — see `get_reasoning_effort_default`), so a dict without
    the key behaves like the form's unset state. The input is not
    mutated."""
    settings = dict(DEFAULT_LLAMA_SETTINGS)
    section = caption_settings.get('llama_settings') or {}
    settings.update(section)
    if 'reasoning_effort' not in section:
        settings['reasoning_effort'] = get_reasoning_effort_default(
            caption_settings.get('model_id', ''))
    return settings


def get_llama_defaults(model_id: str) -> dict:
    """The per-model llama.cpp load defaults for `model_id`:
    `{'n_ctx': int, 'gpu_layers_max': int | None}`.

    Mirrors `models_list.get_model_class`'s dispatch for the llama
    models (same substring matching, same precedence) but returns plain
    values, so the settings form can apply them without importing a model
    class (which would load `llama_cpp`). An id the app does not know
    gets the safe fallback and a `None` layer count — the form then uses
    `UNKNOWN_GPU_LAYERS_MAX`."""
    lowercase_model_id = model_id.lower()
    if 'gemma-4-31b' in lowercase_model_id:
        return dict(_GEMMA4_DEFAULTS)
    if 'qwen3.8' in lowercase_model_id:
        return dict(_QWEN38_DEFAULTS)
    if 'qwen4' in lowercase_model_id:
        return dict(_QWEN4_DEFAULTS)
    return {'n_ctx': DEFAULT_LLAMA_SETTINGS['n_ctx'], 'gpu_layers_max': None}


def get_reasoning_efforts(model_id: str) -> list[str]:
    """The `reasoning_effort` values the model's chat template accepts.

    Mirrors `get_llama_defaults`' dispatch (same substring matching, same
    precedence) but returns plain values, so the settings form can populate
    its combo box without importing a model class. Ids that are not one of
    the models with their own effort values get the shared list (the Qwen
    3.8 and every other template-using id; the row is hidden for the models
    whose template does not take an effort variable at all).
    """
    lowercase_model_id = model_id.lower()
    if 'qwen4' in lowercase_model_id:
        return list(QWEN4_REASONING_EFFORTS)
    return list(REASONING_EFFORTS)


def get_reasoning_effort_default(model_id: str) -> str:
    """The `reasoning_effort` value to show for `model_id` while the user
    has not set one: the Qwen 4 template's default (`high`, the value its
    model card documents) or the shared default (`xhigh` — the Qwen 3.8
    template's default). Mirrors the dispatchers above (same substring
    matching)."""
    if 'qwen4' in model_id.lower():
        return QWEN4_DEFAULT_REASONING_EFFORT
    return DEFAULT_LLAMA_SETTINGS['reasoning_effort']


def resolve_reasoning_effort(llama_settings: dict, model_id: str) -> str:
    """The effective `reasoning_effort` for `model_id`: the setting when
    the model's template accepts it, the per-model default otherwise (the
    templates raise on values their list does not contain)."""
    effort = llama_settings.get('reasoning_effort')
    if effort not in get_reasoning_efforts(model_id):
        effort = get_reasoning_effort_default(model_id)
    return effort


def build_llama_kwargs(llama_settings: dict) -> dict:
    """The `Llama` constructor keyword arguments for `llama_settings`
    (the context size, the GPU-layer offload and the KV cache
    quantization)."""
    kv_cache_type = llama_settings.get('kv_cache_type')
    if kv_cache_type not in KV_CACHE_TYPES:
        kv_cache_type = DEFAULT_LLAMA_SETTINGS['kv_cache_type']
    ggml_type = KV_CACHE_TYPES[kv_cache_type]
    return {
        'n_ctx': int(llama_settings.get('n_ctx',
                                        DEFAULT_LLAMA_SETTINGS['n_ctx'])),
        'n_gpu_layers': int(llama_settings.get(
            'n_gpu_layers', DEFAULT_LLAMA_SETTINGS['n_gpu_layers'])),
        # The quantized KV cache types require flash attention; the app
        # always enables it.
        'flash_attn': True,
        'verbose': False,
        'type_k': ggml_type,
        'type_v': ggml_type,
    }


def build_template_variables(llama_settings: dict,
                             supports_reasoning_effort: bool,
                             efforts: list[str] | None = None) -> dict:
    """The variables rendered into the GGUF chat template for
    `llama_settings`.

    `enable_thinking` is passed explicitly for both models: with
    thinking off the Qwen template still renders its (empty) thinking
    block — the model's behavior before this setting existed. The
    `reasoning_effort` variable is passed only for models whose template
    takes it, and only while thinking is on (the template reads it in
    the thinking branch only — and the Qwen 4 template raises on a
    conflicting `enable_thinking`/`reasoning_effort` combination, so
    passing the effort only with thinking on is also conflict-safe).
    `efforts` are the model's accepted effort values
    (`get_reasoning_efforts`); `None` means the shared list."""
    if efforts is None:
        efforts = REASONING_EFFORTS
    variables = {'enable_thinking': bool(
        llama_settings.get('enable_thinking',
                           DEFAULT_LLAMA_SETTINGS['enable_thinking']))}
    if variables['enable_thinking'] and supports_reasoning_effort:
        effort = llama_settings.get('reasoning_effort')
        if effort not in efforts:
            effort = DEFAULT_LLAMA_SETTINGS['reasoning_effort']
        variables['reasoning_effort'] = effort
    return variables


def split_thinking_block(caption: str, end_token: str | None) -> tuple[str, str]:
    """Split a raw completion into `(thinking, caption)`.

    A thinking model writes its reasoning block, then the answer, and the
    block's end token is rendered as literal text in the completion, so
    the split is at the end token's *last* occurrence: the text before it
    (stripped) is the thinking, the text after it (stripped) the caption.
    Either half may be empty: a completion cut off at the token has no
    caption, and a model that emits the token immediately (thinking off
    primes an empty thinking block) has no thinking. When the token is
    absent (a completion truncated inside the block, or one that skipped
    the block) the whole text is the caption — that case is ambiguous, so
    the text is kept rather than dropped."""
    if end_token and end_token in caption:
        thinking, after = caption.rsplit(end_token, 1)
        return thinking.strip(), after.strip()
    return '', caption
