from enum import Enum


class SettingGroup(Enum):
    def __new__(cls, label, is_advanced):
        obj = object.__new__(cls)
        obj._value_ = label
        obj.is_advanced = is_advanced
        return obj

    PROMPT = ("Prompt", False)
    CAPTION_START = ("Start caption with", False)
    DEVICE = ("Device", False)
    LOAD_IN_4_BIT = ("Load in 4-bit (requires bitsandbytes)", False)
    REMOVE_TAG_SEPARATORS = ("Remove tag separators in captions", False)
    DISCOURAGED_WORDS = ("Discourage from caption", True)
    FORCED_WORDS = ("Include in caption", True)
    SEED = ("Seed", True)
    MIN_TOKENS = ("Minimum tokens", True)
    MAX_TOKENS = ("Maximum tokens", True)
    NUM_BEAMS = ("Number of beams", True)
    LENGTH_PENALTY = ("Length penalty", True)
    USE_SAMPLING = ("Use sampling", True)
    TEMPERATURE = ("Temperature", True)
    TOP_K = ("Top-k", True)
    TOP_P = ("Top-p", True)
    REPETITION_PENALTY = ("Repetition penalty", True)
    NO_REPEAT_NGRAM = ("No-repeat n-gram size", True)
    # The llama.cpp model-load settings (see `auto_captioning/llama_settings.py`).
    N_CTX = ("Context size", True)
    GPU_LAYERS = ("GPU layers", True)
    KV_CACHE_TYPE = ("KV cache type", True)
    # The llama.cpp thinking settings. The checkbox is a basic row (it
    # controls the caption itself); the reasoning-effort row is shown for
    # the models whose template takes an effort variable (the Qwen ones).
    ENABLE_THINKING = ("Enable thinking", False)
    REASONING_EFFORT = ("Reasoning effort", False)
    # Qwen4's n-gram table download choice (Q8_0 / BF16) — the size of the
    # table the download path links as the model's second GGUF shard.
    NGRAM_TABLE = ("N-gram table", False)
    GPU_INDEX = ("GPU index", True)
    # Shared tagger options (show probabilities, maximum tags, tags to
    # exclude), used by both the WD Tagger and the PixAI Tagger.
    TAGGER = ("TAGGER", False)
    # One group to hold the WD Tagger's minimum probability row, since it is
    # unique to the WD Tagger (the PixAI Tagger uses per-category
    # thresholds instead).
    WD_TAGGER = ("WD_TAGGER", False)
    # The PixAI Tagger's per-category thresholds.
    PIXAI_TAGGER = ("PIXAI_TAGGER", True)


# The set of settings rows each captioning family shows. These are defined here
# (rather than inline in the model classes) so that `widgets/auto_captioner.py`
# can show/hide its rows at *widget construction* time via
# `models_list.get_setting_groups(model_id)` — without importing a model class,
# which would load that backend's heavy libraries (torch, transformers,
# onnxruntime, ...) at app startup. The model classes' `get_setting_groups()`
# return these same constants, so the *contents* of each set have a single
# source of truth (only the id→family dispatch is shared with `models_list`).
SHARED_GROUPS: set[SettingGroup] = {
    SettingGroup.PROMPT,
    SettingGroup.REMOVE_TAG_SEPARATORS,
}

WD_TAGGER_GROUPS: set[SettingGroup] = {
    SettingGroup.TAGGER,
    SettingGroup.WD_TAGGER,
    SettingGroup.DEVICE,
    SettingGroup.GPU_INDEX,
}

PIXAI_TAGGER_GROUPS: set[SettingGroup] = {
    SettingGroup.TAGGER,
    SettingGroup.PIXAI_TAGGER,
    SettingGroup.DEVICE,
    SettingGroup.GPU_INDEX,
}

# The Hugging Face (transformers) backend's rows.
TRANSFORMERS_GROUPS: set[SettingGroup] = SHARED_GROUPS | {
    SettingGroup.CAPTION_START,
    SettingGroup.LOAD_IN_4_BIT,
    SettingGroup.DEVICE,
    SettingGroup.DISCOURAGED_WORDS,
    SettingGroup.FORCED_WORDS,
    SettingGroup.MIN_TOKENS,
    SettingGroup.MAX_TOKENS,
    SettingGroup.NUM_BEAMS,
    SettingGroup.LENGTH_PENALTY,
    SettingGroup.USE_SAMPLING,
    SettingGroup.TEMPERATURE,
    SettingGroup.TOP_K,
    SettingGroup.TOP_P,
    SettingGroup.REPETITION_PENALTY,
    SettingGroup.NO_REPEAT_NGRAM,
    SettingGroup.GPU_INDEX,
}

# The llama.cpp (GGUF) backend's rows.
LLAMA_GROUPS: set[SettingGroup] = SHARED_GROUPS | {
    SettingGroup.SEED,
    SettingGroup.MAX_TOKENS,
    SettingGroup.TEMPERATURE,
    SettingGroup.TOP_K,
    SettingGroup.TOP_P,
    SettingGroup.REPETITION_PENALTY,
    SettingGroup.N_CTX,
    SettingGroup.GPU_LAYERS,
    SettingGroup.KV_CACHE_TYPE,
    SettingGroup.ENABLE_THINKING,
}

# The Qwen 3.8 adds the reasoning-effort row: its chat template takes a
# `reasoning_effort` variable (the Gemma 4's does not).
QWEN38_GROUPS: set[SettingGroup] = LLAMA_GROUPS | {
    SettingGroup.REASONING_EFFORT,
}

# Qwen4 runs through the llama-server backend (see
# `llama_server_captioning_model.py`) and differs from the Qwen 3.8 in two
# rows: it has NO thinking checkbox — its model card's documented flow
# controls thinking through the effort value alone (`off` means no
# thinking block; see `llama_settings.QWEN4_REASONING_EFFORTS`) — and it
# adds the n-gram table choice (the Q8_0 / BF16 download sizes; the other
# llama models have no table).
QWEN4_GROUPS: set[SettingGroup] = (
    LLAMA_GROUPS - {SettingGroup.ENABLE_THINKING}) | {
        SettingGroup.REASONING_EFFORT,
        SettingGroup.NGRAM_TABLE,
    }

# The settings rows unique to the llama.cpp backends — present in no other
# family's set. The llama and transformers families *share* rows (PROMPT,
# MAX_TOKENS, TEMPERATURE, ...), so intersecting with LLAMA_GROUPS itself
# does not identify the backend; intersecting with this set does (every
# llama-backend model shows N_CTX / GPU_LAYERS / KV_CACHE_TYPE — Qwen4
# included even without the thinking checkbox row).
# `widgets/auto_captioner.py` uses it to decide whether the llama rows'
# per-model defaults and bounds apply to the selected model.
LLAMA_SPECIFIC_GROUPS: set[SettingGroup] = {
    SettingGroup.N_CTX,
    SettingGroup.GPU_LAYERS,
    SettingGroup.KV_CACHE_TYPE,
    SettingGroup.ENABLE_THINKING,
    SettingGroup.REASONING_EFFORT,
    SettingGroup.NGRAM_TABLE,
}

