from auto_captioning.llama_server_captioning_model import \
    LlamaServerCaptioningModel
from auto_captioning.llama_settings import QWEN_THINKING_END_TOKEN
from auto_captioning.settings_group import QWEN4_GROUPS, SettingGroup


class Qwen4(LlamaServerCaptioningModel):
    """Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO, IQ3_XXS build) vision captioning
    model, run through a `llama-server` subprocess (see the module docstring
    of `llama_server_captioning_model.py` for why, and the TODO there about
    switching back to the in-process `llama_cpp` backend).

    The model's n-gram embedding table is a separate ~41 GB GGUF that the
    Hub keeps under `ngram/`; llama.cpp's Qwen4 layout expects it as the
    model's second shard, so the download step links it as
    `...-00002-of-00002.gguf` next to the model file (the local-file layout
    already has that name — LM Studio's documented flow is the same
    rename). The token embedding and the table are assigned to the CPU/SSD
    automatically whatever the GPU-layer offload is; the table is
    memory-mapped and lazily loaded (the default for tensors over 4 GiB).

    The chat template takes a `reasoning_effort` variable with a different
    value set than the Qwen 3.8's (`xhigh` / `high` / `low` — no `medium`;
    the template raises on unknown values), and raises on a conflicting
    `enable_thinking`/`reasoning_effort` combination — both are handled by
    `llama_settings` (per-model effort values; the effort is only passed
    while thinking is on).
    """

    supports_reasoning_effort = True

    # With thinking on the model writes its reasoning block, then the
    # caption; the block's end token is the same one the Qwen 3.8 uses
    # (verified against the Qwen 4 chat template). Never used as a
    # generation stop sequence — it is only a post-hoc split point.
    thinking_end_token = QWEN_THINKING_END_TOKEN

    # Raised image-token budget for better image processing.
    image_min_tokens = 1024
    image_max_tokens = 4096

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        return QWEN4_GROUPS

    @staticmethod
    def get_default_prompt() -> str:
        return 'Describe this image in extensive detail. Use explicit uncensored language without any euphmisms. Output only the image description.'

    @staticmethod
    def get_model_repo_id() -> str:
        return 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'

    @staticmethod
    def get_model_file_name() -> str:
        return 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'

    @staticmethod
    def get_vision_file_name() -> str:
        return 'mmproj-Qwen4-35B-A3B-BF16.gguf'

    @staticmethod
    def get_ngram_file_name() -> str:
        return 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf'

    @staticmethod
    def get_second_shard_file_name() -> str:
        return 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'
