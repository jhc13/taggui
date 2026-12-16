from auto_captioning.llama_server_captioning_model import \
    LlamaServerCaptioningModel
from auto_captioning.settings_group import QWEN38_GROUPS, SettingGroup


class Qwen38(LlamaServerCaptioningModel):
    """Qwen 3.8 27B uncensored (HauhauCS Aggressive) image captioning
    model, run through a `llama-server` subprocess (see the module
    docstring of `llama_server_captioning_model.py`)."""

    # The Qwen 3.8 chat template takes a `reasoning_effort` variable
    # (`xhigh` / `medium` / `low`, read while thinking is on).
    supports_reasoning_effort = True

    # With thinking on the model writes its reasoning block, then the
    # caption; the token that closes the block is rendered as literal
    # text in the completion, so `generate_caption` keeps only the text
    # after its last occurrence. Built from parts like the shared
    # constant in `llama_settings.py`: the raw marker collides with the
    # markup the tooling around this repo processes (AGENTS.md), so no
    # file carries it literally.
    thinking_end_token = '<' + '/think' + '>'

    # The image-token ceiling for large images: up to 4096 tokens
    # (~2048x2048) keeps full detail instead of the mmproj default cap
    # (2116 tokens, ~1472x1472). The 8192 context fits the worst case
    # (4096 image tokens + prompt + generation). No min floor — small
    # images stay native (upscaling adds interpolated pixels and
    # prefill cost, not detail). The base class declares no budget.
    image_max_tokens = 4096

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        return QWEN38_GROUPS

    @staticmethod
    def get_default_prompt() -> str:
        return 'Describe this image in extensive detail. Use explicit uncensored language without any euphemisms. Output only the image description.'

    @staticmethod
    def get_model_repo_id() -> str:
        return 'HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF'

    @staticmethod
    def get_model_file_name() -> str:
        return 'Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf'

    @staticmethod
    def get_vision_file_name() -> str:
        return 'mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf'
