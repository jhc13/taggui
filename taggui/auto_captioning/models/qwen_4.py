from auto_captioning.llama_server_captioning_model import \
    LlamaServerCaptioningModel
from auto_captioning.llama_settings import (DEFAULT_LLAMA_SETTINGS,
                                            QWEN4_NGRAM_TABLES,
                                            QWEN_THINKING_END_TOKEN,
                                            resolve_reasoning_effort)
from auto_captioning.settings_group import QWEN4_GROUPS, SettingGroup


class Qwen4(LlamaServerCaptioningModel):
    """Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO, IQ3_XXS build) vision captioning
    model, run through a `llama-server` subprocess (see the module docstring
    of `llama_server_captioning_model.py`).

    The model's n-gram embedding table is a separate GGUF that the Hub keeps
    under `ngram/` in two sizes — Q8_0 (~22 GB) and BF16 (~41 GB, the model
    card's recommendation, not benchmarked against Q8_0) — and llama.cpp's
    Qwen4 layout expects it as the model's second shard, so the download step
    links the chosen one (the `llama_settings` `ngram_table` setting, default
    BF16 — the model card's recommendation) as `...-00002-of-00002.gguf` next
    to the model file (the local-file layout already has that name — LM
    Studio's documented flow is the same rename). The token embedding and
    the table are assigned to the CPU/SSD
    automatically whatever the GPU-layer offload is; the table stays on the
    SSD, memory-mapped, and only the rows a token needs are read.

    Thinking is effort-controlled only — the model card documents the
    `reasoning_effort` chat-completion body field with the values
    `xhigh`/`high`/`low`/`off` (default `high`; `off` = no thinking block),
    so there is no "Enable thinking" row: the effort row alone is the
    thinking control. The effort is sent as the body field the card documents
    (verified against the pinned build: b13171's `common/chat.cpp` parses
    `reasoning_effort` from the request JSON and applies it via
    `jinja::caps_apply_reasoning_effort`); `enable_thinking` is deliberately
    not sent — the server's `--reasoning` default (auto) enables thinking for
    templates that support it.
    TODO: verify the values against the GGUF's embedded template on the first
    real run — the earlier template check disagreed with the model card,
    which is authoritative here.
    """

    supports_reasoning_effort = True

    # With thinking on the model writes its reasoning block, then the
    # caption; the block's end token is the same one the Qwen 3.8 uses
    # (verified against the Qwen 4 chat template). Never used as a
    # generation stop sequence — it is only a post-hoc split point.
    thinking_end_token = QWEN_THINKING_END_TOKEN

    # The image-token ceiling for large images: up to 4096 tokens
    # (~2048x2048) keeps full detail instead of the mmproj default cap
    # (2116 tokens, ~1472x1472). The 8192 context fits the worst case
    # (4096 image tokens + prompt + generation). No min floor — small
    # images stay native (upscaling adds interpolated pixels and
    # prefill cost, not detail). The base class declares no budget.
    image_max_tokens = 4096

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        return QWEN4_GROUPS

    @staticmethod
    def get_default_prompt() -> str:
        return 'Describe this image in extensive detail. Use explicit uncensored language without any euphemisms. Output only the image description in plain text.'

    @staticmethod
    def get_model_repo_id() -> str:
        return 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'

    @staticmethod
    def get_model_file_name() -> str:
        return 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'

    @staticmethod
    def get_vision_file_name() -> str:
        return 'mmproj-Qwen4-35B-A3B-BF16.gguf'

    def get_ngram_file_name(self) -> str:
        """The chosen n-gram table's repo path — an instance method because
        the table size is a setting (`llama_settings` `ngram_table`, default
        BF16, the model card's recommendation; both file names are verified
        against the repository's file list). An invalid value falls back to
        the default."""
        table = self.llama_settings.get('ngram_table')
        if table not in QWEN4_NGRAM_TABLES:
            table = DEFAULT_LLAMA_SETTINGS['ngram_table']
        return QWEN4_NGRAM_TABLES[table]

    @staticmethod
    def get_second_shard_file_name() -> str:
        return 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'

    # --- Thinking: the effort body field ---------------------------------------

    def get_thinking_fields(self) -> dict:
        # The model card documents the effort as a top-level chat-completion
        # body field, and the pinned build (b13171) parses it — see the class
        # docstring. `enable_thinking` is deliberately not sent: the server's
        # `--reasoning` default (auto) enables thinking for templates that
        # support it, and the effort alone controls it ('off' means no
        # thinking block — the card's documented flow). The value is validated
        # against the model's accepted effort list (the template raises on
        # anything else; an invalid value falls back to the model default).
        # TODO: verify against the GGUF's embedded template on the first
        # real run (the earlier template check disagreed with the card).
        return {'reasoning_effort': resolve_reasoning_effort(
            self.llama_settings, self.model_id)}

    def thinking_enabled(self) -> bool:
        # Thinking is effort-controlled here (no checkbox row): any effort
        # other than 'off' expects the thinking block — this drives the
        # console notes regardless of the (unused for this model)
        # enable-thinking setting, which may hold a stale value from another
        # model.
        return resolve_reasoning_effort(self.llama_settings,
                                        self.model_id) != 'off'
