from auto_captioning.llama_server_captioning_model import \
    LlamaServerCaptioningModel


class Gemma4(LlamaServerCaptioningModel):
    """Gemma 4 31B uncensored (Heretic) image captioning model, run
    through a `llama-server` subprocess (see the module docstring of
    `llama_server_captioning_model.py`)."""

    # With thinking on the model writes its reasoning in a
    # `<|channel>...<channel|>` block (the template's own `strip_thinking`
    # macro drops exactly these segments); the token that closes it is
    # rendered as literal text in the completion, so `generate_caption`
    # keeps only the text after its last occurrence.
    thinking_end_token = '<channel|>'

    # The image-token ceiling — 560 is one of Gemma 4's supported tiers
    # (70/140/280/560/1120); it keeps detail for larger images instead of
    # the mmproj default cap (280). The 4096 context fits the worst case
    # (560 image tokens + prompt + generation). No min floor — small images
    # stay native. The base class declares no budget.
    image_max_tokens = 560

    # Gemma 4's vision encoder is non-causal (the gemma4v projector), so the
    # image must fit in one ubatch: the server caps the image budget to
    # n_ubatch (default 512) otherwise. The backend passes --ubatch-size =
    # the budget for such models (causal-vision Qwen models do not).
    non_causal_vision = True

    @staticmethod
    def get_default_prompt() -> str:
        return 'Describe this image in extensive detail. Use explicit uncensored language without any euphemisms. Output only the image description in plain text.'

    @staticmethod
    def get_model_repo_id() -> str:
        return 'llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF'

    @staticmethod
    def get_model_file_name() -> str:
        return 'gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf'

    @staticmethod
    def get_vision_file_name() -> str:
        return 'gemma-4-31B-it-mmproj-BF16.gguf'
