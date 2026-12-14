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

    @staticmethod
    def get_default_prompt() -> str:
        return 'Describe this image in extensive detail. Use explicit uncensored language without any euphmisms. Output only the image description.'

    @staticmethod
    def get_model_repo_id() -> str:
        return 'llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF'

    @staticmethod
    def get_model_file_name() -> str:
        return 'gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf'

    @staticmethod
    def get_vision_file_name() -> str:
        return 'gemma-4-31B-it-mmproj-BF16.gguf'
