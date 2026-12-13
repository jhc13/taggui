from pathlib import Path

import numpy as np

from utils.cuda_preload import preload_cuda_libs

# Must run before llama_cpp is imported; see utils/cuda_preload.py.
preload_cuda_libs()

from llama_cpp import Llama  # noqa: E402
from llama_cpp.llama_chat_format import MTMDChatHandler  # noqa: E402
from auto_captioning.auto_captioning_model import AutoCaptioningModel
from auto_captioning.image_utils import build_caption_messages
from auto_captioning.llama_settings import (build_llama_kwargs,
                                            build_template_variables,
                                            get_llama_settings,
                                            split_thinking_block)
from utils.image import Image
from auto_captioning.worker_context import WorkerContext
from auto_captioning.settings_group import LLAMA_GROUPS, SettingGroup


class LlamaVisionChatHandler(MTMDChatHandler):
    """`MTMDChatHandler` that renders the GGUF chat template with extra
    variables, e.g. `enable_thinking=False` to suppress the reasoning block
    of thinking models."""

    def __init__(self, clip_model_path: str,
                 template_variables: dict | None = None, **kwargs):
        super().__init__(clip_model_path, **kwargs)
        self.template_variables = dict(template_variables or {})

    def __call__(self, **kwargs):
        for key, value in self.template_variables.items():
            kwargs.setdefault(key, value)
        return super().__call__(**kwargs)


class LlamaCaptioningModel(AutoCaptioningModel):

    # Whether the model's chat template takes a `reasoning_effort`
    # variable (the Qwen 3.8 template does; the Gemma 4's does not).
    supports_reasoning_effort = False

    # The token that ends the model's thinking block in the raw
    # completion (the tokenizer renders it as literal text). `None` for
    # models without a thinking block; with thinking on, `generate_caption`
    # keeps only the text after the token's last occurrence.
    thinking_end_token: str | None = None

    def __init__(self,
                 worker_context: WorkerContext,
                 caption_settings: dict):
        super().__init__(worker_context, caption_settings)
        generation_params = caption_settings['generation_parameters']
        self.max_tokens = generation_params['max_new_tokens']
        self.temperature = generation_params['temperature']
        self.top_k = generation_params['top_k']
        self.top_p = generation_params['top_p']
        self.repeat_penalty = generation_params['repetition_penalty']
        self.seed = caption_settings['seed']
        llama_settings = get_llama_settings(caption_settings)
        self.llama_settings = llama_settings
        self.enable_thinking = llama_settings['enable_thinking']

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        # TODO configure these groups.
        return LLAMA_GROUPS

    def update_caption_settings(self, caption_settings: dict):
        super().update_caption_settings(caption_settings)
        generation_params = caption_settings['generation_parameters']
        self.max_tokens = generation_params['max_new_tokens']
        self.temperature = generation_params['temperature']
        self.top_k = generation_params['top_k']
        self.top_p = generation_params['top_p']
        self.repeat_penalty = generation_params['repetition_penalty']
        self.seed = caption_settings['seed']
        # The thinking settings are chat-template variables, not model-
        # load arguments, so they are applied to the already-loaded
        # handler in place: it renders the template with its current
        # `template_variables` on every call, and `Llama` looks its
        # `chat_handler` up dynamically, so the next caption picks them
        # up without a model reload.
        llama_settings = get_llama_settings(caption_settings)
        self.llama_settings = llama_settings
        self.enable_thinking = llama_settings['enable_thinking']
        if self.processor is not None:
            self.processor.template_variables = build_template_variables(
                llama_settings, self.supports_reasoning_effort)


    @staticmethod
    def get_model_repo_id() -> str:
        raise NotImplementedError("The model repo id must be overidden in a child class")

    @staticmethod
    def get_model_file_name() -> str:
        raise NotImplementedError("The model file must be overidden in a child class")

    @staticmethod
    def get_vision_file_name() -> str:
        raise NotImplementedError("The vision file must be overidden in a child class")

    def get_template_variables(self) -> dict:
        # Extra variables rendered into the GGUF chat template (the
        # thinking settings, read from the `llama_settings` section).
        return build_template_variables(
            get_llama_settings(self.caption_settings),
            self.supports_reasoning_effort)

    def get_chat_handler(self, models_directory_path: Path | None):
        """Return a chat handler for this model.

        Uses `LlamaVisionChatHandler`, the generic multimodal handler that
        `Gemma4ChatHandler` is built on top of. It renders the chat template
        embedded in the GGUF file, so most subclasses do not need to override
        this."""
        vision_file_name = self.get_vision_file_name()
        template_variables = self.get_template_variables()
        if models_directory_path:
            vision_path = models_directory_path / vision_file_name
            return LlamaVisionChatHandler(
                clip_model_path=str(vision_path),
                template_variables=template_variables)
        return LlamaVisionChatHandler.from_pretrained(
            repo_id=self.get_model_repo_id(),
            filename=vision_file_name,
            template_variables=template_variables)

    def get_llama_kwargs(self) -> dict:
        """The `Llama` / `Llama.from_pretrained` constructor arguments for
        this model's current settings: the context size, the GPU-layer
        offload and the KV cache quantization from the `llama_settings`
        section. (These are process-level: changing them starts a fresh
        worker, see `model_subprocess_manager._config_signature`.)"""
        return build_llama_kwargs(
            get_llama_settings(self.caption_settings))

    def get_error_message(self):
        pass

    def get_model_inputs(self, image_prompt: str,
                         image: Image) -> dict | np.ndarray:
        # The shared message list (system prompt + the image as a data URI
        # and the prompt text); see `auto_captioning/image_utils.py`.
        return build_caption_messages(image_prompt, Path(image.path))

    def load_processor_and_model(self):
        print(f'Loading {self.model_id}...')
        models_directory_path = self.context.models_directory_path
        self.processor = self.get_chat_handler(models_directory_path)
        # Shared by both loading paths.
        llama_kwargs = {'chat_handler': self.processor,
                        **self.get_llama_kwargs()}
        if models_directory_path:
            model_path = models_directory_path / self.get_model_file_name()
            self.model = Llama(model_path=str(model_path),
                               **llama_kwargs)
        else:
            self.model = Llama.from_pretrained(
                repo_id=self.get_model_repo_id(),
                filename=self.get_model_file_name(),
                **llama_kwargs)

    def generate_caption(self, model_inputs: dict | np.ndarray,
                         image_prompt: str) -> tuple[str, str]:
        response = self.model.create_chat_completion(
            messages=model_inputs,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repeat_penalty=self.repeat_penalty,
            seed=self.seed
        )
        raw_caption = response['choices'][0]['message']['content'].strip()
        # With thinking enabled the completion starts with the model's
        # reasoning block: the thinking is shown in the console, and only
        # the text after the block's end token is kept as the caption.
        thinking, caption = split_thinking_block(raw_caption,
                                                 self.thinking_end_token)
        note = ''
        if self.enable_thinking and self.thinking_end_token:
            if not caption:
                # No text after the block's end token (or an empty
                # completion) — the generation was most likely cut off by
                # the maximum token count, so everything the model wrote
                # is reasoning, not a caption. The console shows it, but
                # nothing is saved (an empty caption is a no-op for the
                # tags and the description).
                note = ('No caption text was found after the thinking '
                        'block — the generation was likely cut off, so '
                        'nothing was saved.')
            elif self.thinking_end_token not in raw_caption:
                # The model never emitted the block's end token: the text
                # may be a caption (the model skipped the block) or
                # reasoning (a generation cut off inside the block). It is
                # saved either way, but the ambiguity is flagged.
                note = ('The thinking block was never closed — if the '
                        'generation was cut off inside it, the saved '
                        'caption may contain reasoning text.')
        # Mirror `TransformersCaptioningModel.get_caption_from_generated_tokens`
        # so that `Remove tag separators in caption` is honored: replace the
        # tag separator with a space so the caption is kept as a single
        # free-form tag.
        if self.remove_tag_separators:
            caption = caption.replace(self.context.tag_separator, ' ').strip()
        console_output = '\n\n'.join(
            part for part in (thinking, caption, f'({note})' if note else '')
            if part)
        return caption, console_output
