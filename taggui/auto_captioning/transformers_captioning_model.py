from __future__ import annotations

import re
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image as PilImage
from PIL.ImageOps import exif_transpose

from utils.enums import CaptionDevice
from utils.image import Image
from auto_captioning.auto_captioning_model import AutoCaptioningModel
from auto_captioning.worker_context import WorkerContext
from auto_captioning.settings_group import TRANSFORMERS_GROUPS, SettingGroup

class TransformersCaptioningModel(AutoCaptioningModel):
    dtype = torch.float16
    # `use_safetensors` semantics (verified on transformers 5.x): `True`
    # requires safetensors weights and errors if absent; `None` uses
    # safetensors when available and falls back to `.bin`. Models without a
    # safetensors version (e.g. Florence-2) override this with `None`.
    use_safetensors = True
    model_load_context_manager = nullcontext()
    # `transformers_model_class` is deliberately *not* defined here (it used to
    # be `AutoModelForImageTextToText`). Defining it would require importing
    # `transformers` at class-definition time, which would pull the whole
    # transformers stack into the non-transformers backends that subclass this
    # class (the WD Tagger, PixAI Tagger). Instead `load_model` resolves it
    # lazily: a subclass that overrides `transformers_model_class` is found via
    # `getattr`, and the generic default is imported on first use.
    image_mode = 'RGB'

    def __init__(self,
                 worker_context: WorkerContext,
                 caption_settings: dict):
        super().__init__(worker_context, caption_settings)
        self.device_setting: CaptionDevice = caption_settings['device']
        self.device: torch.device = self._get_device()
        if self.dtype == torch.bfloat16:
            # Imported lazily (only reached when a model requests `bfloat16`)
            # so that importing this module does not require `transformers`.
            from transformers.utils.import_utils import \
                is_torch_bf16_gpu_available
            if self.device.type != 'cuda' or not is_torch_bf16_gpu_available():
                self.dtype = torch.float16
        self.dtype_argument = ({'dtype': self.dtype}
                               if self.device.type == 'cuda' else {})
        self.caption_start = caption_settings['caption_start'].strip()
        self.load_in_4_bit = caption_settings['load_in_4_bit']
        self.bad_words_string = caption_settings['bad_words']
        self.forced_words_string = caption_settings['forced_words']
        self.generation_parameters = caption_settings['generation_parameters']
        self.beam_count = self.generation_parameters['num_beams']

    @classmethod
    def get_setting_groups(cls) -> set[SettingGroup]:
        return TRANSFORMERS_GROUPS

    def update_caption_settings(self, caption_settings: dict):
        super().update_caption_settings(caption_settings)
        self.caption_start = caption_settings['caption_start'].strip()
        self.bad_words_string = caption_settings['bad_words']
        self.forced_words_string = caption_settings['forced_words']
        self.generation_parameters = caption_settings['generation_parameters']
        self.beam_count = self.generation_parameters['num_beams']

    def _get_device(self) -> torch.device:
        if (self.device_setting == CaptionDevice.GPU
                and torch.cuda.is_available()):
            gpu_index = self.caption_settings['gpu_index']
            device = torch.device(f'cuda:{gpu_index}')
        else:
            device = torch.device('cpu')
        return device

    def get_error_message(self) -> str | None:
        if self.forced_words_string.strip() and self.beam_count < 2:
            return ('`Number of beams` must be greater than 1 when `Include '
                    'in caption` is not empty.')
        return self.get_additional_error_message()

    def get_processor(self):
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(self.model_id,
                                             trust_remote_code=True)

    def get_model_load_arguments(self) -> dict:
        arguments = {'device_map': self.device, 'trust_remote_code': True,
                     'use_safetensors': self.use_safetensors}
        if self.load_in_4_bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_quant_storage=self.dtype,
                bnb_4bit_use_double_quant=True
            )
            arguments['quantization_config'] = quantization_config
        if self.device.type == 'cuda':
            arguments['dtype'] = self.dtype
        return arguments

    def load_model(self, model_load_arguments: dict):
        # Resolve the model class lazily (see the class-body note about
        # `transformers_model_class`). A subclass that overrides it is found
        # here; the generic default is imported only when it is actually used.
        model_class = getattr(type(self), 'transformers_model_class', None)
        if model_class is None:
            from transformers import AutoModelForImageTextToText
            model_class = AutoModelForImageTextToText
        with self.model_load_context_manager:
            model = model_class.from_pretrained(
                self.model_id, **model_load_arguments)
        model.eval()
        return model

    def patch_source_code(self) -> bool:
        # Return `True` if the source code was patched.
        return False

    def get_model(self):
        model_load_arguments = self.get_model_load_arguments()
        model = self.load_model(model_load_arguments)
        if self.patch_source_code():
            print('Patched the model source code. Reloading the model...')
            model = self.load_model(model_load_arguments)
        return model

    def load_processor_and_model(self):
        models_directory_path = self.context.models_directory_path
        if models_directory_path:
            config_path = models_directory_path / self.model_id / 'config.json'
            tags_path = (models_directory_path / self.model_id
                         / 'selected_tags.csv')
            if config_path.is_file() or tags_path.is_file():
                self.model_id = str(models_directory_path / self.model_id)
        # Only GPUs support 4-bit quantization.
        self.load_in_4_bit = self.load_in_4_bit and self.device.type == 'cuda'
        # Load the new processor and model. The parent process clears the
        # console when the worker reports the model is loaded.
        print(f'Loading {self.model_id}...')
        self.processor = self.get_processor()
        self.model = self.get_model()

    def load_image(self, image: Image) -> PilImage:
        pil_image = PilImage.open(image.path)
        # Rotate the image according to the orientation tag.
        pil_image = exif_transpose(pil_image)
        pil_image = pil_image.convert(self.image_mode)
        return pil_image

    def get_input_text(self, image_prompt: str) -> str:
        if image_prompt and self.caption_start:
            text = f'{image_prompt} {self.caption_start}'
        else:
            text = image_prompt or self.caption_start
        return text

    def get_model_inputs(self, image_prompt: str,
                         image: Image) -> BatchFeature | dict | np.ndarray:
        text = self.get_input_text(image_prompt)
        pil_image = self.load_image(image)
        model_inputs = (self.processor(text=text, images=pil_image,
                                       return_tensors='pt')
                        .to(self.device, **self.dtype_argument))
        return model_inputs

    def get_generation_model(self):
        return self.model

    def get_tokenizer(self):
        return self.processor.tokenizer

    def get_bad_words_ids(self) -> list[list[int]] | None:
        if not self.bad_words_string.strip():
            return None
        words = re.split(r'(?<!\\),', self.bad_words_string)
        words = [word.strip() for word in words if word.strip()]
        if not words:
            return None
        words = [word.replace(r'\,', ',') for word in words]
        # Also discourage generating the versions of the words with spaces
        # before them.
        words += [' ' + word for word in words]
        bad_words_ids = self.tokenizer(words,
                                       add_special_tokens=False).input_ids
        return bad_words_ids

    def get_forced_words_ids(self) -> list[list[list[int]]] | None:
        if not self.forced_words_string.strip():
            return None
        word_groups = re.split(r'(?<!\\),', self.forced_words_string)
        forced_words_ids = []
        for word_group in word_groups:
            word_group = word_group.strip().replace(r'\,', ',')
            words = re.split(r'(?<!\\)\|', word_group)
            words = [word.strip() for word in words if word.strip()]
            if not words:
                continue
            words = [word.replace(r'\|', '|') for word in words]
            words_ids = self.tokenizer(words,
                                       add_special_tokens=False).input_ids
            forced_words_ids.append(words_ids)
        if not forced_words_ids:
            return None
        return forced_words_ids

    @staticmethod
    def get_additional_generation_parameters() -> dict:
        return {}

    @staticmethod
    def postprocess_image_prompt(image_prompt: str) -> str:
        return image_prompt

    @staticmethod
    def postprocess_generated_text(generated_text: str) -> str:
        return generated_text

    def get_caption_from_generated_tokens(
            self, generated_token_ids: torch.Tensor, image_prompt: str) -> str:
        generated_text = self.processor.batch_decode(
            generated_token_ids, skip_special_tokens=True)[0]
        image_prompt = self.postprocess_image_prompt(image_prompt)
        generated_text = self.postprocess_generated_text(generated_text)
        if image_prompt.strip() and generated_text.startswith(image_prompt):
            caption = generated_text[len(image_prompt):]
        elif (self.caption_start
              and generated_text.startswith(self.caption_start)):
            caption = generated_text
        else:
            caption = f'{self.caption_start} {generated_text.strip()}'
        caption = caption.strip()
        if self.remove_tag_separators:
            caption = caption.replace(self.context.tag_separator, ' ')
        return caption

    def generate_caption(self, model_inputs: BatchFeature | dict | np.ndarray,
                         image_prompt: str) -> tuple[str, str]:
        generation_model = self.get_generation_model()
        self.tokenizer = self.get_tokenizer()
        bad_words_ids = self.get_bad_words_ids()
        forced_words_ids = self.get_forced_words_ids()
        additional_generation_parameters = (
            self.get_additional_generation_parameters())
        with torch.inference_mode():
            generated_token_ids = generation_model.generate(
                **model_inputs, bad_words_ids=bad_words_ids,
                force_words_ids=forced_words_ids, **self.generation_parameters,
                **additional_generation_parameters)
        caption = self.get_caption_from_generated_tokens(generated_token_ids,
                                                         image_prompt)
        console_output_caption = caption
        return caption, console_output_caption
