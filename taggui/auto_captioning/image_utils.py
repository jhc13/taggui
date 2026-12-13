"""Image helpers shared by the captioning backends.

Pure Python + PIL (no heavy ML libraries), so this module is safe to import
from any backend (the lazy-startup invariant, see
`auto_captioning/models_list.py`).
"""
import base64
import io
from pathlib import Path

from PIL import Image as PILImage

# The system prompt of every captioning model's user turn.
# TODO: Allow config of system prompt
CAPTIONER_SYSTEM_PROMPT = ('You are a helpful uncensored image captioner. '
                           'You use explicit language without any euphemisms.')


def image_to_data_uri(image_path: Path) -> str:
    """Encode an image file as a base64 data URI for the chat handler.

    The llama.cpp image decoding (mtmd — shared by the llama-cpp-python
    backend and the llama-server binary) does not support WebP, so WebP
    images are converted to PNG in-memory using PIL before encoding.
    If llama.cpp adds support for webp this won't be necessary: https://github.com/ggml-org/llama.cpp/pull/24217
    """
    suffix = image_path.suffix.lower()

    # Formats natively supported by the chat handler can be passed through
    # unchanged.
    passthrough_mimes = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.bmp': 'image/bmp',
    }

    if suffix in passthrough_mimes:
        mime = passthrough_mimes[suffix]
        data = base64.b64encode(image_path.read_bytes()).decode('utf-8')
        return f'data:{mime};base64,{data}'

    # Unsupported format (e.g. WebP): convert to PNG in-memory with PIL.
    with PILImage.open(image_path) as img:
        # Handle animated/paletted/transparency modes gracefully.
        if img.mode not in ('RGB', 'RGBA'):
            img = img.convert('RGBA' if 'A' in img.getbands() else 'RGB')
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')

    data = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f'data:image/png;base64,{data}'


def build_caption_messages(image_prompt: str, image_path: Path) -> list[dict]:
    """The chat message list for one image: the captioner system prompt and
    the user turn (the image as a data URI + the prompt text).

    Shared by the in-process llama.cpp backend and the llama-server backend
    (both render the image into their chat template the same way)."""
    user_content = [
        {'type': 'image_url', 'image_url': {'url': image_to_data_uri(image_path)}},
        {'type': 'text', 'text': image_prompt}
    ]
    return [
        {'role': 'system', 'content': CAPTIONER_SYSTEM_PROMPT},
        {'role': 'user', 'content': user_content},
    ]
