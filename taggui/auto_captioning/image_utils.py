"""Image helpers for the llama-server captioning backend.

Pure Python + PIL (no heavy ML libraries), so this module is safe to import
from anywhere (the lazy-startup invariant, see
`auto_captioning/models_list.py`).
"""
import base64
import io
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageOps as PILImageOps

# The system prompt of every captioning model's user turn.
# TODO: Allow config of system prompt
CAPTIONER_SYSTEM_PROMPT = ('You are a helpful uncensored image captioner. '
                           'You use explicit language without any euphemisms.')


def _exif_orientation(raw: bytes) -> int | None:
    """The Exif orientation tag (274) of an image file's bytes, or None when
    the file has no readable EXIF."""
    try:
        with PILImage.open(io.BytesIO(raw)) as img:
            return img.getexif().get(274)
    except Exception:
        return None


def _encode_transposed_as_png(img: PILImage.Image) -> bytes:
    """The PNG bytes of `img` with its Exif orientation applied.

    The server's decoder ignores the Exif orientation tag, so the rotation
    is baked into the pixels here. The mode is then normalized to RGB/RGBA
    before saving: PNG cannot store every mode PIL decodes (a CMYK JPEG,
    say — "cannot write mode CMYK as PNG"), and a paletted image with a
    transparency chunk ("P" mode reports no "A" band) must keep its alpha
    instead of flattening onto the palette's first color.
    """
    img = PILImageOps.exif_transpose(img)
    has_alpha = ('A' in img.getbands()
                 or (img.mode == 'P' and 'transparency' in img.info))
    if img.mode not in ('RGB', 'RGBA'):
        img = img.convert('RGBA' if has_alpha else 'RGB')
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return buffer.getvalue()


def image_to_data_uri(image_path: Path) -> str:
    """Encode an image file as a base64 data URI for the chat handler.

    The llama.cpp image decoding (mtmd — used by the llama-server binary)
    does not support WebP, so WebP images are converted to PNG in-memory
    using PIL before encoding.
    The server's decoder also ignores the Exif orientation tag, while the
    app displays these images auto-rotated, so a file whose orientation
    requests a rotation or flip is applied here (re-encoded as PNG); files
    without one (the common case) are passed through unchanged.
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
        raw = image_path.read_bytes()
        if _exif_orientation(raw) in (None, 1):
            data = base64.b64encode(raw).decode('utf-8')
            return f'data:{mime};base64,{data}'
        # Oriented file: apply the rotation/flip and re-encode as PNG.
        with PILImage.open(io.BytesIO(raw)) as img:
            png_bytes = _encode_transposed_as_png(img)
        data = base64.b64encode(png_bytes).decode('utf-8')
        return f'data:image/png;base64,{data}'

    # Unsupported format (e.g. WebP): convert to PNG in-memory with PIL
    # (the orientation is applied the same way, see the helper).
    with PILImage.open(image_path) as img:
        png_bytes = _encode_transposed_as_png(img)

    data = base64.b64encode(png_bytes).decode('utf-8')
    return f'data:image/png;base64,{data}'


def build_caption_messages(image_prompt: str, image_path: Path) -> list[dict]:
    """The chat message list for one image: the captioner system prompt and
    the user turn (the image as a data URI + the prompt text).

    Used by the llama-server backend when it builds a request (the server
    renders the image into its chat template)."""
    user_content = [
        {'type': 'image_url', 'image_url': {'url': image_to_data_uri(image_path)}},
        {'type': 'text', 'text': image_prompt}
    ]
    return [
        {'role': 'system', 'content': CAPTIONER_SYSTEM_PROMPT},
        {'role': 'user', 'content': user_content},
    ]
