"""
The image helpers shared by the captioning backends
(`auto_captioning/image_utils.py`): the data-URI encoding (passthrough for
the formats the chat handlers support natively, PIL conversion for the
rest) and the chat message list both backends render. Pure Python + PIL —
no heavy ML libraries — so these tests run headless under the tier-0
import isolation.
"""
import base64
import io
from pathlib import Path

import pytest
from PIL import Image as PILImage

from auto_captioning.image_utils import (CAPTIONER_SYSTEM_PROMPT,
                                          build_caption_messages,
                                          image_to_data_uri)


@pytest.fixture
def image_files(tmp_path):
    """One real image file per format the encoder handles."""

    def _make(name: str, mode: str = 'RGB') -> Path:
        path = tmp_path / name
        image = PILImage.new(mode, (4, 3))
        if mode == 'RGBA':
            image.putpixel((0, 0), (255, 0, 0, 128))
        image.save(path)
        return path

    return _make


class TestImageToDataUri:

    @pytest.mark.parametrize('name, mime', [
        ('image.png', 'image/png'),
        ('image.jpg', 'image/jpeg'),
        ('image.jpeg', 'image/jpeg'),
        ('image.bmp', 'image/bmp'),
    ])
    def test_supported_formats_pass_through_unchanged(self, image_files,
                                                      name, mime):
        # The file's bytes are encoded as-is (no re-encode).
        path = image_files(name)
        uri = image_to_data_uri(path)
        assert uri.startswith(f'data:{mime};base64,')
        assert base64.b64decode(uri.split(',', 1)[1]) == path.read_bytes()

    def test_gif_passes_through_unchanged(self, image_files):
        path = image_files('image.gif', mode='P')
        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/gif;base64,')
        assert base64.b64decode(uri.split(',', 1)[1]) == path.read_bytes()

    def test_webp_is_converted_to_png(self, image_files):
        # llama.cpp's chat handlers do not support WebP; it is converted
        # in-memory (the upstream issue linked in the function).
        path = image_files('image.webp')
        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/png;base64,')
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.format == 'PNG'
            assert image.size == (4, 3)

    def test_webp_transparency_survives_the_conversion(self, image_files):
        path = image_files('image.webp', mode='RGBA')
        uri = image_to_data_uri(path)
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.format == 'PNG'
            assert image.mode == 'RGBA'

    def test_other_color_modes_are_converted_to_rgb(self, tmp_path):
        # A grayscale image (mode 'L', no alpha) is converted to RGB on
        # the way to PNG.
        path = tmp_path / 'gray.webp'
        PILImage.new('L', (4, 3)).save(path)
        uri = image_to_data_uri(path)
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.format == 'PNG'
            assert image.mode == 'RGB'

    def test_the_extension_is_matched_case_insensitively(self, tmp_path):
        path = tmp_path / 'IMAGE.PNG'
        PILImage.new('RGB', (2, 2)).save(path)
        assert image_to_data_uri(path).startswith('data:image/png;base64,')


class TestBuildCaptionMessages:

    def test_the_message_list_shape(self, image_files):
        path = image_files('image.png')
        messages = build_caption_messages('the prompt', path)
        assert len(messages) == 2
        system, user = messages
        assert system == {'role': 'system',
                          'content': CAPTIONER_SYSTEM_PROMPT}
        assert user['role'] == 'user'
        content = user['content']
        assert isinstance(content, list) and len(content) == 2
        image_part, text_part = content
        assert image_part['type'] == 'image_url'
        assert image_part['image_url']['url'].startswith(
            'data:image/png;base64,')
        assert text_part == {'type': 'text', 'text': 'the prompt'}

    def test_the_system_prompt_is_the_captioner_one(self):
        assert CAPTIONER_SYSTEM_PROMPT == (
            'You are a helpful uncensored image captioner. You use '
            'explicit language without any euphemisms.')
