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

    @staticmethod
    def _oriented_block_image() -> PILImage.Image:
        """A 60x40 black image with a red block in its top-left corner —
        asymmetric under rotation, so the rotation direction is pinned."""
        image = PILImage.new('RGB', (60, 40), 'black')
        for x in range(20):
            for y in range(20):
                image.putpixel((x, y), (255, 0, 0))
        return image

    def test_an_oriented_jpeg_is_re_encoded_transposed(self, tmp_path):
        # The server's decoder ignores the Exif orientation while the app
        # displays these images auto-rotated, so an oriented file is
        # rotated here and re-encoded as PNG. Stored 60x40 with orientation
        # 6 (rotate 90 CW) displays as 40x60: the red top-left corner lands
        # top-right.
        exif = PILImage.Exif()
        exif[0x0112] = 6
        path = tmp_path / 'oriented.jpg'
        self._oriented_block_image().save(path, format='JPEG',
                                          exif=exif.tobytes())
        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/png;base64,')
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.format == 'PNG'
            assert image.size == (40, 60)
            r, g, b = image.getpixel((35, 10))  # the rotated red block
            assert r > g and r > b
            r, g, b = image.getpixel((5, 5))    # the old top-left corner
            assert not (r > g and r > b)

    def test_an_oriented_webp_is_transposed(self, tmp_path):
        # The conversion branch (non-passthrough format) applies the Exif
        # orientation like the passthrough path.
        exif = PILImage.Exif()
        exif[0x0112] = 6
        path = tmp_path / 'oriented.webp'
        self._oriented_block_image().save(path, format='WEBP',
                                          exif=exif.tobytes(), lossless=True)
        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/png;base64,')
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.size == (40, 60)
            assert image.getpixel((35, 10)) == (255, 0, 0)
            assert image.getpixel((5, 5)) == (0, 0, 0)

    def test_a_paletted_transparent_image_keeps_its_alpha(self, tmp_path):
        # A "P" mode image with a transparency chunk reports no "A" band;
        # it must keep its alpha instead of flattening onto the palette's
        # first color. PIL detects the format by content, so paletted PNG
        # content under a non-passthrough extension reaches the conversion
        # branch.
        image = PILImage.new('P', (4, 3))
        image.putpalette([255, 0, 0, 0, 0, 255] + [0] * (256 * 3 - 6))
        image.putpixel((0, 0), 0)  # index 0: transparent
        image.putpixel((1, 0), 1)  # index 1: opaque blue
        buffer = io.BytesIO()
        image.save(buffer, format='PNG', transparency=0)
        path = tmp_path / 'mislabeled.webp'
        path.write_bytes(buffer.getvalue())

        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/png;base64,')
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.mode == 'RGBA'
            assert image.getpixel((0, 0))[3] == 0    # the transparency kept
            assert image.getpixel((1, 0))[3] == 255  # the opaque pixel

    def test_an_oriented_cmyk_jpeg_is_encoded_as_rgb(self, tmp_path):
        # Regression: the oriented passthrough branch saved the PNG without
        # normalizing the mode, and PNG cannot store CMYK — an oriented CMYK
        # JPEG (a print/scan file) raised "cannot write mode CMYK as PNG"
        # and the image was skipped by the captioning run. The mode is
        # converted to RGB on the way to PNG, like the other branch does.
        exif = PILImage.Exif()
        exif[0x0112] = 6
        path = tmp_path / 'oriented_cmyk.jpg'
        self._oriented_block_image().convert('CMYK').save(
            path, format='JPEG', exif=exif.tobytes())
        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/png;base64,')
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.format == 'PNG'
            assert image.mode == 'RGB'
            assert image.size == (40, 60)
            r, g, b = image.getpixel((35, 10))  # the rotated red block
            assert r > g and r > b
            r, g, b = image.getpixel((5, 5))    # the old top-left corner
            assert not (r > g and r > b)

    def test_an_oriented_paletted_transparent_png_keeps_its_alpha(
            self, tmp_path):
        # The oriented passthrough branch keeps alpha like the conversion
        # branch: a "P" image with a transparency chunk (stored 4x3,
        # orientation 6) displays as 3x4 with the transparent pixel at its
        # rotated position.
        image = PILImage.new('P', (4, 3))
        image.putpalette([255, 0, 0, 0, 0, 255] + [0] * (256 * 3 - 6))
        image.putpixel((0, 0), 0)  # index 0: transparent
        image.putpixel((1, 0), 1)  # index 1: opaque blue
        exif = PILImage.Exif()
        exif[0x0112] = 6
        path = tmp_path / 'oriented.png'
        image.save(path, format='PNG', transparency=0, exif=exif.tobytes())

        uri = image_to_data_uri(path)
        assert uri.startswith('data:image/png;base64,')
        decoded = base64.b64decode(uri.split(',', 1)[1])
        with PILImage.open(io.BytesIO(decoded)) as image:
            assert image.mode == 'RGBA'
            assert image.size == (3, 4)
            assert image.getpixel((2, 0))[3] == 0    # the transparency kept
            assert image.getpixel((2, 1))[3] == 255  # the opaque pixel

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
