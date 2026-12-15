"""Render the patch order on RGB values without changing model inference."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image
from preprocess_image import PreprocessImage


class DisplayCrop(PreprocessImage):
    def to_tensor(self, image):
        # Inherit the real resize/crop. Keep uint8 colors for display only.
        return np.array(image).transpose(2, 0, 1)[None]


def assemble(patches):
    """Read each row as CHW, then tile the 49 rows from left to right."""
    tiles = patches.reshape(7, 7, 3, 32, 32)
    pixels = tiles.transpose(0, 3, 1, 4, 2).reshape(224, 224, 3)
    return Image.fromarray(pixels)


def patch_views(encoder, source):
    rgb = DisplayCrop()(source)
    correct = encoder.patchify(rgb)
    # This counterexample never enters the search or modifies the encoder.
    wrong = rgb.reshape(1, 49, 3072)
    return assemble(correct), assemble(wrong)


def png_url(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
