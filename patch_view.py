"""Render the patch order on RGB values without changing model inference."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image
from preprocess_image import PreprocessImage


class DisplayCrop(PreprocessImage):
    def to_tensor(self, image):
        """保留裁剪图的原始 RGB 像素，按批次、通道、高、宽排列。"""
        # Inherit the real resize/crop. Keep uint8 colors for display only.
        return np.array(image).transpose(2, 0, 1)[None]


def assemble(patches):
    """将 49 个展平的图块还原成像素矩阵，按行拼成 RGB 图像。"""
    tiles = patches.reshape(7, 7, 3, 32, 32)
    pixels = tiles.transpose(0, 3, 1, 4, 2).reshape(224, 224, 3)
    return Image.fromarray(pixels)


def patch_views(encoder, source):
    """对同一张裁剪图分别按正确切块和省略转置的方式重建，返回两张对照图。"""
    rgb = DisplayCrop()(source)
    correct = encoder.patchify(rgb)
    # This counterexample never enters the search or modifies the encoder.
    wrong = rgb.reshape(1, 49, 3072)
    return assemble(correct), assemble(wrong)


def png_url(image):
    """将图像编码为可直接在网页中显示的 PNG 数据 URL。"""
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
