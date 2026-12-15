import numpy as np
from PIL import Image


class PreprocessImage:
    def __call__(self, path):
        """将图片短边缩放至 224 像素，居中裁剪为正方形后将 RGB 图像交给 to_tensor。"""
        with Image.open(path) as image:
            width, height = image.size
            if width <= height:
                size = (224, int(224 * height / width))
            else:
                size = (int(224 * width / height), 224)
            image = image.resize(size, Image.Resampling.BICUBIC)
            left = round((size[0] - 224) / 2)
            top = round((size[1] - 224) / 2)
            image = image.crop((left, top, left + 224, top + 224)).convert('RGB')
            return self.to_tensor(image)

    def to_tensor(self, image):
        """将 RGB 像素按通道标准化，返回形状为 [1, 3, 224, 224] 的浮点数组。"""
        pixels = np.array(image, dtype='float32').transpose(2, 0, 1) / np.float32(255)
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
        return ((pixels - mean) / std)[None]
