import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """加载微调权重和 BPE 合并表，初始化图像与文本编码器。"""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        """将图片路径或文件流中的图像编码为 512 维单位向量。"""
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        """将一条或多条文本编码为每行 512 维的单位向量。"""
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08 计算图文余弦相似度矩阵，行对应图片，列对应文本。"""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09 对同下标配对的图文计算两个检索方向的平均交叉熵。"""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        scores = self.similarity(images, texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        logits = scores * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            sums = np.exp(shifted).sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            row_losses = [math.log(total) - float(shifted[i, i]) for i, total in enumerate(sums)]

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            losses.append(sum(row_losses) / len(row_losses))

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        return sum(losses) / len(losses)

    def rank(self, scores):
        """按分数降序返回候选下标，同分时保留原顺序。"""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
